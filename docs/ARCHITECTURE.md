# Architecture

## Overview

One worker process talks to paperless-ngx; PaddleOCR runs in a child process
it starts and, if need be, kills:

```
+-----------------+      poll (tagged docs)      +------------------+
| paperless-ngx    | <---------------------------- | ocr_worker.py    |
| (REST API)       | ----------------------------> | (this container) |
+-----------------+   download doc / PATCH content +------------------+
                                                            |
                                                            v
                                                  PDFium renders PDF 
                                                  pages -> PIL images
                                                            |
                                                            v
                                                  PaddleOCR PP-OCRv6 in
                                                  a child process, per page
                                                            |
                                                            v
                                                  joined text -> PATCH
                                                  back to paperless-ngx
```

There's a small built-in HTTP server (`HealthHandler`) exposing `/health` on
`PAPERLESS_HEALTH_PORT`, used by the Docker `HEALTHCHECK`. It runs on a
background thread so it stays responsive even mid-OCR-run, and handles each
connection on its own thread with a socket timeout so one stuck client
can't block it.

## Modules

`ocr_worker.py` holds the documentation of every setting, the startup banner
and the main loop. The rest is in `worker/`, lowest layer first; a module
only imports from those above it in this table:

| Module | What it does |
|---|---|
| `configuration` | `Config` from the environment, cache directories |
| `runtime` | Logging, exceptions, shutdown, heartbeat, progress, `RunStats` |
| `imaging` | File type detection, PDF pages, choosing embedded text, image preparation |
| `pdf_page` | Everything that calls PDFium: opening, rendering and inspecting pages |
| `ocr_process`, `ocr_child` | The PaddleOCR process: the worker's side and the child's |
| `text_rows` | Putting the pieces of text PaddleOCR finds back into rows |
| `paddle_engine` | Model choice, building engines, reading one image |
| `tag_config`, `accounts` | Which tags queue a document; users and their LLM's health |
| `paperless_api` | Every call to paperless-ngx, including verified writes |
| `ledgers` | LLM pages sent today, and the list of poorly read documents |
| `worker_status`, `vision` | `/status` and summaries; the LLM client, probes and outage notes |
| `ocr_cache` | Cached text, page checkpoints, recovery ledger |
| `recognition` | A file into text, page by page |
| `pipeline` | One run: recover, claim, OCR, update |
| `http_api`, `startup` | `/health`, `/status`, `/trigger`; checks and setup |

Anything a test may replace is called through its module
(`paperless_api.update_document(...)`), so patch it where it is defined.
`vision_llm.py` is separate: it knows nothing about paperless or `Config`.

## The PaddleOCR process

Python can't interrupt a native call, and a segfault or the out-of-memory
killer takes the whole process. `OcrProcess` therefore runs PaddleOCR in a
child (`python -m worker.ocr_child`) and talks to it over a pipe, one request
at a time: build an engine, or OCR an image. `OcrEngine` stands in for
`PaddleOCR` in the worker; if the child was replaced it rebuilds itself there
before the next page. The worker never imports Paddle: the child reports the
PP-OCRv6 language list when it starts. Its temp dir is on the cache volume,
so PaddleX's move of a finished model download is a rename.

`_ocr_pages()` tries a failing page twice. In between, `check_backend()` asks
whether the engine or the LLM is broken, in which case the document stays
queued. A page that fails twice becomes a marker line, and `failed_pages()`
finds the markers again, so checkpoints and cached text carry them without
extra state. If the document fails, its checkpoint is cut back to before the
first marker, so a retry reads that page again. If it finishes with markers,
`settle_checkpoint()` keeps the checkpoint as `.partial`; with the partial tag
still on the document, `open_checkpoint()` picks it up on the next request and
only the marked pages are read and replaced.

## Run flow

1. Release stale claims: any document still carrying
   `PAPERLESS_PROCESSING_TAG` plus a queue tag (`PAPERLESS_INPUT_TAG`, or an
   AI tag when AI OCR is on) was left behind by an interrupted worker (OOM
   kill, crash, a stop that outlasted the stop timeout), so the processing
   tag is removed and the document re-queued. After
   `PAPERLESS_MAX_RECOVERIES` interruptions without progress it gets the
   error tag instead (see `RecoveryLedger` and
   [Stale claims](CONFIGURATION.md#documents-stuck-with-the-processing-tag))
2. Poll paperless-ngx for documents matching `PAPERLESS_INPUT_TAG` that
   don't have `PAPERLESS_PROCESSING_TAG` and, unless `PAPERLESS_REPROCESS=true`,
   don't have `PAPERLESS_PROCESSED_TAG` (`already_done()`: the error or partial tag cancels it); with AI OCR on, add every document
   with an AI tag that isn't claimed. If the LLM is marked down, `ai_gate()`
   probes it once and holds the AI documents for this run if it still fails
3. Re-read each document's tags, pick its model (conflicting model or AI
   tags: error tag, no OCR), then download it and identify it from its bytes
   (`sniff_mime_type()`), not just the Content-Type header. If it isn't a
   PDF or image, `skip_non_ocr_download()` asks paperless what the document
   is: only a genuinely unsupported type loses its input tag; a proxy or
   login page leaves it queued
4. For a PDF on the PaddleOCR route, `find_embedded_text()` picks the pages
   that need no OCR. If that is all of them, `_finish_skipped()` retags the
   document and stops. Then make sure the OCR engine can be built (unless the
   OCR text is already cached). If it can't, the run stops with every document still queued
   (`OCREngineUnavailableError`)
5. Apply `PAPERLESS_PROCESSING_TAG` to claim the document before OCR
6. If it's a PDF, render each page to an image with PDFium; otherwise use
   the image directly. Run PaddleOCR over each page/image with the default
   model, or with the model picked by the document's `OCR_TAG_MODELS` tag.
   Pages with trusted embedded text use it as is.
   Each finished page is appended to a checkpoint (`PageCheckpoint`), and
   pages a checkpoint already holds are skipped
7. Cache the full text, drop the checkpoint, then `PATCH` the document's `content` field with the extracted text, remove the
   processing and input tags, and apply the processed/output tag. On OCR
   failure, remove the processing and input tags and apply the error tag, so
   the document leaves the queue (re-apply the input tag to retry). On
   final-update failure, make a best-effort attempt to remove the processing
   tag; the input tag stays and the cached OCR text is reused on the next run
8. Log the run summary (`log_run_summary()`), then sleep for
   `PAPERLESS_INTERVAL_SECONDS` and repeat (daemon mode), or exit
   (oneshot mode; exit code 1 if the run failed). With `PAPERLESS_TRIGGER_MODE=webhook`, a `POST /trigger`
   ends the sleep early (see [Webhook trigger](CONFIGURATION.md#webhook-trigger))

## AI OCR route

`vision_llm.py` is pure: it knows nothing about
paperless or `Config`, takes a `VisionLLMSettings`, and turns one page image
into text over one of four wire formats (OpenAI-compatible chat completions,
Anthropic Messages, Ollama's native chat, Azure OpenAI deployments). Providers are presets in `PROVIDERS`, not code.

`process_document()` sets `use_ai` from the document's *current* tags
(`PAPERLESS_AI_INPUT_TAG`, only when `AI_OCR_PROVIDER` is set). From there
the document takes the same path as any other: `extract_text(ai=True)` swaps
PaddleOCR for `ai_recognizer()` inside `_ocr_pages()`, so rendering,
progress, heartbeats, per-page checkpoints and the result cache all apply.
Differences: the cache key comes from `VisionLLMSettings.signature()`, the AI
tag skips the processed-tag check, `fetch_candidate_documents()` adds a
second query for it, and every place that removes the input tag removes the
AI tag too (`input_tag_names()`).

Errors are classified so a dead backend can't error-tag a queue:
`LLMUnavailableError` becomes `AIBackendUnavailableError` (claim released,
AI documents are held for the run while `to_ocr` documents carry on; a
one-time outage note is posted via the notes API after `AI_OCR_NOTIFY_AFTER`); `LLMRequestError` is an ordinary per-document
OCR failure. An `LLMUnavailableError` with `model_specific` set (404, a
text-only model) for a routed `AI_OCR_TAG_MODELS` model becomes
`AIModelUnavailableError` instead: `run_once()` holds only that model's
documents and tracks it in its own `AIHealth` (`ai_model_health()`), because
the backend probe uses `AI_OCR_MODEL` and would keep passing. A 200 without an answer is split the same way: an `error` in
the body is the provider failing that page, while no error and no answer
means the URL serves another API (unavailable). Redirects are not followed.
The client uses its own `requests.Session`, never `SESSION`, which carries
the paperless token.

The outage note's "already posted" flag is kept in memory and as a marker
file in `OCR_CACHE_DIR` (`AIHealth.marker`, one per user and routed model),
so restarts during one outage don't repeat it; any successful AI page or
probe clears it. The marker is written only after the note's POST succeeds
(`confirm_notice()`), so a restart in between can't suppress the note.

Each LLM request runs on a helper thread (`_call_until_shutdown()`): a stop
abandons a page still waiting on the model instead of outlasting the stop
timeout and getting SIGKILLed with the document claimed.

## Multiple users

`build_users()` turns `PAPERLESS_USERS` into `PaperlessUser`s (token,
optional LLM key, own `AIHealth`). `run_users()` calls `use_user()` (swaps
the `SESSION` token, clears tag and LLM-client caches) and `run_once()` for
each in turn; one user's exception is logged and the others still run.
`connect_users()` does the same at startup: a rejected token is skipped
unless every token is, and the first accepted user creates missing tags.
Tags are shared; `_pick_tag_id()` resolves a duplicated name to the lowest
ID so the same ID is used on every run. The startup probe runs once per
distinct LLM key (`HealthGroup` fans the result out).

## Tag writes

The candidate list is read once per run, but a run can last hours. Every
tag change therefore goes through `update_document()`, which re-reads the
document's current tags (`fetch_document_tags()`), works out the worker's
own additions/removals, and hands them to `_write_document()`. Tags are
passed by name so a 400 caused by a tag recreated in paperless mid-run can
be retried with freshly resolved IDs. `recover_stale_claims()` goes through
it too.

`_write_document()` (with `PAPERLESS_ATOMIC_TAGS`, the default) PATCHes
only `content`, then sends the tag delta to `bulk_edit` `modify_tags`, which
adds and removes single tags server-side, so a concurrent user edit is never
overwritten. Content goes first: a failed tag step leaves the document
queued and the retry rewrites the same cached text, while tags first could
mark it done without its text. `bulk_edit` answers 400 (not 404) for a
deleted document, so a 400 re-reads the document to raise
`DocumentGoneError`; a 404/405 from paperless itself (an old version) switches the process to whole-list PATCHes.

Since paperless 3.5 `bulk_edit` answers `OK` when the change is queued, not
made. `_check_paperless_version()` reads the `X-Version` header of every
document read and switches such versions to whole-list PATCHes before the
first write. If the header is missing, a `task_id` in the answer does the
same, after `_wait_for_queued_tags()` has seen that one change arrive.

In whole-list mode `PATCH` replaces the entire tag list, so the re-read must be exact:
`fetch_document_tags()` uses `parse_tag_ids_strict()`, which raises
`UnexpectedResponseError` (a `requests.RequestException`) for a missing
`tags` key or an entry it can't read instead of skipping it. Every caller
already treats a `RequestException` as "write nothing, retry later".

In that mode the re-read and the PATCH are two requests, so a user edit
that lands between them is overwritten. See
[Known limitations](CONFIGURATION.md#tag-edits-made-at-the-moment-the-worker-writes).

## Status

`WorkerStatus` (`STATUS`) holds what `GET /status` serves: the main loop
sets `begin_run()` / `end_run()` (from `RunStats`), `process_document()`
calls `start_document()`, `_ocr_pages()` reports each page, and
`run_once()` clears it after every document. A lock guards it, since the
HTTP thread reads it while the main thread writes.

## OCR engines

`ocr_engine_kwargs()` turns `OCR_ENGINE` into PaddleOCR arguments:
nothing for `paddle`; `engine="onnxruntime"` with an `engine_config` for
`onnxruntime` and `openvino` (the latter with `OpenVINOExecutionProvider`
on `OCR_OPENVINO_DEVICE`). PaddleOCR 3.8 has no `openvino` engine of its
own. `validate_ocr_engine_runtime()` checks the runtime and device at
startup; `preload_custom_ocr_engine()` then builds every model so a
non-ONNX model also fails there. The `:latest-openvino` image is the same
Dockerfile with `VARIANT=openvino` and `requirements-openvino.txt`.

`LowConfidenceRecognizer` (opt-in `AI_OCR_LOW_CONFIDENCE`) wraps PaddleOCR
as the page recognizer in `_ocr_pages()` and asks the LLM for pages under
the threshold; any LLM failure keeps PaddleOCR's text.

## Failure handling at the boundaries

- **paperless responses.** Bodies are checked before use (`_json_dict()`,
  `parse_tag_ids_strict()`, `get_or_create_tag_id()`); a 2xx that isn't what
  the API returns is an `UnexpectedResponseError`. Document lists are
  fetched `ordering=id` and de-duplicated so page boundaries can't shift; a
  page that adds nothing while `next` is set raises instead of looping.
  Downloads are identified by `sniff_mime_type()` with strict signatures
  (`%PDF-<digit>`, a BMP's DIB header size), so a text document starting
  "BM" isn't opened as a bitmap.
- **Writes are confirmed.** A PATCH must return the document and `bulk_edit`
  must return `OK`, or the cached text is kept. `TimeoutSession` refuses a
  301/302/303 on a write, because requests would resend it without its body.
  A 404 means "deleted" only in paperless' own JSON (`_is_api_error()`).
- **Downloads.** If neither `Content-Length` nor chunked encoding frames the
  body, `_check_download_size()` compares it with paperless' recorded size.
- **Whose fault.** After a failed page `ocr_engine_error()` tries a test
  image, on a rebuilt engine if needed; after an LLM timeout
  `confirm_llm_answers()` sends a blank page. If those fail too, the
  documents stay queued instead of getting the error tag.
- **Work left queued.** `RunStats.retry_later()` / `hold()` record it. It
  shows as `retry` / `held`, protects those documents' cache files from
  pruning, and makes a webhook-only worker run again after an hour.
- **Files.** Cached text and the recovery ledger are written with
  `_atomic_write_text()` (temp file, fsync, rename, fsync the directory).
  Checkpoints are append-only JSON lines, fsync'd per page; `load()` keeps
  the valid prefix and truncates a torn last line. An undecodable cache
  file is deleted and treated as a miss.
- **Oversized content.** With `PAPERLESS_MAX_CONTENT_BYTES`, `fit_content()`
  cuts the text (measured JSON-encoded, as sent) at a line break and
  `save_full_text()` writes the whole text to `OCR_CACHE_DIR/truncated/`
  first; if that write fails nothing is cut.
- **Crash-loop guard.** `recoveries.json` (`RecoveryLedger`) counts stale
  claims per document. A deliberate release whose PATCH failed
  (`_note_released_claim()`) isn't counted, and the count restarts when
  `_doc_progress()` (checkpointed pages, or a cached full result) grew since
  the last release, so restarts during a long document never error-tag it.
- **Stopping.** `install_signal_handlers()` turns SIGTERM/SIGINT into the
  `SHUTDOWN` event (as PID 1, Python would otherwise ignore SIGTERM until
  SIGKILL). `_ocr_pages()` checks it before each page and raises
  `ShutdownRequested`, a `BaseException` so the per-document
  `except Exception` handlers can't record it as an OCR failure.
  `process_document()` releases the claim and re-raises; `main()` exits 0.
  Waits use `_interruptible_sleep()` / the `WAKE` event so a stop between
  runs is immediate.
- **Configuration.** `build_users()`, `validate_runtime_config()`,
  `validate_ai_config()`, `validate_trigger_config()` and
  `validate_ocr_model_config()` run before anything else, and every problem
  is reported at once. `_env_*()` treat a blank value as unset.

## Images

`to_bgr_array()` turns every PIL image into the 3-channel uint8 BGR array
PaddleX assumes it is given (it passes numpy input through untouched).
PDF pages and image files share `_ocr_pages()`, which handles progress
logging and heartbeats; `OCR_MAX_PAGE_PIXELS` caps the size of each page.

## Why PDFium instead of poppler or PyMuPDF

The original prototype used `pdf2image`, which shells out to `poppler-utils`
(`pdftoppm`). That means an extra system package, an extra subprocess per
page, and an extra failure mode ("poppler not found"/version mismatches).
PDFium comes as a self-contained Python wheel (`pypdfium2`) with no external
binary, and lets pages be rendered and processed one at a time
(`iter_pdf_page_images`) without loading the whole PDF's rendered pages into
memory at once.

Until v1.8.9 this was PyMuPDF, which is AGPL-3.0: an image that contains it
can't be passed on under MIT alone. PaddleX already depends on `pypdfium2`, so
switching removed a package. PDFium isn't thread-safe, so only the main loop
may call `pdf_page`. It has few substitutes for fonts that aren't in the PDF and
leaves other letters blank, so `check_drawable()` turns a page that would lose
text into a visible failure, and the image installs a font for Chinese,
Japanese and Korean. It ignores a page's `UserUnit`, which only matters for
pages over 200 inches, and those are scaled down by `OCR_MAX_PAGE_PIXELS` anyway.

## Why PP-OCRv6's `predict()` instead of `ocr.ocr()`

PaddleOCR's older `.ocr()` method is deprecated in favor of `.predict()`,
which returns a list of result dicts per image with `rec_texts` /
`rec_scores` keys — used directly in `ocr_image()`.

## Configuration philosophy

Everything is an environment variable (see `docs/CONFIGURATION.md`), read
once into the `Config` class at import time. There's no config file and no
CLI flags — the container's environment is the single source of truth,
which keeps `docker-compose.yml` the one place you look to understand how a
deployment is set up.

## Testing without the OCR runtime

`paddlepaddle`/`paddleocr` are large binary dependencies. Unit
tests stub them out (see `tests/conftest.py`; PDFs are real, from `tests/pdfs.py`) so the suite can validate the
plumbing (tag handling, pagination, dry-run behavior, config parsing)
without installing gigabytes of ML runtime. Anything that needs real OCR
behavior belongs in a manual/integration test against a real paperless-ngx
instance, not the default `pytest` run.

- `tests/test_ocr_process.py` runs the real child process with a fake
  `paddleocr` module (`tests/fake_paddle/`) that hangs or dies on request.
- `tests/integration/test_paperless.py` runs the whole worker against a real
  paperless-ngx in containers.
- `tests/integration/image_smoke.py` OCRs a PDF inside the built images with
  the real libraries and models.

CI runs all three.

## Extending

- **New OCR languages**: set `OCR_LANG` — PaddleOCR downloads the
  corresponding model on first use into `OCR_CACHE_DIR`. Model choice lives
  in `_resolve_model_kwargs()`: PaddleOCR ignores `lang` whenever a model
  name is passed, so it returns either both model names or `lang` alone
  (PP-OCRv6 languages get tiered v6 models, others PaddleOCR's v5 script
  model; `OCR_REC_MODEL` overrides both). `OCR_TAG_MODELS` values go
  through the same resolver; `select_model_for_doc()` picks one per
  document and `get_ocr_engine()` caches one engine per distinct model
- **New AI providers**: an OpenAI-compatible endpoint is a `Preset` in
  `vision_llm.PROVIDERS` (base URL, key required, token field name); anything
  else speaks one of the protocols already, or needs a new branch in
  `VisionLLMClient._build_request` / `_extract_text`
- **New backends**: `OCR_ENGINE` is passed straight through to
  `PaddleOCR(engine=...)`; add the name to `OCR_ENGINES` (the startup
  check) when PaddleOCR gains a new one
- **Multiple paperless instances / configs**: run multiple containers with
  different env vars and different `OCR_CACHE_DIR` volumes (required)
