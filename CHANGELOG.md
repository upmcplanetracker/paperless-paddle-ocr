# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.12.2] - 2027-01-01

### Changed
- The base image is pinned to a digest, so a new build can't pick up a changed one unnoticed. Dependabot proposes the updates.
- Dependabot waits a week before it proposes a new version, because hijacked releases are usually found within days. Security updates do not wait.

## [1.12.1] - 2026-12-31

### Fixed
- The weekly issue "The original has changed" no longer comes back after you closed it, just because a bot committed something to the original.

## [1.12.0] - 2026-12-30

### Added
- **A daily limit for AI pages.** `AI_OCR_MAX_PAGES_PER_DAY=200` sends at most 200 pages a day to the LLM. AI documents then wait, and go on at the next page the day after. Off by default. [Details](docs/CONFIGURATION.md#a-daily-page-limit)
- **A list of poorly read documents.** If PaddleOCR was unsure about a page (confidence below `OCR_REVIEW_CONFIDENCE`, default `0.8`), `/status` lists the document and the log names it. With `PAPERLESS_REVIEW_TAG=ocr_review` it also gets a tag, so you can find it in paperless and add `to_ocr_ai`. The text and the other tags are as before. [Details](docs/CONFIGURATION.md#poorly-read-documents)

## [1.11.1] - 2026-12-30

### Fixed
- **A comment after a token became part of it.** The settings templates had lines such as `# AI_OCR_API_KEY=   # hosted providers only`. Podman and `docker run --env-file` keep what follows the value, so after removing the first `#` the worker sent the comment along and was refused. In the templates, comments now have lines of their own, and a token with a space in it is reported at startup. Docker Compose drops such comments, so it wasn't affected.
- Documentation: the heading of "Embedded PDF text" was missing, so links to it led nowhere.

## [1.11.0] - 2026-12-28

### Added
- **Table rows stay on one line.** PaddleOCR reports each cell separately, and every one got a line of its own. Now `Total` and its amount are on the same line, also on slightly crooked scans. `OCR_JOIN_ROWS=false` brings back the old layout, which suits pages set in several columns better. Existing documents only change if you OCR them again.

## [1.10.2] - 2026-12-28

### Fixed
- **PNG images with a transparent color came out black.** Transparency was put on white only when it had its own channel. Image optimizers often store a transparent page as one clear color instead, usually black: black text on it was unreadable, and the document was marked done without text.
- **TIFF images with values from 0 to 1** (floating point, from imaging software) came out black, with the same result.

### Security
- An update that is redirected from https to http, or to another port, fails instead of sending the document's text there. The token was already held back, so such an update never worked.

## [1.3.0 to 1.10.1] - 2026-11-29 to 2026-12-28

### Security
- A log message takes one line, whatever a document's title contains. Paperless can take titles from e-mail subjects, so a line break could fake log lines, and terminal codes could clear or rewrite the terminal showing the log.
- Logins in URLs (`http://user:password@host`), tokens and API keys are masked in every log line, tracebacks included. A login in `AI_OCR_BASE_URL` was logged at startup and in errors, and appeared in the outage note on the document.
- A login in `PAPERLESS_BASE_URL` is a configuration error. It replaced the API token, so it never worked, and was logged.
- An image is only opened with the decoder for the type its first bytes show, instead of with any Pillow has.
- An update that is redirected to another host fails instead of sending the document's text there.
- Pin pip 26.3 in the lockfiles (its vendored msgpack and urllib3 were flagged HIGH by Trivy) and ignore the CVE-2025-47273 false positive from pip's vendored setuptools listing (`.trivyignore`).

### Changed
- **PDFium replaces PyMuPDF** for rendering PDF pages and reading their embedded text. PyMuPDF is AGPL-3.0, which would apply to the whole image; PDFium is permissively licensed and was already in it through PaddleX. Embedded text comes out without runs of padding spaces and doubled letters in fake-bold text. What else changes:
  - A page is OCR'd instead of using its embedded text more often: when it has text in a layer, or letters drawn one by one in a font that has no substitute.
  - Russian, Greek, Polish and other non-Western text can't be drawn if its font isn't in the PDF. Such a page counts as unreadable, and the log names the font. Chinese, Japanese and Korean use the new fallback font (`fonts-droid-fallback`).
  - A PDF cut off before its end fails with the error tag instead of being read in part.
  - PDFs with wrong entries in their index are repaired, and reported as damaged.
- License notices: the copyright line names silentprior and this fork instead of a template placeholder, and the image contains `LICENSE`.

### Fixed
- **HEIC and GIF images were skipped with `PAPERLESS_DOWNLOAD_ORIGINAL=true`**: the input tag was removed without OCR. GIF is now read directly. For an image type the worker can't read, such as HEIC, it OCRs paperless' archived PDF instead.
- **Partial and failed documents ignored the input tag.** Re-applying it is the documented way to retry them, but the processed tag hid them, without a word in the log. It now works, and finished documents that still have the input tag are named in the log once (unless they also have an AI tag, which redoes them).
- **One bad page could block the AI queue forever.** A page that made the LLM server answer 500/502/504 or 403 counted as an outage: every AI document was held, and the next run started with the same page. A blank test page now decides whether the page or the server is at fault, and a document that caused an outage goes last.
- **AI queue error-tagged during a Cloudflare outage** (520-530, server down behind the tunnel). These now count as server errors.
- **`AI_OCR_TIMEOUT` didn't cover the whole answer.** A gateway sending keep-alive spaces could stall a run without limit, and an answer that stopped part-way was requested (and billed) again and taken for an outage.
- **Webhook-only mode could miss new documents:** paperless sends the webhook before the document is visible. A webhook run is now followed by one more look after a minute.
- Without `PAPERLESS_INPUT_TAG`, failed documents were OCR'd and unsupported ones downloaded again on every poll. Failed ones now wait until you remove the error tag.
- An update that paperless saved but whose answer was lost (timeout, 504) left its cached text behind, which then answered the next request to OCR the document again.
- Finished OCR is kept (for `OCR_RESULTS_CACHE_MAX_AGE_DAYS`) when the document was moved to paperless' trash meanwhile.
- Born-digital PDFs that paperless has no text for were tagged "OCR not needed" and stayed without text; the embedded text is now stored.
- Reasoning ending in `</think>` without an opening tag (Qwen, DeepSeek) was saved as document text.
- A token or API key containing a typographic quote or ellipsis is a configuration error. In `AI_OCR_API_KEY` it error-tagged every AI document.
- Smaller fixes: documents the token may only view were downloaded on every poll, and with one user nothing said why they stayed queued; a claim landing after its timeout counted as a crash; the outage note counted as posted when paperless failed to save it, and could be posted twice after a timeout; changing `OCR_MAX_PAGE_PIXELS` reused pages read with the old limit; a webhook refused for its size (413) is logged; startup warns when a page may take longer than `PAPERLESS_HEALTH_STALE_SECONDS`.
- **Text lost behind a redirect.** With `PAPERLESS_BASE_URL` on an address that answers 301/302/303, updates arrived without their text and still counted as saved. Such writes now fail with the address to set, and every update must be confirmed by paperless before the cached text is deleted.
- **Tags on paperless 3.5 and later.** These versions only queue `bulk_edit` tag changes, so tags could change late: a finished document could keep or regain the processing tag, or stay queued. The worker now detects them and writes tags with `PATCH`, which takes effect at once.
- **Finished OCR discarded on a proxy's 404** (Traefik while paperless restarts). Only paperless' own 404 means the document was deleted.
- **A container stopped during the first model download** could leave half a model that was never downloaded again. Downloads now appear in the cache in one step.
- Broken Unicode in an LLM answer crashed the cache write after the pages were paid for, and the document was sent again.
- `[[NO_TEXT]].` and similar variants from an LLM replaced a document's content; they now mean a blank page.
- An OCR runtime that dies mid-run (GPU reset), an LLM server that hangs, and gateway errors relayed inside a 200 no longer error-tag the whole queue; the documents stay queued.
- Answers a provider cut off part-way (`finish_reason: error`, a full context window) are no longer saved as the page.
- Cached OCR of queued documents was deleted at startup if the worker had been off for longer than `OCR_RESULTS_CACHE_MAX_AGE_DAYS`.
- Webhook-only mode (`PAPERLESS_INTERVAL_SECONDS=0`) never retried a failed run or held documents; it now does after an hour.
- A claim that timed out but reached paperless was counted as a crash.
- A download cut short without a `Content-Length` was OCR'd as if complete, and a PDF without readable pages was marked done.
- Smaller fixes: failed updates showed as successful in the run summary; changing `OCR_DPI`, orientation or unwarping reused pages read with the old settings; a dry run created tags; a failed read of `recoveries.json` reset its counts; a list shrinking between pages failed the run; BigTIFF files were never recognised; the startup timeout didn't say what went wrong.
- Tags the worker creates have no owner, so every user can see them.
- Skipped (embedded text) documents now log their resulting tags.

### Added
- AVIF images can be OCR'd, for when paperless accepts them. Other image types paperless adds later, such as JPEG XL, are read from its archived PDF.
- **Retrying a partial document reads only its unreadable pages.** One bad page in a 1,600-page PDF no longer means reading all of it again. Remove `ocr_partial` and the processed tag as well to read every page.
- `already_done` and `view_only` in `GET /status` (with document IDs): documents that wait forever because the processed tag or missing permissions keep them out.
- The published images are scanned with Trivy every week, not only when they are built.
- **PaddleOCR runs in its own process.** A page that hangs is stopped after `OCR_PAGE_TIMEOUT` (default 600s), and a crash or an out-of-memory kill costs that page instead of the worker.
- **One bad page no longer fails a document.** Every failed page is tried twice; up to `OCR_MAX_FAILED_PAGES` (default 5) unreadable ones are marked in the text and the document gets `PAPERLESS_PARTIAL_TAG` (`ocr_partial`). Applies to PaddleOCR and AI OCR. `OCR_MAX_FAILED_PAGES=0` restores the old behaviour.
- `partial` in `GET /status` and the run summary.
- `retry` in `GET /status` and the run summary: documents an error left queued.
- CI on pull requests: lint, format, types, unit tests, the worker against a real paperless-ngx and, when the image's inputs change, a build of both images that OCRs a page in each.
- **Embedded PDF text is reused.** Born-digital pages are no longer OCR'd; the check is per page. A document needing no OCR keeps its content and gets `ocr_skipped` (`PAPERLESS_SKIPPED_TAG`). Re-add the input tag to force OCR. **On by default**; `PAPERLESS_USE_EMBEDDED_TEXT=false` restores the old behaviour.
- **Log heartbeat.** After `LOG_HEARTBEAT_SECONDS` (default 3600, `0` = off) with no log output, one line reports the document and page in progress, or the next scheduled check and the time until it. The daemon also logs the next check after every run.
- **Multiple users.** `PAPERLESS_USERS` plus `PAPERLESS_API_TOKEN_<NAME>` lets one worker OCR for several paperless users in turn; `AI_OCR_API_KEY_<NAME>` gives a user their own LLM key. Tags stay shared (create once as admin). Unset = unchanged single-token behaviour.
- Multi-user logs: every line from a user's pass is prefixed `[name]`.
- AI OCR outage handling: an unreachable LLM never crashes or stops the worker; AI-tagged documents are held and retried every run (blank test page) while `to_ocr` documents carry on, and one note is posted on a held document after `AI_OCR_NOTIFY_AFTER` seconds (default 120) telling you to check the server.
- AI OCR startup also logs the transcription prompt in full (built-in or custom `AI_OCR_PROMPT`).
- AI OCR startup: logs every AI setting, then probes the LLM in the background with a test page and logs connected / NOT connected, retrying until it answers (`AI_OCR_STARTUP_CHECK`).
- **AI OCR through a vision LLM.** Tag a document `to_ocr_ai`
  (`PAPERLESS_AI_INPUT_TAG`) and its pages are transcribed by a vision model
  instead of PaddleOCR, for handwriting and documents PaddleOCR reads badly.
  The document then finishes like any other (`ocr_done`, tags cleaned up).
  Off until `AI_OCR_PROVIDER` is set. Providers: `ollama`, `litellm`,
  `openai-compatible` (vLLM, LM Studio, Groq...), `openai`, `openrouter`,
  `huggingface`, `gemini`, `azure` (deployments) and `anthropic`, over four wire
  formats; `ollama` uses Ollama's native API so the context window
  (`AI_OCR_NUM_CTX`) can be set per page. A dead or
  misconfigured backend holds the AI documents (others keep processing) instead of
  error-tagging them; truncated answers fail rather than saving half a page;
  `AI_OCR_MAX_PAGES` guards against tagging a huge PDF by mistake. The AI tag
  also re-OCRs documents already marked done. See
  [AI OCR](docs/CONFIGURATION.md#ai-ocr-vision-llm).
- **AI OCR: per-tag model routing.** `AI_OCR_TAG_MODELS` (`to_ocr_ai_fast=model-a,to_ocr_ai_hq=model-b`) adds AI tags that pick another model on the same backend. Routed tags that name different models put the document in the error state. See [A model per AI tag](docs/CONFIGURATION.md#a-model-per-ai-tag).
- **AI OCR: empty-page fallback.** A page the LLM answers with nothing is retried with PaddleOCR (`AI_OCR_FALLBACK`, default `true`); rejected pages still fail.
- AI OCR usage log: one line per AI document (pages, scan and LLM time, tokens in/out, fallback pages, model and tag), and the model, tag and tokens so far on the progress lines.
- A run summary at the end of every run: documents by engine, from cache, failed and held, PaddleOCR time and AI usage.
- `AI_OCR_STARTUP_WAIT` (default 60s): the first scan waits for the startup LLM check, so AI documents aren't held just because the model was still loading.
- README: hobby-project note (not for sale, no thanks needed).
- **Intel GPU OCR: the `:latest-openvino` image.** `OCR_ENGINE=openvino` runs
  PaddleOCR's official ONNX models (every PP-OCRv6 tier, the PP-OCRv5 script
  models, rotation/unwarping) through ONNX Runtime's OpenVINO provider on an
  Intel iGPU/Arc (`OCR_OPENVINO_DEVICE=GPU`, default) or CPU. The image adds
  Intel's GPU compute runtime, pinned by SHA-256; startup checks the runtime
  and that the device is visible, and loads every model so problems stop it
  at once. Compiled models are cached in `OCR_CACHE_DIR/openvino`. Built by
  the same workflow (`VARIANT=openvino`, `requirements-openvino.txt`).
  Experimental: not yet run on a real GPU. Setup, checks and troubleshooting
  are in [Intel GPU / OpenVINO](docs/CONFIGURATION.md#intel-gpu--openvino).
- **`PAPERLESS_MAX_CONTENT_BYTES`** (default off): text over paperless'
  request limit (issue #25) is cut at a line break with a note, the document
  finishes, and the full text is kept in `OCR_CACHE_DIR/truncated/`;
  optional `PAPERLESS_TRUNCATED_TAG` marks it.
- **`GET /status`**: JSON with the worker's state, the document and page in
  progress, the last run's counts and the AI state, for dashboards (Homepage
  `customapi` example in the docs).
- **`AI_OCR_LOW_CONFIDENCE`** (default off): PaddleOCR pages below the
  threshold are re-read by the LLM; any LLM problem keeps PaddleOCR's text.
- **Atomic tag writes** (`PAPERLESS_ATOMIC_TAGS`, default on): tags change
  through `bulk_edit` `modify_tags`, so a tag edit made at the same moment as
  the worker's write is no longer lost. Falls back to whole-list PATCH where
  `bulk_edit` isn't available.
- `podman/`: a rootless Podman Quadlet (`.container`, `.volume` and an
  env-file example) equivalent to `docker-compose.yml`.
- `OCR_MAX_PAGE_PIXELS` (default 50 MP): oversized PDF pages are rendered at
  a lower DPI and oversized images are scaled down, so a single huge page
  can't run the container out of memory.
- `PAPERLESS_DOWNLOAD_ORIGINAL` (default `false`): OCR the uploaded original
  instead of paperless' archived PDF.
- Documented using one "done" tag: setting `PAPERLESS_PROCESSED_TAG` to the
  same value as `PAPERLESS_OUTPUT_TAG` (e.g. both `ocr_done`) replaces the
  separate `paddle_processed` tag. Added a table of what happens to each tag
  for every outcome.
- Per-document OCR model selection by tag. `OCR_TAG_MODELS` maps paperless
  tags to models (`ppocr_ar=ar, ppocr_hi=devanagari_PP-OCRv5_mobile_rec`,
  values are a language code, a `*_rec` model, or `rec:det`). A document
  queued by the input tag that also carries a model tag is OCR'd with that
  model; everything else uses the default. The input tag still drives the
  queue, the webhook trigger and stale-claim recovery. Model tags are kept
  after OCR, created in paperless at startup, and every mapped model is
  loaded at startup so a bad name fails fast. Model tags that pick
  different models put the document in the error state instead of
  guessing. Cached OCR text is now keyed by model as well as file checksum.
- Optional webhook trigger. `PAPERLESS_TRIGGER_MODE=webhook` (default
  stays `poll`) serves `POST /trigger` on `PAPERLESS_HEALTH_PORT` so a
  paperless-ngx Workflow Webhook action can start a run immediately when a
  document is tagged. `PAPERLESS_INTERVAL_SECONDS` remains as a fallback
  poll (`0` = webhook only). Optional `PAPERLESS_WEBHOOK_TOKEN` shared
  secret. Triggers that arrive mid-run coalesce into one re-poll, and
  `PAPERLESS_WEBHOOK_COOLDOWN_SECONDS` (default 60) spaces webhook-triggered
  runs so the worker's own tag edits can't drive a tight retry loop. Invalid
  trigger settings (unknown mode, `0` interval in poll mode) now fail at
  startup instead of busy-looping.
- Stale processing-claim recovery. At the start of every poll, documents
  still carrying both the input tag and `PAPERLESS_PROCESSING_TAG` (left by
  a worker killed mid-document) have the processing tag removed and are
  retried in the same run. After `PAPERLESS_MAX_RECOVERIES` interruptions
  (default 3) the error tag is applied and the document leaves the queue,
  so a document that kills the worker can't crash-loop it. Counts are kept
  in `OCR_CACHE_DIR/recoveries.json`. Toggle with
  `PAPERLESS_RECOVER_STALE_CLAIMS` (default `true`); assumes one worker per
  paperless instance.
- `OCR_DOC_ORIENTATION` and `OCR_DOC_UNWARPING` (both default `true`,
  matching PaddleOCR's previous implicit behaviour) toggle PaddleOCR's
  page-rotation classifier and UVDoc page unwarping. Disabling either skips
  loading its model; disabling unwarping noticeably speeds up flat scans.
- `OCR_REC_MODEL` / `OCR_DET_MODEL` pick PaddleOCR models explicitly
  (e.g. `arabic_PP-OCRv5_mobile_rec`), overriding `OCR_LANG`/`OCR_TIER`.
  The startup log now shows the resolved models on an `OCR MODELS` line.

### Changed
- `ocr_worker.py` is split into the `worker/` package. The entry point and every setting stay the same.
- A worker refuses to start on an `OCR_CACHE_DIR` that another worker is using. Workers for different paperless instances need separate cache volumes.
- An unknown `LOG_LEVEL` is a configuration error instead of silently `INFO`.
- **Breaking:** settings are validated at startup and every problem is
  reported before the worker exits. A true/false value other than
  `1/true/yes/on` or `0/false/no/off` is now an error (before, a typo such
  as `PAPERLESS_DRY_RUN=ture` silently meant `false`), and a blank value
  now means the default (before, blank meant `false`). Also rejected:
  unknown `PAPERLESS_RUN_MODE` / `OCR_ENGINE`, a `PAPERLESS_BASE_URL`
  without `http(s)://`, non-positive `OCR_DPI` / `OCR_THREADS` /
  `PAPERLESS_HTTP_TIMEOUT`, negative delays/timeouts, `inf`/`nan`, a health
  port outside 1-65535, two tag settings naming the same tag (except output
  + processed), and `PAPERLESS_REPROCESS=true` without an input tag in
  daemon mode. Tag names and other string settings have surrounding spaces
  removed.
- An unwritable `OCR_CACHE_DIR` is reported with the rootless Podman fix
  instead of a traceback at import.
- A document whose OCR fails now has its input tag removed along with the
  processing tag, and gets the error tag. Before, it kept the input tag and
  was OCR'd again on every poll, so a document that fails every time (a
  corrupt file, an out-of-memory kill on a huge PDF) looped forever unless a
  paperless workflow removed the tag. This matches the stale-claim and
  model-conflict paths. Re-apply the input tag to retry.
- PaddleOCR 3.7.0 → 3.8.0 (PaddleX 3.7.2 → 3.8.0). No change to the classic
  OCR pipeline used here: `PaddleOCR()`/`predict()` are unchanged, the
  PP-OCRv6 det/rec model names are still registered, and the private
  `_PPOCRV6_LANGS` set the worker imports is identical. 3.8 mostly adds
  PaddleOCR-VL-1.8 and PP-DocLayoutV4.

### Fixed
Second boundary audit (environment, paperless API, LLM responses, files,
stop/restart):

- **A blank setting now means the default for every variable,** as documented.
  `OCR_CACHE_DIR=` put the cache in the container's working directory, so cached
  OCR text, checkpoints and the crash-loop counts were lost on every restart and
  finished OCR was redone; `PAPERLESS_PROCESSING_TAG=` silently turned off
  claiming and stale-claim recovery; `OCR_LANG=` asked PaddleOCR for language `""`.
- **Restarts during a long document no longer use up its retries.** Every
  SIGKILL (stop timeout exceeded, OOM, host reboot) counted toward
  `PAPERLESS_MAX_RECOVERIES`, so a 1,600-page PDF interrupted three times was
  error-tagged and dropped from the queue hours in, though it resumes from its
  checkpoint each time. The count now starts over whenever the checkpoint (or a
  cached full result) grew since the last release; a page that kills the worker
  every time still gives up.
- **A deliberate release that couldn't reach paperless isn't counted as a crash.**
  A stop, an AI outage or a failed final update while paperless was down left the
  processing tag behind, and the next poll counted it as an interruption. It is
  now noted in `recoveries.json` and released without counting.
- **Stopping no longer waits for a slow LLM page.** One AI page can take
  `AI_OCR_TIMEOUT` (300s in the Ollama example) times the retries, longer than the
  120s stop timeout, so `podman stop` SIGKILLed the worker with the document
  claimed. The in-flight request is now abandoned and the page redone next run.
- **A bad routed AI model no longer holds every AI document, forever, silently.**
  A 404 (unknown model) or text-only model in `AI_OCR_TAG_MODELS` marked the whole
  backend down: every AI document behind it in the run was held, the next run's
  test page (which uses `AI_OCR_MODEL`) passed, and it happened again every run
  with no outage note. Only that tag's documents are held now, with their own
  single note.
- **The AI outage note can't be lost to a restart.** Its "posted" marker was
  written before the note was sent; a restart in between suppressed the note for
  the rest of the outage. The marker is written after the POST succeeds.
- **Plain-text documents starting with "BM" are no longer opened as bitmaps** and
  error-tagged; BMP detection needs a real header, and PDF detection needs
  `%PDF-` followed by a version digit.
- **A document list that never advances fails the run instead of hanging it.** A
  proxy that drops the query string served page 1 forever with `next` set.
- **Log timestamps follow your time zone and show the UTC offset**
  (`2026-12-14 06:57:01,123 -0500`). The Quadlet and compose hard-coded
  `TZ=UTC`, so the worker's timestamps disagreed with journald's next to them.
  The Quadlet now uses `Timezone=local` (the host's zone); compose takes `TZ` from
  `.env` (default still UTC).
- **`OCR_ENGINE=openvino` never worked**: it was passed to PaddleOCR as an
  engine name, which PaddleOCR 3.8 rejects, so every run failed and documents
  sat in the queue. It now uses PaddleOCR's `onnxruntime` engine with the
  OpenVINO provider (see Added), and a missing runtime is a startup error.
- `mypy ocr_worker.py` passes again.
- Docs: blank = default, `TZ`, what `OCR_CACHE_DIR` holds, the AI cache key (no
  `AI_OCR_DPI`), the crash-loop rules, SECURITY.md's "never sends data anywhere
  else" (AI OCR does, opt-in), how images are released (tag push), and this
  changelog's missing entries for the AI routing/fallback/summary and startup-wait
  changes.

Boundary audit of AI OCR and multi-user mode (LLM responses, startup,
container restarts, compose/Quadlet environment):

- **A missing LLM answer is no longer saved as a blank page.** An OpenAI-style
  `content: null` (no refusal), an Anthropic reply without a text block or an
  Ollama `done: false` returned `""`, so the document was marked done with its
  text silently lost. These now fail the page (error tag); a real blank page is
  still `[[NO_TEXT]]` or an empty string.
- **A misconfigured LLM URL holds the queue instead of error-tagging it.** A
  200 whose body is neither an answer nor an error (the URL speaks another API),
  a `405`, or a redirect failed every AI document one by one; they are now
  "backend unavailable" and the documents stay queued.
- **Redirects from the LLM server are not followed.** requests turned the POST
  into a GET and forwarded `x-api-key` / `api-key` to the new host (it only
  strips `Authorization`). Set `AI_OCR_BASE_URL` to the final address.
- A connection dropped mid-answer (`ChunkedEncodingError`) is retried like a
  refused connection.
- **The AI outage note is posted once per outage, not once per restart.** The
  "posted" flag is also kept as a marker file in `OCR_CACHE_DIR`, cleared when
  the backend answers. The note goes on the document that was actually held
  (not the run's first AI document, which may already be done), names the
  configured tags instead of a hard-coded `to_ocr`, and no longer claims a
  once-a-minute retry the worker doesn't do.
- The startup AI probe runs once per distinct API key instead of once per user,
  so users on the shared key don't each send a (billed) test page.
- **One user's rejected token no longer stops every user.** In multi-user mode a
  401/403 at startup exited the worker, and the restart policy looped it forever;
  the user is now logged and skipped (and retried every run), and startup fails
  only if every token is rejected. Missing tags are created by the first accepted
  user; tag-visibility and tag-setup errors at startup are logged, not fatal.
- **A tag name visible twice (shared + private copy) resolves to the same ID on
  every run** (the lower one, with a one-time warning). Picking whichever the API
  listed first could claim a document under one ID and fail to release it under
  the other.
- A document shared view-only with a listed user is skipped at info level instead
  of logging a claim error every run.
- `AI_OCR_API_KEY_<NAME>` set while AI OCR is off is a config error, not ignored.
- Docs: how to re-run a document with the other engine (AI → PaddleOCR needs the
  processed tag removed, not just `ocr_done`), and the webhook setup now says to add a
  workflow trigger for `to_ocr_ai`, or AI-tagged documents wait for the fallback poll.
- **docker-compose.yml: multi-user mode could never start**, because compose always
  set `PAPERLESS_API_TOKEN=changeme`; and `AI_OCR_API_KEY`, `PAPERLESS_WEBHOOK_TOKEN`
  and per-user tokens put in `.env` never reached the container (`.env` was only used
  for interpolation). Compose now loads `.env` with `env_file` (optional, Compose
  v2.24+) and no longer forces a token. `.env.example` and the Quadlet env file
  example list the multi-user variables; the Quadlet no longer shows tokens as
  `Environment=` lines.

Audit of every external boundary (environment, paperless API, files,
container stop/restart) for silent data loss, crashes and repeated work.

- **Stopping the container no longer kills a document mid-OCR.** As PID 1,
  Python ignored SIGTERM, so every `podman stop`, image update or reboot
  waited out the stop timeout and SIGKILLed the worker. The claim was left
  behind and counted as a crash: three routine restarts during one long PDF
  put a healthy document in the error state. The worker now finishes the
  current page, releases the document (input tag kept, not counted) and
  exits 0.
- **Interrupted OCR resumes where it stopped.** Each finished page is
  checkpointed under `OCR_CACHE_DIR/results/`, so a stopped or killed
  worker continues at the next page instead of page 1.
- **A failed model download no longer error-tags the whole queue.** The
  OCR engine is now built before a document is claimed; if it can't be, the
  run stops with every document still queued.
- **A proxy/login page no longer drops a document from the queue.**
  Downloads are identified from their bytes; a PDF served as
  `application/octet-stream` is OCR'd, and a download that isn't the
  document paperless says it is leaves the document queued (logged as an
  error). Only a document paperless records as an unsupported type loses
  its input tag.
- **A malformed API response can no longer wipe a document's tags.** Tag
  lists that will be written back are parsed strictly; anything unreadable
  is treated as a failed API call and nothing is written. Tag lookups and
  document lists are validated the same way.
- Stale-claim recovery re-reads a document's tags right before changing
  them, like every other tag write, so a concurrent edit isn't overwritten.
- Document lists are fetched in ID order and de-duplicated, so paperless'
  non-unique default ordering can't shift page boundaries mid-listing.
- An undecodable cached OCR result is discarded instead of failing every
  retry until the document was error-tagged. Reusing a cached result resets
  its age, so it isn't pruned while a failing update is still retried.
- Cached text and `recoveries.json` are written durably (fsync of the file
  and its directory), so a power loss can't lose a finished result or reset
  the crash-loop counts.
- NUL characters are stripped from OCR text; PostgreSQL rejects them, which
  failed the update on every retry.
- A token paperless rejects (401/403) fails startup at once with that
  message, instead of "did not become ready" after the startup timeout.
- `oneshot` mode exits with code 1 when the run failed.
- PyMuPDF silently repairs damaged PDFs; that is now logged as a warning so
  a short result isn't a silent loss.
- An image over Pillow's ~179 MP safety limit now fails with a clear `ERROR`
  line saying why and what to do, instead of Pillow's "could be
  decompression bomb DOS attack" and a traceback. It still gets the error tag.
- Documented the known limitations in `docs/CONFIGURATION.md`: one worker per
  paperless instance, tag edits that land between the worker's re-read and
  write, and images over ~179 MP.
- `docker-compose.yml`: the healthcheck follows `PAPERLESS_HEALTH_PORT`, and
  `stop_grace_period: 2m` gives the worker time to stop cleanly.

Earlier fixes:

- Tag changes made in paperless during a run were overwritten. The worker
  wrote back the tag list it read at the start of the run, which can be
  hours old by the time a document further down the queue is claimed or a
  long OCR finishes. It now re-reads a document's tags right before every
  tag change and only adds or removes its own tags. A document whose input
  tag was removed, or that was processed or deleted, since the run started
  is skipped.
- An empty OCR result (blank page, unreadable photo) replaced the
  document's existing content with an empty string. The content is now left
  unchanged; the tags are still updated.
- An interrupted write of the cached OCR text could leave a truncated file
  that the next run saved to paperless as the full text. Cache writes are
  now atomic (temp file, fsync, rename).
- Grayscale and black-and-white images, CMYK JPEGs, 16-bit TIFFs and
  transparent PNGs failed OCR or were misread: PaddleOCR expects a
  3-channel BGR array and got the image's own layout (and RGB channel order
  for colour images). Every image is now converted first. Phone photos have
  their EXIF orientation applied, and every page of a multi-page TIFF is
  OCR'd instead of only the first.
- An unexpected error on one document ended the whole run, skipping every
  document after it. The run now logs it and moves on; the document is
  retried by stale-claim recovery.
- A tag deleted and recreated in paperless kept its old cached ID until the
  worker restarted, failing every update with 400. Tag IDs are now
  re-resolved at the start of each run, and an update that fails with 400
  is retried once if a tag's ID has changed.
- A bad number in an environment variable (`OCR_DPI=abc`) crashed with a
  bare traceback at import time; it's now reported as a config error at
  startup.
- `/health` now starts before the model preload and the wait for
  paperless, so a slow first start (model downloads) isn't marked unhealthy
  before the endpoint exists.
- `OCR_LANG` was silently ignored: the worker always passed explicit
  PP-OCRv6 model names, which makes PaddleOCR drop `lang`, so every
  language was read with the Latin/CJK v6 model. Languages PP-OCRv6 covers
  still use `PP-OCRv6_<tier>`; any other language (Arabic, Cyrillic,
  Devanagari, Korean, Thai, Greek, Tamil, Telugu) now gets PaddleOCR's
  PP-OCRv5 model for its script. `ja`/`zh`/`ko` are accepted as aliases for
  PaddleOCR's `japan`/`ch`/`korean`.
- Invalid `OCR_TIER` values now fail at startup. With a non-default model
  choice the engine is built at startup too, so a bad model name or unknown
  language exits instead of error-tagging every document in the run.

### Security
- **Breaking:** `PAPERLESS_TRIGGER_MODE=webhook` now refuses to start
  without `PAPERLESS_WEBHOOK_TOKEN`. Set a token (and the matching header on
  the paperless Webhook action), or set
  `PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED=true` to keep the old behaviour.
- The `/health` + `/trigger` server is now threaded with a 10s socket
  timeout. Before, one client that connected and sent nothing blocked it,
  failing every healthcheck until the container was restarted.
- `docker-compose.yml` no longer publishes the health port on the host
  (`/health` and `/trigger` are reached from inside the container network),
  and drops all capabilities with `no-new-privileges`. See "Hardening the
  container" in `docs/CONFIGURATION.md` for the Podman Quadlet equivalents.
- Cached OCR text under `OCR_CACHE_DIR/results/` is now written 0600 in a
  0700 directory, and entries older than `OCR_RESULTS_CACHE_MAX_AGE_DAYS`
  (default 30) are deleted at startup.

### Performance
- PDF pages are wrapped straight from PyMuPDF's raw pixels instead of being
  PNG-encoded and decoded again for every page.

## [1.2.0] - 2026-11-29

Fork of silentprior/paperless-paddle-ocr v1.1.0, published to
`ghcr.io/upmcplanetracker/paperless-paddle-ocr`.

### Added
- Periodic OCR progress logging for multi-page PDFs: an INFO line at each
  `OCR_PROGRESS_PERCENT` milestone (default 25, `0` disables) with pages
  done/total, elapsed time and a running-average ETA, prefixed `[DOC:id]`.
  ([#29](https://github.com/silentprior/paperless-paddle-ocr/issues/29))
- `/health` now reflects liveness: it returns 503 when a run has made no
  progress for `PAPERLESS_HEALTH_STALE_SECONDS` (default 1800, `0`
  disables). Previously it returned `OK` even if the worker loop had hung.
- `PAPERLESS_HTTP_TIMEOUT` (default 300s read, 10s connect) applied to
  every paperless API call. Previously only the startup probe had a
  timeout, so a stalled download or update could hang the worker forever.

### Changed
- Base image `python:3.11-slim-bookworm` → `python:3.13-slim-trixie`.
- Dependencies are now locked: `requirements.in` holds the direct
  dependency ranges and `requirements.txt` is a hashed pip-compile
  lockfile installed with `--require-hashes` (`make lock` to regenerate).
  Resolved at paddlepaddle 3.3.1, paddleocr 3.7.0, numpy 2.3.5,
  Pillow 13.0.0, pymupdf 1.28.2, requests 2.34.2.
- Removed the stale `numpy<2` cap and the `paddlepaddle>=2.6` floor
  (PaddleOCR 3.x requires Paddle 3.x).
- `pymupdf` capped below 2.0: PyMuPDF 2.x bundles layout-analysis add-ons
  that pull in onnxruntime, none of which is used for page rendering.
- Images are `linux/amd64` only and published to GHCR by a manually run
  **Build image** workflow. The CI workflow, Docker Hub publishing,
  description sync and Trivy step were removed.
- `extract_text()` accepts an optional `doc_id` keyword argument.

### Fixed
- The OCR result cache key no longer depends on a `checksum` field the
  document list never returns; it now always uses the sha256 of the
  downloaded file (the effective behaviour before, made explicit).

## [1.1.0] - 2026-09-30

### Added
- Extracted OCR text is now cached to `OCR_CACHE_DIR/results/` before the
  paperless update, and reused on the next run instead of re-running OCR
  if that update fails. A large document no longer loses hours of OCR
  work to a single failed PATCH; the cache file is removed automatically
  after a successful update.
  ([#25](https://github.com/silentprior/paperless-paddle-ocr/issues/25),
  [#30](https://github.com/silentprior/paperless-paddle-ocr/pull/30))
- The `/health` endpoint now listens on a dual-stack IPv6 + IPv4 socket,
  falling back to IPv4-only when IPv6 is unavailable, so it works in
  IPv6-only environments. Thanks to @upmcplanetracker.
  ([#31](https://github.com/silentprior/paperless-paddle-ocr/pull/31))

### Changed
- `PAPERLESS_INPUT_TAG` is now removed from a document once it has been
  processed (and when it is skipped for an unsupported MIME type), so
  handled documents leave the input queue. To OCR a document again, re-apply
  the input tag. No effect when `PAPERLESS_INPUT_TAG` is unset.
  ([#26](https://github.com/silentprior/paperless-paddle-ocr/issues/26),
  [#34](https://github.com/silentprior/paperless-paddle-ocr/pull/34))
- Update failure logs now include the outgoing JSON payload size and a
  pointer to the Django `DATA_UPLOAD_MAX_MEMORY_SIZE` limit when a large
  document's update is rejected with a 400/413, instead of only logging
  the (often unhelpful) response body. See the Troubleshooting section
  in `docs/CONFIGURATION.md`.
  ([#25](https://github.com/silentprior/paperless-paddle-ocr/issues/25),
  [#30](https://github.com/silentprior/paperless-paddle-ocr/pull/30))
- Updated core and development dependencies:
  - `pymupdf` updated to `>=1.28.2` ([#15](https://github.com/silentprior/paperless-paddle-ocr/pull/15))
  - `mypy` updated to `>=2.3.1` ([#18](https://github.com/silentprior/paperless-paddle-ocr/pull/18))
  - `ruff` updated to `>=0.16.9` ([#19](https://github.com/silentprior/paperless-paddle-ocr/pull/19))
  - `pytest-mock` updated to `>=3.16.0` ([#17](https://github.com/silentprior/paperless-paddle-ocr/pull/17))
  - `types-requests` updated to `>=2.33.0.20260906` ([#13](https://github.com/silentprior/paperless-paddle-ocr/pull/13))
- Updated GitHub Actions workflow dependencies:
  - `docker/setup-qemu-action` bumped from v3 to v4 ([#16](https://github.com/silentprior/paperless-paddle-ocr/pull/16))
  - `docker/build-push-action` bumped from v6 to v7 ([#12](https://github.com/silentprior/paperless-paddle-ocr/pull/12))
  - `actions/setup-python` bumped from v5 to v7 ([#14](https://github.com/silentprior/paperless-paddle-ocr/pull/14))

### Fixed
- Use PaddleX 3.x's `PADDLE_PDX_CACHE_HOME` environment variable so model
  downloads stay under `OCR_CACHE_DIR` and persist across one-shot runs.
  Thanks to @TayfurYldz.
  ([#27](https://github.com/silentprior/paperless-paddle-ocr/issues/27),
  [#28](https://github.com/silentprior/paperless-paddle-ocr/pull/28))

## [1.0.1] - 2026-09-17

### Fixed
- **Concurrency hardening** for worker processing. Issue #23's reported
  duplicate execution was not conclusively reproduced, but a separate
  `PAPERLESS_PROCESSING_TAG` is now written *before* OCR runs while the
  completed tag remains the permanent success marker. A non-blocking
  `flock`-based singleton guard also makes a second worker process in the
  same container fail fast. If OCR then fails, the provisional processing
  claim is rolled back so the document is retried on a later run. If the
  final Paperless update fails, the worker also makes a best-effort attempt
  to remove the processing tag.
  ([#23](https://github.com/silentprior/paperless-paddle-ocr/issues/23))

## [1.0.0] - 2026-08-12

### Added
- Initial public release.
- PaddleOCR PP-OCRv6 integration via the current `predict()` API.
- PDF rendering via PyMuPDF (no poppler/system OCR binaries required).
- Full environment-variable configuration surface (`OCR_*`, `PAPERLESS_*`).
- Non-root Docker image with `HEALTHCHECK`, multi-arch build
  (`linux/amd64`, `linux/arm64`).
- Daemon and one-shot run modes, dry-run mode.
- Unit test suite with heavy OCR/PDF dependencies stubbed out.
- CI (lint, type check, tests) and release (multi-arch Docker Hub publish)
  GitHub Actions workflows.

### Changed
- Replaced the deprecated `PaddleOCR.ocr()` call with `PaddleOCR.predict()`.
- Replaced `pdf2image`/poppler-based PDF rendering with PyMuPDF.

[Unreleased]: https://github.com/upmcplanetracker/paperless-paddle-ocr/compare/v1.12.1...HEAD
[1.12.1]: https://github.com/upmcplanetracker/paperless-paddle-ocr/compare/v1.12.0...v1.12.1
[1.12.0]: https://github.com/upmcplanetracker/paperless-paddle-ocr/compare/v1.11.1...v1.12.0
[1.11.1]: https://github.com/upmcplanetracker/paperless-paddle-ocr/compare/v1.11.0...v1.11.1
[1.11.0]: https://github.com/upmcplanetracker/paperless-paddle-ocr/compare/v1.10.2...v1.11.0
[1.10.2]: https://github.com/upmcplanetracker/paperless-paddle-ocr/compare/v1.10.1...v1.10.2
[1.3.0 to 1.10.1]: https://github.com/upmcplanetracker/paperless-paddle-ocr/compare/v1.2.0...v1.10.1
[1.2.0]: https://github.com/upmcplanetracker/paperless-paddle-ocr/releases/tag/v1.2.0
[1.1.0]: https://github.com/silentprior/paperless-paddle-ocr/releases/tag/v1.1.0
[1.0.1]: https://github.com/silentprior/paperless-paddle-ocr/releases/tag/v1.0.1
[1.0.0]: https://github.com/silentprior/paperless-paddle-ocr/releases/tag/v1.0.0
