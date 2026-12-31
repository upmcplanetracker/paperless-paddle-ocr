# Configuration reference

All configuration is via environment variables — there are no config files.
Set these in `docker-compose.yml`, the [Podman Quadlet](#podman-quadlet-rootless),
a `docker run -e ...`, or your `.env` file (compose loads it into the
container; a variable set under `environment:` in the compose file wins over
`.env`). Tokens and API keys belong in `.env` or the Quadlet env file.

Every value is checked at startup and all problems are logged together
before the worker exits, so a typo can't quietly change behaviour:

- **Blank means default.** A variable set to an empty value (`OCR_LANG=`,
  `OCR_CACHE_DIR=`, often left over from a template) behaves exactly like an
  unset one, for every setting.
- **true/false** settings accept `1`/`true`/`yes`/`on` and
  `0`/`false`/`no`/`off` (any case, so `TRUE`, `Yes` and `OFF` work too). Anything else (`ture`, `enabled`) is
  an error.
- **Numbers** must be in range (`OCR_DPI`, `OCR_THREADS` and
  `PAPERLESS_HTTP_TIMEOUT` above 0; delays and timeouts not negative;
  `inf`/`nan` rejected). `PAPERLESS_RUN_MODE`, `PAPERLESS_TRIGGER_MODE`,
  `OCR_TIER`, `OCR_ENGINE` and `AI_OCR_PROVIDER` must be one of their listed
  values.
- **Tag names** have surrounding spaces removed, and each tag setting must
  name a different tag. The one exception is `PAPERLESS_OUTPUT_TAG` and
  `PAPERLESS_PROCESSED_TAG` (see [One done tag](#one-done-tag-instead-of-two)).

## Paperless connection

| Variable | Default | Description |
|---|---|---|
| `PAPERLESS_BASE_URL` | *(required)* | Base URL of your paperless-ngx instance, starting with `http://` or `https://`, without a user name or password |
| `PAPERLESS_API_TOKEN` | *(required, unless `PAPERLESS_USERS` is set)* | API token (Settings → My Profile → API Token in paperless-ngx). If paperless rejects it (401/403) the worker exits at startup with that error instead of waiting out `PAPERLESS_STARTUP_TIMEOUT` (with `PAPERLESS_USERS`, only when every user's token is rejected) |
| `PAPERLESS_VERIFY_SSL` | `true` | Set `false` to skip TLS cert verification (e.g. self-signed certs) |
| `PAPERLESS_HTTP_TIMEOUT` | `300` | Read timeout in seconds for every paperless API call (connect timeout is fixed at 10s). Raise it if paperless is slow to accept very large content updates |
| `PAPERLESS_ATOMIC_TAGS` | `true` | Change tags with paperless' `bulk_edit` (`modify_tags`), which adds and removes single tags on the server, so a tag you change at the same moment as the worker is never lost. Only used up to paperless 3.4: later versions [queue such changes](#tag-edits-made-at-the-moment-the-worker-writes), so there the worker uses `PATCH`. `false` writes the whole tag list with `PATCH`, as older releases did. If paperless (or a proxy) has no `bulk_edit` endpoint the worker falls back to `PATCH` by itself and logs it once |
| `PAPERLESS_DOWNLOAD_ORIGINAL` | `false` | OCR the originally uploaded file (`/download/?original=true`) instead of the archived PDF paperless made from it. The archived PDF is the default because paperless also creates one for types the worker can't read itself (Office documents, e-mails); with `true` those are skipped as unsupported. [Images the worker can't read](#image-files) still use the archived PDF |

### Multiple users

By default the worker acts as one paperless user (`PAPERLESS_API_TOKEN`) and
only sees the documents that user may view and change. To OCR for several
users with one worker, list them and give each their own token. These are
secrets, so put them in `.env` (compose) or the Quadlet env file, not in
`docker-compose.yml` or the `.container` file, and don't set
`PAPERLESS_API_TOKEN` as well:

```bash
PAPERLESS_USERS=alice,bob
PAPERLESS_API_TOKEN_ALICE=...
PAPERLESS_API_TOKEN_BOB=...
AI_OCR_API_KEY_BOB=...   # optional: bob's own LLM key (alice uses AI_OCR_API_KEY)
```

| Variable | Description |
|---|---|
| `PAPERLESS_USERS` | Comma-separated user names (letters, digits, `_`; case-insensitive, no duplicates). Don't set `PAPERLESS_API_TOKEN` as well; that is an error |
| `PAPERLESS_API_TOKEN_<NAME>` | That user's paperless token (name upper-cased). Required for every listed user |
| `AI_OCR_API_KEY_<NAME>` | Optional LLM key for that user, so their AI-tagged documents bill to their own provider account. Falls back to `AI_OCR_API_KEY` |

Each run goes through the users one after another. For each, the worker
swaps in that user's token, tag IDs and LLM key, so a user's documents are
only read and written with their own permissions. One user's AI outage
doesn't hold the others, and a bad token for one user is logged and the rest
still run (the run counts as failed, so `oneshot` exits 1). The LLM server,
model, prompt and every other `AI_OCR_*` setting are shared. Tokens and keys
are never logged, and the LLM client never sees a paperless token. In multi-user mode every log line from a user's pass is prefixed with their name, e.g. `[bob] [DOC:12] Starting processing: ...`; single-user logs are unchanged.

Unlisted variables are errors, not ignored: a `PAPERLESS_API_TOKEN_<NAME>` or
`AI_OCR_API_KEY_<NAME>` whose name isn't in `PAPERLESS_USERS` stops startup,
which catches typos, and so does an `AI_OCR_API_KEY_<NAME>` while AI OCR is
off. Startup checks every token: a rejected one is logged
(`User bob is skipped until it's fixed`) and the other users start normally,
since exiting would put the container in a restart loop and stop everyone.
That user's pass fails, and is logged, on every run until the token is
fixed. Startup only fails if every token is rejected.

A document shared with a user **view-only** is skipped for that user
(`may view but not change it`, an info line); its owner, or another listed
user who may change it, processes it.

**Tags are shared.** All users use the same tag names (`to_ocr`, `to_ocr_ai`,
`ocr_done`, the processing, processed and error tags, and any model tags).
Create them **once as an admin** and give every user View/Change access (or
make them public), because a tag a user can't see would otherwise be
re-created under that user's account and split the queue. The first accepted
user's token creates any that are missing at startup; later users only get a
warning (`User bob can't see tag(s) ...`). If a user can see two tags with the
same name (a shared one and a private copy), the worker always uses the one
with the lower ID and logs `Tag 'to_ocr' exists 2 times ...` once: delete or
rename the extra copy. An admin or superuser token sees every
document, so don't list one alongside regular users unless you want it to OCR
other people's queued documents too.

This is still one worker: see [One worker per paperless instance](#one-worker-per-paperless-instance).
Don't start one worker per user.

## Tagging / workflow

| Variable | Default | Description |
|---|---|---|
| `PAPERLESS_INPUT_TAG` | *(none — all docs)* | Only process documents carrying this tag. Removed from a document once it has been processed. Re-apply it to retry a failed, partial or skipped document; to OCR a finished one again, also remove its processed tag |
| `PAPERLESS_OUTPUT_TAG` | *(none)* | Tag applied after a successful OCR |
| `PAPERLESS_ERROR_TAG` | *(none)* | Tag applied if OCR fails; the input tag is removed at the same time, so re-apply it to retry. Without an input tag, documents with the error tag are skipped until you remove it. Removed automatically on a later success |
| `PAPERLESS_MAX_CONTENT_BYTES` | `0` (no limit) | Largest content update to send, in bytes of the JSON request. Longer text is cut at a line break, ends with a line saying it was cut, and the full text is kept in `OCR_CACHE_DIR/truncated/<document id>.txt`. `2500000` fits paperless' default 2.5 MB limit. See [Update fails with an oversized document](#update-fails-with-an-oversized-document-bad-request--400) |
| `PAPERLESS_PARTIAL_TAG` | `ocr_partial` | Tag added to a document finished with [unreadable pages](#pages-that-cant-be-read); removed again when a later OCR reads them all |
| `PAPERLESS_TRUNCATED_TAG` | *(none)* | Tag added to a document whose text was cut off by `PAPERLESS_MAX_CONTENT_BYTES`; removed again when a later OCR fits |
| `PAPERLESS_REVIEW_TAG` | *(none)* | Tag added to a document PaddleOCR was unsure about, e.g. `ocr_review`; removed again when a later OCR is surer or the LLM has read it. See [Poorly read documents](#poorly-read-documents) |
| `PAPERLESS_USE_EMBEDDED_TEXT` | `true` | Reuse the embedded text of born-digital PDF pages instead of OCR'ing them. See [Embedded PDF text](#embedded-pdf-text) |
| `PAPERLESS_SKIPPED_TAG` | `ocr_skipped` | Tag added when every page had usable embedded text and no OCR ran |
| `PAPERLESS_PROCESSING_TAG` | `paddle_processing` | Temporary internal tag applied while a document is being OCR'd |
| `PAPERLESS_PROCESSED_TAG` | `paddle_processed` | Tag used to mark a document as successfully processed; documents with it are skipped, unless they also have the error or partial tag and you re-applied the input tag. The log names documents that have the input tag but are skipped for this reason. May be the same tag as `PAPERLESS_OUTPUT_TAG` (see [One done tag](#one-done-tag-instead-of-two)) |
| `PAPERLESS_TRACKING_TAG` | `paddle_processed` | Legacy alias for `PAPERLESS_PROCESSED_TAG`; used only when the preferred variable is unset |
| `PAPERLESS_REPROCESS` | `false` | If `true`, ignore the processed tag and OCR matching docs again; documents with the processing tag are still skipped. In daemon mode it needs `PAPERLESS_INPUT_TAG` (otherwise every document would be re-OCR'd on every poll); use `PAPERLESS_RUN_MODE=oneshot` for a one-off pass over everything |
| `PAPERLESS_DRY_RUN` | `false` | Log what would change without writing anything to paperless |
| `PAPERLESS_RECOVER_STALE_CLAIMS` | `true` | At the start of every poll, remove `PAPERLESS_PROCESSING_TAG` from documents an interrupted worker left behind so they are retried. **Assumes one worker per paperless instance** (see [One worker per paperless instance](#one-worker-per-paperless-instance)). See [Documents stuck with the processing tag](#documents-stuck-with-the-processing-tag) |
| `PAPERLESS_MAX_RECOVERIES` | `3` | How many times in a row a document's stale claim is released without the document getting any further before giving up: the error tag is applied and the document leaves the queue. `0` gives up on the first interruption. See [Documents stuck with the processing tag](#documents-stuck-with-the-processing-tag) |

### What happens to the tags

The worker queues documents that have `PAPERLESS_INPUT_TAG` (or, with
[AI OCR](#ai-ocr-vision-llm) on, the AI tag) and don't have
`PAPERLESS_PROCESSING_TAG` or (unless `PAPERLESS_REPROCESS=true`)
`PAPERLESS_PROCESSED_TAG`; the error or partial tag cancels the processed tag,
so re-applying the input tag retries those. Every outcome leaves a document either done, out
of the queue, or queued for a deliberate retry, so you don't need paperless
workflows that remove the input tag afterwards.

| Outcome | Input tag | Processing tag | Other tags |
|---|---|---|---|
| Success | removed | removed | processed + output tags added, error tag removed |
| Every page has [usable embedded text](#embedded-pdf-text) | removed | never applied | skipped tag added; processed, error and truncated tags removed; content unchanged |
| The same, but paperless has no text for the document | removed | removed | like success; the embedded text is stored |
| The token may view the document but not change it | kept | never applied | none; logged (as a warning with a single user) and not downloaded |
| OCR error | removed | removed | error tag added |
| Up to `OCR_MAX_FAILED_PAGES` [unreadable pages](#pages-that-cant-be-read) | removed | removed | like success, plus the partial tag |
| Stopped (`podman stop`, image update, reboot) | kept, retried | removed before exit | none; OCR resumes at the next page ([Stopping and restarts](#stopping-and-restarts)) |
| Killed (OOM kill, crash, stop timeout exceeded) | kept, retried | released on the next poll | after `PAPERLESS_MAX_RECOVERIES` interruptions *without progress*: error tag added, input tag removed. OCR resumes at the next page ([details](#documents-stuck-with-the-processing-tag)) |
| Conflicting model tags | removed | never applied | error tag added |
| AI OCR: server unusable (can't connect, bad key, unknown `AI_OCR_MODEL`) | kept, retried | removed | none; AI documents are held, other documents carry on, and every run retries ([AI OCR](#ai-ocr-vision-llm)) |
| AI OCR: [daily page limit](#a-daily-page-limit) reached | kept, retried | removed | none; AI documents wait until the next day and go on at the next page, other documents carry on |
| AI OCR: one [routed model](#a-model-per-ai-tag) unknown to the server or text-only | kept, retried | removed | none; only that tag's documents are held, every run retries one ([Failures](#failures)) |
| Unsupported file type (not a PDF or an [image the worker reads](#image-files), with no archived PDF to use instead) | removed | never applied | none |
| Download isn't the document (e.g. a proxy or login page) | kept, retried | never applied | none; logged as an error |
| OCR engine can't load (model download failed) | kept, retried | never applied | none; the run stops and the next run retries |
| Final update rejected (e.g. 400 on a huge PDF) | kept, retried | removed | none; the OCR text is cached so the retry doesn't OCR again |
| Text over `PAPERLESS_MAX_CONTENT_BYTES` (when set) | removed | removed | like success with the text cut off; `PAPERLESS_TRUNCATED_TAG` added, full text kept on disk |
| Download failed | kept, retried | never applied | none |
| No text found (blank page, unreadable photo) | removed | removed | like success, but the document's existing content is left unchanged |
| Input tag removed, or document deleted, before the worker reached it | n/a | never applied | none; the document is skipped |

The worker reads a document's tags again right before every tag change and
only adds or removes its own tags. Tags you change in paperless while a long
run is in progress (including on the document being OCR'd) are kept, except
for an edit that lands in the instant between that re-read and the write
(see [Known limitations](#tag-edits-made-at-the-moment-the-worker-writes)).

To retry a document that got the error tag, add the input tag again.

Tags at a glance:

| Tag | Set by | Meaning |
|---|---|---|
| `to_ocr` (`PAPERLESS_INPUT_TAG`) | you or a workflow | OCR with PaddleOCR |
| `to_ocr_ai` (`PAPERLESS_AI_INPUT_TAG`) | you or a workflow | OCR with the [vision LLM](#ai-ocr-vision-llm); wins over `to_ocr` and model tags, and redoes documents already done |
| `PAPERLESS_PROCESSING_TAG` | worker | claimed, being OCR'd right now |
| `ocr_done` / processed tag | worker | finished, whichever engine did it |
| error tag | worker | failed; re-apply a queue tag to retry |
| `ocr_partial` (`PAPERLESS_PARTIAL_TAG`) | worker | finished, but some pages couldn't be read; add `to_ocr` again to retry |
| `ocr_review` (`PAPERLESS_REVIEW_TAG`, if set) | worker | finished, but PaddleOCR was unsure; [check it or add `to_ocr_ai`](#poorly-read-documents) |
| `ocr_skipped` (`PAPERLESS_SKIPPED_TAG`) | worker | embedded text was good enough; add `to_ocr` again to force OCR |

### Where the text is stored

The worker writes OCR text **only to the document's `content` field** in the
paperless database (the Content tab, used by search). It never modifies or
re-uploads the original or archive file, so:

- `content` is overwritten; the worker keeps no copy of the previous text there.
- Selecting or copying text in the PDF still uses the file's own text layer,
  which can differ from `content`. Scans without a text layer don't gain one.
- **Reprocess** in paperless rebuilds `content` from the file and discards the
  worker's text.

### Embedded PDF text

Exported and "print to PDF" files already carry exact text, which OCR can only
match or make worse. With `PAPERLESS_USE_EMBEDDED_TEXT=true` (default) each PDF
page is checked, and its embedded text is used only if **all** of these hold:

- at least 50 non-space characters
- no more than 5% unreadable characters (broken font encoding)
- no invisible text (how scanners and Tesseract add their OCR layer), and no
  text in layers, which can be switched off
- no letters drawn one by one in a font that is neither in the PDF nor in the
  image, because they are missing from the embedded text
- images cover no more than 15% of the page
- no form fields or annotations
- no more than 200 curves (text drawn as outlines)

Any other page is OCR'd. Results:

| Document | `content` | Tags |
|---|---|---|
| Every page passes | left as paperless extracted it (if paperless has none, the embedded text is stored and the document is tagged as after any OCR) | input tag removed, `PAPERLESS_SKIPPED_TAG` added |
| Some pages pass | embedded and OCR text merged in page order | as after any OCR |
| No page passes | OCR text | as after any OCR |

- **Force OCR:** add the input tag to a document that has the skipped tag.
  Without `PAPERLESS_INPUT_TAG`, skipped documents are not revisited; set
  `PAPERLESS_USE_EMBEDDED_TEXT=false` to OCR them.
- **AI tag:** `to_ocr_ai` always sends every page to the LLM. Images are
  always OCR'd.
- **Heuristic:** text that is visible but simply wrong passes these checks, and
  a small picture of text on a digital page (under 15%) is not read. Force OCR
  if you spot either.
- **Restoring overwritten text:** documents OCR'd by an earlier version keep
  that text. **Reprocess** in paperless re-extracts the embedded text
  (`PAPERLESS_OCR_MODE` must not be `redo` or `force`).

**Tag shows as hidden?** The worker creates missing tags on first use. If
paperless shows a new tag as hidden, give your user view permission on it
(**Tags → Edit**), or create the tags yourself beforehand to avoid this.

### One done tag instead of two

`PAPERLESS_PROCESSED_TAG` (default `paddle_processed`) is the tag the worker
uses to skip documents it has already done. `PAPERLESS_OUTPUT_TAG` is an
optional extra tag for you. If you set both, every OCR'd document ends up
with two tags that mean the same thing. To use just one, give both
variables the same value:

```yaml
PAPERLESS_OUTPUT_TAG: "ocr_done"
PAPERLESS_PROCESSED_TAG: "ocr_done"
```

Existing documents that already have both tags are fine: they still carry
`ocr_done`, so they stay skipped. After restarting the worker you can delete
the old `paddle_processed` tag in paperless (*Tags → paddle_processed →
Delete*), which removes it from every document. Only do that if every
document with `paddle_processed` also has `ocr_done`. Otherwise any of them
that still have the input tag would be OCR'd again.

## Run behaviour

| Variable | Default | Description |
|---|---|---|
| `PAPERLESS_RUN_MODE` | `daemon` | `daemon` (loop forever) or `oneshot` (run once, exit). In `oneshot` mode the exit code is 1 if the run failed (e.g. paperless unreachable), so a systemd timer or cron job sees the failure |
| `PAPERLESS_INTERVAL_SECONDS` | `3600` | Seconds between polling runs in daemon mode. With `PAPERLESS_TRIGGER_MODE=webhook` this is the fallback poll; `0` disables it (webhook only), except that a run that failed or left documents queued is retried after an hour. `0` is rejected in `poll` mode |
| `PAPERLESS_TRIGGER_MODE` | `poll` | What starts a run in daemon mode: `poll` (timer only) or `webhook` (`POST /trigger` on `PAPERLESS_HEALTH_PORT` starts one immediately, timer as fallback). See [Webhook trigger](#webhook-trigger) for the paperless Workflow setup |
| `PAPERLESS_WEBHOOK_TOKEN` | *(none)* | Shared secret for `POST /trigger`: requests must send `Authorization: Bearer <token>` or `X-Webhook-Token: <token>`, otherwise 401. Required in webhook mode unless `PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED=true` |
| `PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED` | `false` | Start in webhook mode without a token. Anyone who can reach the port can then start runs; only use it on a network you trust |
| `PAPERLESS_WEBHOOK_COOLDOWN_SECONDS` | `60` | Minimum seconds between the end of a run and a webhook-triggered run. Prevents the worker's own tag edits (which also fire the paperless workflow) from causing a tight retry loop, e.g. on a document whose final update keeps failing. `0` disables |
| `PAPERLESS_DELAY_SECONDS` | `1` | Seconds to sleep between documents within a run |
| `PAPERLESS_STARTUP_TIMEOUT` | `60` | Seconds to wait for the paperless API to become reachable at boot |
| `PAPERLESS_HEALTH_PORT` | `8080` | Port for the internal `/health` endpoint used by the Docker `HEALTHCHECK`, [`/status`](#status-endpoint) and `/trigger` in webhook mode. It doesn't need to be published on the host |
| `PAPERLESS_HEALTH_STALE_SECONDS` | `1800` | While a run is in progress, `/health` returns 503 if no progress (a page OCR'd, an API step finished) has been made for this many seconds. Idle time between polls is always healthy. `0` disables the check. Keep it above `OCR_PAGE_TIMEOUT` and `AI_OCR_TIMEOUT` (startup warns otherwise) — see [Health check](#health-check) |

## Webhook trigger

See [docs/PIPELINE.md](PIPELINE.md) for where this fits in paperless ingestion.

By default the worker polls every `PAPERLESS_INTERVAL_SECONDS` (1 hour), so
a newly tagged document can wait up to an hour. To start right away, switch
on the webhook trigger and have a paperless-ngx Workflow call it whenever a
document gets your input tag. Polling stays on as a fallback, so nothing is
missed if the worker was down when the webhook fired. A run started by a
webhook is followed by one more a minute later, because paperless can send
the webhook just before the new document is visible.

**Worker side.** Add to the worker's environment:

```bash
PAPERLESS_TRIGGER_MODE=webhook
PAPERLESS_WEBHOOK_TOKEN=<long random string>   # required; e.g. openssl rand -hex 32
# PAPERLESS_INTERVAL_SECONDS=3600              # fallback poll; 0 = webhook only
# PAPERLESS_WEBHOOK_COOLDOWN_SECONDS=60        # min gap after a run before a webhook-triggered run
```

The worker then accepts `POST /trigger` on `PAPERLESS_HEALTH_PORT` (8080
inside the container). paperless-ngx must be able to reach that port. The
simplest way is to put both containers on the same Docker/Podman network
and use the worker's container name as the hostname. No host port mapping
is needed, and none is recommended.

The worker refuses to start in webhook mode without a token. If the port
is only reachable from a network you fully trust, you can opt out with
`PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED=true`.

**Paperless side.** In paperless-ngx go to *Workflows → Create*:

1. **Triggers**: add a **Document Updated** trigger with *Has these tag(s)*
   set to your `PAPERLESS_INPUT_TAG` (e.g. `to_ocr`). If documents can get
   the tag during consumption (a mail rule or another workflow), add a second
   **Document Added** trigger with the same tag filter. Model tags from
   `OCR_TAG_MODELS` don't need their own trigger.

   **With [AI OCR](#ai-ocr-vision-llm) on**, also add a **Document Updated**
   trigger (and a **Document Added** one, if consumption can apply it) with
   *Has these tag(s)* set to `to_ocr_ai` (`PAPERLESS_AI_INPUT_TAG`). A
   trigger matches its own tag, so without it AI-tagged documents wait for
   the fallback poll. Both triggers can share the one Webhook action below.
2. **Actions**: add a **Webhook** action:

   | Field | Value |
   |---|---|
   | Webhook url | `http://<worker-container-name>:8080/trigger` (e.g. `http://paperless-paddle-ocr:8080/trigger`) |
   | Use parameters for webhook body | Off |
   | Send webhook payload as JSON | Off (either works; the body is ignored) |
   | Webhook body / params | Leave empty |
   | Webhook headers | `Authorization` = `Bearer <your PAPERLESS_WEBHOOK_TOKEN>` (`X-Webhook-Token` = `<token>` also works) |
   | Include document | **Off**. The worker downloads the file itself, and bodies over 1 MiB are rejected with 413 |

The worker doesn't read the payload: a webhook only means "poll now", and
the worker finds the work with the same tag query as a timed poll. That makes
it safe for the webhook to fire more often than needed (the worker's own tag
edits fire the workflow too; the extra poll finds the document already
claimed and skips it). Webhooks that arrive during a run are merged into one
re-poll afterwards.

A webhook-triggered run starts no sooner than
`PAPERLESS_WEBHOOK_COOLDOWN_SECONDS` (default 60) after the previous run
ended. Without it, a document whose final update keeps failing (for example
the [upload-size limit](#troubleshooting)) would have its processing tag
removed, which re-triggers the workflow and starts the next retry
immediately, in an endless loop. Stale-claim recovery is unaffected: it
still runs at the start of every run.

To test from the paperless container (or any host on the same network):

```bash
curl -i -X POST -H "Authorization: Bearer <token>" http://<worker-container-name>:8080/trigger
# HTTP/1.0 202 Accepted ... queued
```

The worker logs `Run requested via webhook from <ip>` and starts a run.
Responses: `202` queued, `401` token missing or wrong, `404`
`PAPERLESS_TRIGGER_MODE` is not `webhook`, `413` body too large (turn off
*Include document*).

If paperless logs that it refused to send the webhook to an internal address
or port, check the webhook URL restrictions in the paperless-ngx
configuration docs.

## OCR engine (PaddleOCR PP-OCRv6)

| Variable | Default | Description |
|---|---|---|
| `OCR_LANG` | `en` | PaddleOCR language code, e.g. `en`, `ch`, `fr`, `de`, `japan`, `ru`, `ar`, `ur`, `hi` (`ja`/`zh`/`ko` are accepted as aliases). Selects the model, see [Languages and models](#languages-and-models) |
| `OCR_DPI` | `200` | PDF render DPI. Higher = better quality, slower |
| `OCR_MAX_PAGE_PIXELS` | `50000000` | Largest page, in pixels, handed to PaddleOCR. A PDF page that would be bigger at `OCR_DPI` is rendered at a lower DPI, and a bigger image is scaled down (both logged), so one huge page (PDF pages can be 200 inches on a side) can't exhaust memory. A US Letter page at 600 DPI is about 34 MP. `0` disables the cap |
| `OCR_TIER` | `small` | PP-OCRv6 model tier: `tiny` (fastest) \| `small` (balanced, default) \| `medium` (most accurate, slowest). Ignored for languages that use a PP-OCRv5 model |
| `OCR_REC_MODEL` | *(unset)* | Explicit PaddleOCR recognition model name, e.g. `arabic_PP-OCRv5_mobile_rec`. Overrides the `OCR_LANG`/`OCR_TIER` choice |
| `OCR_DET_MODEL` | *(unset)* | Explicit detection model name. Only valid with `OCR_REC_MODEL`; defaults to `PP-OCRv6_<tier>_det` for a PP-OCRv6 rec model, else `PP-OCRv5_server_det` |
| `OCR_TAG_MODELS` | *(unset)* | Per-document model choice by paperless tag, e.g. `ppocr_ar=ar, ppocr_ru=ru`. See [Choosing a model per document](#choosing-a-model-per-document) |
| `OCR_ENGINE` | `paddle` | Inference backend: `paddle` \| `onnxruntime` \| `openvino`. The last two run PaddleOCR's official ONNX models through ONNX Runtime (`openvino` with Intel's OpenVINO provider, on an Intel GPU or CPU) and need the `:latest-openvino` image. See [Intel GPU / OpenVINO](#intel-gpu--openvino) |
| `OCR_OPENVINO_DEVICE` | `GPU` | OpenVINO device for `OCR_ENGINE=openvino`: `GPU` (integrated or Arc), `CPU`, `NPU`, `GPU.1` for a second GPU, or `AUTO:GPU,CPU`. Checked at startup against the devices OpenVINO can see |
| `OCR_ENABLE_MKLDNN` | `false` | Enable the oneDNN CPU backend (`OCR_ENGINE=paddle` only). Off by default — it can crash on some CPU/model combinations |
| `OCR_PAGE_TIMEOUT` | `600` | Seconds PaddleOCR may take for one page before it is stopped and the page tried once more. `0` = no limit |
| `OCR_MAX_FAILED_PAGES` | `5` | Pages that may stay [unreadable](#pages-that-cant-be-read) before the whole document fails. `0` = any unreadable page fails it |
| `OCR_THREADS` | `4` | CPU threads PaddleOCR uses for inference (ONNX Runtime's thread count with the other engines) |
| `OCR_DOC_ORIENTATION` | `true` | Classify and correct whole-page rotation (0/90/180/270°) before OCR using the `PP-LCNet_x1_0_doc_ori` model. Turn off if your pages are always upright to save a little time per page |
| `OCR_DOC_UNWARPING` | `true` | Straighten curved/warped pages (phone photos of books, folded receipts) before OCR using the `UVDoc` model. Adds noticeable time per page and can slightly degrade flat scans and digital PDFs, so consider `false` for scanner/born-digital input |
| `OCR_JOIN_ROWS` | `true` | Put text that stands side by side, such as a table row, on one line. See [Table rows](#table-rows) |
| `OCR_REVIEW_CONFIDENCE` | `0.8` | `0`-`1`, `0` = off. A document with a page PaddleOCR was less sure of is listed by `/status` and gets `PAPERLESS_REVIEW_TAG`. See [Poorly read documents](#poorly-read-documents) |
| `OCR_PROGRESS_PERCENT` | `25` | Log an INFO progress line each time a multi-page PDF crosses this percentage of its pages (25 → 25/50/75/100%), with pages done, elapsed time and a running-average ETA. `0` disables it. Single-page documents never log progress |
| `OCR_CACHE_DIR` | `/app/.paddle_cache` | Where model weights are downloaded/cached, where extracted OCR text is cached (under `results/`) before a paperless update, and where per-page checkpoints of a running OCR are kept (`results/*.pages`; `*.partial` for documents with [unreadable pages](#pages-that-cant-be-read)). Also holds the crash-loop ledger (`recoveries.json`), the AI outage-note markers (`ai-outage-noted*`), full texts cut off by `PAPERLESS_MAX_CONTENT_BYTES` (`truncated/`) and compiled OpenVINO models (`openvino/`). Mount this as a volume so models survive restarts/rebuilds, OCR results survive a failed update and an interrupted OCR can resume — see [Troubleshooting](#troubleshooting). Must be writable by uid 1000 in the container; the worker checks at startup |
| `OCR_RESULTS_CACHE_MAX_AGE_DAYS` | `30` | Cached OCR text and checkpoints under `results/` not used for this many days are deleted after a run, except those of documents still queued. Half-written files from an interrupted write are deleted at startup. Reusing a cached result (a retried update) resets its age. Cached files are readable only by the worker's user (0600). `0` keeps them forever |

### Pages that can't be read

A page that fails is tried once more, with PaddleOCR or the LLM. If it fails
again, the document's text gets this line in its place, and the other pages
are kept:

```
[paperless-paddle-ocr: page 12 could not be read]
```

The document finishes as usual and also gets `PAPERLESS_PARTIAL_TAG`
(`ocr_partial`). Add the input tag again to retry it: only the unreadable
pages are read again, and the good ones are kept. For that their text stays in
`results/*.partial` for `OCR_RESULTS_CACHE_MAX_AGE_DAYS`. Every page is read
again if that file is gone, if the document, model or DPI changed, or if you
also remove `ocr_partial` and the processed tag.

A document gets the error tag instead, and keeps its old text, if more than
`OCR_MAX_FAILED_PAGES` pages fail or none can be read.

PaddleOCR runs in its own process. A page that hangs longer than
`OCR_PAGE_TIMEOUT`, crashes PaddleOCR or runs it out of memory therefore
counts as a failed page, and PaddleOCR is started again for the next one. If
even a small test image fails, the engine is broken rather than the page: the
run stops and every document stays queued.

### Image files

Images are converted to the 3-channel colour format PaddleOCR expects, so
grayscale and black-and-white scans, CMYK JPEGs, 16-bit and floating-point TIFFs and
transparent PNGs all work (transparency is flattened onto white). The EXIF
orientation of phone photos is applied before OCR. Every page of a
multi-page TIFF is OCR'd; for animated WebP/PNG/GIF/AVIF only the first frame is.
By default paperless hands the worker its archived PDF of an image, so
these rules apply with `PAPERLESS_DOWNLOAD_ORIGINAL=true` or when paperless
kept no archive version.

The worker reads JPEG, PNG, TIFF, BMP, WebP, GIF and AVIF itself. For any other
image, such as HEIC, it uses the archived PDF even with
`PAPERLESS_DOWNLOAD_ORIGINAL=true`; without one the document is skipped as
unsupported. Images over about 179 megapixels can't be opened
at all; see [Known limitations](#images-over-about-179-megapixels).

### Table rows

PaddleOCR reports a table row, or "Total" with an amount at the other margin, as
separate pieces of text. With `OCR_JOIN_ROWS=true` (default) the pieces of one row
become one line, left to right, or right to left for scripts such as Arabic:

| `true` | `false` |
|---|---|
| `Desk lamp, black 2 39.98`<br>`Total 39.98` | `Desk lamp, black`<br>`2`<br>`39.98`<br>`Total`<br>`39.98` |

It works on slightly crooked scans too. Text written downwards stays on lines of its
own. In a page set in several columns, lines at the same height are joined as well;
use `false` if you mostly OCR those. Documents already OCR'd keep their text until you
OCR them again. The LLM decides about its own lines (see `AI_OCR_PROMPT`).

### Poorly read documents

PaddleOCR says how sure it is of every line. Typed pages score about 0.95;
handwriting, faint print and bad scans much less, and their text is often
wrong. A document with a page below `OCR_REVIEW_CONFIDENCE` (default `0.8`,
`0` = off) finishes as usual, but

- the log names it and its worst page,
- [`/status`](#status-endpoint) lists it under `low_confidence`, the worst
  first, and
- it gets `PAPERLESS_REVIEW_TAG`, if you set one (e.g. `ocr_review`).

With the tag you can filter for these documents in paperless, look at them,
and add `to_ocr_ai` to those worth an [AI pass](#ai-ocr-vision-llm), several
at once with a bulk edit. Without AI OCR, a better scan or another
[model](#choosing-a-model-per-document) may help.

- Reading the document again, by either engine, takes it off the list and
  removes the tag, unless PaddleOCR is still unsure. Entries also go after 30
  days, whether or not you did anything.
- Pages with fewer than 20 characters don't count: specks on a blank page
  score low too. Neither do pages with [embedded text](#embedded-pdf-text) or
  text from the LLM.
- Only documents OCR'd from v1.12.0 on are listed.
- A high score isn't a guarantee: PaddleOCR can be sure and wrong.

To have such pages read by the LLM without asking you first, see
[Low-confidence pages](#low-confidence-paddleocr-pages).

### Languages and models

PaddleOCR reads a page in two steps, each with its own model. **Detection**
(`OCR_DET_MODEL`) finds where the text is and is mostly language-independent.
**Recognition** (`OCR_REC_MODEL`) reads the characters, so it decides which
languages can be read: an English model can't read Arabic. You rarely need to
set the detection model, as the worker pairs a sensible one automatically.
Page rotation (`OCR_DOC_ORIENTATION`) and straightening (`OCR_DOC_UNWARPING`)
use separate models and don't depend on the language.

Precedence when several settings apply: **model tag > `OCR_REC_MODEL` > `OCR_LANG`**.

PP-OCRv6 is one model covering Chinese (`ch`, `chinese_cht`), English,
Japanese (`japan`) and the Latin-script languages (`fr`, `de`, `es`, `it`,
`pt`, `nl`, `pl`, `tr`, ...). For those, the worker uses
`PP-OCRv6_<OCR_TIER>_det/_rec`.

Any other language gets PaddleOCR's PP-OCRv5 model for its script, with
`PP-OCRv5_server_det` for detection. `OCR_TIER` doesn't apply:

| Script | Example `OCR_LANG` | Recognition model |
|---|---|---|
| Arabic | `ar`, `fa`, `ur`, `ug`, `ps`, `ku`, `sd` | `arabic_PP-OCRv5_mobile_rec` |
| East Slavic | `ru`, `uk`, `be` | `eslav_PP-OCRv5_mobile_rec` |
| Other Cyrillic | `bg`, `mn`, `rs_cyrillic`, ... | `cyrillic_PP-OCRv5_mobile_rec` |
| Devanagari | `hi`, `mr`, `ne`, ... | `devanagari_PP-OCRv5_mobile_rec` |
| Korean | `korean` | `korean_PP-OCRv5_mobile_rec` |
| Thai / Greek / Tamil / Telugu | `th` / `el` / `ta` / `te` | `<code>_PP-OCRv5_mobile_rec` |

PaddleOCR documents the Korean, Thai, Greek and East Slavic models as also
reading English and digits, so documents mixing one of those scripts with
English need only one pass. The startup log's `OCR MODELS` line shows what was picked.

Set `OCR_REC_MODEL` (and optionally `OCR_DET_MODEL`) to pick a model
directly, e.g. a script model for a language code PaddleOCR maps differently,
or `PP-OCRv6_medium_rec` with a smaller detection tier. When the model
choice isn't the default PP-OCRv6 one, the engine is built at startup, so a
bad model name or unknown language exits right away instead of failing every
document. To use different models for different documents, see below.

### Choosing a model per document

The settings above pick the **default** model. `OCR_TAG_MODELS` lets whoever
tags a document pick a different one for just that document, with a second
"model tag" next to the usual input tag:

```yaml
PAPERLESS_INPUT_TAG: "to_ocr"
OCR_TAG_MODELS: "ppocr_ar=ar, ppocr_ru=ru, ppocr_hi=devanagari_PP-OCRv5_mobile_rec"
```

| Tags on the document | Model |
|---|---|
| `to_ocr` | The default (`OCR_LANG` / `OCR_TIER` / `OCR_REC_MODEL`) |
| `to_ocr` + `ppocr_ar` | `arabic_PP-OCRv5_mobile_rec` + `PP-OCRv5_server_det` (also reads English) |
| `to_ocr` + `ppocr_ru` | `eslav_PP-OCRv5_mobile_rec` + `PP-OCRv5_server_det` |
| `ppocr_ar` alone | Nothing — the input tag is still what queues a document |

- **The input tag still queues the document.** Model tags only choose the
  model, so the queue, the [webhook trigger](#webhook-trigger)
  workflow and stale-claim recovery all stay keyed on the one input tag.
  (paperless workflow triggers match exact tag names, so this is also what
  keeps the workflow to a single trigger.)
- **Values** are comma-separated `tag=value` pairs. `value` is one of:
  - a PaddleOCR language code (`ar`, `ru`, `en`, `ja`, ...), resolved exactly
    like `OCR_LANG` (PP-OCRv6 at `OCR_TIER` where it covers the language,
    otherwise PaddleOCR's PP-OCRv5 model for the script);
  - a recognition model name ending in `_rec`, paired with a detection
    model the same way as `OCR_REC_MODEL`;
  - `rec_model:det_model` to set both.
- **Model tags are kept** on the document after OCR, as a record of its
  language. Re-applying the input tag later re-OCRs it with the same model.
- **Conflicts.** If a document carries model tags that pick *different*
  models, it isn't OCR'd: the input tag is removed and the error tag (if
  configured) is applied. Remove the extra model tag and re-apply the input
  tag to retry. Two tags that resolve to the same model are fine.
- **Startup.** Model tags are created in paperless if missing, so they show
  up in the tag picker. Every mapped model is loaded at startup (a bad model
  name exits immediately) and stays loaded; each costs a few hundred MB of
  RAM. The startup log prints one `OCR TAG MODEL` line per tag, and each
  document logs `Using <models> (tag <name>)` when a model tag applies.
- Tag names are matched case-insensitively and must not be any tag the
  worker manages itself (input, output, error, processing, processed).

To check which model was used, look at the startup log and the per-document line:

```
OCR MODELS             : PP-OCRv6_small_det + PP-OCRv6_small_rec
OCR TAG MODEL          : ppocr_ar -> PaddleOCR's PP-OCRv5 model for lang=ar (OCR_TIER not used)
OCR TAG MODEL          : ppocr_hi -> PP-OCRv5_server_det + devanagari_PP-OCRv5_mobile_rec
[DOC:42] Using PP-OCRv5_server_det + arabic_PP-OCRv5_mobile_rec (tag ppocr_ar)
```

## AI OCR (vision LLM)

For handwriting, forms and anything PaddleOCR reads badly, tag the document
with the **AI tag** (`to_ocr_ai`) instead of, or as well as, the regular
input tag. Its pages are then transcribed by a vision-capable LLM, and the
document finishes exactly like a PaddleOCR one: text written to `content`,
input and processing tags removed, processed/output tags (`ocr_done`) added,
error tag on failure.

It is **off** until you set `AI_OCR_PROVIDER`. With it off, the AI tag means
nothing and the worker behaves as before.

> [!WARNING]
> Every page of a tagged document is sent to the configured server as a JPEG.
> For anything private, point it at a model you host (`ollama`, `litellm`,
> `openai-compatible`). A hosted provider means a third party sees the
> documents; for regulated data (medical, legal, financial) check that you
> have the agreement the regulation requires first. The startup log and each
> AI document's log line name the server the pages go to.

### Settings

| Variable | Default | Description |
|---|---|---|
| `AI_OCR_PROVIDER` | *(off)* | `ollama`, `litellm`, `openai-compatible`, `openai`, `azure`, `openrouter`, `huggingface`, `gemini` or `anthropic` (see below) |
| `AI_OCR_MODEL` | *(required)* | Model name as the provider spells it (`qwen2.5vl:7b`, `anthropic/claude-sonnet-4.5`, ...). Must accept images. For `azure` this is the **deployment name** |
| `AI_OCR_BASE_URL` | provider default | Required for `ollama`, `litellm`, `openai-compatible` and `azure`. Overrides the default for the others (e.g. an enterprise gateway). A login (`http://user:password@host`) works when no key is set, and is masked in the logs |
| `AI_OCR_API_KEY` | *(none)* | Required for the hosted providers. Put it in the env file, not in the compose file or the Quadlet |
| `PAPERLESS_AI_INPUT_TAG` | `to_ocr_ai` | The tag that routes a document to the LLM. Created in paperless at startup. Needs `PAPERLESS_INPUT_TAG` to be set too, and must differ from every other tag setting |
| `AI_OCR_TAG_MODELS` | *(none)* | Extra AI tags that use a different model on the same backend: `tag=model, tag=model`. See [A model per AI tag](#a-model-per-ai-tag) |
| `AI_OCR_FALLBACK` | `true` | A page the LLM leaves empty is retried with PaddleOCR. See [Empty pages](#empty-pages-and-the-paddleocr-fallback) |
| `AI_OCR_LOW_CONFIDENCE` | `0` (off) | `0`-`1`. A **PaddleOCR** page (`to_ocr`) whose average confidence is below this is re-read by the LLM. Sends those pages to the LLM server. See [Low-confidence pages](#low-confidence-paddleocr-pages) |
| `AI_OCR_PROMPT` | built-in transcription prompt | System prompt, logged in full at startup. Changing it re-runs cached documents |
| `AI_OCR_TIMEOUT` | `120` | Seconds to wait for one page's complete answer. Local models on a CPU may need much more |
| `AI_OCR_MAX_TOKENS` | `4096` | Cap on the answer length per page. A page that hits it **fails** instead of saving a half-transcription: raise it for dense pages |
| `AI_OCR_TEMPERATURE` | provider default; `0` for the self-hosted presets | `0`-`2`. Leave unset for hosted providers unless you know the model accepts it |
| `AI_OCR_RETRIES` | `2` | Retries for rate limits (`429`), server errors and dropped connections, with backoff (`Retry-After` is honoured, up to 60s) |
| `AI_OCR_DPI` | `150` | PDF render resolution for the LLM. Pages are also scaled so the long edge is at most `AI_OCR_MAX_DIMENSION` |
| `AI_OCR_MAX_DIMENSION` | `2000` | Pixels on the long edge of the JPEG sent; `0` sends the full render. Models downscale big images themselves, so more only costs upload time and tokens |
| `AI_OCR_MAX_PAGES` | `100` | A document with more pages fails with the error tag before any page is sent (one LLM call per page); `0` = no limit |
| `AI_OCR_MAX_PAGES_PER_DAY` | `0` (no limit) | Pages sent to the LLM per day, for all documents and users together. Documents beyond it wait until the next day. See [A daily page limit](#a-daily-page-limit) |
| `AI_OCR_NUM_CTX` | `8192` | `ollama` only: context window requested per page (an image takes thousands of tokens of it). `0` leaves it to the server |
| `AI_OCR_AZURE_API_VERSION` | `2024-10-21` | `azure` only: the `api-version` query parameter |
| `AI_OCR_VERIFY_SSL` | `true` | `false` for a self-signed certificate on your own server |
| `AI_OCR_NOTIFY_AFTER` | `120` | Seconds the LLM must stay unreachable before ONE note is posted on a held AI document in paperless; `0` = never. Not repeated after a container restart during the same outage |
| `AI_OCR_STARTUP_CHECK` | `true` | At startup, a background thread sends a blank test page to the LLM and logs `AI OCR: connected to …` or `NOT connected … Retrying in Ns` (5s doubling to 60s) until it answers. Never fails the worker; AI-tagged documents wait while it is down (see `AI_OCR_STARTUP_WAIT`). With several users, one test page per distinct API key (users on the shared key share one). `false` skips the call (e.g. to avoid a paid request on every restart) |
| `AI_OCR_STARTUP_WAIT` | `60` | Seconds the first scan waits for the startup check to answer (the wait overlaps the paperless connection wait). Connected: scan starts at once. Timeout: logs a warning and scans anyway; `to_ocr_ai` documents are held and retried every run, `to_ocr` documents process normally. Set above your model's cold-load time. `0` = don't wait. Ignored when `AI_OCR_STARTUP_CHECK=false` |

### Providers

Four wire formats cover everything, so adding most providers is a preset, not code.

| `AI_OCR_PROVIDER` | Protocol | Default base URL | Key |
|---|---|---|---|
| `ollama` | Ollama native `/api/chat` | *(set `AI_OCR_BASE_URL`, e.g. `http://ollama:11434`; a trailing `/v1` is accepted)* | no |
| `litellm` | OpenAI-compatible | *(set `AI_OCR_BASE_URL`, e.g. `http://litellm:4000/v1`)* | if your proxy has one |
| `openai-compatible` | OpenAI-compatible | *(set `AI_OCR_BASE_URL`)* vLLM, LM Studio, llama.cpp server, Groq, Together... | optional |
| `openai` | OpenAI-compatible | `https://api.openai.com/v1` | yes |
| `azure` | Azure OpenAI deployment | *(set `AI_OCR_BASE_URL` to the resource, `https://<name>.openai.azure.com`)* | yes (`api-key`) |
| `openrouter` | OpenAI-compatible | `https://openrouter.ai/api/v1` | yes |
| `huggingface` | OpenAI-compatible | `https://router.huggingface.co/v1` | yes (HF token) |
| `gemini` | OpenAI-compatible | `https://generativelanguage.googleapis.com/v1beta/openai` | yes |
| `anthropic` | Anthropic Messages | `https://api.anthropic.com` | yes |

```yaml
# Local model through Ollama
AI_OCR_PROVIDER: "ollama"
AI_OCR_BASE_URL: "http://ollama:11434"
AI_OCR_MODEL: "qwen2.5vl:7b"
AI_OCR_TIMEOUT: "300"

# Azure OpenAI (AI_OCR_API_KEY goes in the env file)
AI_OCR_PROVIDER: "azure"
AI_OCR_BASE_URL: "https://my-resource.openai.azure.com"
AI_OCR_MODEL: "my-gpt4o-deployment"

# Claude directly (AI_OCR_API_KEY goes in the env file)
AI_OCR_PROVIDER: "anthropic"
AI_OCR_MODEL: "<a Claude model name>"
```

Ollama notes: the `ollama` provider uses Ollama's native API so it can ask
for a big enough context window per page (`AI_OCR_NUM_CTX`); through the
OpenAI-style `/v1` an image can silently overflow the default window and
come back empty or cut off. A different value than the loaded model uses
makes Ollama reload it. Pick a model that actually reads images; a text-only
model is reported at the first page. To keep using Ollama's `/v1` instead,
use `openai-compatible`. Models behind LiteLLM (`litellm`) set `num_ctx` in
the LiteLLM model entry.

Azure notes: use the resource endpoint, not a full deployment URL. The
deployment must be a vision-capable model (e.g. a GPT-4o family one). A
`404 DeploymentNotFound` means the name in `AI_OCR_MODEL` is wrong and, like
any unusable backend, holds the documents.

### How documents are routed

| Tags on the document | OCR |
|---|---|
| `to_ocr` | PaddleOCR |
| `to_ocr_ai` | The LLM |
| `to_ocr` + `to_ocr_ai` | The LLM. The AI tag is an explicit request, so it wins over the input tag and over [model tags](#choosing-a-model-per-document) |
| `to_ocr_ai` + `ocr_done` / processed tag | The LLM again. Unlike the input tag, the AI tag also re-OCRs documents that are already done, so you can redo one PaddleOCR read badly |

Both queue tags are removed when the document finishes, so the AI tag can't
re-trigger itself. To have the AI tag applied automatically, use a paperless
workflow. With the [webhook trigger](#webhook-trigger), the workflow needs a
trigger for `to_ocr_ai` as well as `to_ocr`, or AI-tagged documents wait for
the fallback poll (polling needs nothing extra).

### A model per AI tag

`AI_OCR_TAG_MODELS` adds AI tags that pick a different model on the same
provider, URL and key, so one tag can mean "fast and cheap" and another
"best quality":

```bash
AI_OCR_MODEL=ppocr-vl                                  # plain to_ocr_ai
AI_OCR_TAG_MODELS=to_ocr_ai_fast=ppocr-vl-3b,to_ocr_ai_hq=ppocr-vl-7b
```

- Routed tags behave exactly like `to_ocr_ai`: created at startup, queue the
  document, win over the input tag, re-OCR finished documents, removed when
  done.
- A document with routed tags that name different models is not OCR'd: like
  conflicting [model tags](#choosing-a-model-per-document) it gets the error
  tag and its queue tags removed. Keep one and re-apply it.
- The value is whatever `AI_OCR_MODEL` would take: a LiteLLM alias, an Ollama
  tag, an Azure deployment name. Tag names must differ from every other tag
  setting and from `OCR_TAG_MODELS` tags.
- The startup test page only exercises `AI_OCR_MODEL`. A routed model the
  server doesn't know (404) or that takes no images shows up on the first
  document with that tag: that tag's documents are held (kept queued) for the
  rest of the run while plain `to_ocr_ai`, other routed tags and `to_ocr`
  carry on. Every run retries one of them, and once it has failed for
  `AI_OCR_NOTIFY_AFTER` seconds one note naming the model is posted. Other
  failures (can't connect, bad key) hold every AI document, as below. The log
  line names the model used.
- The result cache is keyed by model, so re-running a document with another
  tag OCRs it again.

### Empty pages and the PaddleOCR fallback

A weak model often fails by answering nothing for a page that has text. With
`AI_OCR_FALLBACK=true` (the default) such a page is retried with PaddleOCR
(the default model) and the result is used instead. The log says
`Page N: the LLM returned no text; retrying it with PaddleOCR` and what
PaddleOCR found.

- Only an **empty** answer triggers it. A page the server *rejects* (bad
  model name, a refusal, cut off by `AI_OCR_MAX_TOKENS`) still fails the
  document, so a wrong setting can't quietly turn every page into PaddleOCR.
- Genuinely blank pages are retried too (cheap, and PaddleOCR confirms they
  are blank).
- PaddleOCR loads on first use, adding a few seconds and its memory. If it
  can't load, the empty page stays empty and the document carries on.
- The reverse (PaddleOCR page to the LLM when it is unsure) is opt-in:
  see [Low-confidence pages](#low-confidence-paddleocr-pages). Without it,
  pages are only ever sent to an AI server for documents you tagged for it.

### A daily page limit

With a paid provider, a mistake such as tagging a whole folder can get
expensive. `AI_OCR_MAX_PAGES_PER_DAY=200` stops at 200 pages a day:

- AI documents then stay queued with their tags, and the first run after
  midnight goes on. A document that was cut off continues at its next page, so
  nothing is paid for twice, and one with more pages than the limit takes
  several days.
- Documents tagged `to_ocr` aren't held. Their
  [low-confidence pages](#low-confidence-paddleocr-pages) count too, and keep
  PaddleOCR's text once the limit is reached.
- The day starts at midnight in the container's time zone (`TZ`). The count is
  kept in `OCR_CACHE_DIR`, so a restart doesn't start it over.
- It counts pages, not money or tokens. A page that fails and is tried again
  counts twice. The blank test page at startup and after an outage doesn't
  count, nor do retries after a dropped connection (`AI_OCR_RETRIES`).
- `/status` shows `pages_today` and `limit_reached`, also without a limit.

A spending limit at the provider is the safer second line.

### Low-confidence PaddleOCR pages

`AI_OCR_LOW_CONFIDENCE` (off by default) is the reverse of the fallback
above: a page of a `to_ocr` document that PaddleOCR reads with an average
confidence below the threshold (typically handwriting or a poor scan) is
sent to the LLM (`AI_OCR_MODEL`), and the LLM's text replaces PaddleOCR's
for that page. Typed pages score about 0.95; `0.8` is a reasonable start.

```bash
AI_OCR_LOW_CONFIDENCE=0.8
```

- **It sends pages of `to_ocr` documents to the LLM server.** Only turn it
  on with a server you'd send those documents to anyway (your own Ollama or
  LiteLLM), never for data you only meant PaddleOCR to see.
- It never fails or holds a `to_ocr` document: if the LLM is down, refuses
  or answers nothing, PaddleOCR's text is kept, and after one LLM error the
  rest of that document stays with PaddleOCR.
- Pages with no text at all aren't sent (there is no confidence to judge).
- The document log says `N low-confidence page(s) sent to the LLM, M
  replaced`, and the run summary counts them.
- Turning it on, or changing the threshold or the AI model, gives
  PaddleOCR documents a new cache key, so cached text from a run without it
  isn't reused.

### What the log shows

Each AI document logs one line when it is done:

```
[DOC:57] AI OCR: 4 page(s) via ppocr-vl-7b (tag to_ocr_ai_hq), scan 43.0s (LLM 41.2s, 10.3s/page), tokens in/out 4,210/980; 1 empty page(s) retried with PaddleOCR (1 had text)
```

`scan` is the whole OCR step (page rendering, the LLM, any fallback); `LLM`
is the time spent waiting on the model. Multi-page documents also get the
usual progress lines (`OCR_PROGRESS_PERCENT`), with the model, tag and tokens
so far added for AI documents. Numbers cover this run only: pages resumed from a checkpoint aren't
included. `tokens in/out not reported` means the backend sent no usage (some
gateways don't). Compare models by tagging the same document with each
routed tag and reading these lines.

Every run ends with a summary (one short line when there was nothing to do):

```
Run summary (63.4s): 5 OCR'd (3 PaddleOCR, 2 AI); 1 from cache, 1 failed, 2 held (AI unreachable)
Run summary: PaddleOCR time 41.0s
Run summary: AI 7 page(s) in 52.3s (7.5s/page), tokens in/out 8,400/2,100, 1 empty page(s) retried with PaddleOCR, 0 LLM error(s)
```

`PaddleOCR time` includes fallback pages. With several users the summary
covers all of them.

### Tips for Ollama and LiteLLM

Suggestions for a self-hosted setup; nothing here is required.

**Ollama**

- `OLLAMA_KEEP_ALIVE=30m` (default `5m`; `-1` = forever) keeps the model in
  memory between runs, so the cold load (about 18s for a 7B model) happens
  once instead of again after every idle period.
- `OLLAMA_MAX_LOADED_MODELS=1` makes models take turns when VRAM is tight and
  the GPU is shared with other tools. The worker's requests then queue behind
  whichever model is loaded; raise `AI_OCR_TIMEOUT` if pages time out.
- Check `ollama ps`: `100% GPU` is what you want. A larger context or a
  second model that spills to CPU is the usual cause of slow pages.

**LiteLLM**

- Give the worker its own [virtual key](https://docs.litellm.ai/docs/proxy/virtual_keys)
  instead of the master key, limited to its model and rate, so a runaway job
  can't starve other tools sharing the GPU:

  ```bash
  curl -X POST http://litellm:4000/key/generate \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" \
    -d '{"key_alias":"paperless-ppocr","models":["ppocr-vl"],"rpm_limit":30,"max_parallel_requests":2}'
  ```

  Put the returned key in `AI_OCR_API_KEY`. `max_budget` and `budget_duration`
  only matter for a paid upstream; a local model costs nothing to LiteLLM.
- Add a fallback model so a down or overloaded primary doesn't hold documents
  (LiteLLM `config.yaml`):

  ```yaml
  router_settings:
    fallbacks: [{"ppocr-vl": ["ppocr-vl-backup"]}]
  ```

  The worker can't tell which model answered, so a fallback changes the
  transcription quietly. Check field names against your LiteLLM version.

### Re-running a document the other way

Every route OCRs the file fresh: cached text is kept per engine, model and
prompt, so neither route reuses the other's result. If the second route
finds no text, the document keeps its current content.

| Done with | To redo with | Do this |
|---|---|---|
| PaddleOCR (`to_ocr`) | The LLM | Add `to_ocr_ai`. Nothing to remove: the AI tag picks up documents already done |
| The LLM (`to_ocr_ai`) | PaddleOCR | Remove the **processed tag** (`paddle_processed`) and add `to_ocr`. Removing only `ocr_done` isn't enough: `to_ocr` skips documents with the processed tag |
| Either | The same route again | Same as above: `to_ocr_ai` alone, or `to_ocr` after removing `paddle_processed`. If the document has `ocr_partial`, remove that too, or only its unreadable pages are read |

With [one done tag](#one-done-tag-instead-of-two) (`PAPERLESS_OUTPUT_TAG` and
`PAPERLESS_PROCESSED_TAG` both `ocr_done`), removing `ocr_done` is the same
thing. With `PAPERLESS_REPROCESS=true`, `to_ocr` alone is enough.

### Failures

- **The page was rejected** (bad request, unreadable image, a refusal, a
  timeout, an answer cut off by `AI_OCR_MAX_TOKENS`, an answer with no text
  at all): the document gets the error tag, like any OCR failure. A missing
  answer is never saved as a blank page; a truly blank page is the model
  answering `[[NO_TEXT]]` (or an empty string).
- **A timeout, a 403 or a server error (5xx)** can be the page's fault or the
  server's. The worker sends a blank test page: if that is answered, the page
  counts as unreadable; if not, the server can't be used (next point). 429,
  503 and 529 always mean the server.
- **The server can't be used** (connection refused, bad key, no credit,
  unknown model, wrong URL, a redirect, a URL that answers but speaks a
  different API than `AI_OCR_PROVIDER`, a text-only model, still
  rate-limited or down after the retries): not the document's fault, so it
  keeps its tags and is **held**. Redirects are not followed: fix
  `AI_OCR_BASE_URL` to the final address (following one would resend your
  API key to the new host). The worker never crashes over this: documents tagged `to_ocr` keep
  processing, and while the LLM is marked down every run first sends one blank
  test page to it and releases the held documents as soon as it answers. The document
  that ran into the problem goes last from then on. Pages already done are
  checkpointed, so a paid API isn't charged twice for them. Fix the setting
  and restart, or wait out the outage.
- **One notice per outage.** Once the LLM has been unreachable for
  `AI_OCR_NOTIFY_AFTER` seconds (default 120), the worker posts a single note
  on a held document (visible in paperless under that document's Notes)
  saying the AI is unreachable, that it is tested again at the start of every
  run, and that you should check the server manually. Paperless has no
  general notification API, so a document note is what the REST API can
  create. No second note until the LLM has recovered and failed again, even
  across container restarts (a marker file in `OCR_CACHE_DIR` remembers it);
  `0` disables it. Needs the token's user to be allowed to add notes.
- **A routed model is unusable** (`AI_OCR_TAG_MODELS` names a model the
  server doesn't have, or one that takes no images): only documents with that
  tag are held, with their own single note. See
  [A model per AI tag](#a-model-per-ai-tag).
- A refusal or a chatty answer that the model doesn't mark as a refusal
  (`I can't read this`) is saved as the transcription: the worker can't tell
  it from text. Spot-check the first documents.

Page text from the model is untrusted input like any OCR text: it only ever
becomes the document's `content`, and the worker gives the model no tools.
A document can still try to talk the model into writing something else
(prompt injection), so don't treat AI-OCR'd text as verified.

The result cache and page checkpoints are keyed by the provider, URL, model,
prompt, `AI_OCR_MAX_DIMENSION`, temperature and `AI_OCR_NUM_CTX`, so changing
any of them re-runs the document instead of reusing text from the old setup.
`AI_OCR_DPI` and `AI_OCR_FALLBACK` are not part of the key: change them and a
document with a cached result or a half-done checkpoint keeps what it has. `PAPERLESS_DRY_RUN=true` still calls the
LLM (and is billed) because it runs the OCR; it only skips the writes.

## Logging

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Python logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `LOG_HEARTBEAT_SECONDS` | `3600` | After this many seconds with no log output, log one `Heartbeat:` line saying what the worker is doing: the document and page in progress, or the next scheduled check and the time left until it. `0` turns it off. Skipped when a scheduled run is less than a minute away. A run that has stalled past `PAPERLESS_HEALTH_STALE_SECONDS` is logged as a warning. In daemon mode the next check is also logged after every run |
| `TZ` | the host's zone in the Quadlet (`Timezone=local`); `UTC` in compose unless `.env` sets `TZ` | Time zone of the log timestamps, e.g. `America/New_York` (the image includes the time zone database). Every timestamp also shows its UTC offset (`2026-12-14 06:57:01,123 -0500`), so lines line up with journald and paperless whatever zone each uses. In the Quadlet, set `Timezone=America/New_York` for a fixed zone; don't also set `Environment=TZ=`, which overrides it. Nothing else depends on the zone: cache ages and timeouts don't |

## Intel GPU / OpenVINO

> [!WARNING]
> **Experimental.** This path is unit-tested and the startup checks were run
> against the real ONNX Runtime and PaddleOCR packages, but no page has been
> OCR'd on an Intel GPU yet. Test one document before moving a backlog over,
> and keep `OCR_ENGINE=paddle` as the fallback.

### How it works

PaddleOCR 3.8 has no OpenVINO engine of its own (passing `openvino` to it,
as releases before this one did, failed every run with
`Invalid engine: openvino`). Instead:

1. The worker asks PaddleOCR for its `onnxruntime` engine, so PaddleOCR
   downloads the official ONNX versions of the same models (`*_onnx`).
2. ONNX Runtime runs them through Intel's OpenVINO execution provider on
   `OCR_OPENVINO_DEVICE` (`GPU` by default), with plain CPU as the fallback
   for any operation OpenVINO can't run.
3. The `:latest-openvino` image supplies the pieces: ONNX Runtime built with
   OpenVINO (`onnxruntime-openvino`) and Intel's GPU compute runtime (OpenCL),
   which Debian doesn't ship, from Intel's releases, pinned by checksum.

It needs an Intel integrated or Arc GPU from Tiger Lake on (Meteor, Arrow,
Lunar and Panther Lake included). The default `:latest` image and
`OCR_ENGINE=paddle` are unchanged; the OpenVINO image is about 300 MB bigger.
`to_ocr_ai` documents never use it: they go to the LLM as before.

### Setup with a Podman Quadlet

1. **Give your user the GPU.** The render device belongs to the `render`
   group on the host:

   ```bash
   ls -l /dev/dri/                       # expect renderD128 owned by group render
   sudo usermod -aG render "$USER"       # then log out and back in (or reboot)
   id -nG | grep -w render               # check
   ```

2. **Edit the `.container` file** (`~/.config/containers/systemd/paperless-paddle-ocr.container`):

   ```ini
   Image=ghcr.io/upmcplanetracker/paperless-paddle-ocr:latest-openvino
   Environment=OCR_ENGINE=openvino
   Environment=OCR_OPENVINO_DEVICE=GPU
   AddDevice=/dev/dri
   GroupAdd=keep-groups
   ```

   `GroupAdd=keep-groups` carries your `render` membership into the rootless
   container. Replace the existing `Image=` and `OCR_ENGINE=` lines rather
   than adding second ones.

3. **Restart and read the startup log:**

   ```bash
   systemctl --user daemon-reload
   systemctl --user restart paperless-paddle-ocr
   journalctl --user -u paperless-paddle-ocr -n 60
   ```

   Expect `OCR_LANG / TIER / ENGN : en / small / openvino (OpenVINO device GPU)`
   and no error. The first start downloads the ONNX models and compiles them
   for the GPU, which can take a minute or two; the compiled models are
   cached in `OCR_CACHE_DIR/openvino`, so later starts are quick. An error
   here stops the worker before it touches any document (see
   [Troubleshooting](#openvino-only-sees-cpu)).

4. **Check what OpenVINO sees:**

   ```bash
   podman exec paperless-paddle-ocr python -c \
     "from onnxruntime.capi import _pybind_state as s; print(s.get_available_openvino_device_ids())"
   # ['CPU', 'GPU']
   ```

5. **OCR one test document** (tag it `to_ocr`) and, while it runs, watch the
   GPU on the host with `sudo intel_gpu_top` (package `intel-gpu-tools`): the
   Render/Compute engines should be busy. Compare the text and the
   `OCR progress ... elapsed` lines with a run on `OCR_ENGINE=paddle`.

### Setup with Docker Compose

```yaml
image: ghcr.io/upmcplanetracker/paperless-paddle-ocr:latest-openvino
environment:
  OCR_ENGINE: "openvino"
  OCR_OPENVINO_DEVICE: "GPU"
devices:
  - /dev/dri:/dev/dri
group_add:
  - "993"   # the host's render group ID: getent group render | cut -d: -f3
```

Docker needs the numeric group ID: the container has no `render` group name.
The same lines are commented out in `docker-compose.yml`.

### Going back

Set `OCR_ENGINE=paddle` (either image works) or switch `Image=` back to
`:latest`, and restart. Cached text and page checkpoints are keyed by the
model, not the engine, so a PDF interrupted on one engine resumes on the
other.

### OpenVINO settings

| Setting | Use |
|---|---|
| `OCR_OPENVINO_DEVICE=GPU` | Integrated or Arc GPU (default). `GPU.1` picks a second GPU |
| `OCR_OPENVINO_DEVICE=CPU` | OpenVINO on the CPU, when the GPU can't be passed through or for comparison |
| `OCR_OPENVINO_DEVICE=AUTO:GPU,CPU` | Let OpenVINO choose, GPU first. Not checked at startup |
| `OCR_ENGINE=onnxruntime` | Plain ONNX Runtime on the CPU, without OpenVINO (same image) |
| `OCR_THREADS` | ONNX Runtime's CPU thread count with these engines |

`OCR_ENABLE_MKLDNN` only applies to `OCR_ENGINE=paddle`. The GPU is shared
with anything else using it (video transcoding, other AI tools), which slows
both but is otherwise fine.

### Languages and model tags

They work exactly as with `paddle`, because every
model the worker can pick has an official ONNX package:

| Setting | Models | ONNX package |
|---|---|---|
| `OCR_LANG` covered by PP-OCRv6 (`en`, `ch`, `japan`, Latin languages) | `PP-OCRv6_<tier>_det/_rec` (all tiers) | yes |
| `OCR_LANG` for other scripts (`ar`, `ru`, `uk`, `bg`, `hi`, `korean`, `th`, `el`, `te`, `ta`) | `PP-OCRv5_server_det` + `<script>_PP-OCRv5_mobile_rec` | yes |
| `OCR_TAG_MODELS` | as above, one engine per tag, all on OpenVINO | yes |
| Rotation, unwarping, text-line orientation | `PP-LCNet_*_ori`, `UVDoc` | yes |
| `OCR_REC_MODEL` set to an older PP-OCRv3/v4 model | — | no: startup stops with PaddleOCR's "does not provide a 'onnx' package" |

Each loaded model is a separate engine held in memory; on an integrated GPU
that memory comes out of system RAM. ONNX and Paddle inference can differ
slightly (scores in the last digits, so text only in rare edge cases).

## Stopping and restarts

`docker stop`, `podman stop`, an image update or a host reboot sends the
worker SIGTERM. It then:

1. finishes the page it is OCR'ing (pages already done are in a checkpoint
   under `OCR_CACHE_DIR/results/`); an [AI OCR](#ai-ocr-vision-llm) page
   still waiting on the LLM is abandoned instead, since one can take
   `AI_OCR_TIMEOUT` or more, and is redone on the next run,
2. removes the processing tag from that document, keeping the input tag (a
   requested stop isn't counted toward `PAPERLESS_MAX_RECOVERIES`),
3. exits with code 0 and the log line `Worker stopped.`

The next run picks the document up again and resumes at the next page
(`Resuming OCR at page 731/1600 from a checkpoint`), so a long PDF isn't
started over. A second SIGTERM/Ctrl-C exits immediately.

A PaddleOCR page still running 60 seconds after the stop request is abandoned
too. Give the container enough time for that:
`stop_grace_period: 2m` in `docker-compose.yml` and `--stop-timeout=120` in
the Quadlet (both set already). If the stop timeout runs out, the worker is
SIGKILLed: the document keeps its processing tag, is [released on the next
poll](#documents-stuck-with-the-processing-tag) and still resumes from its
checkpoint. It counts as an interruption only if no page was finished since
the previous one. If paperless is unreachable while the worker releases the
document, the leftover claim is released on the next start without counting.

## Podman Quadlet (rootless)

[`podman/`](../podman) holds a rootless Quadlet equivalent of
`docker-compose.yml`:

| File | Install as | Purpose |
|---|---|---|
| `paperless-paddle-ocr.container` | `~/.config/containers/systemd/paperless-paddle-ocr.container` | The container: same environment, hardening, health check and stop timeout as compose |
| `paperless-paddle-ocr-cache.volume` | `~/.config/containers/systemd/paperless-paddle-ocr-cache.volume` | Named volume for `OCR_CACHE_DIR` |
| `paperless-paddle-ocr.env.example` | `~/.config/containers/systemd/paperless-paddle-ocr.env` (`chmod 600`) | `PAPERLESS_BASE_URL`, `PAPERLESS_API_TOKEN` (or `PAPERLESS_USERS` + per-user tokens) and other secrets |

```bash
systemctl --user daemon-reload
systemctl --user start paperless-paddle-ocr
journalctl --user -u paperless-paddle-ocr -f
```

- **Network.** Uncomment `Network=paperless.network` (use your paperless
  network's name) so `PAPERLESS_BASE_URL` can use the paperless container
  name and paperless can reach `/trigger`.
- **Bind mount instead of the volume.** The image runs as uid 1000, and
  under rootless Podman a host directory you own appears as root-owned in
  the container. Add `UserNS=keep-id:uid=1000,gid=1000` (or mount with
  `:U`). Otherwise the worker exits at startup with
  `OCR_CACHE_DIR ... is not writable`.
- **Health port.** `HealthCmd` uses port 8080; change it together with
  `PAPERLESS_HEALTH_PORT`.
- **Intel GPU.** The commented `AddDevice=/dev/dri` / `GroupAdd=keep-groups`
  block and the `:latest-openvino` image line enable
  [OpenVINO on the GPU](#setup-with-a-podman-quadlet).

## Health check

`GET /health` on `PAPERLESS_HEALTH_PORT` returns:

- `200 OK` while the worker is idle between polls, or busy and making
  progress
- `503 STALE: no progress for Ns (threshold Ms)` when a run has made no
  progress for longer than `PAPERLESS_HEALTH_STALE_SECONDS`

"Progress" is any OCR'd page or finished paperless API step, so a slow
1,000-page PDF stays healthy as long as pages keep completing. A single
page or API call that blocks past the threshold marks the container
unhealthy. Pair it with a restart-on-unhealthy policy (for example Podman
Quadlet `HealthOnFailure=kill` plus `Restart=always`, commented out in
[`podman/`](../podman)) if you want a hung worker restarted automatically;
the document it was on resumes from its checkpoint. Keep the threshold well above your
slowest single page and above `PAPERLESS_HTTP_TIMEOUT`, or a restart can
interrupt a long OCR run that was still progressing.

## Status endpoint

`GET /status` on `PAPERLESS_HEALTH_PORT` returns JSON for a dashboard:

```json
{
  "state": "running",
  "healthy": true,
  "next_run": null,
  "current": {"document": 868, "user": "default", "engine": "paddle", "pages_done": 731, "pages_total": 1600, "started": "2026-12-14T06:02:11-05:00"},
  "last_run": {"started": "...", "finished": "2026-12-14T05:01:40-05:00", "seconds": 98.2, "ok": true,
               "found": 4, "ocrd": 3, "paddle": 2, "ai": 1, "from_cache": 0, "failed": 1, "held": 0, "retry": 0, "partial": 0, "low_confidence": 1,
               "already_done": 1, "already_done_ids": [412], "view_only": 0, "view_only_ids": [],
               "ai_pages": 3, "ai_tokens_in": 4210, "ai_tokens_out": 980, "llm_errors": 0},
  "ai": {"enabled": true, "backend_down": false, "models_down": [],
         "pages_today": 37, "max_pages_per_day": 200, "limit_reached": false},
  "low_confidence": {"below": 0.8, "count": 1,
                     "documents": [{"document": 861, "confidence": 0.58, "page": 2, "at": "2026-12-14T05:01:02-05:00"}]},
  "runs": 12, "started": "2026-12-14T00:00:05-05:00", "health_detail": "busy, last progress 4s ago"
}
```

`state` is `starting`, `running`, `idle` or `stopping`; `current` is the
document being OCR'd (`null` between documents); times carry their UTC
offset. `retry` counts documents an error left queued (a failed download or
update); `ocrd` can include them, since the OCR itself succeeded.
`already_done` counts finished documents that still have the input tag and
are skipped because of the processed tag; `view_only` those that no
configured user's token may change. Neither gets done until you act, so they
are worth a widget. Their `_ids` list the first 20. The `low_confidence`
section lists the 20 worst [poorly read documents](#poorly-read-documents)
with their worst page; its count is complete. The endpoint holds counts and document IDs only (no titles, text or keys) and
needs no token. Like `/health`, it doesn't need a host port: reach it over the
container network.

A [Homepage](https://gethomepage.dev) `customapi` widget:

```yaml
- Paperless OCR:
    icon: paperless-ngx.svg
    widget:
      type: customapi
      url: http://paperless-paddle-ocr:8080/status
      refreshInterval: 30000
      mappings:
        - field: state
          label: State
        - field: {current: pages_done}
          label: Page
        - field: {last_run: ocrd}
          label: Last run OCR'd
        - field: {last_run: failed}
          label: Failed
        - field: {last_run: already_done}
          label: Ignored (already done)
        - field: {low_confidence: count}
          label: Poorly read
        - field: {ai: pages_today}
          label: AI pages today
```

## Notifications

The worker doesn't send notifications itself. paperless-ngx has no API for
outside apps to post into its notification pop-ups. The one exception is the
[AI outage note](#failures): a single note on a held document, because a
document note is the only user-visible message the API can create. Options:

- **A paperless-ngx Workflow (no extra software).** When the worker writes
  its result back, paperless fires its *Document Updated* trigger. Add a
  Workflow with that trigger, filter it on your output tag (e.g. `ocr_done`)
  or error tag (e.g. `ocr_failed`), and give it an **Email** or **Webhook**
  action. You get one notification per document. The trigger also fires on
  any later edit to a document that still has that tag, so expect the odd
  extra message.
- **An external notification service.** Point the Workflow's Webhook action
  at [ntfy](https://ntfy.sh), [Gotify](https://gotify.net),
  [Apprise](https://github.com/caronc/apprise) or Home Assistant for push
  notifications.
- **Your container monitoring.** Failures are logged as `ERROR` lines with
  the document ID (`[DOC:123] OCR failed: ...`), `/health` returns 503
  when a run stalls, and [`/status`](#status-endpoint) has the last run's
  failed and held counts for a dashboard.

## Hardening the container

The worker needs no Linux capabilities and only writes to `OCR_CACHE_DIR`
and `/tmp`. For Podman Quadlet (the first two are already in
[`podman/paperless-paddle-ocr.container`](../podman/paperless-paddle-ocr.container)),
the `[Container]` settings are:

```ini
DropCapability=ALL
NoNewPrivileges=true
ReadOnly=true
Tmpfs=/tmp
```

For Docker Compose the equivalents are `cap_drop: [ALL]`,
`security_opt: ["no-new-privileges:true"]`, `read_only: true` and
`tmpfs: [/tmp]` (the first two are already in `docker-compose.yml`). Check
the logs after the first start with `ReadOnly`: if a library tries to write
under the home directory, add `Tmpfs=/home/appuser` as well.

Don't publish `PAPERLESS_HEALTH_PORT` on the host. The healthcheck runs
inside the container, and paperless reaches `/trigger` over the shared
container network.

## Known limitations

### One worker per paperless instance

Run exactly one worker against a paperless instance (it can serve several
users: see [Multiple users](#multiple-users)). Running more is **not
supported**:

- Each worker processes one document at a time, so at the start of every
  poll it treats any document still carrying `PAPERLESS_PROCESSING_TAG` as
  left behind by a crash and releases it. With two workers, that includes
  documents the *other* worker is OCR'ing right now: both then OCR the same
  document, both write its content, and its count toward
  `PAPERLESS_MAX_RECOVERIES` goes up, so a healthy document can end up with
  the error tag.
- A lock file in `OCR_CACHE_DIR` stops a second worker that shares the cache
  volume, but not one with its own volume or on another host.

Workers for *different* paperless instances each need their own
`OCR_CACHE_DIR` volume: cached text and crash counts are stored by document
ID, which both instances use. A worker refuses to start on a cache that
another one is using.

Setting `PAPERLESS_RECOVER_STALE_CLAIMS=false` on every worker stops the
first problem, but then nothing releases a document left claimed by a crash;
you have to remove its processing tag yourself. If you need more throughput,
raise `OCR_THREADS` or `OCR_TIER=tiny` on the one worker instead.

### Tag edits made at the moment the worker writes

By default (`PAPERLESS_ATOMIC_TAGS=true`) the worker changes tags with
paperless' `bulk_edit` `modify_tags`, which adds and removes only the
worker's own tags on the server, so a tag edit you make at any moment is
kept. The content goes in a separate `PATCH` just before (if the tag step
then fails, the document stays queued and the retry rewrites the same
cached text).

paperless 3.5 and later only *queue* a `bulk_edit` and make the change
whenever their task queue gets to it, which can be minutes later during an
import. The worker can't build on that, so it recognises these versions and
changes tags the other way.

With those versions, with `PAPERLESS_ATOMIC_TAGS=false`, or when paperless has
no `bulk_edit` endpoint, the worker sets tags the old way: it reads the current list,
changes its own tags and writes the whole list back. An edit made in
paperless *between that read and the write* is then lost. That window is
normally a few milliseconds, but can be as long as `PAPERLESS_HTTP_TIMEOUT`.
Text and tags are written together in that case.

Separately and by design, the worker *replaces* a document's content with
the OCR text. A content edit made in paperless while the document is being
OCR'd is overwritten when the result is written.

### Images over about 179 megapixels

Image files (as opposed to PDFs) are opened with Pillow, which refuses any
image over 178,956,970 pixels (for example 15,000 × 12,000) as a possible
"decompression bomb". That check happens when the file is opened, before
`OCR_MAX_PAGE_PIXELS` can scale it down, so the worker can't OCR it. The
document fails like any OCR error: the error tag is added and the input tag
removed, and an `ERROR` line explains why:

```
[DOC:42] OCR failed: image is too large to open (Image size (180000000 pixels) exceeds limit of 178956970 pixels); Pillow refuses images over 178,956,970 pixels, so OCR_MAX_PAGE_PIXELS can't scale it down. ...
```

To OCR it, upload a smaller image, or, if paperless kept an archived PDF of
it, leave `PAPERLESS_DOWNLOAD_ORIGINAL=false` so the worker OCRs that PDF
instead. PDF pages aren't affected: they are rendered at a lower DPI to stay
under `OCR_MAX_PAGE_PIXELS`. Images between about 89 and 179 MP open with a
Pillow warning on stderr and are scaled down normally.

## Troubleshooting

### Update fails with an oversized document ("Bad Request" / 400)

Symptom: the worker logs an update failure right after OCR finishes on a
large, image-heavy PDF, something like:

```
[DOC:123] Update failed: 400 Client Error: Bad Request for url: ... | payload=3123456 bytes | response=...
[DOC:123] Payload exceeds Django's default 2.5MB request limit (DATA_UPLOAD_MAX_MEMORY_SIZE). ...
```

paperless-ngx runs on Django, which by default rejects any request body
larger than 2.5 MB (`DATA_UPLOAD_MAX_MEMORY_SIZE`). A long, OCR'd document
can easily produce a `content` field bigger than that, so the PATCH that
writes the extracted text back is rejected — the response body is often a
generic "Bad Request" page rather than a useful error, since paperless-ngx
doesn't run with Django's `DEBUG` on in production.

The worker itself can't raise this limit — it lives on the paperless-ngx
side, and as of the current
[paperless-ngx configuration reference](https://docs.paperless-ngx.com/configuration/)
there is no `PAPERLESS_*` environment variable for it. Some deployments
work around this by overriding `DATA_UPLOAD_MAX_MEMORY_SIZE` at the Django
level — mounting a small settings module that wildcard-imports
`paperless.settings` and overrides the value, then pointing
`DJANGO_SETTINGS_MODULE` at it. See
[paperless-ngx discussion #3228](https://github.com/paperless-ngx/paperless-ngx/discussions/3228)
for this same pattern applied to LDAP config (not `DATA_UPLOAD_MAX_MEMORY_SIZE`
specifically); several users there also hit a `ModuleNotFoundError` until
the settings file was mounted at the exact path Django expected, so treat
this as an unofficial, unverified-for-this-setting workaround rather than
a documented feature — confirm it takes effect on your paperless-ngx
version before relying on it, and check paperless-ngx's docs/release notes
in case a dedicated variable has been added since.

**Option: store what fits.** Set `PAPERLESS_MAX_CONTENT_BYTES=2500000` (and
optionally `PAPERLESS_TRUNCATED_TAG=ocr_truncated`). Text that would be
bigger is cut at a line break and ends with a line saying so; the document
finishes (searchable up to that point) and the full text is written to
`OCR_CACHE_DIR/truncated/<document id>.txt`, which isn't pruned. If you raise
paperless' limit later, remove the truncated tag's documents' processed tag
and re-apply the input tag to store the whole text (the cut-off note at the
end of the content says where the full file is). The full text is saved
before anything is cut; if that write fails, nothing is cut and the update
behaves as below.

The good news: this worker caches the extracted text under
`OCR_CACHE_DIR/results/` before attempting the update, and reuses it on the
next run instead of re-running OCR. Once the limit is raised, the next poll
picks the cached text back up and retries the update immediately rather
than repeating a potentially multi-hour OCR pass. Each retry resets the
cached file's age, so it isn't pruned while the document is still being
retried. The cached file is deleted automatically after a successful update.

### Documents stuck with the processing tag

Symptom: a document carries both the input tag (`to_ocr`) and
`paddle_processing`, but the worker isn't working on it, and it is never
picked up again.

This happens when the worker is killed mid-document — an OOM kill, a crash,
or a stop that outlasted the stop timeout — so it never gets to remove its
temporary processing tag, and every poll skips claimed documents. A normal
stop doesn't leave one behind (see [Stopping and restarts](#stopping-and-restarts)).

With `PAPERLESS_RECOVER_STALE_CLAIMS=true` (the default) the worker fixes
this itself at the start of every poll. It processes one document at a time
and only one worker loop runs per container, so at that moment nothing is in
progress and any such claim is orphaned. It removes the processing tag and
logs a warning such as:

```
[DOC:868] PA DHS CHIP Application: released stale processing claim (recovery 1/3); re-queued
```

The document is then picked up again in the same run and resumes at the
page after the last one checkpointed. If OCR had already finished and only
the final update was interrupted, the cached result under
`OCR_CACHE_DIR/results/` is reused instead of repeating OCR.

Each release is counted per document in `OCR_CACHE_DIR/recoveries.json`.
If the same document is interrupted `PAPERLESS_MAX_RECOVERIES` times without
getting any further (for example, a page that runs the container out of
memory every time), the worker stops retrying it so it can't crash-loop: it
applies `PAPERLESS_ERROR_TAG` and removes the processing and input tags.
Re-apply the input tag to try again with a fresh set of retries.

Two cases don't use up retries:

- **Progress.** The ledger also stores how many pages the document had
  checkpointed at its last release. If the checkpoint has grown since (or the
  full text is now cached), the count starts over and the log says
  `OCR had progressed since the last one`. A 1,600-page PDF that is killed
  by host reboots or image updates every few hours keeps going instead of
  being error-tagged hours in.
- **Claims the worker gave back.** When a stop, an AI outage or a failed
  final update releases a document but paperless can't be reached at that
  moment, the worker notes it in the ledger and the next poll releases that
  claim without counting it (`released a claim the worker had already given
  back`).

The count is cleared whenever a document finishes. If no input tag is configured ("process all"
mode), the processing tag is kept on abandoned documents instead, because
removing it would re-queue them immediately; remove it yourself to retry.

Only run one worker per paperless instance (see
[One worker per paperless instance](#one-worker-per-paperless-instance)): a
second worker's in-progress claims would look orphaned and be released, and
both workers would OCR the same document.

### "isn't one; a reverse proxy or login page in front of paperless?"

paperless records the document as a PDF or image, but the download came back
as something else (usually HTML), so the worker didn't OCR it and left it
queued. Check that `PAPERLESS_BASE_URL` reaches paperless directly, not
through an SSO/forward-auth proxy, and that the token works for downloads:

```bash
curl -sI -H "Authorization: Token <token>" <PAPERLESS_BASE_URL>/api/documents/<id>/download/
```

A PDF served with a generic type such as `application/octet-stream` is fine:
the worker identifies PDFs and images from their content.

### "document list: page N added no new documents but says there are more"

paperless answered a page of the document list that held nothing new while
still pointing to a next page, so following it would have looped forever.
Something between the worker and paperless is ignoring the `page` query
parameter, usually a reverse proxy that drops the query string. The run
fails with nothing claimed and the next run tries again; point
`PAPERLESS_BASE_URL` at paperless directly.

### "OpenVINO only sees CPU"

`OCR_OPENVINO_DEVICE=GPU`, but the GPU isn't visible inside the container.
Check, in order:

1. The host has a render device: `ls -l /dev/dri/renderD*`.
2. Your user is in its group: `id -nG | grep -w render` (log out and back in
   after `usermod`).
3. The `.container` file has both `AddDevice=/dev/dri` and
   `GroupAdd=keep-groups` (Docker: `devices` plus `group_add` with the
   numeric render group ID).
4. Inside the container: `podman exec paperless-paddle-ocr ls -l /dev/dri`.

If the device is there and OpenVINO still lists only `CPU`, the bundled Intel
compute runtime may not support the GPU yet; open an issue with the output of
`lspci -nn | grep -i vga`. `OCR_OPENVINO_DEVICE=CPU` works meanwhile.

### "OCR_ENGINE=openvino needs ONNX Runtime" / "has no OpenVINO provider"

The container runs the regular `:latest` image. Set
`Image=ghcr.io/upmcplanetracker/paperless-paddle-ocr:latest-openvino` (or
`image:` in compose) and restart.

### "does not provide a 'onnx' package" at startup

`OCR_REC_MODEL` (or an `OCR_TAG_MODELS` value) names a model that has no
official ONNX version, such as an older PP-OCRv3/v4 model. Use a PP-OCRv6 or
PP-OCRv5 model (see [Languages and model tags](#languages-and-model-tags)), or
`OCR_ENGINE=paddle`.

### "Run failed: couldn't initialise PaddleOCR"

The OCR models couldn't be loaded, usually because the first-use model
download failed (no internet, DNS, a full disk). The run stops before
claiming anything, so every document stays queued, and the next run tries
again. Model downloads go to `OCR_CACHE_DIR`; check it is a writable volume
with free space.

If it fails the same way on every run, a model download was probably
interrupted (releases before this fix could leave half a model behind).
Stop the worker and delete `paddlex/official_models` in `OCR_CACHE_DIR`; the
next start downloads the models again.

"PaddleOCR stopped working on document N" is the same situation in the middle
of a run (a GPU reset, for example): a small test image failed too, so the
run stops with everything still queued.

### "was redirected ... and nothing was written"

`PAPERLESS_BASE_URL` points at an address that redirects (usually `http://`
to `https://` with a 301 or 302), which drops the text from the update. Set
it to the final address. A 307 or 308 keeps the text and is followed.

### "OCR_CACHE_DIR ... is not writable"

The worker runs as uid 1000. A host directory mounted there must be writable
by that uid in the container; under rootless Podman see
[Podman Quadlet](#podman-quadlet-rootless). A named volume needs nothing extra.

