# paperless-paddle-ocr

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Fork of [silentprior/paperless-paddle-ocr](https://github.com/silentprior/paperless-paddle-ocr)
> with a hashed dependency lockfile, Python 3.13, HTTP timeouts, OCR progress
> logging, a liveness-aware health check, an optional webhook trigger,
> stale-claim recovery and per-document language/model selection. Images are published to
> `ghcr.io/upmcplanetracker/paperless-paddle-ocr` (linux/amd64). See [CHANGELOG.md](CHANGELOG.md).

A small, CPU-friendly sidecar worker that OCRs [paperless-ngx](https://github.com/paperless-ngx/paperless-ngx)
documents using **[PaddleOCR PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR)** and writes the extracted
text back to paperless via its REST API.

It's useful when paperless-ngx's built-in OCR (Tesseract) struggles with a
document, or when you specifically want PaddleOCR's accuracy on scans,
handwriting-adjacent text, or non-Latin scripts.

## Features

- **PP-OCRv6** — the current PaddleOCR model generation, CPU-friendly, with
  optional OpenVINO acceleration on Intel hardware
- **No poppler / system OCR binaries** — PDF pages are rendered with
  [PyMuPDF](https://pymupdf.readthedocs.io/), a pure-Python wheel
- **Tag-driven workflow** — pick up documents by an input tag, mark them
  done/failed with output/error tags, skip anything already processed
- **Multiple languages** — Chinese, English, Japanese and Latin-script
  languages with PP-OCRv6, plus Arabic, Cyrillic, Devanagari, Korean, Thai,
  Greek and more with PaddleOCR's script models. Set a default language, or
  [pick the model per document with a paperless tag](#multiple-language-support)
- **Instant start with a webhook** (optional) — a paperless-ngx Workflow can
  trigger a run the moment a document is tagged; polling stays as a fallback
- **Self-healing** — documents left half-done by a restart or crash are
  re-queued automatically, and OCR text is saved before each paperless
  update so a failed update retries without redoing the OCR
- **Fully configurable via environment variables** — no code changes needed
  for day-to-day tuning (language, model tier, DPI, engine, thread count...)
- **Daemon or one-shot** run modes, dry-run mode for safe testing
- **Progress logging** for long PDFs: pages done, elapsed and ETA at
  configurable percentage milestones
- **Runs as non-root**, ships a `HEALTHCHECK` that fails if a run stops
  making progress, `linux/amd64` image on GHCR
- **Reproducible builds**: the image installs a hashed lockfile

## Quickstart

### 1. Docker Compose (recommended)

```bash
git clone https://github.com/upmcplanetracker/paperless-paddle-ocr.git
cd paperless-paddle-ocr
cp .env.example .env
# edit .env and set PAPERLESS_API_TOKEN
# edit docker-compose.yml and set PAPERLESS_BASE_URL to your paperless instance

docker compose up -d
docker compose logs -f
```

### 2. Plain `docker run`

```bash
docker run -d \
  --name paperless-paddle-ocr \
  -e PAPERLESS_BASE_URL="http://paperless-ngx:8000" \
  -e PAPERLESS_API_TOKEN="your_token_here" \
  -e PAPERLESS_INPUT_TAG="to_ocr" \
  -e PAPERLESS_OUTPUT_TAG="ocr_done" \
  -v paddle-ocr-cache:/app/.paddle_cache \
  ghcr.io/upmcplanetracker/paperless-paddle-ocr:latest
```

Then in paperless-ngx, tag any document you want OCR'd with your
`PAPERLESS_INPUT_TAG` (default: `to_ocr`). The worker polls on the interval
you configure and writes extracted text back into the document's content.

### 3. Optional: start OCR instantly with a paperless webhook

By default the worker polls every `PAPERLESS_INTERVAL_SECONDS` (1 hour), so
a newly tagged document can wait up to an hour. If you'd rather it start
right away, switch on the webhook trigger and have a paperless-ngx Workflow
call it whenever a document gets your input tag. Polling stays on as a
fallback, so nothing is missed if the worker was down when the webhook
fired.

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
is needed for this, and none is recommended.

The worker refuses to start in webhook mode without a token. If the port
is only reachable from a network you fully trust, you can opt out with
`PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED=true`.

**Paperless side.** In paperless-ngx go to *Workflows → Create*:

1. **Triggers**: add a **Document Updated** trigger with *Has these tag(s)*
   set to your `PAPERLESS_INPUT_TAG` (e.g. `to_ocr`). This fires when you
   tag an existing document. If documents can get the tag during
   consumption (a mail rule or another workflow), add a second **Document
   Added** trigger with the same tag filter. Model tags from
   `OCR_TAG_MODELS` don't need their own trigger: they ride along with the
   input tag.
2. **Actions**: add a **Webhook** action and fill it in like this:

   | Field | Value |
   |---|---|
   | Webhook url | `http://<worker-container-name>:8080/trigger` (e.g. `http://paperless-paddle-ocr:8080/trigger`) |
   | Use parameters for webhook body | Off |
   | Send webhook payload as JSON | Off (either works; the body is ignored) |
   | Webhook body | Leave empty |
   | Webhook params | Leave empty |
   | Webhook headers | `Authorization` = `Bearer <your PAPERLESS_WEBHOOK_TOKEN>` (`X-Webhook-Token` = `<token>` also works) |
   | Include document | **Off**. The worker downloads the file itself, and bodies over 1 MiB are rejected with 413 |

That's all the webhook needs. The worker doesn't read anything from the
payload: a webhook only means "poll now", and the worker then finds the
work using the same tag query as a timed poll. This makes it safe for the
webhook to fire more often than necessary. For example, the worker adding
its own processing tag counts as an update and fires the workflow again.
That extra poll just finds the document already claimed and skips it.
Webhooks that arrive while a run is in progress are merged into one
re-poll after that run finishes.

A webhook-triggered run starts no sooner than
`PAPERLESS_WEBHOOK_COOLDOWN_SECONDS` (default 60) after the previous run
ended. This matters because the worker's own tag edits also fire the
workflow. Without the cooldown, a document whose final update keeps
failing (for example the paperless upload-size limit in
[Troubleshooting](docs/CONFIGURATION.md#troubleshooting)) would have its
processing tag removed, which re-triggers the workflow and starts the
next retry immediately, in an endless loop. Stale-claim recovery is
unaffected: it still runs at the start of every run, timed or webhook,
because runs never overlap.

To test it from the paperless container (or any host on the same network):

```bash
curl -i -X POST -H "Authorization: Bearer <token>" http://<worker-container-name>:8080/trigger
# HTTP/1.0 202 Accepted ... queued
```

The worker logs `Run requested via webhook from <ip>` and starts a run.
Responses:

- `202`: queued.
- `401`: token missing or wrong.
- `404`: `PAPERLESS_TRIGGER_MODE` is not `webhook`.
- `413`: body too large; turn off *Include document*.

If paperless logs that it refused to send the webhook to an internal
address or port, check the webhook URL restrictions in the paperless-ngx
configuration docs.

## Multiple language support

PaddleOCR reads many scripts, but each recognition model reads only some of
them. This section covers how the worker picks a model and the three ways
you can control that choice.

### Detection vs recognition models

PaddleOCR reads a page in two steps, and each step uses its own model:

| Step | Model setting | What it does | Language-specific? |
|---|---|---|---|
| **Detection** (`det`) | `OCR_DET_MODEL` | Finds *where* the text is and draws a box around each line | Mostly no. It only finds text, it doesn't read it |
| **Recognition** (`rec`) | `OCR_REC_MODEL` | Reads the characters inside each box | **Yes.** An English model can't read Arabic and the reverse |

So the **recognition model decides which languages can be read**. The
detection model mostly affects speed and how well lines are found. You
rarely need to set it: the worker picks a sensible detection model for
whatever recognition model is in use.

Model names show which is which. `arabic_PP-OCRv5_mobile_rec` is a
recognition model and `PP-OCRv5_server_det` is a detection model. In
`PP-OCRv6_small_rec`, `small` is the tier, set with `OCR_TIER`.

Page rotation (`OCR_DOC_ORIENTATION`) and page straightening
(`OCR_DOC_UNWARPING`) use separate preprocessing models. They don't depend
on the language.

### Which model reads which language

**PP-OCRv6**, the default, is one recognition model for Chinese (`ch`,
`chinese_cht`), English, Japanese (`japan`) and the Latin-script languages
(`fr`, `de`, `es`, `it`, `pt`, `nl`, `pl`, `tr`, ...). A document mixing any
of these needs no special setup. It comes in three tiers (`OCR_TIER`):
`tiny`, `small` (default) and `medium`.

**Other scripts** use PaddleOCR's PP-OCRv5 model for that script, paired with
`PP-OCRv5_server_det`. `OCR_TIER` doesn't apply to these:

| Script | Language codes | Recognition model | Also reads English? |
|---|---|---|---|
| Arabic | `ar`, `fa`, `ur`, `ug`, `ps`, `ku`, `sd` | `arabic_PP-OCRv5_mobile_rec` | Yes |
| East Slavic | `ru`, `uk`, `be` | `eslav_PP-OCRv5_mobile_rec` | Yes |
| Other Cyrillic | `bg`, `mn`, `rs_cyrillic`, ... | `cyrillic_PP-OCRv5_mobile_rec` | |
| Devanagari | `hi`, `mr`, `ne`, ... | `devanagari_PP-OCRv5_mobile_rec` | |
| Korean | `korean` (or `ko`) | `korean_PP-OCRv5_mobile_rec` | Yes |
| Thai / Greek / Tamil / Telugu | `th` / `el` / `ta` / `te` | `<code>_PP-OCRv5_mobile_rec` | Thai, Greek: yes |

"Also reads English" follows PaddleOCR's own model documentation. Each
document is OCR'd with **one** model. For a document mixing English with
Arabic, Russian, Korean, Thai or Greek, the script model handles both. For
other mixes, pick the model for the script that matters most.

`ja`, `zh` and `ko` are accepted as aliases for PaddleOCR's `japan`, `ch` and
`korean`.

### Three ways to choose the model

| Method | Setting | Applies to | Use it when |
|---|---|---|---|
| 1. Language code | `OCR_LANG` | Every document | Your documents are mostly in one language. This is the normal setting |
| 2. Explicit model | `OCR_REC_MODEL` (+ optional `OCR_DET_MODEL`) | Every document | You want a specific model by name, e.g. a different tier for detection and recognition |
| 3. Per-document tag | `OCR_TAG_MODELS` | Only documents carrying a model tag | Your library mixes languages and you want to choose per document |

Methods 1 and 2 set the **default model**. Method 3 overrides the default for
tagged documents only. Precedence: **model tag > `OCR_REC_MODEL` > `OCR_LANG`**.

#### 1. `OCR_LANG`: by language code

```yaml
OCR_LANG: "ar"     # every document uses the Arabic model
```

The worker turns the code into models: PP-OCRv6 at `OCR_TIER` for the
PP-OCRv6 languages, otherwise the script model from the table above.

#### 2. `OCR_REC_MODEL` / `OCR_DET_MODEL`: by model name

```yaml
OCR_REC_MODEL: "PP-OCRv6_medium_rec"   # most accurate recognition...
OCR_DET_MODEL: "PP-OCRv6_small_det"    # ...with faster detection
```

- `OCR_REC_MODEL` overrides `OCR_LANG`. `OCR_TIER` still sets the default
  detection model.
- `OCR_DET_MODEL` is optional and **only valid together with
  `OCR_REC_MODEL`**. On its own it would make PaddleOCR fall back to its
  default recognition model, so the worker refuses to start. If unset,
  detection is paired automatically: `PP-OCRv6_<OCR_TIER>_det` for a
  PP-OCRv6 recognition model, else `PP-OCRv5_server_det`.

#### 3. `OCR_TAG_MODELS`: per document, with paperless tags

Keep your input tag (`to_ocr`) as the way documents are queued. Add a second
"model tag" to a document to choose its model:

```yaml
PAPERLESS_INPUT_TAG: "to_ocr"
OCR_TAG_MODELS: "ppocr_ar=ar, ppocr_ru=ru, ppocr_hi=devanagari_PP-OCRv5_mobile_rec"
```

| Tags on the document | Model used |
|---|---|
| `to_ocr` | The default model (methods 1/2) |
| `to_ocr` + `ppocr_ar` | `arabic_PP-OCRv5_mobile_rec` + `PP-OCRv5_server_det` |
| `to_ocr` + `ppocr_ru` | `eslav_PP-OCRv5_mobile_rec` + `PP-OCRv5_server_det` |
| `ppocr_ar` alone | Nothing. Only the input tag queues a document |
| `to_ocr` + `ppocr_ar` + `ppocr_ru` | Not OCR'd: conflicting model tags (see below) |

`OCR_TAG_MODELS` is a comma-separated list of `tag=value` pairs. The tag
names are yours to choose. Each value is one of:

| Value form | Example | Meaning |
|---|---|---|
| Language code | `ppocr_ar=ar` | Same as setting `OCR_LANG=ar` for this document |
| Recognition model (ends in `_rec`) | `ppocr_en_hq=PP-OCRv6_medium_rec` | Same as `OCR_REC_MODEL`. Detection is paired automatically |
| `rec:det` pair | `ppocr_hi=devanagari_PP-OCRv5_mobile_rec:PP-OCRv5_server_det` | Same as setting both `OCR_REC_MODEL` and `OCR_DET_MODEL` |

How model tags behave:

- **The input tag is still required.** Model tags only choose the model, so
  the paperless webhook workflow needs only its one trigger on `to_ocr`.
  paperless workflow triggers match exact tag names, so a trigger per
  language would otherwise be needed.
- **Model tags are kept** after OCR, as a record of the document's language.
  Re-applying `to_ocr` later re-OCRs it with the same model.
- **Conflicts.** If a document's model tags pick *different* models, it is
  not OCR'd. The input tag is removed and the error tag (if set) is applied.
  Remove the extra model tag and re-apply `to_ocr`. Two tags that pick the
  same model are fine.
- **Startup.** Missing model tags are created in paperless so they show up
  in the tag picker. Every mapped model is loaded at startup, so a misspelled
  model name stops the worker right away instead of failing documents.
  Loaded models stay in memory, a few hundred MB each.
- Tag names are case-insensitive and can't reuse a tag the worker manages
  itself (input, output, error, processing, processed).

### Checking which model was used

At startup the log shows the default model and every tag mapping:

```
OCR MODELS             : PP-OCRv6_small_det + PP-OCRv6_small_rec
OCR TAG MODEL          : ppocr_ar -> PaddleOCR's PP-OCRv5 model for lang=ar (OCR_TIER not used)
OCR TAG MODEL          : ppocr_hi -> PP-OCRv5_server_det + devanagari_PP-OCRv5_mobile_rec
```

Each document that has a model tag logs which models it got:

```
[DOC:42] Using PP-OCRv5_server_det + arabic_PP-OCRv5_mobile_rec (tag ppocr_ar)
```

## How it works

1. Release stale claims: any document still carrying both
   `PAPERLESS_INPUT_TAG` and `PAPERLESS_PROCESSING_TAG` was left behind by an
   interrupted worker (restart, OOM kill, image update), so the processing
   tag is removed and the document re-queued. After
   `PAPERLESS_MAX_RECOVERIES` interruptions it gets the error tag instead
   (see [Stale claims](docs/CONFIGURATION.md#documents-stuck-with-the-processing-tag))
2. Poll paperless-ngx for documents matching `PAPERLESS_INPUT_TAG` that
  don't have `PAPERLESS_PROCESSING_TAG` and, unless `PAPERLESS_REPROCESS=true`,
  don't have `PAPERLESS_PROCESSED_TAG`
3. Apply `PAPERLESS_PROCESSING_TAG` to claim the document before OCR
4. Download each matching document
5. If it's a PDF, render each page to an image with PyMuPDF; otherwise use
   the image directly
6. Run PaddleOCR over each page/image with the default model, or with the
   model picked by the document's `OCR_TAG_MODELS` tag if it has one
7. `PATCH` the document's `content` field in paperless-ngx with the
  extracted text, remove the processing tag and the input tag, and apply the
  processed/output tag. On OCR failure, remove the processing tag and the input
  tag and apply the error tag, so the document leaves the queue (re-apply the
  input tag to retry). On final-update failure, make a best-effort attempt to
  remove the processing tag; the input tag stays and the cached OCR text is
  reused on the next run.
8. Sleep for `PAPERLESS_INTERVAL_SECONDS` and repeat (daemon mode), or exit
   (oneshot mode). With `PAPERLESS_TRIGGER_MODE=webhook`, a `POST /trigger`
   ends the sleep early (see [webhook trigger](#3-optional-start-ocr-instantly-with-a-paperless-webhook))

## Configuration

All configuration is via environment variables. Every variable is listed
below. [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) has the longer
explanations, and the docstring at the top of [`ocr_worker.py`](ocr_worker.py)
has the same list.

Having trouble with a large document failing to update after OCR? See
[Troubleshooting](docs/CONFIGURATION.md#troubleshooting).

**Paperless connection**

| Variable | Default | Description |
|---|---|---|
| `PAPERLESS_BASE_URL` | *(required)* | URL of your paperless-ngx instance |
| `PAPERLESS_API_TOKEN` | *(required)* | Paperless API token |
| `PAPERLESS_VERIFY_SSL` | `true` | `false` skips TLS certificate checks (self-signed certs) |
| `PAPERLESS_HTTP_TIMEOUT` | `300` | Read timeout in seconds for every paperless API call (connect timeout is fixed at 10s), so a stalled paperless can't hang the worker |
| `PAPERLESS_DOWNLOAD_ORIGINAL` | `false` | OCR the originally uploaded file instead of paperless' archived PDF. With `true`, types paperless only converts to PDF (Office files, e-mails) are skipped as unsupported |

**Tags**

| Variable | Default | Description |
|---|---|---|
| `PAPERLESS_INPUT_TAG` | *(none, all docs)* | Only process documents with this tag. It's removed after processing, so re-apply it to OCR again |
| `PAPERLESS_OUTPUT_TAG` | *(none)* | Tag applied after a successful OCR |
| `PAPERLESS_ERROR_TAG` | *(none)* | Tag applied when OCR fails, after repeated interruptions, or for conflicting model tags. The input tag is removed at the same time, so re-apply it to retry. Removed on a later success |
| `PAPERLESS_PROCESSING_TAG` | `paddle_processing` | Temporary tag that claims a document while it's being OCR'd |
| `PAPERLESS_PROCESSED_TAG` | `paddle_processed` | Marks a document as done, and done documents are skipped (legacy alias: `PAPERLESS_TRACKING_TAG`). Set it to the same tag as `PAPERLESS_OUTPUT_TAG` (e.g. both `ocr_done`) to get one "done" tag instead of two; see [One done tag](docs/CONFIGURATION.md#one-done-tag-instead-of-two) |
| `PAPERLESS_REPROCESS` | `false` | OCR documents again even if they have the processed tag |
| `PAPERLESS_DRY_RUN` | `false` | Log intended changes without writing them |
| `PAPERLESS_RECOVER_STALE_CLAIMS` | `true` | At the start of each run, re-queue documents an interrupted worker left with the processing tag (one worker per paperless only) |
| `PAPERLESS_MAX_RECOVERIES` | `3` | Interruptions per document before giving up with the error tag |

**Running and triggering**

| Variable | Default | Description |
|---|---|---|
| `PAPERLESS_RUN_MODE` | `daemon` | `daemon` (loop forever) or `oneshot` (run once and exit) |
| `PAPERLESS_INTERVAL_SECONDS` | `3600` | Seconds between polls. In webhook mode this is the fallback poll (`0` = webhook only) |
| `PAPERLESS_TRIGGER_MODE` | `poll` | `poll` (timer only) or `webhook` (`POST /trigger` starts a run immediately). See [webhook setup](#3-optional-start-ocr-instantly-with-a-paperless-webhook) |
| `PAPERLESS_WEBHOOK_TOKEN` | *(none)* | Shared secret required on `POST /trigger` (`Authorization: Bearer …` or `X-Webhook-Token`). Required in webhook mode |
| `PAPERLESS_WEBHOOK_ALLOW_UNAUTHENTICATED` | `false` | `true` lets webhook mode run without a token (anyone who can reach the port can start runs) |
| `PAPERLESS_WEBHOOK_COOLDOWN_SECONDS` | `60` | Minimum gap between a run ending and a webhook-triggered run, so the worker's own tag edits can't loop. `0` disables |
| `PAPERLESS_DELAY_SECONDS` | `1` | Seconds to sleep between documents within a run |
| `PAPERLESS_STARTUP_TIMEOUT` | `60` | Seconds to wait for the paperless API at startup |

**Language and model selection.** See [Multiple language support](#multiple-language-support).

| Variable | Default | Description |
|---|---|---|
| `OCR_LANG` | `en` | Default language code (`en`, `fr`, `ch`, `japan`, `ar`, `ru`, `hi`, ...). Picks the default **recognition** model, which decides what can be read |
| `OCR_TIER` | `small` | PP-OCRv6 size: `tiny` (fastest) \| `small` \| `medium` (most accurate). Not used by PP-OCRv5 script models |
| `OCR_REC_MODEL` | *(unset)* | Default **recognition** model by name, e.g. `arabic_PP-OCRv5_mobile_rec`. Overrides `OCR_LANG` |
| `OCR_DET_MODEL` | *(unset)* | Default **detection** model by name (finds where text is). Only valid with `OCR_REC_MODEL`. Paired automatically if unset |
| `OCR_TAG_MODELS` | *(unset)* | Per-document model by tag, e.g. `ppocr_ar=ar, ppocr_ru=ru`. A document tagged `to_ocr` + `ppocr_ar` uses the Arabic model |

**OCR processing**

| Variable | Default | Description |
|---|---|---|
| `OCR_DPI` | `200` | PDF render resolution. Higher is more accurate but slower |
| `OCR_ENGINE` | `paddle` | Backend: `paddle` \| `onnxruntime` \| `openvino` (fastest on Intel CPUs, see [docs](docs/CONFIGURATION.md#enabling-the-openvino-backend)) |
| `OCR_THREADS` | `4` | CPU threads for inference |
| `OCR_ENABLE_MKLDNN` | `false` | oneDNN CPU backend. Off by default because it crashes on some CPU/model combinations |
| `OCR_DOC_ORIENTATION` | `true` | Fix whole-page rotation before OCR. `false` if pages are always upright |
| `OCR_DOC_UNWARPING` | `true` | Straighten warped pages (UVDoc). `false` is faster and can be better for flat scans |
| `OCR_CACHE_DIR` | `/app/.paddle_cache` | Model downloads, plus OCR text saved before each paperless update so a failed update can retry without redoing the OCR. Mount it as a volume |
| `OCR_RESULTS_CACHE_MAX_AGE_DAYS` | `30` | Saved OCR text older than this is deleted at startup. `0` keeps it |
| `OCR_MAX_PAGE_PIXELS` | `50000000` | Largest page handed to PaddleOCR. Bigger PDF pages render at a lower DPI and bigger images are scaled down, so one huge page can't exhaust memory. `0` disables |

**Monitoring**

| Variable | Default | Description |
|---|---|---|
| `OCR_PROGRESS_PERCENT` | `25` | Log pages done, elapsed time and ETA every N% of a multi-page PDF. `0` disables |
| `PAPERLESS_HEALTH_PORT` | `8080` | Port for `/health` (Docker `HEALTHCHECK`) and `/trigger` (webhook) |
| `PAPERLESS_HEALTH_STALE_SECONDS` | `1800` | `/health` returns 503 if a run makes no progress for this long. Idle time between runs is always healthy. `0` disables |
| `LOG_LEVEL` | `INFO` | `DEBUG` adds per-page word counts and confidence |

## Notifications

The worker doesn't send notifications itself. paperless-ngx has no API for
outside apps to post into its notification pop-ups, which come only from
paperless' own consumer. If you want to be told when documents are OCR'd or
fail, use one of these:

- **A paperless-ngx Workflow (no extra software).** When the worker writes
  its result back, paperless fires its *Document Updated* trigger. Add a
  Workflow with that trigger, filter it on your output tag (e.g. `ocr_done`)
  or error tag (e.g. `ocr_failed`), and give it an **Email** or **Webhook**
  action. You get one notification per document, not one per run. The
  trigger also fires on any later edit to a document that still has that
  tag, so expect the odd extra message.
- **An external notification service.** Point the Workflow's Webhook action
  at something like [ntfy](https://ntfy.sh), [Gotify](https://gotify.net),
  [Apprise](https://github.com/caronc/apprise) or Home Assistant to get push
  notifications on your phone.
- **Your container monitoring.** Failures are logged as `ERROR` lines with
  the document ID (`[DOC:123] OCR failed: ...`), and `/health` returns 503
  when a run stalls. Any log watcher or uptime monitor that can see the
  container can alert on those.

## Building the image locally

```bash
docker build -t paperless-paddle-ocr:dev .
```

Published images are built by the manually triggered **Build image**
workflow (Actions tab → *Build image* → *Run workflow*). It pushes
`ghcr.io/upmcplanetracker/paperless-paddle-ocr` tagged `latest`, `sha-<short>`, and an optional version you enter.

## Dependencies

`requirements.in` lists the direct runtime dependencies with loose ranges.
`requirements.txt` is a hashed lockfile generated from it, and is what the
image installs (`pip install --require-hashes`). To change or upgrade
dependencies, edit `requirements.in` and regenerate the lock under Python
3.13 on linux x86_64:

```bash
make lock
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

ruff check .          # lint
ruff format --check . # formatting
mypy ocr_worker.py    # type check
pytest                # unit tests (heavy OCR deps are stubbed, see tests/conftest.py)
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full workflow, and
[`docs/`](docs) for architecture notes.

## Status / limitations

- CPU-only by design; no GPU support is wired up
- Run **one worker per paperless instance**: stale-claim recovery assumes
  any processing tag it finds at the start of a poll is orphaned. Set
  `PAPERLESS_RECOVER_STALE_CLAIMS=false` if you run more than one
- `linux/amd64` only: paddlepaddle stopped publishing Linux aarch64 wheels
  on PyPI after 3.2.2, and this image uses 3.3.x. An arm64 image would need
  its own lockfile pinned to an older paddlepaddle, and I have no arm64
  hardware to test that it OCRs correctly. If you run arm64 and are willing
  to test, open an issue
- Tested against paperless-ngx's documents/tags API; large paperless
  instances with thousands of matching documents per run haven't been
  load-tested
- OCR quality depends heavily on scan quality and the chosen `OCR_TIER`/`OCR_DPI`
- Each document is OCR'd with one model. Documents mixing two non-Latin
  scripts read best in whichever script the chosen model covers. See
  [Multiple language support](#multiple-language-support)


## License

[MIT](LICENSE). This project talks to paperless-ngx over its HTTP API only —
it does not bundle or link against paperless-ngx or PaddleOCR source code, so
their own licenses (GPL-3.0 and Apache-2.0, respectively) are unaffected by
and don't apply to this repository.
