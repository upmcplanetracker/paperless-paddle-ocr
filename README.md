# paperless-paddle-ocr

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Fork of [silentprior/paperless-paddle-ocr](https://github.com/silentprior/paperless-paddle-ocr)
> with a hashed dependency lockfile, Python 3.13, HTTP timeouts, OCR progress
> logging, a liveness-aware health check, an optional webhook trigger,
> stale-claim recovery, per-document language/model selection, optional AI
> (vision LLM) OCR and multi-user support. Images are published to
> `ghcr.io/upmcplanetracker/paperless-paddle-ocr` (linux/amd64; `:latest`, and `:latest-openvino` for Intel GPUs). See
> **[Changes from the original repo](docs/CHANGES_FROM_ORIGINAL.md)** and [CHANGELOG.md](CHANGELOG.md).

> [!WARNING]
> **AI-assisted code.** The changes in this fork were written heavily with
> [Claude Code](https://claude.com/claude-code). I review and run it myself,
> but treat it accordingly: read the code, test with `PAPERLESS_DRY_RUN=true`
> first, and keep backups of your paperless data.

A small, CPU-friendly sidecar worker that OCRs [paperless-ngx](https://github.com/paperless-ngx/paperless-ngx)
documents with **[PaddleOCR PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR)** and writes the text
back through the paperless REST API with an added link to AI for OCR via VL models for handwritten pages. Use it when Tesseract struggles with a
document, or when you want PaddleOCR's accuracy on scans or non-Latin scripts.

## Features

- **PP-OCRv6**, CPU-friendly, with an optional [`:latest-openvino` image](docs/CONFIGURATION.md#intel-gpu--openvino) that runs it on an Intel iGPU/Arc
- **Tag-driven**: queue documents with an input tag, get output/error tags back
- **Skips OCR it doesn't need**: born-digital PDF pages keep their [embedded text](docs/CONFIGURATION.md#embedded-pdf-text), decided page by page
- **Many languages**, set globally or [per document with a tag](docs/CONFIGURATION.md#choosing-a-model-per-document)
- **Optional AI OCR**: tag a document `to_ocr_ai` and a [vision LLM](docs/CONFIGURATION.md#ai-ocr-vision-llm) (Ollama, OpenRouter, Claude, OpenAI, ...) reads it instead, for handwriting PaddleOCR can't; optionally also for [pages PaddleOCR is unsure of](docs/CONFIGURATION.md#low-confidence-paddleocr-pages)
- **Multiple users**: one worker can [OCR for several paperless users](docs/CONFIGURATION.md#multiple-users), each with their own token and optional LLM key
- **Optional webhook** so a paperless Workflow starts OCR the moment a document is tagged
- **Self-healing**: a stopped or crashed worker resumes a document at the page it reached, and OCR text is cached so a failed update never redoes the OCR
- **No poppler or system OCR binaries**: PDFs are rendered with PyMuPDF
- **Runs as non-root** with a `HEALTHCHECK` that fails if a run stalls, and a [`/status` JSON endpoint](docs/CONFIGURATION.md#status-endpoint) for dashboards like Homepage

## Quickstart

### Docker Compose (recommended)

```bash
git clone https://github.com/upmcplanetracker/paperless-paddle-ocr.git
cd paperless-paddle-ocr
cp .env.example .env
# set PAPERLESS_API_TOKEN in .env (or PAPERLESS_USERS + per-user tokens)
# set PAPERLESS_BASE_URL in docker-compose.yml

docker compose up -d
docker compose logs -f
```

### Podman Quadlet (rootless)

[`podman/`](podman) has a Quadlet equivalent of `docker-compose.yml`. The
install steps are at the top of
[`paperless-paddle-ocr.container`](podman/paperless-paddle-ocr.container);
details in [docs/CONFIGURATION.md](docs/CONFIGURATION.md#podman-quadlet-rootless).

### Plain `docker run`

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

Then tag any document in paperless-ngx with your input tag (default `to_ocr`).
The worker polls hourly, OCRs it, and writes the text into the document's content.

## Configuration

Everything is set with environment variables, checked at startup (a typo is
reported, not silently ignored). The ones you'll most likely touch:

| Variable | Default | What it does |
|---|---|---|
| `PAPERLESS_BASE_URL` | *(required)* | Your paperless-ngx URL |
| `PAPERLESS_API_TOKEN` | *(required)* | Paperless API token ([several users](docs/CONFIGURATION.md#multiple-users): `PAPERLESS_USERS` instead) |
| `PAPERLESS_INPUT_TAG` | *(all docs)* | Only OCR documents with this tag |
| `PAPERLESS_OUTPUT_TAG` | *(none)* | Tag added after a successful OCR |
| `PAPERLESS_ERROR_TAG` | *(none)* | Tag added when OCR fails |
| `PAPERLESS_USE_EMBEDDED_TEXT` | `true` | Reuse embedded PDF text instead of OCR'ing those pages |
| `PAPERLESS_SKIPPED_TAG` | `ocr_skipped` | Tag added when no page needed OCR |
| `OCR_LANG` | `en` | Default language code |
| `OCR_TIER` | `small` | `tiny`, `small` or `medium` (speed vs accuracy) |
| `PAPERLESS_DRY_RUN` | `false` | Log what would change without writing |

On/off settings take `true`/`false`, `yes`/`no`, `on`/`off` or `1`/`0`, in any case.

The full reference is in **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)**:

- [All environment variables](docs/CONFIGURATION.md#paperless-connection)
- [Languages and per-document models](docs/CONFIGURATION.md#languages-and-models)
- [Webhook trigger](docs/CONFIGURATION.md#webhook-trigger) (instant start from a paperless Workflow)
- [Notifications](docs/CONFIGURATION.md#notifications)
- [Stopping and restarts](docs/CONFIGURATION.md#stopping-and-restarts), [health check](docs/CONFIGURATION.md#health-check), [container hardening](docs/CONFIGURATION.md#hardening-the-container) and [troubleshooting](docs/CONFIGURATION.md#troubleshooting)

## How it works

Each run claims documents carrying the input tag, downloads them, renders PDF
pages with PyMuPDF, reuses [embedded text](docs/CONFIGURATION.md#embedded-pdf-text) where it can be trusted, runs PaddleOCR (or, for `to_ocr_ai`, the vision LLM), and
`PATCH`es the text back into the document's `content`. Your PDF files are [never modified](docs/CONFIGURATION.md#where-the-text-is-stored). Tags are updated to mark the document done or failed.
To redo a document with the other engine, see
[Re-running a document the other way](docs/CONFIGURATION.md#re-running-a-document-the-other-way)
(PaddleOCR → AI: add `to_ocr_ai`; AI → PaddleOCR: remove `paddle_processed`, add `to_ocr`).
With the webhook trigger, add a workflow trigger for `to_ocr_ai` too.
Step-by-step detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#run-flow).
How it fits with paperless ingestion, workflows and suggestions: [docs/PIPELINE.md](docs/PIPELINE.md).

## Limitations

- GPU: Intel only, through the `:latest-openvino` image (no CUDA image)
- Text over paperless' 2.5 MB request limit is only stored if you allow truncation ([`PAPERLESS_MAX_CONTENT_BYTES`](docs/CONFIGURATION.md#update-fails-with-an-oversized-document-bad-request--400)) or raise the limit in paperless
- Run **one worker per paperless instance**. More than one isn't supported ([why](docs/CONFIGURATION.md#one-worker-per-paperless-instance))
- Image files over about 179 megapixels can't be opened, so they fail with the error tag ([details](docs/CONFIGURATION.md#images-over-about-179-megapixels))
- `linux/amd64` only: paddlepaddle stopped publishing Linux aarch64 wheels after 3.2.2. I have no arm64 hardware to test with; open an issue if you can help
- Each document is OCR'd with one model, so documents mixing two non-Latin scripts read best in the script the chosen model covers
- Not load-tested against paperless instances with thousands of matching documents per run

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests, dependency lockfile
(`make lock`) and local image builds, and [docs/](docs) for architecture notes.

## License

[MIT](LICENSE), for both the original code (© silentprior and contributors) and my changes.

The Docker images also contain software under other licenses. The one to know about is
[PyMuPDF](https://github.com/pymupdf/PyMuPDF), which renders the PDFs: it is
**AGPL-3.0** (or a paid license from Artifex). The code here stays MIT, but as I
understand it (I'm not a lawyer), anyone who passes on the image, or a program built from this code with PyMuPDF,
has to follow the AGPL for the whole, which includes making the source available.
paperless-ngx (GPL-3.0) is only reached over its HTTP API and isn't included.

## Hobby project

I'm a hobbyist. This isn't meant for sale, and I never intend to make money from this fork. No thanks needed: I'm not doing this for attention.
