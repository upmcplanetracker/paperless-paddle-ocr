# Changes from the original repo

**Last compared: 2026-12-30**

| | Original | This fork |
|---|---|---|
| Repo | [silentprior/paperless-paddle-ocr](https://github.com/silentprior/paperless-paddle-ocr) | [upmcplanetracker/paperless-paddle-ocr](https://github.com/upmcplanetracker/paperless-paddle-ocr) |
| Version compared | v1.1.0 ([`4f15924`](https://github.com/silentprior/paperless-paddle-ocr/commit/4f15924eac9344c1607636a1d1724368d9cdaed6), 2026-10-01), its latest `main` | v1.12.2 |
| License | MIT (the name in its copyright line was never filled in) | MIT |

The fork starts at that same v1.1.0 commit, so it contains everything in the original's `main`. This page covers what a user would notice; the full history is in [CHANGELOG.md](../CHANGELOG.md).

Every Monday, [a workflow](../.github/workflows/upstream.yml) opens an issue here if the original has changed since. After comparing, update this page and `COMPARED` in that file.

## At a glance

| | Original | This fork |
|---|---|---|
| **OCR engines** | PaddleOCR | PaddleOCR, plus an optional vision LLM (`to_ocr_ai` tag) |
| **PDF pages that already have text** | OCR'd anyway | Embedded text reused, page by page |
| **Languages** | `OCR_LANG` is passed on, but the PP-OCRv6 model is always used | A model that fits the script; can be chosen per document with a tag |
| **Start of a run** | Polling | Polling or a paperless webhook |
| **Paperless users** | One | One or several |
| **Interrupted document** | Stays tagged as processing and is skipped from then on | Resumes at the page it reached |
| **A page that can't be read** | The document fails | Retried, then marked in the text; the rest is saved |
| **Health check** | Always `OK` while the process runs | Fails if a run stalls; `/status` gives details |
| **Intel GPU** | No (OpenVINO by editing `requirements.txt` and rebuilding) | Separate `:latest-openvino` image, experimental |
| **Image** | Docker Hub, `amd64` + `arm64` | GHCR, **`amd64` only** |
| **PDF library** | PyMuPDF (AGPL-3.0) | PDFium (BSD-3-Clause and Apache-2.0) |
| **Base and dependencies** | Python 3.11, minimum versions | Python 3.13, hashed lockfile |

## Added

- **AI OCR** through Ollama, LiteLLM, OpenAI, OpenRouter, Anthropic, Gemini and others, for handwriting and poor scans. Off by default. When on, page images go to the server you configure. A daily page limit keeps paid providers in check. [Details](CONFIGURATION.md#ai-ocr-vision-llm)
- **Poorly read documents** are listed and can be tagged, so you know which ones to check. [Details](CONFIGURATION.md#poorly-read-documents)
- **Table rows on one line.** The original puts every cell on a line of its own. [Details](CONFIGURATION.md#table-rows)
- **Models per document**: `OCR_TAG_MODELS` for PaddleOCR, `AI_OCR_TAG_MODELS` for the LLM. [Details](CONFIGURATION.md#choosing-a-model-per-document)
- **Webhook trigger**, so tagging a document can start OCR at once. [Details](CONFIGURATION.md#webhook-trigger)
- **Multiple users** with one worker. [Details](CONFIGURATION.md#multiple-users)
- **Oversized text**: `PAPERLESS_MAX_CONTENT_BYTES` can shorten text that exceeds paperless' request limit and keeps the full copy on disk. The original keeps the text cached and retries.
- **Logs and status**: progress with an ETA, a summary per run, a heartbeat, and [`GET /status`](CONFIGURATION.md#status-endpoint).
- **Podman Quadlet** files, next to Docker Compose.

## Fixed or hardened

- Tag edits made in paperless during a run are kept. The original writes back the tag list it read when the run started.
- An empty OCR result no longer erases the document's existing text.
- All pages of a multi-page TIFF are read, not just the first. Grayscale, CMYK, 16-bit and transparent images are converted first, and photos are rotated upright.
- GIF and AVIF images are read too. The original takes a GIF that has no archived PDF out of the queue without OCR.
- Every paperless request has a timeout. In the original only the startup check does.
- Stopping the container finishes the current page and releases the document.
- PaddleOCR runs in its own process, so a hang or crash costs one page, not the worker.
- The Compose file drops all capabilities and doesn't publish the health port.
- Tokens, API keys and logins in URLs are masked in the logs.
- A document title with line breaks or terminal codes can't fake log lines or change the terminal.
- Tests also run against a real paperless-ngx, and images are scanned with Trivy before publishing. The base image is pinned to a digest.

## Switching from the original

Every setting of the original still exists under the same name. These behave differently:

- **Failed documents leave the queue.** The input tag is removed and the error tag added; re-apply the input tag to retry. The original keeps the input tag and tries again on every poll.
- **Born-digital PDFs may not be OCR'd.** If no page needs it, the document gets `ocr_skipped`. Set `PAPERLESS_USE_EMBEDDED_TEXT=false` for the original behaviour.
- **Invalid settings stop the worker at startup**, with a list of what is wrong. In the original, a typo in a true/false setting means `false`.
- **A PDF cut off before its end fails** with the error tag, because PDFium can't open it. The original reads what is left of it, without a warning. A PDF with a broken index is still read, with a warning in the log.
- **Fonts missing from the PDF.** Western text, Chinese, Japanese and Korean are drawn with a substitute font. For other scripts, such as Russian or Greek, and for accented letters outside Western European languages, the page counts as unreadable and the log names the font. PyMuPDF in the original has substitutes for more scripts.
- **Extra tags** can appear: `ocr_skipped` and `ocr_partial`.
- **No `arm64` image.** Use the original on a Raspberry Pi or other ARM machine.

## When the original is the better choice

You need `arm64`, or you want a small, single-file worker that is easy to read: about 740 lines, against several thousand here.
