# Architecture

## Overview

`ocr_worker.py` is a single-process, single-file worker:

```
+-----------------+      poll (tagged docs)      +------------------+
| paperless-ngx    | <---------------------------- | ocr_worker.py    |
| (REST API)       | ----------------------------> | (this container) |
+-----------------+   download doc / PATCH content +------------------+
                                                            |
                                                            v
                                                  PyMuPDF renders PDF
                                                  pages -> PIL images
                                                            |
                                                            v
                                                  PaddleOCR PP-OCRv6
                                                  predict() per page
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

## Run flow

1. Release stale claims: any document still carrying both
   `PAPERLESS_INPUT_TAG` and `PAPERLESS_PROCESSING_TAG` was left behind by an
   interrupted worker (restart, OOM kill, image update), so the processing
   tag is removed and the document re-queued. After
   `PAPERLESS_MAX_RECOVERIES` interruptions it gets the error tag instead
   (see [Stale claims](CONFIGURATION.md#documents-stuck-with-the-processing-tag))
2. Poll paperless-ngx for documents matching `PAPERLESS_INPUT_TAG` that
   don't have `PAPERLESS_PROCESSING_TAG` and, unless `PAPERLESS_REPROCESS=true`,
   don't have `PAPERLESS_PROCESSED_TAG`
3. Apply `PAPERLESS_PROCESSING_TAG` to claim the document before OCR
4. Download each matching document
5. If it's a PDF, render each page to an image with PyMuPDF; otherwise use
   the image directly
6. Run PaddleOCR over each page/image with the default model, or with the
   model picked by the document's `OCR_TAG_MODELS` tag if it has one
7. `PATCH` the document's `content` field with the extracted text, remove the
   processing and input tags, and apply the processed/output tag. On OCR
   failure, remove the processing and input tags and apply the error tag, so
   the document leaves the queue (re-apply the input tag to retry). On
   final-update failure, make a best-effort attempt to remove the processing
   tag; the input tag stays and the cached OCR text is reused on the next run
8. Sleep for `PAPERLESS_INTERVAL_SECONDS` and repeat (daemon mode), or exit
   (oneshot mode). With `PAPERLESS_TRIGGER_MODE=webhook`, a `POST /trigger`
   ends the sleep early (see [Webhook trigger](CONFIGURATION.md#webhook-trigger))

## Tag writes

The candidate list is read once per run, but a run can last hours. Every
tag change therefore goes through `update_document()`, which re-reads the
document's current tags (`fetch_document_tags()`), applies only the
worker's own additions/removals, and PATCHes the result. Tags are passed by
name so a 400 caused by a tag recreated in paperless mid-run can be retried
with freshly resolved IDs. `recover_stale_claims()` is the exception: it
PATCHes immediately after its own listing, so there is no long window.

## Images

`to_bgr_array()` turns every PIL image into the 3-channel uint8 BGR array
PaddleX assumes it is given (it passes numpy input through untouched).
PDF pages and image files share `_ocr_pages()`, which handles progress
logging and heartbeats; `OCR_MAX_PAGE_PIXELS` caps the size of each page.

## Why PyMuPDF instead of `pdf2image`/poppler

The original prototype used `pdf2image`, which shells out to `poppler-utils`
(`pdftoppm`). That means an extra system package, an extra subprocess per
page, and an extra failure mode ("poppler not found"/version mismatches).
PyMuPDF is a self-contained Python wheel with no external binary, and lets
pages be rendered and processed one at a time (`iter_pdf_page_images`)
without loading the whole PDF's rendered pages into memory at once.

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

`paddlepaddle`/`paddleocr`/`pymupdf` are large binary dependencies. Unit
tests stub them out (see `tests/conftest.py`) so the suite can validate the
plumbing (tag handling, pagination, dry-run behavior, config parsing)
without installing gigabytes of ML runtime. Anything that needs real OCR
behavior belongs in a manual/integration test against a real paperless-ngx
instance, not the default `pytest` run.

## Extending

- **New OCR languages**: set `OCR_LANG` — PaddleOCR downloads the
  corresponding model on first use into `OCR_CACHE_DIR`. Model choice lives
  in `_resolve_model_kwargs()`: PaddleOCR ignores `lang` whenever a model
  name is passed, so it returns either both model names or `lang` alone
  (PP-OCRv6 languages get tiered v6 models, others PaddleOCR's v5 script
  model; `OCR_REC_MODEL` overrides both). `OCR_TAG_MODELS` values go
  through the same resolver; `select_model_for_doc()` picks one per
  document and `get_ocr_engine()` caches one engine per distinct model
- **New backends**: `OCR_ENGINE` is passed straight through to
  `PaddleOCR(engine=...)`; anything PaddleOCR itself supports should work
- **Multiple paperless instances / configs**: run multiple containers with
  different env vars and (recommended) different `OCR_CACHE_DIR` volumes
