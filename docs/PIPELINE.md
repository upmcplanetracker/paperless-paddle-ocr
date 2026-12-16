# Where the worker fits in paperless-ngx

## Ingestion pipeline

```text
file arrives
  -> [Consumption Started workflows]      may assign tags; no document yet
  -> paperless text extraction / OCR      writes `content`, archive PDF
  -> matching: rules + "Auto" classifier  uses PAPERLESS' text
  -> inbox tags, [Document Added workflows], search index
  -> document visible in the API and UI
        |
        |  poll, or webhook POST /trigger
        v
  -> worker claims it (processing tag)
  -> embedded-text check -> PaddleOCR, or vision LLM for to_ocr_ai
  -> worker PATCHes `content` and tags
        |
        v
  -> search re-indexed, suggestion caches cleared
  -> [Document Updated workflows]
```

The worker can't run before paperless finishes: until then there is no document
in the API to work on.

## What uses which text

| Feature | When it runs | Text it sees |
|---|---|---|
| Rule and "Auto" matching at ingest | during consumption | paperless' own |
| Document Added workflows | during consumption | paperless' own |
| Search | on every update | current `content` |
| Document Updated workflows | on every update, including the worker's | current `content` |
| **Suggest** button | when clicked | current `content` |
| Classifier training | periodically | current `content`, documents without inbox tags |

**Matching is not re-run** when the worker replaces `content`. A tag or
correspondent that only the better text would match is not added by itself.
Options:

- click **Suggest** on the document and accept what you want
- use a Document Updated workflow with a content filter
- re-run matching, for example for document 123:
  `podman exec <paperless-container> document_retagger -T -c -t -s --id-range 123 123`
  (leave off `-f`, which overwrites existing assignments)

The created date is also chosen at ingest and is not recalculated.

## Suggestions: classic and AI

| | Classic (machine learning) | AI (LLM, paperless-ngx 3+) |
|---|---|---|
| Setup | built in | `PAPERLESS_AI_ENABLED=true` and a backend |
| Suggests | tags, correspondent, type, storage path, dates | the same, plus a title and new names |
| Based on | your matching rules and what you've filed | the LLM's reading of the document |
| Data leaves paperless | no | yes, to the configured LLM |

- **Suggest after OCR** uses the worker's text. Cached suggestions are cleared
  when the document is saved. Nothing changes until you accept a suggestion.
- Opening a document with an inbox tag requests suggestions automatically
  (a paperless setting). Before the worker finishes, they reflect the old text.
- If your input tag (`to_ocr`) is also your only inbox tag, documents leave the
  inbox when OCR finishes, so the classifier trains on them before you've
  reviewed them. Use a separate inbox tag if you review documents.
- The worker's `to_ocr_ai` is unrelated to paperless' AI: it uses a vision LLM
  to **read the pages**, while paperless' AI suggests **metadata** from
  `content`. Each has its own settings.

## Best practice

1. Assign `to_ocr` at ingest (inbox tag, **Consumption Started** or **Document
   Added** workflow).
2. For an instant start, send the [webhook](CONFIGURATION.md#webhook-trigger)
   from **Document Added** / **Document Updated**, never Consumption Started.
3. Run anything that depends on good text **after** the worker: trigger on
   **Document Updated** with the tag `ocr_done` or `ocr_skipped`.
4. Don't use **Apply AI Suggestions** on Document Added for documents the worker
   will OCR: it reads the old text.
5. Don't **Reprocess** after OCR unless you want the worker's text discarded.

### Optional: apply AI suggestions once, after OCR

Document Updated fires on every later edit too, so use a one-off marker tag:

| Workflow part | Setting |
|---|---|
| At ingest | also assign `needs_ai` |
| Trigger | Document Updated; has any of `ocr_done`, `ocr_skipped`; has all of `needs_ai` |
| Action 1 | Apply AI Suggestions |
| Action 2 | Removal: tag `needs_ai` |

Try it on one document first. `ocr_done` here means your
`PAPERLESS_PROCESSED_TAG` / `PAPERLESS_OUTPUT_TAG` value.

*Paperless behaviour above was checked against paperless-ngx 3.6.1 source and
docs; other versions may differ.*
