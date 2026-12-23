# Security Policy

## Supported versions

Only the latest image (`latest` / most recent version tag on
`ghcr.io/upmcplanetracker/paperless-paddle-ocr`) receives security fixes. There is no long-term support branch
for older versions — please stay on `latest` or a recent tag where possible.

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, use GitHub's private vulnerability reporting:
**Security tab → "Report a vulnerability"** on this repository. If that's
unavailable, email the maintainer listed on the GitHub profile with a
description of the issue, reproduction steps, and impact.

Please include:

- The image tag/version affected
- Whether the issue is in this worker's own code, or in an upstream
  dependency (PaddleOCR, PyMuPDF, the base image, etc.)
- Any relevant logs (with `PAPERLESS_API_TOKEN` and other secrets redacted)

## Scope notes

- This project talks to your paperless-ngx instance over HTTP(S) using the
  token you provide. It sends data nowhere else, with one opt-in exception:
  with AI OCR on (`AI_OCR_PROVIDER` set), the pages of documents tagged for
  it are sent as images to the LLM server you configure, and with
  `AI_OCR_LOW_CONFIDENCE` also low-confidence pages of `to_ocr` documents.
  The paperless token is never sent there.
- `/status` and `/health` need no token and expose only state, counts and
  document IDs. Don't publish `PAPERLESS_HEALTH_PORT` beyond the container
  network.
- The `:latest-openvino` image installs Intel's GPU compute runtime from
  Intel's GitHub releases, verified against pinned SHA-256 checksums.
- `PAPERLESS_API_TOKEN` (or `PAPERLESS_API_TOKEN_<NAME>`), `AI_OCR_API_KEY[_<NAME>]`
  and `PAPERLESS_WEBHOOK_TOKEN` are secrets — pass them via `.env` or the
  Quadlet env file, not committed into `docker-compose.yml`, the `.container`
  file or version control.
- The container runs as a non-root user (`appuser`, uid 1000) by design;
  please report any behavior that requires or silently falls back to root.
- Base image and dependency vulnerabilities are tracked via Dependabot
  (pip lockfile, base image, actions), and the published images are scanned
  with Trivy when built and every week after. If you spot a CVE that isn't yet
  flagged, a report is still welcome.
