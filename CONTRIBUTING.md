# Contributing

Thanks for considering a contribution! This is a small project, so the
process is intentionally lightweight.

## Getting set up

```bash
git clone https://github.com/upmcplanetracker/paperless-paddle-ocr.git
cd paperless-paddle-ocr
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Before opening a PR

```bash
ruff check .          # lint
ruff format --check . # formatting
mypy ocr_worker.py vision_llm.py worker  # type check
pytest                # unit tests
```

CI (`.github/workflows/ci.yml`) runs the same four on every pull request. If
the Dockerfile, a lockfile or the worker changed, it also builds both images
and imports the worker in them, without pushing anything.

## Making changes

- Keep `ocr_worker.py` a single, readable file unless there's a strong
  reason to split it up — this project favors "read the whole worker in
  five minutes" over premature modularization. The one exception is
  `vision_llm.py`, the optional AI OCR client: it knows nothing about
  paperless or `Config`, so it reads and tests on its own.
- New behavior controlled by an environment variable should be documented
  in three places: the `Config` class docstring in `ocr_worker.py`,
  `docs/CONFIGURATION.md`, and the table in `README.md` if it's a
  commonly-used option.
- Add or update unit tests for any new logic in `tests/`. Heavy OCR/PDF
  dependencies are stubbed (see `tests/conftest.py`) — you shouldn't need
  to install `paddlepaddle` to run the test suite.
- If you're changing Docker build behavior, verify `docker build .` and
  `docker compose up` still work end-to-end. Keep `docker-compose.yml` and
  the Quadlet in `podman/` in step (check the unit with
  `QUADLET_UNIT_DIRS=$PWD/podman /usr/libexec/podman/quadlet -dryrun -user`).
- Runtime dependencies live in `requirements.in` (`requirements-openvino.in`
  adds the OpenVINO image's extras); never hand-edit the hashed lockfiles.
  `make lock` regenerates both under Python 3.13 on linux x86_64 (the image's
  platform), keeping every shared package at the same version.
- The OpenVINO image builds with `make build-openvino`
  (`--build-arg VARIANT=openvino`). Bumping Intel's GPU runtime means
  updating the `INTEL_*` build args and their SHA-256 lines in the
  `Dockerfile` together.

## Commit messages / PRs

- Keep PRs focused — one logical change per PR is easier to review and
  revert if needed.
- Reference the issue you're fixing, if any (`Fixes #123`).
- Update `CHANGELOG.md` under an `## [Unreleased]` heading for anything
  user-facing (new env var, behavior change, bug fix).

## Releasing

Images are built only on demand: pushing a version tag, or running the
**Build image** workflow from the Actions tab (*Build image* → *Run
workflow*, optionally entering a version such as `1.2.0`). It builds
`linux/amd64` and pushes `ghcr.io/upmcplanetracker/paperless-paddle-ocr`
tagged `latest`, `sha-<short>` and the version (a tag push also adds
`<major>.<minor>`), plus the same tags with `-openvino` for the OpenVINO image. After merging to `main` and updating `CHANGELOG.md`:

```bash
git tag v1.2.0
git push origin v1.2.0   # starts the image build
```
