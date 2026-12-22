"""Runs PaddleOCR in a child process, so a hang or a crash costs one page, not the worker.

A native call can't be interrupted from Python, and a segfault or the
kernel's out-of-memory killer takes the whole process. In a child, a page
that runs too long is ended by killing the child, and a child that dies is
started again for the next page.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import signal
import subprocess
import sys
import time
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

from worker import configuration
from worker.configuration import Config
from worker.runtime import SHUTDOWN, ShutdownRequested, logger

# Importing PaddleOCR takes seconds; loading models includes downloading them.
START_TIMEOUT = 600.0
BUILD_TIMEOUT = 3600.0
# How long a page may still run after a stop was requested. Must stay under
# the container's stop timeout (120s in compose and the Quadlet).
SHUTDOWN_GRACE = 60.0
_POLL_SECONDS = 0.5
_APP_DIR = Path(__file__).resolve().parent.parent


class OCRProcessError(RuntimeError):
    """PaddleOCR raised an exception (its own message, from the child)."""


class OCRProcessDied(OCRProcessError):  # noqa: N818 - an event, reads better in logs
    """The child ended by itself: a native crash, or out of memory."""


class OCRTimeoutError(OCRProcessError):
    """The child took too long and was killed."""


class OcrProcess:
    """Owns the child: starts it on demand, sends requests, kills it on a timeout.

    Used by the main thread only. ``generation`` changes with every start, so
    an engine can tell that the child it was built in is gone.
    """

    def __init__(self) -> None:
        self.generation = 0
        self.v6_languages: list[str] | None = None
        self._proc: subprocess.Popen | None = None
        self._conn: Connection | None = None

    def ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.stop()
        ours, theirs = Pipe()
        env = dict(os.environ)
        # PaddleX downloads a model to the temp dir and moves it into the
        # cache. From /tmp, on another file system, that move is a file-by-
        # file copy, and a container stopped halfway left an incomplete model
        # that PaddleX trusted from then on. Within one volume it is a rename.
        with contextlib.suppress(OSError):
            configuration.OCR_TMP_DIR.mkdir(mode=0o700, exist_ok=True)
            env["TMPDIR"] = str(configuration.OCR_TMP_DIR)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (env.get("PYTHONPATH"), str(_APP_DIR))))
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "worker.ocr_child", str(theirs.fileno())],
                pass_fds=(theirs.fileno(),),
                env=env,
            )
        finally:
            theirs.close()
        self._conn = ours
        self.generation += 1
        self.v6_languages = self._wait(START_TIMEOUT, "starting PaddleOCR", grace=0)

    def request(self, op: str, key: Any, payload: Any, timeout: float, what: str, grace: float) -> Any:
        """Send one request and return its result; raises OCRProcessError or ShutdownRequested."""
        assert self._conn is not None
        try:
            self._conn.send((op, key, payload))
        except OSError as exc:
            raise self._died(what) from exc
        return self._wait(timeout, what, grace)

    def _wait(self, timeout: float, what: str, grace: float) -> Any:
        assert self._conn is not None
        started = time.monotonic()
        deadline = started + timeout if timeout > 0 else None
        stop_at: float | None = None
        while True:
            try:
                if self._conn.poll(_POLL_SECONDS):
                    status, value = self._conn.recv()
                    break
            except (EOFError, OSError) as exc:
                raise self._died(what) from exc
            now = time.monotonic()
            if SHUTDOWN.is_set():
                stop_at = stop_at if stop_at is not None else now + grace
                if now >= stop_at:
                    logger.info("Stopping: abandoned %s; it is redone on the next run", what)
                    self.stop()
                    raise ShutdownRequested
            if deadline is not None and now >= deadline:
                self.stop()
                raise OCRTimeoutError(f"{what} took longer than {timeout:g}s and was stopped")
        if status == "ok":
            return value
        raise OCRProcessError(value)

    def _died(self, what: str) -> OCRProcessDied:
        code: int | None = None
        if self._proc is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                code = self._proc.wait(5)
        self.stop()
        if code is not None and code < 0:
            reason = f"killed by {signal.Signals(-code).name}"
            if code == -signal.SIGKILL:
                reason += ", probably out of memory"
        else:
            reason = f"exit code {code}"
        return OCRProcessDied(f"the OCR process died while {what} ({reason})")

    def stop(self) -> None:
        """Kill the child, if any. The next request starts a new one."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None


OCR_PROCESS = OcrProcess()


class OcrEngine:
    """Stand-in for ``PaddleOCR(**kwargs)`` whose work happens in the child.

    Built at once, so a bad model name fails here. If the child has been
    replaced since, the engine is rebuilt in the new one before the next page.
    """

    _ids = itertools.count(1)

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self._key = next(self._ids)
        self._generation = -1
        self._build()

    def _build(self) -> None:
        OCR_PROCESS.ensure_started()
        OCR_PROCESS.request("build", self._key, self.kwargs, BUILD_TIMEOUT, "loading the OCR models", grace=0)
        self._generation = OCR_PROCESS.generation

    def predict(self, image: np.ndarray, timeout: float | None = None) -> list[dict[str, list]]:
        """OCR one BGR image within ``timeout`` seconds (default: OCR_PAGE_TIMEOUT; 0 = no limit)."""
        OCR_PROCESS.ensure_started()
        if self._generation != OCR_PROCESS.generation:
            logger.info("Loading the OCR models again in a new OCR process")
            self._build()
        limit = Config.OCR_PAGE_TIMEOUT if timeout is None else timeout
        return OCR_PROCESS.request("predict", self._key, image, limit, "reading a page", SHUTDOWN_GRACE)
