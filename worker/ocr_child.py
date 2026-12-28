"""The process that runs PaddleOCR. Started by ocr_process.py, never imported by the worker.

It answers one request at a time over a pipe: build an engine, or OCR an
image with one. It holds no state worth keeping, so the parent may kill it at
any moment. It exits when the pipe closes, which is also how it notices that
the parent died.
"""

from __future__ import annotations

import contextlib
import signal
import sys
import traceback
from multiprocessing.connection import Connection
from typing import Any


def _v6_languages() -> list[str] | None:
    """PaddleOCR's own list of PP-OCRv6 languages; None if a release moved it (it's private)."""
    try:
        from paddleocr._pipelines.ocr import _PPOCRV6_LANGS
    except ImportError:
        return None
    return sorted(_PPOCRV6_LANGS)


def _plain(results: Any) -> list[dict[str, list]]:
    """The fields the worker reads, as plain Python values.

    ``rec_polys`` (four corners for each text) is left out when it isn't as
    expected; the texts are then used without their positions.
    """
    return [
        {
            "rec_texts": [str(t) for t in result.get("rec_texts") or []],
            "rec_scores": [
                float(s) for s in (result.get("rec_scores") if "rec_scores" in result else None) or []
            ],
            "rec_polys": _corners(result),
        }
        for result in results
    ]


def _corners(result: Any) -> list[list[list[float]]]:
    """Each text's corners, clockwise from the top left; [] if any has another shape."""
    polygons = result.get("rec_polys") if "rec_polys" in result else None
    corners = [
        [[float(x), float(y)] for x, y in polygon] for polygon in (polygons if polygons is not None else [])
    ]
    return corners if all(len(polygon) == 4 for polygon in corners) else []


def serve(conn: Connection) -> None:
    """Announce the languages, then answer ("build", key, kwargs) and ("predict", key, image)."""
    from paddleocr import PaddleOCR

    conn.send(("ok", _v6_languages()))
    engines: dict[Any, Any] = {}
    while True:
        op, key, payload = conn.recv()
        try:
            if op == "build":
                engines[key] = PaddleOCR(**payload)
                reply: tuple[str, Any] = ("ok", None)
            else:
                reply = ("ok", _plain(engines[key].predict(payload)))
        except Exception as exc:  # noqa: BLE001 - reported to the parent, which decides
            traceback.print_exc()
            reply = ("error", f"{type(exc).__name__}: {exc}")
        conn.send(reply)


def main() -> None:
    # Ctrl-C reaches the whole process group; the parent decides when to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    conn = Connection(int(sys.argv[1]))
    with contextlib.suppress(EOFError, BrokenPipeError, ConnectionResetError):
        try:
            serve(conn)
        except ImportError as exc:
            conn.send(("error", f"{type(exc).__name__}: {exc}"))


if __name__ == "__main__":
    main()
