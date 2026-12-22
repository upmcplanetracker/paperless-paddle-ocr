"""OCR results cache: atomic, private writes and startup pruning."""

from __future__ import annotations

import os
import stat
import time

from worker import configuration, ocr_cache


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_cached_text_is_written_private_and_whole():
    ocr_cache._save_cached_text(1, "key", "secret text")
    path = ocr_cache._result_cache_path(1, "key")
    assert path.read_text(encoding="utf-8") == "secret text"
    assert _mode(path) == 0o600
    assert [p.name for p in configuration.OCR_RESULTS_CACHE_DIR.iterdir()] == [path.name]


def test_failed_write_leaves_no_partial_file(monkeypatch):
    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    ocr_cache._save_cached_text(2, "key", "text")
    assert list(configuration.OCR_RESULTS_CACHE_DIR.iterdir()) == []
    assert ocr_cache._load_cached_text(2, "key") is None


def test_prune_removes_old_and_partial_files_and_tightens_the_rest():
    cache = configuration.OCR_RESULTS_CACHE_DIR
    now = time.time()
    old = cache / "1-old.txt"
    fresh = cache / "2-fresh.txt"
    partial = cache / "3-x.txt.99.tmp"
    for path in (old, fresh, partial):
        path.write_text("x")
        path.chmod(0o644)
    os.utime(old, (now - 40 * 86400, now - 40 * 86400))

    assert ocr_cache.prune_results_cache(max_age_days=30, now=now) == 2

    assert sorted(p.name for p in cache.iterdir()) == ["2-fresh.txt"]
    assert _mode(fresh) == 0o600
    assert _mode(cache) == 0o700


def test_prune_with_zero_age_keeps_everything_but_partials():
    cache = configuration.OCR_RESULTS_CACHE_DIR
    old = cache / "1-old.txt"
    old.write_text("x")
    os.utime(old, (0, 0))
    (cache / "2.txt.1.tmp").write_text("x")

    assert ocr_cache.prune_results_cache(max_age_days=0) == 1
    assert [p.name for p in cache.iterdir()] == ["1-old.txt"]
