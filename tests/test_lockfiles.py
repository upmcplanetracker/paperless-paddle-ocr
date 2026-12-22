"""requirements-openvino.txt must pin what both images share to the same versions.

Dependabot can bump one lockfile and not the other.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_PIN = re.compile(r"^([A-Za-z0-9._-]+)==([^ \\]+)", re.MULTILINE)


def _pins(name: str) -> dict[str, str]:
    pins = dict(_PIN.findall((ROOT / name).read_text(encoding="utf-8")))
    assert len(pins) > 10, f"couldn't parse {name}"
    return pins


def test_both_lockfiles_pin_the_same_versions():
    base, openvino = _pins("requirements.txt"), _pins("requirements-openvino.txt")
    differ = {n: (v, openvino.get(n)) for n, v in base.items() if openvino.get(n) != v}
    assert not differ, f"run `make lock`: {differ}"
