from __future__ import annotations

import subprocess
import sys

import pytest

from hypotrek.cli import main

LAB_ONLY = ("mcp", "pandas", "sklearn", "scipy", "pyarrow", "cryptography", "hypotrek.lab")


def test_doctor(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    assert "numpy" in capsys.readouterr().out


def test_help_offers_only_what_is_for_users(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "preflight" in out and "explain" in out
    assert "serve" not in out and "evidence" not in out and "--lab" not in out


def test_everything_but_the_lab_works_without_the_lab_s_packages() -> None:
    code = f"""
import sys
for name in {LAB_ONLY!r}:
    sys.modules[name] = None  # importing it now raises ImportError
import hypotrek.adviser, hypotrek.brain, hypotrek.causes, hypotrek.experience
import hypotrek.explain, hypotrek.failure_map, hypotrek.inherited
import hypotrek.recorder, hypotrek.takeapart, hypotrek.why
from hypotrek.cli import main
assert main(["doctor"]) == 0
assert main(["preflight"]) == 0
assert main(["status"]) == 2
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "'lab' extra" in done.stderr
