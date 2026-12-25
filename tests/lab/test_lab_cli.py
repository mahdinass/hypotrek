from __future__ import annotations

from pathlib import Path

import pytest

from hypotrek.cli import main


def test_init_status_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lab = str(tmp_path / "lab")
    assert main(["--lab", lab, "init"]) == 0
    assert (tmp_path / "lab" / "lab.json").exists()
    assert (tmp_path / "lab" / ".gitignore").read_text(encoding="utf-8").strip().endswith("*")
    assert main(["--lab", lab, "status"]) == 0
    assert '"datasets": []' in capsys.readouterr().out
    assert main(["verify", "--lab", lab]) == 0


def test_status_without_lab_fails_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--lab", str(tmp_path / "missing"), "status"]) == 2
    assert "hypotrek init" in capsys.readouterr().err
