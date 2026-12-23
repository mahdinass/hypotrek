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


@pytest.mark.parametrize(
    "client,needle",
    [
        ("claude", "claude mcp add"),
        ("codex", "[mcp_servers.hypotrek]"),
        ("gemini", "agy mcp add hypotrek --"),
    ],
)
def test_setup_prints_registration(client: str, needle: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["setup", client]) == 0
    assert needle in capsys.readouterr().out


def test_doctor(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "scikit-learn" in out and "mcp" in out
