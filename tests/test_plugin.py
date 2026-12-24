"""The Claude Code plugin: the hook must catch unrecorded training once, and otherwise stay out of the way."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOOP = "import torch\nloss.backward()\noptimizer.step()\n"


def hook(event: dict, **env: str) -> tuple[dict | None, str]:
    done = subprocess.run(
        [sys.executable, str(ROOT / "hooks" / "hook.py")],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        env={**os.environ, **env},
    )
    assert done.returncode == 0
    return (json.loads(done.stdout) if done.stdout else None), done.stderr


@pytest.fixture
def launch(tmp_path: Path):
    session, scratch = uuid.uuid4().hex, tmp_path / "tmp"
    scratch.mkdir()

    def run(command: str, session: str = session, **env: str) -> bool:
        """True when the command was held."""
        event = {
            "hook_event_name": "PreToolUse",
            "session_id": session,
            "cwd": str(tmp_path),
            "tool_name": "Bash",
            "tool_input": {"command": command},
        }
        out, err = hook(event, TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch), **env)
        assert not err
        if out is None:
            return False
        answer = out["hookSpecificOutput"]
        assert (
            answer["permissionDecision"] == "deny"
            and "why.json" in answer["permissionDecisionReason"]
            and "{" not in answer["permissionDecisionReason"].replace('goal={"metric"', "")
        )
        return True

    return run


def test_unrecorded_training_is_held_once_per_session(launch, tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text(LOOP)
    assert launch("python train.py --lr 0.1")
    assert not launch("python train.py --lr 0.1")
    assert launch("python train.py", session="another")


@pytest.mark.parametrize(
    "command",
    [
        "CUDA_VISIBLE_DEVICES=0 python3 -u exp/train.py > log.txt 2>&1 &",
        "cd exp && python train.py",
        "uv run python exp/train.py",
        "python -m exp.train",
        "torchrun --nproc_per_node 2 exp/train.py",
        "nohup python3.12 exp/train.py | tee out.log",
        "mkdir -p out; python exp/train.py",
        "for s in 0 1 2; do python exp/train.py --seed $s; done",
        "for r in old new; do\n  for s in 0 1; do\n    python exp/train.py $r $s\n  done\ndone",
        "if true; then python exp/train.py; fi",
        "cd exp && python train.py --out /home/me/hypotrek-why/out",
    ],
)
def test_the_ways_to_launch_a_script(launch, tmp_path: Path, command: str) -> None:
    (tmp_path / "exp").mkdir()
    (tmp_path / "exp" / "train.py").write_text(LOOP)
    assert launch(command)


@pytest.mark.parametrize(
    "command",
    ["ls", "cat train.py", "python prepare.py", "python train.py --help", "python -c 'print(1)'", "pytest tests",
     "python missing.py", "echo 'python train.py", "git commit -m 'python train.py'", "python recorded.py"],
)  # fmt: skip
def test_everything_else_passes(launch, tmp_path: Path, command: str) -> None:
    (tmp_path / "train.py").write_text(LOOP)
    (tmp_path / "prepare.py").write_text("import torch\nprint(torch.ones(1))\n")
    (tmp_path / "recorded.py").write_text("from hypotrek.recorder import Recorder\n" + LOOP)
    assert not launch(command)


def test_a_training_loop_in_an_imported_module_counts(launch, tmp_path: Path) -> None:
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "__init__.py").write_text("")
    (tmp_path / "lib" / "loop.py").write_text("from .inner import fit\n")
    (tmp_path / "lib" / "inner.py").write_text(LOOP)
    (tmp_path / "main.py").write_text("from lib import loop\nloop.fit()\n")
    assert launch("python main.py")
    (tmp_path / "lib" / "inner.py").write_text("from hypotrek.recorder import Recorder\n" + LOOP)
    assert not launch("python main.py", session="another")


def test_the_hold_can_be_switched_off(launch, tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text(LOOP)
    assert not launch("python train.py", HYPOTREK_HOOK="off")


def test_a_broken_event_never_blocks() -> None:
    out, err = hook({"hook_event_name": "PreToolUse", "tool_input": "?"})
    assert out is None and "skipped" in err


@pytest.mark.skipif(os.name == "nt", reason="sources the file with a POSIX shell")
def test_session_start_makes_the_recorder_importable(tmp_path: Path) -> None:
    env_file = tmp_path / "env.sh"
    hook({"hook_event_name": "SessionStart"}, CLAUDE_ENV_FILE=str(env_file), PYTHONPATH="/some where/else")
    code = "import sys, hypotrek.recorder as r; print(r.__file__); print('/some where/else' in sys.path)"
    # -S leaves out site-packages: the recorder must need nothing but Python and, later, PyTorch.
    done = subprocess.run(
        ["sh", "-c", f'. "{env_file}"; {shlex.quote(sys.executable)} -S -c "{code}"'],
        capture_output=True,
        text=True,
    )
    assert done.stdout.split() == [str(ROOT / "src" / "hypotrek" / "recorder.py"), "True"], done.stderr


def test_manifests_agree() -> None:
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    assert [p["name"] for p in market["plugins"]] == [plugin["name"]] == ["hypotrek"]
    skill = (ROOT / "skills" / "explain-training" / "SKILL.md").read_text()
    assert skill.startswith("---\nname: explain-training\ndescription: ")


def test_a_command_that_adds_the_recorder_passes(launch, tmp_path: Path) -> None:
    """A held command loses its edits, so the very edit that the hook asks for must not be held."""
    (tmp_path / "train.py").write_text(LOOP)
    assert not launch("sed -i '1i from hypotrek.recorder import Recorder' train.py && python train.py")
    assert launch("python train.py")


def test_several_recorded_runs_need_a_plan(launch, tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text("from hypotrek.recorder import Recorder\n" + LOOP)
    assert not launch("python train.py --recipe old")
    assert launch("for s in 0 1; do python train.py --recipe old --seed $s; done")
    assert launch("python train.py old && python train.py new", session="another")


def test_a_plan_beside_the_script_lets_it_pass(launch, tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text(LOOP)
    (tmp_path / "why.json").write_text('{"question": "Why?", "reasons": []}')
    assert not launch("for s in 0 1; do python train.py --seed $s; done")
