"""Run one benchmark session: one agent, one condition, one task instance.

    python run_session.py --agent claude --condition hypotrek --task loan_default --seed 101

Everything the session produces (prompt, raw transcript, answer, workspace or lab) goes to
``<bench root>/sessions/<session id>/``. Nothing here scores the session; see ``score.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import (
    AGENTS,
    ANSWER_SCHEMA,
    CONDITIONS,
    bench_root,
    build_instance,
    instance_dir,
    load_meta,
    session_dir,
)
from prompts import build_prompt

SETTINGS = {"max_runs": 30, "minutes": 40, "threads": 4}
HARD_TIMEOUT_MIN = 75
CLAUDE_MODEL = os.environ.get("BENCH_CLAUDE_MODEL", "opus")
CODEX_MODEL = os.environ.get("BENCH_CODEX_MODEL", "gpt-6.1-sol")


def _python_in(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def baseline_venv() -> Path:
    return Path(os.environ.get("BENCH_BASELINE_VENV", bench_root() / "envs" / "baseline"))


def hypotrek_python() -> Path:
    env = os.environ.get("BENCH_HYPOTREK_PYTHON")
    return Path(env) if env else _python_in(bench_root() / "envs" / "hypotrek")


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.wait(timeout=20)


def _prepare_lab(lab: Path, home: Path) -> None:
    code = (
        "import json,sys; from hypotrek.lab import Lab; lab = Lab.open(sys.argv[1], actor='harness'); "
        "lab.config['settings'] = {'max_concurrent_runs': 2, 'threads_per_run': 2}; "
        "lab.paths.config.write_text(json.dumps(lab.config, indent=2), encoding='utf-8')"
    )
    env = {**os.environ, "HYPOTREK_HOME": str(home)}
    subprocess.run([str(hypotrek_python()), "-c", code, str(lab)], check=True, env=env)


def _mcp_server(lab: Path, home: Path) -> dict[str, Any]:
    return {
        "command": str(hypotrek_python()),
        "args": ["-m", "hypotrek", "serve", "--lab", str(lab)],
        "env": {"HYPOTREK_HOME": str(home), "PYTHONIOENCODING": "utf-8"},
    }


def claude_command(condition: str, sdir: Path, prompt: str) -> list[str]:
    claude = shutil.which("claude") or "claude"
    cmd = [
        claude,
        "-p",
        prompt,
        "--model",
        CLAUDE_MODEL,
        "--output-format",
        "stream-json",
        "--verbose",
        "--json-schema",
        json.dumps(ANSWER_SCHEMA),
        "--setting-sources",
        "project",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--permission-mode",
        "dontAsk",
    ]
    if condition == "baseline":
        (sdir / "mcp.json").write_text(json.dumps({"mcpServers": {}}), encoding="utf-8")
        cmd += ["--mcp-config", str(sdir / "mcp.json")]
        cmd += ["--tools", "Bash,Read,Write,Edit,Glob,Grep"]
        cmd += ["--allowedTools", "Bash,Read,Write,Edit,Glob,Grep"]
    else:
        cfg = {"mcpServers": {"hypotrek": _mcp_server(sdir / "lab", sdir / "home")}}
        (sdir / "mcp.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        cmd += ["--mcp-config", str(sdir / "mcp.json")]
        cmd += ["--tools", ""]
        cmd += ["--allowedTools", "mcp__hypotrek"]
    return cmd


def codex_command(condition: str, sdir: Path) -> list[str]:
    codex = shutil.which("codex") or "codex"
    cmd = [
        codex,
        "exec",
        "--ignore-user-config",
        "--skip-git-repo-check",
        "--ephemeral",
        "-m",
        CODEX_MODEL,
        "--json",
        "--output-schema",
        str(sdir / "schema.json"),
        "-o",
        str(sdir / "answer_raw.txt"),
        "-C",
        str(sdir / "work"),
        "-c",
        'approval_policy="never"',
        "-c",
        'model_reasoning_effort="medium"',
        "-c",
        'web_search="disabled"',
    ]
    if sys.platform == "win32":
        # Without the elevated Windows sandbox, workspace-write rejects every shell command.
        cmd += ["-c", 'windows.sandbox="elevated"']
    for feature in ("plugins", "apps", "browser_use", "computer_use", "in_app_browser", "memories"):
        cmd += ["--disable", feature]
    if condition == "baseline":
        cmd += ["-s", "workspace-write"]
    else:
        srv = _mcp_server(sdir / "lab", sdir / "home")
        cmd += ["-s", "read-only", "--disable", "shell_tool", "--disable", "unified_exec"]
        cmd += ["-c", f"mcp_servers.hypotrek.command={json.dumps(srv['command'])}"]
        cmd += ["-c", f"mcp_servers.hypotrek.args={json.dumps(srv['args'])}"]
        env = ", ".join(f"{k} = {json.dumps(v)}" for k, v in srv["env"].items())
        cmd += ["-c", f"mcp_servers.hypotrek.env={{ {env} }}"]
        cmd += ["-c", "mcp_servers.hypotrek.tool_timeout_sec=120"]
        cmd += ["-c", "mcp_servers.hypotrek.startup_timeout_sec=60"]
        # Without required=true the first turn can start before the server is up, and its tools
        # are then missing for the whole session.
        cmd += ["-c", "mcp_servers.hypotrek.required=true"]
    cmd.append("-")  # prompt on stdin
    return cmd


def _parse_claude(transcript: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    model = None
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            model = ev.get("model")
        if ev.get("type") == "result":
            result = ev
    usage = result.get("usage") or {}
    answer = result.get("structured_output")
    if answer is None and isinstance(result.get("result"), str):
        with contextlib.suppress(json.JSONDecodeError):
            answer = json.loads(result["result"])
    return {
        "model": model,
        "answer": answer,
        "num_turns": result.get("num_turns"),
        "is_error": result.get("is_error"),
        "result_subtype": result.get("subtype"),
        "tokens": {
            "input": usage.get("input_tokens"),
            "cache_creation": usage.get("cache_creation_input_tokens"),
            "cache_read": usage.get("cache_read_input_tokens"),
            "output": usage.get("output_tokens"),
        },
        "cost_usd_list_price": result.get("total_cost_usd"),
    }


def _parse_codex(transcript: Path, answer_raw: Path) -> dict[str, Any]:
    tokens = {"input": 0, "cached_input": 0, "output": 0, "reasoning_output": 0}
    turns = 0
    errors = []
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "turn.completed":
            turns += 1
            u = ev.get("usage") or {}
            tokens["input"] += u.get("input_tokens", 0)
            tokens["cached_input"] += u.get("cached_input_tokens", 0)
            tokens["output"] += u.get("output_tokens", 0)
            tokens["reasoning_output"] += u.get("reasoning_output_tokens", 0)
        if ev.get("type") in ("error", "turn.failed"):
            errors.append(str(ev)[:500])
    answer = None
    if answer_raw.exists():
        with contextlib.suppress(json.JSONDecodeError):
            answer = json.loads(answer_raw.read_text(encoding="utf-8"))
    return {"model": CODEX_MODEL, "answer": answer, "turns": turns, "tokens": tokens, "errors": errors[-5:]}


def _versions(agent: str) -> dict[str, str | None]:
    """The agent CLI's version, the installed HypoTrek version and the repository commit."""

    def out(cmd: list[str], cwd: Path | None = None) -> str | None:
        exe = shutil.which(cmd[0])
        if exe is None:
            return None
        try:
            r = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=60, cwd=cwd)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout.strip() or None

    hypotrek = subprocess.run(
        [str(hypotrek_python()), "-c", "import hypotrek; print(hypotrek.__version__)"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "agent_cli": out([agent, "--version"]),
        "hypotrek": hypotrek or None,
        "repository_commit": out(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent),
    }


def run(agent: str, condition: str, task: str, seed: int, session_id: str | None = None) -> dict[str, Any]:
    if not (instance_dir(task, seed) / "secret" / "meta.json").exists():
        build_instance(task, seed)
    meta = load_meta(task, seed)
    sid = session_id or f"{task}-s{seed}-{agent}-{condition}"
    sdir = session_dir(sid)
    if sdir.exists():
        raise SystemExit(f"{sdir} exists; remove it to rerun this session")
    work = sdir / "work"
    work.mkdir(parents=True)
    src = instance_dir(task, seed) / "public" / "train.csv"
    if condition == "baseline":
        (work / "data").mkdir()
        shutil.copyfile(src, work / "data" / "train.csv")
        data_path = "data/train.csv"
    else:
        (sdir / "data").mkdir()
        shutil.copyfile(src, sdir / "data" / "train.csv")
        data_path = str(sdir / "data" / "train.csv")
        _prepare_lab(sdir / "lab", sdir / "home")
    prompt = build_prompt(meta, condition, data_path, SETTINGS)
    (sdir / "prompt.md").write_text(prompt, encoding="utf-8")
    (sdir / "schema.json").write_text(json.dumps(ANSWER_SCHEMA, indent=2), encoding="utf-8")

    env = dict(os.environ)
    env.pop("HYPOTREK_LAB", None)
    env.pop("HYPOTREK_HOME", None)
    if condition == "baseline":
        scripts = _python_in(baseline_venv()).parent
        env["PATH"] = str(scripts) + os.pathsep + env.get("PATH", "")
        env["VIRTUAL_ENV"] = str(baseline_venv())
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[k] = str(SETTINGS["threads"])
    if agent == "claude":
        cmd, stdin = claude_command(condition, sdir, prompt), subprocess.DEVNULL
    else:
        cmd, stdin = codex_command(condition, sdir), subprocess.PIPE

    started = datetime.now(timezone.utc)
    t0 = time.monotonic()
    timed_out = False
    with open(sdir / "transcript.jsonl", "wb") as out, open(sdir / "stderr.log", "wb") as err:
        kwargs: dict[str, Any] = {"cwd": str(work), "env": env, "stdout": out, "stderr": err, "stdin": stdin}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kwargs)
        if stdin == subprocess.PIPE:
            assert proc.stdin is not None
            proc.stdin.write(prompt.encode("utf-8"))
            proc.stdin.close()
        while proc.poll() is None:
            if time.monotonic() - t0 > HARD_TIMEOUT_MIN * 60:
                timed_out = True
                _kill_tree(proc)
                break
            time.sleep(2)
    wall = time.monotonic() - t0
    parsed = (
        _parse_claude(sdir / "transcript.jsonl")
        if agent == "claude"
        else _parse_codex(sdir / "transcript.jsonl", sdir / "answer_raw.txt")
    )
    record = {
        "session_id": sid,
        "agent": agent,
        "condition": condition,
        "task_id": task,
        "seed": seed,
        "started": started.isoformat(timespec="seconds"),
        "wall_seconds": round(wall, 1),
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "settings": SETTINGS,
        "hard_timeout_minutes": HARD_TIMEOUT_MIN,
        "requested_model": CLAUDE_MODEL if agent == "claude" else CODEX_MODEL,
        "versions": _versions(agent),
        **parsed,
    }
    (sdir / "session.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if parsed.get("answer") is not None:
        (sdir / "answer.json").write_text(json.dumps(parsed["answer"], indent=2), encoding="utf-8")
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=AGENTS, required=True)
    ap.add_argument("--condition", choices=CONDITIONS, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--session-id")
    args = ap.parse_args()
    rec = run(args.agent, args.condition, args.task, args.seed, args.session_id)
    print(json.dumps({k: rec[k] for k in ("session_id", "wall_seconds", "exit_code", "timed_out")}))
    print("answer:", "yes" if rec.get("answer") else "no")


if __name__ == "__main__":
    main()
