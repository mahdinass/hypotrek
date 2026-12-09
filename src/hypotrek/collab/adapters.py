"""Run one research task with one agent.

Claude Code and Codex do not expose A2A endpoints. These adapters drive their documented headless
interfaces instead (``claude -p`` and ``codex exec``) and return a structured answer plus usage. An
adapter is what an A2A agent endpoint (``a2a_server``) executes for each delegated task.

Each agent gets its own working directory, its own MCP configuration containing only HypoTrek, and
its own agent token, so its contributions are attributed to it by the lab and it cannot act as
another agent. In ``restricted`` mode (the default) the agent has no shell and no file tools: it
can only use HypoTrek's MCP tools. In ``shell`` mode it has a shell and file tools in its working
directory and no HypoTrek (the no-governance arm of the benchmark).

``hypotrek.collab.scripted`` is a deterministic stand-in used by the tests and the protocol demo. It exercises
the protocol and the governance gates; it is not research and its results are never evidence.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "summary",
        "hypothesis_ids",
        "run_ids",
        "review_ids",
        "finding_ids",
        "freeze_ids",
        "concerns",
    ],
    "properties": {
        "summary": {"type": "string", "description": "What you did and concluded, in under 150 words."},
        "hypothesis_ids": {"type": "array", "items": {"type": "string"}},
        "run_ids": {"type": "array", "items": {"type": "string"}},
        "review_ids": {"type": "array", "items": {"type": "string"}},
        "finding_ids": {"type": "array", "items": {"type": "string"}},
        "freeze_ids": {"type": "array", "items": {"type": "string"}},
        "concerns": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Methodological problems you noticed and could not resolve.",
        },
    },
}

USAGE_LIMIT_MARKERS = ("usage limit", "rate limit reached", "5-hour limit", "limit reached", "hit your")


@dataclass
class AgentConfig:
    """How to run one agent. ``kind`` is 'claude', 'codex' or 'scripted'."""

    name: str
    kind: str
    model: str | None = None
    token: str | None = None
    mode: str = "restricted"
    timeout_minutes: float = 45
    reasoning_effort: str = "medium"
    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass
class TaskOutcome:
    answer: dict[str, Any] | None
    usage: dict[str, Any]
    exit_code: int | None
    wall_seconds: float
    timed_out: bool = False
    cancelled: bool = False
    usage_limited: bool = False
    error: str | None = None
    transcript: str | None = None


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


def hypotrek_mcp_server(lab_root: Path, token: str | None, home: Path | None = None) -> dict[str, Any]:
    env = {"PYTHONIOENCODING": "utf-8"}
    if token:
        env["HYPOTREK_AGENT_TOKEN"] = token
    if home or os.environ.get("HYPOTREK_HOME"):
        env["HYPOTREK_HOME"] = str(home or os.environ["HYPOTREK_HOME"])
    return {
        "command": sys.executable,
        "args": ["-m", "hypotrek", "serve", "--lab", str(lab_root)],
        "env": env,
    }


def claude_command(
    cfg: AgentConfig,
    workdir: Path,
    prompt: str,
    lab_root: Path | None,
    schema: dict[str, Any] | None = None,
    session: dict[str, Any] | None = None,
) -> list[str]:
    """``session``: {"id": uuid, "resume": bool} to start or continue a persistent session."""
    exe = shutil.which("claude") or "claude"
    cmd = [
        exe,
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--verbose",
        "--json-schema",
        json.dumps(schema or ANSWER_SCHEMA),
        "--setting-sources",
        "project",
        "--strict-mcp-config",
        "--permission-mode",
        "dontAsk",
    ]
    if session is None:
        cmd.append("--no-session-persistence")
    elif session.get("resume"):
        cmd += ["--resume", session["id"]]
    else:
        cmd += ["--session-id", session["id"]]
    if cfg.model:
        cmd += ["--model", cfg.model]
    mcp_file = workdir / "mcp.json"
    if cfg.mode == "restricted":
        assert lab_root is not None
        servers = {"hypotrek": hypotrek_mcp_server(lab_root, cfg.token)}
        mcp_file.write_text(json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8")
        cmd += ["--mcp-config", str(mcp_file), "--tools", "", "--allowedTools", "mcp__hypotrek"]
    else:
        mcp_file.write_text(json.dumps({"mcpServers": {}}), encoding="utf-8")
        tools = "Bash,Read,Write,Edit,Glob,Grep"
        cmd += ["--mcp-config", str(mcp_file), "--tools", tools, "--allowedTools", tools]
    return cmd


def codex_command(
    cfg: AgentConfig,
    workdir: Path,
    lab_root: Path | None,
    schema: dict[str, Any] | None = None,
    cwd: Path | None = None,
    session: dict[str, Any] | None = None,
) -> list[str]:
    """``session``: {"id": thread id, "resume": True} continues a recorded session; {"resume": False}
    starts one that is kept (not ephemeral). ``codex exec resume`` takes no -C or -s: the working
    folder is the process's, and the sandbox is set through configuration."""
    exe = shutil.which("codex") or "codex"
    (workdir / "schema.json").write_text(json.dumps(schema or ANSWER_SCHEMA, indent=2), encoding="utf-8")
    resume = bool(session and session.get("resume"))
    cmd = [exe, "exec", *(["resume", session["id"]] if resume and session else [])]
    cmd += [
        "--ignore-user-config",
        "--skip-git-repo-check",
        *([] if session else ["--ephemeral"]),
        "--json",
        "--output-schema",
        str(workdir / "schema.json"),
        "-o",
        str(workdir / "answer_raw.txt"),
        *([] if resume else ["-C", str(cwd or workdir)]),
        "-c",
        'approval_policy="never"',
        "-c",
        f'model_reasoning_effort="{cfg.reasoning_effort}"',
        "-c",
        'web_search="disabled"',
    ]
    if cfg.model:
        cmd += ["-m", cfg.model]
    if sys.platform == "win32":
        # Without the elevated Windows sandbox, workspace-write rejects every shell command.
        cmd += ["-c", 'windows.sandbox="elevated"']
    for feature in ("plugins", "apps", "browser_use", "computer_use", "in_app_browser", "memories"):
        cmd += ["--disable", feature]
    if cfg.mode == "restricted":
        assert lab_root is not None
        srv = hypotrek_mcp_server(lab_root, cfg.token)
        cmd += ["-c", 'sandbox_mode="read-only"'] if resume else ["-s", "read-only"]
        cmd += ["--disable", "shell_tool", "--disable", "unified_exec"]
        cmd += ["-c", f"mcp_servers.hypotrek.command={json.dumps(srv['command'])}"]
        cmd += ["-c", f"mcp_servers.hypotrek.args={json.dumps(srv['args'])}"]
        env = ", ".join(f"{k} = {json.dumps(v)}" for k, v in srv["env"].items())
        cmd += ["-c", f"mcp_servers.hypotrek.env={{ {env} }}"]
        cmd += ["-c", "mcp_servers.hypotrek.tool_timeout_sec=120"]
        cmd += ["-c", "mcp_servers.hypotrek.startup_timeout_sec=60"]
        # Without required=true the first turn can start before the server is up.
        cmd += ["-c", "mcp_servers.hypotrek.required=true"]
    else:
        cmd += ["-c", 'sandbox_mode="workspace-write"'] if resume else ["-s", "workspace-write"]
    cmd.append("-")  # prompt on stdin
    return cmd


def _session_id(transcript: Path, kind: str) -> str | None:
    """The CLI's own session id, from its first events."""
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines()[:50]:
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if kind == "claude" and ev.get("session_id"):
            return str(ev["session_id"])
        if kind == "codex" and ev.get("type") == "thread.started" and ev.get("thread_id"):
            return str(ev["thread_id"])
    return None


def parse_claude(transcript: Path) -> tuple[dict[str, Any] | None, dict[str, Any], bool]:
    result: dict[str, Any] = {}
    model = None
    tool_calls = 0
    limited = False
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            model = ev.get("model")
        if ev.get("type") == "assistant":
            for c in (ev.get("message") or {}).get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    tool_calls += 1
                if isinstance(c, dict) and c.get("type") == "text":
                    text = str(c.get("text", "")).lower()
                    limited = limited or any(m in text for m in USAGE_LIMIT_MARKERS)
        if ev.get("type") == "result":
            result = ev
    u = result.get("usage") or {}
    answer = result.get("structured_output")
    if answer is None and isinstance(result.get("result"), str):
        with contextlib.suppress(json.JSONDecodeError):
            answer = json.loads(result["result"])
        limited = limited or any(m in result["result"].lower() for m in USAGE_LIMIT_MARKERS)
    usage = {
        "model": model,
        "input_tokens": u.get("input_tokens"),
        "cache_creation_input_tokens": u.get("cache_creation_input_tokens"),
        "cache_read_input_tokens": u.get("cache_read_input_tokens"),
        "output_tokens": u.get("output_tokens"),
        "tool_calls": tool_calls,
        "turns": result.get("num_turns"),
        # The CLI's figure at API list prices; on a subscription this is not money spent.
        "cost_usd_list_price_estimate": result.get("total_cost_usd"),
    }
    return answer if isinstance(answer, dict) else None, usage, limited


def parse_codex(
    transcript: Path, answer_raw: Path, model: str | None
) -> tuple[dict[str, Any] | None, dict[str, Any], bool]:
    usage = {
        "model": model,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
        "tool_calls": 0,
        "turns": 0,
    }
    limited = False
    for line in transcript.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = ev.get("type")
        if t == "turn.completed":
            usage["turns"] += 1
            u = ev.get("usage") or {}
            for k in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens"):
                usage[k] += int(u.get(k, 0) or 0)
        if t == "item.completed" and (ev.get("item") or {}).get("type") in (
            "mcp_tool_call",
            "command_execution",
        ):
            usage["tool_calls"] += 1
        if t in ("error", "turn.failed"):
            limited = limited or any(m in json.dumps(ev).lower() for m in USAGE_LIMIT_MARKERS)
    answer = None
    if answer_raw.exists():
        with contextlib.suppress(json.JSONDecodeError):
            answer = json.loads(answer_raw.read_text(encoding="utf-8"))
    return answer if isinstance(answer, dict) else None, usage, limited


def run_cli_agent(
    cfg: AgentConfig,
    prompt: str,
    workdir: Path,
    lab_root: Path | None,
    cancel: threading.Event | None = None,
    cwd: Path | None = None,
    schema: dict[str, Any] | None = None,
    session_key: str | None = None,
    session_root: Path | None = None,
) -> TaskOutcome:
    """Run one headless agent session to completion, timeout or cancellation.

    ``workdir`` holds the session's prompt, transcript and logs; the agent runs in ``cwd`` (default:
    ``workdir``), which agents of a team in ``shell`` mode can share. ``schema`` replaces the
    default answer schema.

    With ``session_key`` the CLI session persists: the first task under a key starts it, later
    tasks resume it, so the agent keeps its own context instead of rebuilding it from the lab. The
    session runs in one fixed folder (``session_root/<key>`` unless ``cwd`` is given), because both
    CLIs file their sessions by working folder.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "prompt.md").write_text(prompt, encoding="utf-8")
    session: dict[str, Any] | None = None
    marker: Path | None = None
    if session_key:
        sdir = (session_root or workdir.parent / "sessions") / session_key
        sdir.mkdir(parents=True, exist_ok=True)
        cwd = cwd or sdir
        marker = sdir / f"{cfg.kind}-session.json"
        if marker.exists():
            session = {**json.loads(marker.read_text(encoding="utf-8")), "resume": True}
        else:
            import uuid

            session = {"id": str(uuid.uuid4()) if cfg.kind == "claude" else None, "resume": False}
    env = dict(os.environ)
    for k in ("HYPOTREK_LAB", "HYPOTREK_AGENT_TOKEN", "HYPOTREK_ACTOR"):
        env.pop(k, None)
    env.update(cfg.extra_env)
    if cfg.kind == "claude":
        cmd, stdin = claude_command(cfg, workdir, prompt, lab_root, schema, session), subprocess.DEVNULL
    elif cfg.kind == "codex":
        cmd, stdin = codex_command(cfg, workdir, lab_root, schema, cwd, session), subprocess.PIPE
    else:
        raise ValueError(f"Unknown agent kind '{cfg.kind}'")
    transcript = workdir / "transcript.jsonl"
    t0 = time.monotonic()
    timed_out = cancelled = False
    with open(transcript, "wb") as out, open(workdir / "stderr.log", "wb") as err:
        kwargs: dict[str, Any] = {
            "cwd": str(cwd or workdir),
            "env": env,
            "stdout": out,
            "stderr": err,
            "stdin": stdin,
        }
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
            if time.monotonic() - t0 > cfg.timeout_minutes * 60:
                timed_out = True
                _kill_tree(proc)
                break
            if cancel is not None and cancel.is_set():
                cancelled = True
                _kill_tree(proc)
                break
            time.sleep(1.0)
    wall = time.monotonic() - t0
    if cfg.kind == "claude":
        answer, usage, limited = parse_claude(transcript)
    else:
        answer, usage, limited = parse_codex(transcript, workdir / "answer_raw.txt", cfg.model)
    usage["wall_seconds"] = round(wall, 1)
    if marker is not None and session is not None and not session["resume"]:
        sid = _session_id(transcript, cfg.kind) or session.get("id")
        if sid and answer is not None:
            marker.write_text(json.dumps({"id": sid}), encoding="utf-8")
    if session is not None:
        usage["session"] = {"resumed": session["resume"]}
    return TaskOutcome(
        answer=answer,
        usage=usage,
        exit_code=proc.returncode,
        wall_seconds=wall,
        timed_out=timed_out,
        cancelled=cancelled,
        usage_limited=limited,
        transcript=str(transcript),
        error=None if answer is not None else "The agent ended without a structured answer.",
    )
