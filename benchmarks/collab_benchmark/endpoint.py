"""One team member of arm B (`team-baseline`) as an A2A endpoint.

Started by ``run_team.py`` as a separate process. The agent works with a shell in the team's
shared workspace; its transcripts go to ``<session>/agents/<name>/<task id>/``. The bearer token
is read from HYPOTREK_A2A_TOKEN.

    python endpoint.py --session-dir <dir> --agent lead --kind claude --model opus --port 8801
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path
from typing import Any

from hypotrek.collab import adapters
from hypotrek.collab.a2a_server import build_app, serve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--kind", choices=["claude", "codex"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--venv", required=True, help="The Python environment the agent's shell uses")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    sdir = Path(args.session_dir)
    venv = Path(args.venv)
    scripts = venv / ("Scripts" if sys.platform == "win32" else "bin")
    env = {
        "PATH": str(scripts) + os.pathsep + os.environ.get("PATH", ""),
        "VIRTUAL_ENV": str(venv),
        **{k: str(args.threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }

    def run(
        payload: dict[str, Any], cancel: threading.Event
    ) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
        cfg = adapters.AgentConfig(
            name=args.agent,
            kind=args.kind,
            model=args.model,
            mode="shell",
            timeout_minutes=float(payload["deadline_minutes"]),
            extra_env=env,
        )
        logs = sdir / "agents" / args.agent / payload["task_id"]
        out = adapters.run_cli_agent(
            cfg,
            payload["prompt"],
            logs,
            None,
            cancel,
            cwd=sdir / "work",
            schema=payload.get("answer_schema"),
            session_key=payload.get("session_key"),
            session_root=sdir / "agents" / args.agent / "sessions",
        )
        usage = {
            **out.usage,
            "exit_code": out.exit_code,
            "timed_out": out.timed_out,
            "usage_limited": out.usage_limited,
        }
        if out.usage_limited:
            return None, usage, "The agent's subscription usage limit was reached."
        if out.timed_out:
            return out.answer, usage, f"Deadline of {cfg.timeout_minutes} minutes reached."
        return out.answer, usage, out.error

    app = build_app(
        args.agent,
        f"Benchmark team member {args.agent} ({args.kind})",
        f"http://127.0.0.1:{args.port}/",
        os.environ["HYPOTREK_A2A_TOKEN"],
        run,
    )
    serve(app, "127.0.0.1", args.port)


if __name__ == "__main__":
    main()
