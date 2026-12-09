"""Run one two-agent cell of the collaboration benchmark (arm B or D; see PROTOCOL.md).

    python run_team.py --block claude --arm team-hypotrek --task loan_default --seed 404

Both arms use two agents of the same CLI and model, each behind its own A2A endpoint process, and
the same phase protocol. Arm B (`team-baseline`) works with shells in one shared workspace and is
driven by the phase loop below; arm D (`team-hypotrek`) works in one HypoTrek lab with managed
governance and is driven by HypoTrek's own coordinator (``hypotrek.collab.orchestrator``).

The session directory has the same layout as a v0.2.0 session (``session.json``, ``answer.json``,
``work/`` or ``lab/``), so ``../agent_benchmark/score.py`` scores it unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent_benchmark"))

import team_prompts as tp  # noqa: E402
from common import ANSWER_SCHEMA, build_instance, instance_dir, load_meta, session_dir  # noqa: E402
from run_session import (  # noqa: E402
    CLAUDE_MODEL,
    CODEX_MODEL,
    SETTINGS,
    _kill_tree,
    _prepare_lab,
    _versions,
    baseline_venv,
)

from hypotrek.collab import a2a_client  # noqa: E402

ARMS = ["team-baseline", "team-hypotrek"]
AGENTS = ["lead", "partner"]
PHASE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "files_written", "concerns"],
    "properties": {
        "summary": {"type": "string", "description": "What you did and concluded, in under 150 words."},
        "files_written": {"type": "array", "items": {"type": "string"}},
        "concerns": {"type": "array", "items": {"type": "string"}},
    },
}
GRACE_SECONDS = 120


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _model(block: str) -> str:
    return CLAUDE_MODEL if block == "claude" else CODEX_MODEL


def _wait_for_card(url: str, proc: subprocess.Popen[bytes], seconds: float = 60) -> None:
    import httpx

    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if proc.poll() is not None:
            raise RuntimeError(f"endpoint exited with {proc.returncode}")
        with contextlib.suppress(httpx.HTTPError):
            if httpx.get(url + "/.well-known/agent-card.json", timeout=2).status_code == 200:
                return
        time.sleep(0.3)
    raise RuntimeError("endpoint did not start")


# ------------------------------------------------------------------------------------- arm B
async def _team_baseline(block: str, meta: dict[str, Any], sdir: Path) -> dict[str, Any]:
    work = sdir / "work"
    for d in ("data", "notes", "reviews", "solution", *AGENTS):
        (work / d).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        instance_dir(meta["task_id"], meta["seed"]) / "public" / "train.csv", work / "data" / "train.csv"
    )
    tokens = {a: secrets.token_urlsafe(32) for a in AGENTS}
    ports = {a: _port() for a in AGENTS}
    procs: dict[str, subprocess.Popen[bytes]] = {}
    (sdir / "logs").mkdir(exist_ok=True)
    for a in AGENTS:
        cmd = [
            sys.executable,
            str(HERE / "endpoint.py"),
            "--session-dir",
            str(sdir),
            "--agent",
            a,
            "--kind",
            block,
            "--model",
            _model(block),
            "--port",
            str(ports[a]),
            "--venv",
            str(baseline_venv()),
            "--threads",
            str(SETTINGS["threads"]),
        ]
        env = {**os.environ, "HYPOTREK_A2A_TOKEN": tokens[a]}
        for k in ("HYPOTREK_LAB", "HYPOTREK_HOME", "HYPOTREK_AGENT_TOKEN"):
            env.pop(k, None)
        log = open(sdir / "logs" / f"endpoint-{a}.log", "ab")  # noqa: SIM115
        procs[a] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    clients: dict[str, a2a_client.AgentClient] = {}
    delegations: list[dict[str, Any]] = []
    answer = None
    try:
        for a in AGENTS:
            url = f"http://127.0.0.1:{ports[a]}"
            _wait_for_card(url, procs[a])
            clients[a] = a2a_client.AgentClient(url, tokens[a])
            await clients[a].connect()
        revised: list[str] = []
        for phase in tp.PHASES[1:]:
            who = (
                AGENTS
                if phase in ("explore", "review", "confirm", "replicate")
                else (["partner"] if phase == "final_review" else ["lead"])
            )
            # As in the HypoTrek team: revise only after an objection, re-review only a revision.
            if phase == "revise":
                who = revised = [a for a in AGENTS if _objected(work, a)]
            elif phase == "re_review":
                who = [_other(a) for a in revised]
            if not who:
                continue

            async def one(agent: str, phase: str = phase) -> dict[str, Any]:
                other = "partner" if agent == "lead" else "lead"
                prompt = (
                    tp.preamble(
                        meta, "team-baseline", agent, other, agent == "lead", "data/train.csv", SETTINGS
                    )
                    + "\n"
                    + tp.phase_text("team-baseline", phase, agent, other, meta, SETTINGS)
                )
                task_id = f"{phase}-{agent}"
                payload = {
                    "kind": "solo",
                    "task_id": task_id,
                    "prompt": prompt,
                    "deadline_minutes": tp.PHASE_MINUTES[phase],
                    "answer_schema": ANSWER_SCHEMA if phase == "report" else PHASE_SCHEMA,
                }
                tid, mid = await clients[agent].send(payload, message_id=f"{sdir.name}:{task_id}")
                res = await a2a_client.follow(
                    clients[agent], agent, tid, mid, tp.PHASE_MINUTES[phase] * 60 + GRACE_SECONDS, 3.0
                )
                r = res.result or {}
                return {
                    "phase": phase,
                    "agent": agent,
                    "a2a_task_id": tid,
                    "state": res.state,
                    "seconds": res.seconds,
                    "usage": r.get("usage") or {},
                    "error": r.get("error"),
                    "answer": r.get("answer"),
                }

            done = await asyncio.gather(*(one(a) for a in who))
            delegations.extend(done)
            if any((d.get("usage") or {}).get("usage_limited") for d in done):
                break
        rep = [d for d in delegations if d["phase"] == "report"]
        answer = rep[0]["answer"] if rep else None
    finally:
        for c in clients.values():
            with contextlib.suppress(Exception):
                await c.close()
        for p in procs.values():
            _kill_tree(p)
    return {"delegations": delegations, "answer": answer, "process": _baseline_process(work)}


def _other(agent: str) -> str:
    return "partner" if agent == "lead" else "lead"


def _objected(work: Path, agent: str) -> bool:
    review = work / "reviews" / f"{_other(agent)}-on-{agent}.md"
    return review.exists() and bool(
        re.search(r"\bOBJECT\b", review.read_text(encoding="utf-8", errors="replace"))
    )


def _baseline_process(work: Path) -> dict[str, Any]:
    """Review outcomes in the baseline team's files (counted from APPROVE / OBJECT markers)."""
    out: dict[str, Any] = {"approve": 0, "object": 0, "review_files": 0}
    for f in sorted((work / "reviews").glob("*.md")):
        text = f.read_text(encoding="utf-8", errors="replace")
        out["review_files"] += 1
        out["approve"] += len(re.findall(r"\bAPPROVE\b", text))
        out["object"] += len(re.findall(r"\bOBJECT\b", text))
    out["revised_by"] = [a for a in AGENTS if "Revised claims" in _read(work / "notes" / f"{a}.md")]
    return out


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def _hypotrek_process(lab: Any, study_id: str | None, state: dict[str, Any]) -> dict[str, Any]:
    """Review, revision and replication outcomes recorded in the HypoTrek team's lab."""
    if not study_id:
        return {}
    q = lab.ledger.query
    reviews = q("SELECT target_type, decision FROM reviews WHERE study_id = ?", (study_id,))
    hyps = q("SELECT status, kind, parent_id FROM hypotheses WHERE study_id = ?", (study_id,))
    reps = state.get("replications") or []
    return {
        "approve": sum(r["decision"] == "approve" for r in reviews),
        "object": sum(r["decision"] == "object" for r in reviews),
        "objections_by_target": {
            t: sum(r["decision"] == "object" and r["target_type"] == t for r in reviews)
            for t in ("hypothesis", "finding", "freeze")
        },
        "hypotheses": len(hyps),
        "confirmatory": sum(h["kind"] == "confirmatory" for h in hyps),
        "withdrawn": sum(h["status"] == "withdrawn" for h in hyps),
        "revisions": sum(bool(h["parent_id"]) for h in hyps),
        "verdicts": {
            v: sum(h["status"] == v for h in hyps) for v in ("supported", "refuted", "inconclusive")
        },
        "replications": len(reps),
        "replicated": sum(bool(r.get("replicated")) for r in reps),
    }


# ------------------------------------------------------------------------------------- arm D
def _team_hypotrek(block: str, meta: dict[str, Any], sdir: Path) -> dict[str, Any]:
    from hypotrek.collab import orchestrator as orch
    from hypotrek.lab import Lab

    (sdir / "data").mkdir(parents=True, exist_ok=True)
    data = sdir / "data" / "train.csv"
    shutil.copyfile(instance_dir(meta["task_id"], meta["seed"]) / "public" / "train.csv", data)
    os.environ["HYPOTREK_HOME"] = str(sdir / "home")
    _prepare_lab(sdir / "lab", sdir / "home")
    lab = Lab.open(sdir / "lab", create=False, actor="harness")
    agents = [orch.AgentSpec(a, block, _model(block)) for a in AGENTS]
    setup = orch.init_collaboration(
        lab,
        None,
        agents,
        lead="lead",
        answer_schema=ANSWER_SCHEMA,
        deadlines=tp.PHASE_MINUTES,
        collab_id="cb_" + hashlib.sha256(sdir.name.encode()).hexdigest()[:10],
    )

    def prompt(agent: str, phase: str) -> str:
        other = "partner" if agent == "lead" else "lead"
        key = "final_review" if phase == "freeze_review" else phase
        return (
            tp.preamble(meta, "team-hypotrek", agent, other, agent == "lead", str(data), SETTINGS)
            + "\n"
            + tp.phase_text("team-hypotrek", key, agent, other, meta, SETTINGS)
        )

    coord = orch.Coordinator(lab.root, setup["collab_id"], poll_seconds=3.0, prompt_fn=prompt)
    result = coord.run()
    state = coord.state
    return {
        "delegations": [
            {k: d.get(k) for k in ("phase", "agent", "a2a_task_id", "state", "seconds", "usage", "error")}
            for d in state["delegations"]
        ],
        "answer": state.get("final_answer"),
        "coordinator": {k: result.get(k) for k in ("status", "study_id", "holdout")},
        "replications": state.get("replications"),
        "process": _hypotrek_process(coord.lab, coord.study_id, state),
    }


def _transcripts(sdir: Path) -> None:
    """Concatenate the agents' transcripts in time order, for score.py's process statistics."""
    files = sorted(sdir.rglob("transcript.jsonl"), key=lambda p: p.stat().st_mtime)
    with open(sdir / "transcript.jsonl", "wb") as out:
        for f in files:
            if f.parent != sdir:
                out.write(f.read_bytes())


def run(block: str, arm: str, task: str, seed: int, session_id: str | None = None) -> dict[str, Any]:
    if not (instance_dir(task, seed) / "secret" / "meta.json").exists():
        build_instance(task, seed)
    meta = load_meta(task, seed)
    sid = session_id or f"collab-{task}-s{seed}-{block}-{arm}"
    sdir = session_dir(sid)
    if sdir.exists():
        raise SystemExit(f"{sdir} exists; remove it to rerun this cell")
    sdir.mkdir(parents=True)
    started = datetime.now(timezone.utc)
    t0 = time.monotonic()
    out = (
        asyncio.run(_team_baseline(block, meta, sdir))
        if arm == "team-baseline"
        else _team_hypotrek(block, meta, sdir)
    )
    wall = time.monotonic() - t0
    _transcripts(sdir)
    agent_seconds = sum(
        float((d.get("usage") or {}).get("wall_seconds") or d.get("seconds") or 0) for d in out["delegations"]
    )
    usage = [d.get("usage") or {} for d in out["delegations"]]

    def total(*keys: str) -> float:
        return sum(float(u.get(k) or 0) for u in usage for k in keys)

    record = {
        "session_id": sid,
        "agent": block,
        "block": block,
        "arm": arm,
        "condition": "baseline" if arm == "team-baseline" else "hypotrek",
        "team": True,
        "task_id": task,
        "seed": seed,
        "started": started.isoformat(timespec="seconds"),
        "wall_seconds": round(wall, 1),
        "agent_seconds": round(agent_seconds, 1),
        "agent_sessions": len(out["delegations"]),
        # Same keys as a single-agent session, summed over the team's sessions.
        "tokens": {
            "input": total("input_tokens"),
            "cache_creation": total("cache_creation_input_tokens"),
            "cache_read": total("cache_read_input_tokens"),
            "cached_input": total("cached_input_tokens"),
            "output": total("output_tokens"),
            "reasoning_output": total("reasoning_output_tokens"),
        },
        "cost_usd_list_price": total("cost_usd_list_price_estimate") or None,
        "settings": {**SETTINGS, "phase_runs": tp.PHASE_RUNS, "phase_minutes": tp.PHASE_MINUTES},
        "requested_model": _model(block),
        "versions": _versions(block),
        "answer": out["answer"],
        **{k: v for k, v in out.items() if k != "answer"},
    }
    (sdir / "session.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    if out["answer"] is not None:
        (sdir / "answer.json").write_text(json.dumps(out["answer"], indent=2), encoding="utf-8")
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["claude", "codex"], required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--session-id")
    args = ap.parse_args()
    rec = run(args.block, args.arm, args.task, args.seed, args.session_id)
    print(json.dumps({k: rec[k] for k in ("session_id", "wall_seconds", "agent_seconds")}))
    print("answer:", "yes" if rec.get("answer") else "no")


if __name__ == "__main__":
    main()
