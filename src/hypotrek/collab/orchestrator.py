"""The coordinator of a collaborative study.

The coordinator is deterministic software, not a model. It owns the study's phase protocol,
delegates each research task to an agent endpoint over A2A, mirrors every delegation on the lab's
task board, and performs the steps that must not be left to a participant: the sealed holdout
evaluation of the frozen, independently reviewed candidate, the report and the evidence bundle.

The phase protocol::

    explore        every agent: baselines, then pre-registered confirmatory hypotheses (not run)
    review         every agent with work by others waiting: approve or object to each hypothesis
    confirm        every agent with approved hypotheses: run the registered candidate, conclude,
                   record a finding
    replicate      every agent: re-run other agents' concluded candidates, review their findings
    finalize       the lead agent: freeze one final candidate with a justification
    freeze_review  another agent: approve or object to the freeze
    close          the coordinator: holdout evaluation (if a freeze is approved), report, bundle

Each phase only runs the tasks that have work; an empty phase is skipped. The state of a
collaboration lives in ``<lab>/collab/<study_id>/``: ``state.json`` (configuration, phase,
delegations, usage) and ``secrets.json`` (agent and endpoint tokens, owner-readable only). A
collaboration is resumable: ``run`` continues from the first unfinished phase, and re-delivered
tasks are deduplicated by their deterministic task ids.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hypotrek.errors import HypoTrekError
from hypotrek.lab import Lab
from hypotrek.util import now_iso

PHASES = ["explore", "review", "confirm", "replicate", "finalize", "freeze_review", "close"]
AGENT_CAPS = ["hypothesize", "experiment", "review", "replicate"]
COORDINATOR = "coordinator"


@dataclass
class AgentSpec:
    name: str
    kind: str  # claude | codex | scripted
    model: str | None = None
    reasoning_effort: str = "medium"
    timeout_minutes: float = 40
    port: int | None = None


@dataclass
class CollabConfig:
    study_id: str
    agents: list[AgentSpec]
    lead: str
    max_exploration_runs: int = 6
    max_hypotheses_per_agent: int = 2
    holdout: bool = True
    created: str = field(default_factory=now_iso)


def collab_dir(lab: Lab, study_id: str) -> Path:
    return lab.root / "collab" / study_id


def _write_private(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with contextlib.suppress(OSError):
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def init_collaboration(
    lab: Lab,
    study_id: str,
    agents: list[AgentSpec],
    lead: str | None = None,
    max_exploration_runs: int = 6,
    max_hypotheses_per_agent: int = 2,
    holdout: bool = True,
) -> dict[str, Any]:
    """Register the agents and the coordinator identities and write the collaboration's state."""
    study = lab._study(study_id)
    if study.get("governance", {}).get("mode") != "managed":
        raise HypoTrekError(
            "A collaborative study must be created with managed governance "
            "(create_study(..., governance_settings='managed'))."
        )
    if len(agents) < 2:
        raise HypoTrekError("A collaboration needs at least two agents.")
    names = [a.name for a in agents]
    if len(set(names)) != len(names) or COORDINATOR in names:
        raise HypoTrekError(f"Agent names must be unique and not '{COORDINATOR}'.")
    lead = lead or names[0]
    if lead not in names:
        raise HypoTrekError(f"The lead must be one of {names}.")
    d = collab_dir(lab, study_id)
    if (d / "state.json").exists():
        raise HypoTrekError(f"Study {study_id} already has a collaboration; use 'resume'.")
    existing = {a["name"] for a in lab.list_agents() if not a.get("revoked")}
    tokens: dict[str, Any] = {"agents": {}}
    suffix = study_id[-6:]
    if f"{COORDINATOR}-{suffix}" not in existing:
        tokens["coordinator"] = lab.add_agent(
            f"{COORDINATOR}-{suffix}", ["coordinate"], provider="hypotrek", description="Study coordinator"
        )["token"]
    for a in agents:
        a.port = a.port or _free_port()
        caps = [*AGENT_CAPS, "coordinate"] if a.name == lead else AGENT_CAPS
        ident = f"{a.name}-{suffix}"
        if ident in existing:
            raise HypoTrekError(f"An agent identity '{ident}' already exists.")
        reg = lab.add_agent(ident, caps, provider=a.kind, description=f"{a.kind} {a.model or ''}".strip())
        tokens["agents"][a.name] = {
            "identity": ident,
            "lab_token": reg["token"],
            "a2a_token": secrets.token_urlsafe(32),
        }
    cfg = CollabConfig(study_id, agents, lead, max_exploration_runs, max_hypotheses_per_agent, holdout)
    state = {"config": asdict(cfg), "phase": 0, "delegations": [], "status": "ready", "updated": now_iso()}
    _write_private(d / "secrets.json", tokens)
    _write_private(d / "state.json", state)
    return {
        "collab_dir": str(d),
        "agents": {a.name: tokens["agents"][a.name]["identity"] for a in agents},
        "lead": lead,
        "phases": PHASES,
    }


def load_state(lab: Lab, study_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    d = collab_dir(lab, study_id)
    if not (d / "state.json").exists():
        raise HypoTrekError(f"Study {study_id} has no collaboration. Start one with 'hypotrek collab start'.")
    state = json.loads((d / "state.json").read_text(encoding="utf-8"))
    secret = json.loads((d / "secrets.json").read_text(encoding="utf-8"))
    return state, secret


def request_cancel(lab: Lab, study_id: str) -> dict[str, Any]:
    d = collab_dir(lab, study_id)
    load_state(lab, study_id)
    (d / "CANCEL").write_text(now_iso(), encoding="utf-8")
    return {
        "study_id": study_id,
        "cancel_requested": True,
        "note": "The running coordinator cancels its in-flight A2A tasks and stops at the next check.",
    }


# ----------------------------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------------------------
_RULES = """You act only through the HypoTrek MCP tools. Your identity is fixed by your token: everything you
do is recorded under your name, and you cannot act as another agent. The study uses managed governance:
- A confirmatory hypothesis is registered with plan={{"candidate": {{...experiment_run arguments...}},
  "reference_run": "<a succeeded run id>"}} before its candidate is run. Another agent must approve it
  before the candidate can run, and the candidate runs exactly as registered (role="candidate").
- Exploratory runs (role="exploration") are allowed but are not confirmatory evidence.
- You never review your own work. Reviews say approve or object, with specific reasons.
- You never touch the holdout; the coordinator evaluates the frozen, reviewed final candidate once.
Call study_brief(study_id="{sid}") first: it shows the state of the study and what is waiting for you.
Use overlap_check before registering a hypothesis or launching a run, to avoid repeating other agents' work.
When you are done, answer with the required JSON: the ids you created and any methodological concerns."""

_TASKS = {
    "explore": """Your task: explore. Profile the dataset (dataset_profile), then establish baselines with at most
{max_runs} exploratory runs in total. Then register at most {max_hyp} confirmatory hypotheses: each a
specific, falsifiable claim about a candidate you have NOT run yet, compared with one of the succeeded
runs, with expect and min_effect chosen before seeing the candidate's result. Do not run the candidates.""",
    "review": """Your task: review. Review every hypothesis, finding or final-candidate freeze by another agent
that is waiting for your review (study_brief lists them). Inspect the evidence (hypothesis_list,
run_status, runs_compare, run_diagnose) and call review_submit for each with decision approve or object.
Object when a claim is not falsifiable, the reference is inappropriate, there is a leakage risk, the
plan is not what the statement claims, or the claim goes beyond the evidence.""",
    "confirm": """Your task: confirm. For each of YOUR confirmatory hypotheses that has been approved and is not
concluded: launch exactly its registered candidate (the binding's candidate arguments, hypothesis_id,
role="candidate"), wait for it, call hypothesis_conclude against the registered reference_run without
overriding the statistical verdict, and record one finding per conclusion (finding_record citing the
run and the hypothesis). Do not change the candidate and do not register new hypotheses.""",
    "replicate": """Your task: replicate. For each confirmatory hypothesis by ANOTHER agent that is concluded as
supported or refuted, re-run its candidate with run_reproduce(run_id=<candidate run>, seed=<a new seed>),
wait for it, and check replication_status. Then review every finding by another agent that is waiting
for your review (review_submit), taking the replication into account.""",
    "finalize": """Your task: finalize. Choose the final candidate among the supported confirmatory candidates,
taking replication and the reviews into account, and freeze it with candidate_freeze and a written
justification. If nothing was supported, freeze nothing and say so. Do not request a holdout
evaluation: the coordinator does that after another agent has reviewed the freeze.""",
}


def build_prompt(lab: Lab, cfg: dict[str, Any], agent: str, kind: str) -> str:
    sid = cfg["study_id"]
    s = lab._study(sid)
    ds = lab._dataset(s["dataset_id"])
    others = [a["name"] for a in cfg["agents"] if a["name"] != agent]
    head = (
        f"You are {agent}, one of {len(cfg['agents'])} research agents (with {', '.join(others)}) working on "
        f"HypoTrek study {sid}: {s['title']}.\nObjective: {s['objective']}\nDataset: {ds['name']} "
        f"({ds['task']}, target '{ds['target']}'). Primary metric: {s['metric']}.\n"
    )
    task = _TASKS[kind].format(max_runs=cfg["max_exploration_runs"], max_hyp=cfg["max_hypotheses_per_agent"])
    return head + "\n" + _RULES.format(sid=sid) + "\n\n" + task


# ----------------------------------------------------------------------------------------------
# Which tasks a phase has
# ----------------------------------------------------------------------------------------------
def plan_phase(lab: Lab, cfg: dict[str, Any], ident: dict[str, str], phase: str) -> list[tuple[str, str]]:
    """The (agent, task kind) pairs that have work in this phase, judged from the lab's records."""
    sid = cfg["study_id"]
    agents = [a["name"] for a in cfg["agents"]]
    hyps = lab.list_hypotheses(sid)
    if phase == "explore":
        return [(a, "explore") for a in agents]
    if phase == "review":
        return [
            (a, "review")
            for a in agents
            if any(h["review_status"] == "pending" and h["actor"] != ident[a] for h in hyps)
        ]
    if phase == "confirm":
        return [
            (a, "confirm")
            for a in agents
            if any(
                h["actor"] == ident[a]
                and h["kind"] == "confirmatory"
                and h["review_status"] == "approved"
                and h["status"] in ("proposed", "testing")
                for h in hyps
            )
        ]
    if phase == "replicate":
        concluded = [
            h for h in hyps if h["kind"] == "confirmatory" and h["status"] in ("supported", "refuted")
        ]
        return [(a, "replicate") for a in agents if any(h["actor"] != ident[a] for h in concluded)]
    if phase == "finalize":
        active = lab.ledger.query(
            "SELECT 1 FROM freezes WHERE study_id = ? AND status IN ('pending', 'approved')", (sid,)
        )
        supported = any(h["status"] == "supported" and h["kind"] == "confirmatory" for h in hyps)
        return [] if active or not supported else [(cfg["lead"], "finalize")]
    if phase == "freeze_review":
        pending = lab.ledger.query(
            "SELECT actor FROM freezes WHERE study_id = ? AND status = 'pending'", (sid,)
        )
        if not pending:
            return []
        reviewer = next((a for a in agents if ident[a] != pending[0]["actor"]), None)
        return [(reviewer, "review")] if reviewer else []
    return []


# ----------------------------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------------------------
def start_endpoints(lab: Lab, study_id: str, state: dict[str, Any], secret: dict[str, Any]) -> dict[str, Any]:
    """Start one A2A endpoint process per agent and wait until each serves its Agent Card."""
    import httpx

    d = collab_dir(lab, study_id)
    (d / "logs").mkdir(parents=True, exist_ok=True)
    procs: dict[str, subprocess.Popen[bytes]] = {}
    for a in state["config"]["agents"]:
        env = dict(os.environ)
        env["HYPOTREK_A2A_TOKEN"] = secret["agents"][a["name"]]["a2a_token"]
        env["HYPOTREK_AGENT_TOKEN"] = secret["agents"][a["name"]]["lab_token"]
        env["HYPOTREK_HOME"] = str(lab.home)
        env["PYTHONIOENCODING"] = "utf-8"
        cmd = [
            sys.executable,
            "-m",
            "hypotrek",
            "a2a",
            "serve",
            "--lab",
            str(lab.root),
            "--study",
            study_id,
            "--agent",
            a["name"],
        ]
        log = open(d / "logs" / f"endpoint-{a['name']}.log", "ab")  # noqa: SIM115 - closed by the process
        kwargs: dict[str, Any] = {"env": env, "stdout": log, "stderr": subprocess.STDOUT}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        procs[a["name"]] = subprocess.Popen(cmd, **kwargs)
    deadline = time.monotonic() + 60
    for a in state["config"]["agents"]:
        url = f"http://127.0.0.1:{a['port']}/.well-known/agent-card.json"
        while True:
            if procs[a["name"]].poll() is not None:
                stop_endpoints(procs)
                raise HypoTrekError(f"The endpoint for {a['name']} exited; see {d / 'logs'}.")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(url, timeout=2).status_code == 200:
                    break
            if time.monotonic() > deadline:
                stop_endpoints(procs)
                raise HypoTrekError(f"The endpoint for {a['name']} did not start; see {d / 'logs'}.")
            time.sleep(0.3)
    return procs


def stop_endpoints(procs: dict[str, Any]) -> None:
    from hypotrek.collab.adapters import _kill_tree

    for p in procs.values():
        _kill_tree(p)


# ----------------------------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------------------------
class Coordinator:
    def __init__(self, lab_root: Path, study_id: str, poll_seconds: float = 2.0, log: Any = None):
        self.lab = Lab.open(lab_root, create=False)
        self.study_id = study_id
        self.state, self.secret = load_state(self.lab, study_id)
        self.cfg = self.state["config"]
        if self.secret.get("coordinator"):
            self.lab.authenticate(self.secret["coordinator"])
        self.ident = {a: v["identity"] for a, v in self.secret["agents"].items()}
        self.poll_seconds = poll_seconds
        self.log = log or (lambda msg: print(msg, flush=True))
        self.dir = collab_dir(self.lab, study_id)

    def _save(self) -> None:
        self.state["updated"] = now_iso()
        _write_private(self.dir / "state.json", self.state)

    def _cancelled(self) -> bool:
        return (self.dir / "CANCEL").exists()

    async def _delegate(
        self, clients: dict[str, Any], phase: str, agent: str, kind: str, attempt: int
    ) -> dict[str, Any]:
        from hypotrek.collab import a2a_client

        spec = next(a for a in self.cfg["agents"] if a["name"] == agent)
        task_id = f"tk_{self.study_id[-8:]}_{phase}_{agent}_{attempt}"
        prompt = build_prompt(self.lab, self.cfg, agent, kind)
        self.lab.task_create(
            self.study_id,
            kind,
            f"{phase}: {kind} by {agent}",
            {"phase": phase, "prompt": prompt},
            assigned_to=self.ident[agent],
            task_id=task_id,
        )
        payload = {
            "kind": kind,
            "study_id": self.study_id,
            "task_id": task_id,
            "prompt": prompt,
            "lab": str(self.lab.root),
            "deadline_minutes": spec["timeout_minutes"],
            "agent_index": [a["name"] for a in self.cfg["agents"]].index(agent),
        }
        client = clients[agent]
        a2a_id, mid = await client.send(payload, message_id=f"{task_id}:msg")
        self.lab.task_update(task_id, "working", external_id=a2a_id)
        self.log(f"  {agent}: {kind} task {a2a_id} delegated")
        res = await a2a_client.follow(
            client,
            agent,
            a2a_id,
            mid,
            spec["timeout_minutes"] * 60 + 120,
            self.poll_seconds,
            should_cancel=self._cancelled,
        )
        result = res.result or {}
        usage = result.get("usage") or {}
        if res.state == "completed":
            self.lab.task_update(task_id, "completed", result=result.get("answer"), usage=usage)
        elif res.state in ("canceled", "cancelled", "timeout"):
            self.lab.task_update(task_id, "cancelled", error=f"A2A task ended: {res.state}", usage=usage)
        else:
            self.lab.task_update(task_id, "failed", error=str(result.get("error") or res.state), usage=usage)
        self.log(f"  {agent}: {kind} {res.state} after {res.seconds:.0f}s")
        return {
            "phase": phase,
            "agent": agent,
            "kind": kind,
            "task_id": task_id,
            "a2a_task_id": a2a_id,
            "state": res.state,
            "seconds": res.seconds,
            "timeline": res.timeline,
            "usage": usage,
            "error": result.get("error"),
        }

    async def _run_phases(self, clients: dict[str, Any]) -> None:
        while self.state["phase"] < len(PHASES) - 1:
            if self._cancelled():
                self.state["status"] = "cancelled"
                return
            phase = PHASES[self.state["phase"]]
            work = plan_phase(self.lab, self.cfg, self.ident, phase)
            self.log(f"phase {phase}: {len(work)} task(s)")
            attempt = 1 + sum(1 for d in self.state["delegations"] if d["phase"] == phase)
            done = await asyncio.gather(*(self._delegate(clients, phase, a, k, attempt) for a, k in work))
            self.state["delegations"].extend(done)
            if self._cancelled():
                self.state["status"] = "cancelled"
                self._save()
                return
            self.state["phase"] += 1
            self._save()

    def close(self) -> dict[str, Any]:
        """The coordinator's own steps: holdout of the approved freeze, report, evidence bundle."""
        from hypotrek.evidence import export_bundle

        out: dict[str, Any] = {}
        fz = self.lab.ledger.query(
            "SELECT id, run_id FROM freezes WHERE study_id = ? AND status = 'approved'", (self.study_id,)
        )
        if fz and self.cfg.get("holdout", True):
            existing = self.lab.ledger.query(
                "SELECT id FROM holdout_evals WHERE run_id = ?", (fz[0]["run_id"],)
            )
            if existing:
                out["holdout"] = self.lab.holdout_status(existing[0]["id"], wait_seconds=0)
            else:
                he = self.lab.holdout_evaluate(
                    fz[0]["run_id"],
                    "Single evaluation of the frozen final candidate after independent review of the freeze.",
                    wait_seconds=50,
                    idempotency_key=f"{self.study_id}:holdout",
                )
                hid = he.get("holdout_eval_id") or he.get("id")
                while he.get("status") in ("queued", "running") and hid:
                    he = self.lab.holdout_status(hid, wait_seconds=30)
                out["holdout"] = he
        else:
            out["holdout"] = None
        out["report"] = self.lab.report(self.study_id)["path"]
        bundle = self.dir / f"{self.study_id}-evidence.zip"
        out["evidence_bundle"] = export_bundle(self.lab, self.study_id, bundle).get("path", str(bundle))
        return out

    def usage_summary(self) -> dict[str, Any]:
        per: dict[str, dict[str, float]] = {}
        for d in self.state["delegations"]:
            u = per.setdefault(d["agent"], {"tasks": 0, "wall_seconds": 0.0})
            u["tasks"] += 1
            u["wall_seconds"] += float(d.get("seconds") or 0)
            for k, v in (d.get("usage") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "wall_seconds":
                    u[k] = u.get(k, 0) + v
        return per

    async def run_async(self) -> dict[str, Any]:
        from hypotrek.collab.a2a_client import AgentClient

        with contextlib.suppress(FileNotFoundError):
            (self.dir / "CANCEL").unlink()
        self.state["status"] = "running"
        self._save()
        procs = start_endpoints(self.lab, self.study_id, self.state, self.secret)
        clients: dict[str, Any] = {}
        try:
            for a in self.cfg["agents"]:
                c = AgentClient(
                    f"http://127.0.0.1:{a['port']}", self.secret["agents"][a["name"]]["a2a_token"]
                )
                card = await c.connect()
                self.log(f"agent {a['name']}: card '{card.name}', skills {c.skills()}")
                clients[a["name"]] = c
            await self._run_phases(clients)
        finally:
            for c in clients.values():
                with contextlib.suppress(Exception):
                    await c.close()
            stop_endpoints(procs)
        result: dict[str, Any] = {"study_id": self.study_id}
        if self.state["status"] != "cancelled":
            self.log("phase close")
            result.update(self.close())
            self.state["phase"] = len(PHASES)
            self.state["status"] = "finished"
        result["status"] = self.state["status"]
        result["usage"] = self.usage_summary()
        self.state["result"] = result
        self._save()
        return result

    def run(self) -> dict[str, Any]:
        return asyncio.run(self.run_async())


def status(lab: Lab, study_id: str) -> dict[str, Any]:
    state, _ = load_state(lab, study_id)
    ph = state["phase"]
    return {
        "study_id": study_id,
        "status": state["status"],
        "phase": PHASES[ph] if ph < len(PHASES) else "done",
        "agents": [{k: a[k] for k in ("name", "kind", "model")} for a in state["config"]["agents"]],
        "lead": state["config"]["lead"],
        "tasks": lab.task_list(study_id),
        "delegations": [
            {k: d[k] for k in ("phase", "agent", "kind", "state", "seconds", "a2a_task_id")}
            for d in state["delegations"]
        ],
        "result": state.get("result"),
    }
