"""The coordinator of a collaborative study.

The coordinator is deterministic software, not a model. It owns the study's phase protocol,
delegates each research task to an agent endpoint over A2A, mirrors every delegation on the lab's
task board, and performs the steps that must not be left to a participant: the sealed holdout
evaluation of the frozen, independently reviewed candidate, the report and the evidence bundle.

Two protocols. ``adaptive`` (the default) brings in a second reasoning agent only where software
cannot do the job, and only as often as the evidence calls for::

    explore        the lead alone: registers the data and the managed study if there is none,
                   explores, and pre-registers confirmatory hypotheses (does not run them)
    review         the critic(s), only if there are hypotheses to review: first an independent
                   assessment of the risks, from the data and a software dossier, then approve or
                   object to each plan; a critic may register one alternative hypothesis
    revise         only after an objection (or an alternative to review): the lead answers it
    re_review      only revised items are reviewed again
    confirm        software: runs each approved candidate exactly as registered and concludes it
                   with the pre-registered test (no agent session)
    replicate      software: the checks that could contradict each verdict (fresh partition,
                   another training seed for seed-dependent models; governance.replication_plan)
    finalize       the lead: records findings and freezes one final candidate
    freeze_review  the critic: reviews the findings and the freeze, with the dossier and the
                   replication results
    refinalize     only if the freeze was rejected: the lead answers once
    refreeze_review  the critic reviews the new freeze; a second rejection leaves no holdout
    close          software: holdout of the approved freeze, report, evidence bundle
    report         the lead: the structured final answer, after the holdout result

``full`` is the fixed workflow of the v0.3 pilots: a setup phase, every agent explores, reviews and
confirms in every round, then finalize, freeze review, close and report.

Each phase only runs the tasks that have work; an empty phase is skipped. The state of a
collaboration lives in ``<lab>/collab/<collab id>/`` (the collab id is the study id unless the
study is created in the setup phase): ``state.json`` (configuration, phase,
delegations, usage) and ``secrets.json`` (agent and endpoint tokens, owner-readable only). A
collaboration is resumable: ``run`` continues from the first unfinished phase, and re-delivered
tasks are deduplicated by their deterministic task ids.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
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

PHASES = [
    "setup",
    "explore",
    "review",
    "revise",
    "re_review",
    "confirm",
    "replicate",
    "finalize",
    "freeze_review",
    "refinalize",
    "refreeze_review",
    "close",
    "report",
]
PROTOCOLS = ("adaptive", "full")
# State files written before phase names were stored keep an index into this list.
_LEGACY_PHASES = ["explore", "review", "confirm", "replicate", "finalize", "freeze_review", "close"]
AGENT_CAPS = ["hypothesize", "experiment", "review", "replicate"]
CRITIC_CHECK_RUNS = 4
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
    study_id: str | None
    agents: list[AgentSpec]
    lead: str
    max_exploration_runs: int = 6
    max_hypotheses_per_agent: int = 2
    holdout: bool = True
    collab_id: str | None = None
    # A JSON schema for a final structured answer from the lead (adds the 'report' phase).
    answer_schema: dict[str, Any] | None = None
    # Per-phase deadlines in minutes; agents' timeout_minutes otherwise.
    deadlines: dict[str, float] | None = None
    # Who replicates concluded confirmatory results: "coordinator" (resampled folds, no agent
    # session) or "agents" (each agent re-runs the others' candidates with run_reproduce).
    replication: str = "coordinator"
    # "adaptive" (second agent only where needed) or "full" (every agent in every phase).
    protocol: str = "adaptive"
    # Resume the lead's own CLI session across its tasks instead of starting a fresh one.
    persistent_sessions: bool = False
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
    study_id: str | None,
    agents: list[AgentSpec],
    lead: str | None = None,
    max_exploration_runs: int = 6,
    max_hypotheses_per_agent: int = 2,
    holdout: bool = True,
    answer_schema: dict[str, Any] | None = None,
    deadlines: dict[str, float] | None = None,
    collab_id: str | None = None,
    replication: str = "coordinator",
    protocol: str = "adaptive",
    persistent_sessions: bool = False,
) -> dict[str, Any]:
    """Register the agents and the coordinator identities and write the collaboration's state.

    Without a study id, the lead creates the managed study in a first 'setup' phase.
    """
    if study_id is not None:
        study = lab._study(study_id)
        if study.get("governance", {}).get("mode") != "managed":
            raise HypoTrekError(
                "A collaborative study must be created with managed governance "
                "(create_study(..., governance_settings='managed'))."
            )
    if replication not in ("coordinator", "agents"):
        raise HypoTrekError("replication must be 'coordinator' or 'agents'.")
    if protocol not in PROTOCOLS:
        raise HypoTrekError(f"protocol must be one of {PROTOCOLS}.")
    if protocol == "adaptive" and replication != "coordinator":
        raise HypoTrekError("The adaptive protocol replicates in software (replication='coordinator').")
    collab_id = collab_id or study_id
    if not collab_id:
        raise HypoTrekError("Give a study id or a collab id.")
    if len(agents) < 2:
        raise HypoTrekError("A collaboration needs at least two agents.")
    names = [a.name for a in agents]
    if len(set(names)) != len(names) or COORDINATOR in names:
        raise HypoTrekError(f"Agent names must be unique and not '{COORDINATOR}'.")
    lead = lead or names[0]
    if lead not in names:
        raise HypoTrekError(f"The lead must be one of {names}.")
    d = collab_dir(lab, collab_id)
    if (d / "state.json").exists():
        raise HypoTrekError(f"Study {collab_id} already has a collaboration; use 'resume'.")
    existing = {a["name"] for a in lab.list_agents() if not a.get("revoked")}
    tokens: dict[str, Any] = {"agents": {}}
    suffix = collab_id[-6:]
    if f"{COORDINATOR}-{suffix}" not in existing:
        # In the adaptive protocol the coordinator also runs the registered confirmatory candidates.
        caps = ["coordinate", "replicate", *(["experiment"] if protocol == "adaptive" else [])]
        tokens["coordinator"] = lab.add_agent(
            f"{COORDINATOR}-{suffix}",
            caps,
            provider="hypotrek",
            description="Study coordinator",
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
    cfg = CollabConfig(
        study_id,
        agents,
        lead,
        max_exploration_runs,
        max_hypotheses_per_agent,
        holdout,
        collab_id,
        answer_schema,
        deadlines,
        replication,
        protocol,
        persistent_sessions,
    )
    first = "explore" if study_id or protocol == "adaptive" else "setup"
    state = {
        "config": asdict(cfg),
        "phase": first,
        "delegations": [],
        "status": "ready",
        "updated": now_iso(),
    }
    _write_private(d / "secrets.json", tokens)
    _write_private(d / "state.json", state)
    return {
        "collab_id": collab_id,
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
    if isinstance(state.get("phase"), int):
        i = state["phase"]
        state["phase"] = _LEGACY_PHASES[i] if i < len(_LEGACY_PHASES) else "done"
    state["config"].setdefault("collab_id", state["config"].get("study_id"))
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
    "finalize": """Your task: finalize. First review every finding by another agent that is waiting for your
review (review_submit), taking replication_status into account. Then choose the final candidate:
prefer supported, independently replicated
confirmatory candidates; if none was supported, choose the best-justified run and say why. Freeze it
with candidate_freeze and a written justification. Do not request a holdout evaluation: the
coordinator does that after another agent has reviewed the freeze.""",
    "revise": """Your task: revise. Some of your confirmatory hypotheses drew objections (study_brief and
hypothesis_list show them; the reviews are in the study's records). For each one, withdraw it
(hypothesis_withdraw) and either register one revised confirmatory hypothesis that answers the
objections (hypothesis_propose with parent_id=<the old id>, kind="confirmatory" and a plan) or, if
the objection is right and cannot be answered, nothing. Do not run candidates.""",
    "investigate": """Your task: investigate, as the team's primary researcher. Profile the dataset
(dataset_profile), decide how the data must be validated for its intended use, establish baselines
and explore with at most {max_runs} runs, and stop exploring when further runs are unlikely to change
your conclusions. Then register at most {max_hyp} confirmatory hypotheses for the claims that matter:
each specific and falsifiable, about a candidate you have NOT run, compared with a succeeded run, with
expect and min_effect fixed before seeing the candidate's result. Do not run the candidates: after
independent review the coordinator runs them exactly as registered and concludes them.""",
    "critique": """Your task: critique, as the team's independent methodologist. Work in this order.
1. Before reading the other agent's hypotheses, write down (note_add, kind="concern") your own
   assessment of the risks in this problem: how the data could mislead (leakage, repeated entities,
   time order, selection), which validation the intended use requires, and which claims would need
   the strongest evidence. Use dataset_profile and the software dossier below; you may launch at most
   {checks} exploratory runs (role="exploration") to test a specific suspicion.
2. Review every hypothesis waiting for you (review_submit): approve, or object with specific,
   checkable reasons when the comparison is confounded, the validation does not match the intended
   use, there is a leakage risk, or the statement claims more than the test can show. Do not object
   to matters of taste: an objection costs the team a revision round.
3. If the hypotheses miss a claim your assessment shows matters, you may register ONE confirmatory
   hypothesis of your own (with a plan); the other agent reviews it.""",
    "final_review": """Your task: final review, as the team's independent methodologist. The coordinator
has run the approved confirmatory tests and the replication checks (the dossier below summarises them;
replication_status gives details). Review every finding and the final-candidate freeze waiting for
you (review_submit). Object to a finding whose statement goes beyond its evidence or whose
replication failed; object to the freeze if a better-justified candidate exists or the chosen one
depends on a methodological flaw. Give specific reasons.""",
    "refinalize": """Your task: answer the objection to your final-candidate freeze (study_brief and the
reviews show it). Either freeze a different candidate with candidate_freeze and a justification that
addresses the objection, or, if you still hold your choice, freeze the same run again with a
justification that answers each point. This is the last round.""",
    "setup": """Your task: set up. Register the data with dataset_register and create the team's study with
study_create and governance="managed". Do not run experiments yet.""",
    "report": """Your task: report. The coordinator has evaluated the frozen final candidate on the sealed holdout
(see study_status). Give the team's final answer in the required format.""",
}


def build_prompt(lab: Lab, cfg: dict[str, Any], agent: str, kind: str) -> str:
    sid = cfg["study_id"]
    if sid is None:
        head = f"You are {agent}, the lead of a team of research agents.\n\n"
        if kind == "investigate":
            return (
                head + "First register the data with dataset_register and create the team's study with "
                'study_create and governance="managed".\n\n'
                + _TASKS[kind].format(
                    max_runs=cfg["max_exploration_runs"],
                    max_hyp=cfg["max_hypotheses_per_agent"],
                    checks=CRITIC_CHECK_RUNS,
                )
            )
        return head + _TASKS[kind]
    s = lab._study(sid)
    ds = lab._dataset(s["dataset_id"])
    others = [a["name"] for a in cfg["agents"] if a["name"] != agent]
    head = (
        f"You are {agent}, one of {len(cfg['agents'])} research agents (with {', '.join(others)}) working on "
        f"HypoTrek study {sid}: {s['title']}.\nObjective: {s['objective']}\nDataset: {ds['name']} "
        f"({ds['task']}, target '{ds['target']}'). Primary metric: {s['metric']}.\n"
    )
    task = _TASKS[kind].format(
        max_runs=cfg["max_exploration_runs"],
        max_hyp=cfg["max_hypotheses_per_agent"],
        checks=CRITIC_CHECK_RUNS,
    )
    return head + "\n" + _RULES.format(sid=sid) + "\n\n" + task


# ----------------------------------------------------------------------------------------------
# Which tasks a phase has
# ----------------------------------------------------------------------------------------------
def plan_phase(lab: Lab, cfg: dict[str, Any], ident: dict[str, str], phase: str) -> list[tuple[str, str]]:
    """The (agent, task kind) pairs that have work in this phase, judged from the lab's records."""
    if cfg.get("protocol", "full") == "adaptive":
        return _plan_adaptive(lab, cfg, ident, phase)
    sid = cfg["study_id"]
    agents = [a["name"] for a in cfg["agents"]]
    if phase == "setup":
        return [] if sid else [(cfg["lead"], "setup")]
    if phase == "report":
        return [(cfg["lead"], "report")] if cfg.get("answer_schema") else []
    hyps = lab.list_hypotheses(sid)
    if phase == "explore":
        return [(a, "explore") for a in agents]
    if phase == "revise":
        return [
            (a, "revise")
            for a in agents
            if any(
                h["actor"] == ident[a] and h["review_status"] == "rejected" and h["status"] == "proposed"
                for h in hyps
            )
        ]
    if phase in ("review", "re_review"):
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
        if cfg.get("replication", "agents") == "coordinator":
            return []  # the coordinator's own step (Coordinator.replicate)
        concluded = [
            h for h in hyps if h["kind"] == "confirmatory" and h["status"] in ("supported", "refuted")
        ]
        return [(a, "replicate") for a in agents if any(h["actor"] != ident[a] for h in concluded)]
    if phase == "finalize":
        active = lab.ledger.query(
            "SELECT 1 FROM freezes WHERE study_id = ? AND status IN ('pending', 'approved')", (sid,)
        )
        succeeded = lab.ledger.query(
            "SELECT 1 FROM runs WHERE study_id = ? AND status = 'succeeded' LIMIT 1", (sid,)
        )
        return [] if active or not succeeded else [(cfg["lead"], "finalize")]
    if phase == "freeze_review":
        pending = lab.ledger.query(
            "SELECT actor FROM freezes WHERE study_id = ? AND status = 'pending'", (sid,)
        )
        if pending:
            reviewer = next((a for a in agents if ident[a] != pending[0]["actor"]), None)
            return [(reviewer, "review")] if reviewer else []
        # No freeze to review: still let agents review findings that wait for them.
        waiting = lab.ledger.query(
            "SELECT actor FROM findings WHERE study_id = ? AND status = 'provisional'", (sid,)
        )
        return [(a, "review") for a in agents if any(f["actor"] != ident[a] for f in waiting)]
    return []


def _plan_adaptive(lab: Lab, cfg: dict[str, Any], ident: dict[str, str], phase: str) -> list[tuple[str, str]]:
    sid = cfg["study_id"]
    lead = cfg["lead"]
    critics = [a["name"] for a in cfg["agents"] if a["name"] != lead]
    if phase == "explore":
        return [(lead, "investigate")]
    if phase == "report":
        return [(lead, "report")] if cfg.get("answer_schema") else []
    if sid is None or phase in ("setup", "confirm", "replicate", "close"):
        return []  # setup is part of the lead's investigation; the rest is software
    hyps = lab.list_hypotheses(sid)

    def pending_for(a: str) -> bool:
        return any(h["review_status"] == "pending" and h["actor"] != ident[a] for h in hyps)

    if phase in ("review", "re_review"):
        kind = "critique" if phase == "review" else "review"
        return [(a, kind) for a in critics if pending_for(a)]
    if phase == "revise":
        # Only when there is something to answer: an objection, or a critic's alternative hypothesis.
        return [
            (a, "revise")
            for a in [lead, *critics]
            if pending_for(a)
            or any(
                h["actor"] == ident[a] and h["review_status"] == "rejected" and h["status"] == "proposed"
                for h in hyps
            )
        ]
    freezes = lab.ledger.query(
        "SELECT actor, status FROM freezes WHERE study_id = ? ORDER BY created", (sid,)
    )
    if phase == "finalize":
        succeeded = lab.ledger.query(
            "SELECT 1 FROM runs WHERE study_id = ? AND status = 'succeeded' LIMIT 1", (sid,)
        )
        return [(lead, "finalize")] if succeeded and not freezes else []
    if phase in ("freeze_review", "refreeze_review"):
        if freezes and freezes[-1]["status"] == "pending":
            return [(a, "final_review") for a in critics if ident[a] != freezes[-1]["actor"]][:1]
        return []
    if phase == "refinalize":
        once = len(freezes) == 1 and freezes[0]["status"] == "rejected"
        return [(lead, "refinalize")] if once else []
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
    def __init__(
        self,
        lab_root: Path,
        collab_id: str,
        poll_seconds: float = 2.0,
        log: Any = None,
        prompt_fn: Any = None,
    ):
        """``prompt_fn(agent, phase) -> str``, if given, replaces the built-in task instructions."""
        self.lab = Lab.open(lab_root, create=False)
        self.collab_id = collab_id
        self.state, self.secret = load_state(self.lab, collab_id)
        self.cfg = self.state["config"]
        self.study_id = self.cfg.get("study_id")
        self.prompt_fn = prompt_fn
        if self.secret.get("coordinator"):
            self.lab.authenticate(self.secret["coordinator"])
        self.ident = {a: v["identity"] for a, v in self.secret["agents"].items()}
        self.poll_seconds = poll_seconds
        self.log = log or (lambda msg: print(msg, flush=True))
        self.dir = collab_dir(self.lab, collab_id)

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
        task_id = f"tk_{self.collab_id[-8:]}_{phase}_{agent}_{attempt}"
        prompt = (
            self.prompt_fn(agent, phase) if self.prompt_fn else build_prompt(self.lab, self.cfg, agent, kind)
        )
        if kind in ("critique", "final_review") and self.study_id:
            from hypotrek import coordination

            stage = "plans" if kind == "critique" else "final"
            prompt += "\n\n" + coordination.dossier(self.lab, self.study_id, stage)
        minutes = float((self.cfg.get("deadlines") or {}).get(phase) or spec["timeout_minutes"])
        board = self.study_id is not None  # the task board belongs to the study
        if board:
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
            "deadline_minutes": minutes,
            "agent_index": [a["name"] for a in self.cfg["agents"]].index(agent),
        }
        if kind == "report" and self.cfg.get("answer_schema"):
            payload["answer_schema"] = self.cfg["answer_schema"]
        if self.cfg.get("persistent_sessions") and agent == self.cfg["lead"]:
            payload["session_key"] = f"{self.collab_id}-{agent}"
        client = clients[agent]
        a2a_id, mid = await client.send(payload, message_id=f"{task_id}:msg")
        if board:
            self.lab.task_update(task_id, "working", external_id=a2a_id)
        self.log(f"  {agent}: {kind} task {a2a_id} delegated")
        res = await a2a_client.follow(
            client,
            agent,
            a2a_id,
            mid,
            minutes * 60 + 120,
            self.poll_seconds,
            should_cancel=self._cancelled,
        )
        result = res.result or {}
        usage = result.get("usage") or {}
        if not board:
            pass
        elif res.state == "completed":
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
            "answer": result.get("answer"),
        }

    def _adopt_study(self) -> None:
        """After setup: the managed study the lead created becomes the collaboration's study."""
        lead = self.ident[self.cfg["lead"]]
        rows = self.lab.ledger.query(
            "SELECT id, governance FROM studies WHERE actor = ? ORDER BY created DESC", (lead,)
        )
        managed = [r for r in rows if (r.get("governance") or {}).get("mode") == "managed"]
        if not managed:
            raise HypoTrekError("The setup phase did not create a study with managed governance.")
        self.study_id = self.cfg["study_id"] = managed[0]["id"]

    async def _run_phase(self, clients: dict[str, Any], phase: str) -> None:
        adaptive = self.cfg.get("protocol", "full") == "adaptive"
        if phase == "confirm" and adaptive:
            self.state["confirmations"] = await asyncio.to_thread(self.confirm)
            self.log(
                f"phase confirm: {len(self.state['confirmations'])} hypotheses tested by the coordinator"
            )
            return
        if phase == "replicate" and self.cfg.get("replication", "agents") == "coordinator":
            self.state["replications"] = await asyncio.to_thread(self.replicate)
            self.log(
                f"phase replicate: {len(self.state['replications'])} hypotheses replicated by the coordinator"
            )
            return
        work = plan_phase(self.lab, self.cfg, self.ident, phase)
        self.log(f"phase {phase}: {len(work)} task(s)")
        attempt = 1 + sum(1 for d in self.state["delegations"] if d["phase"] == phase)
        done = await asyncio.gather(*(self._delegate(clients, phase, a, k, attempt) for a, k in work))
        self.state["delegations"].extend(done)
        if (phase == "setup" or (phase == "explore" and adaptive)) and work and self.study_id is None:
            self._adopt_study()
        if phase == "report":
            ans = next((d.get("answer") for d in done if d["state"] == "completed"), None)
            self.state["final_answer"] = ans

    async def _run_phases_until(self, clients: dict[str, Any], stop: str) -> None:
        while self.state["phase"] != stop and self.state["phase"] in PHASES:
            if self._cancelled():
                self.state["status"] = "cancelled"
                return
            phase = self.state["phase"]
            await self._run_phase(clients, phase)
            if self._cancelled():
                self.state["status"] = "cancelled"
                self._save()
                return
            i = PHASES.index(phase) + 1
            self.state["phase"] = PHASES[i] if i < len(PHASES) else "done"
            self._save()

    async def _run_phases(self, clients: dict[str, Any]) -> None:
        """The agents' phases up to the coordinator's own 'close' step."""
        await self._run_phases_until(clients, "close")

    def confirm(self, wait_seconds: float = 3600) -> list[dict[str, Any]]:
        """Run each approved confirmatory candidate exactly as registered and conclude it.

        This is mechanical, so software does it: the binding fixes the candidate and the reference,
        and the verdict is the pre-registered statistical test. Idempotency keys make it safe to
        repeat after an interruption.
        """
        sid = self.study_id
        out: list[dict[str, Any]] = []
        todo = [
            h
            for h in self.lab.list_hypotheses(sid)
            if h["kind"] == "confirmatory"
            and h["review_status"] == "approved"
            and h["status"] in ("proposed", "testing")
        ]
        launched: dict[str, str | None] = {}
        for h in todo:
            hid = h["hypothesis_id"]
            b = self.lab._hypothesis(hid).get("binding") or {}
            try:
                r = self.lab.run_experiment(
                    sid,
                    f"confirmatory test of {hid}",
                    hypothesis_id=hid,
                    role="candidate",
                    idempotency_key=f"{sid}:confirm:{hid}",
                    **(b.get("candidate") or {}),
                )
                launched[hid] = r.get("run_id") or r.get("duplicate_of")
            except HypoTrekError as e:
                self.log(f"  candidate of {hid} not launched: {e}")
                out.append({"hypothesis_id": hid, "error": str(e)})
        deadline = time.monotonic() + wait_seconds
        for hid, rid in launched.items():
            st: dict[str, Any] = {}
            while rid and time.monotonic() < deadline:
                st = self.lab.run_status(rid, wait_seconds=min(30, max(1, deadline - time.monotonic())))
                if st.get("status") not in ("queued", "running"):
                    break
            b = self.lab._hypothesis(hid).get("binding") or {}
            if st.get("status") != "succeeded":
                out.append({"hypothesis_id": hid, "run_id": rid, "error": f"candidate {st.get('status')}"})
                continue
            try:
                c = self.lab.conclude_hypothesis(
                    hid, rid, b["reference_run"], "Concluded by the coordinator with the pre-registered test."
                )
                out.append(
                    {"hypothesis_id": hid, "run_id": rid, "verdict": c.get("verdict") or c.get("status")}
                )
            except HypoTrekError as e:
                out.append({"hypothesis_id": hid, "run_id": rid, "error": str(e)})
        return out

    def replicate(self, wait_seconds: float = 1800) -> list[dict[str, Any]]:
        """Run, for each concluded confirmatory hypothesis, the checks that could contradict it.

        ``governance.replication_plan`` chooses them: the candidate and its reference on a fresh
        cross-validation partition, and the candidate with another training seed when its model
        depends on the seed. Seeds come from the study id, so they are fixed before any result is
        seen and nobody can re-draw them. One partition per study, so a reference shared by several
        hypotheses is re-run once. Idempotency keys make the step safe to repeat.
        """
        from hypotrek import governance

        sid = self.study_id
        digest = hashlib.sha256(f"{sid}:replication".encode()).hexdigest()
        seed = 1 + int(digest[:6], 16)
        train_seed = 1 + int(digest[6:12], 16)
        hyps = [
            h
            for h in self.lab.list_hypotheses(sid)
            if h["kind"] == "confirmatory" and h["status"] in ("supported", "refuted", "inconclusive")
        ]
        launched: dict[str, str] = {}

        def launch(key: str, rid: str, **kw: Any) -> None:
            if key in launched:
                return
            try:
                r = self.lab.reproduce_run(rid, idempotency_key=f"{sid}:replicate:{key}", **kw)
            except HypoTrekError as e:  # e.g. the budget is spent: record it, go on
                self.log(f"  replication {key} not launched: {e}")
                return
            launched[key] = r.get("run_id") or r.get("duplicate_of")

        for h in hyps:
            v = self.lab._hypothesis(h["hypothesis_id"]).get("verdict") or {}
            checks = governance.replication_plan(self.lab, h["hypothesis_id"])["checks"]
            cand, ref = v.get("candidate_run"), v.get("reference_run")
            if "resample_robustness" in checks:
                for rid in (cand, ref):
                    if rid:
                        launch(f"{rid}:{seed}", rid, resample_seed=seed)
            if "seed_robustness" in checks and cand:
                launch(f"{cand}:seed{train_seed}", cand, seed=train_seed)
        deadline = time.monotonic() + wait_seconds
        for new in launched.values():
            while time.monotonic() < deadline:
                st = self.lab.run_status(new, wait_seconds=min(30, max(1, deadline - time.monotonic())))
                if st.get("status") not in ("queued", "running"):
                    break
        out = []
        for h in hyps:
            rs = self.lab.replication_status(h["hypothesis_id"])
            out.append(
                {
                    "hypothesis_id": h["hypothesis_id"],
                    "verdict": h["status"],
                    "status": rs["status"],
                    "replicated": rs["replicated"],
                    "required_checks": rs.get("required_checks", []),
                    "attempts": rs["attempts"],
                }
            )
        return out

    def close(self) -> dict[str, Any]:
        """The coordinator's own steps: holdout of the approved freeze, report, evidence bundle."""
        from hypotrek.evidence import export_bundle

        out: dict[str, Any] = {}
        fz = (
            self.lab.ledger.query(
                "SELECT id, run_id FROM freezes WHERE study_id = ? AND status = 'approved'", (self.study_id,)
            )
            if self.study_id
            else []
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
        if self.study_id is None:
            return {"holdout": None, "report": None, "evidence_bundle": None}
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
        result: dict[str, Any] = {"collab_id": self.collab_id}
        if self.state["phase"] == "done":
            result.update(self.state.get("result") or {})
            result["status"] = self.state["status"] = "finished"
            self._save()
            return result
        procs = start_endpoints(self.lab, self.collab_id, self.state, self.secret)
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
            if self.state["status"] != "cancelled" and self.state["phase"] == "close":
                self.log("phase close")
                self.state["close"] = self.close()
                self.state["phase"] = "report"
                self._save()
            if self.state["status"] != "cancelled":
                await self._run_phases_until(clients, "done")
        finally:
            for c in clients.values():
                with contextlib.suppress(Exception):
                    await c.close()
            stop_endpoints(procs)
        result["study_id"] = self.study_id
        if self.state["status"] != "cancelled":
            result.update(self.state.get("close") or {})
            if self.cfg.get("answer_schema"):
                result["final_answer"] = self.state.get("final_answer")
            self.state["phase"] = "done"
            self.state["status"] = "finished"
        result["status"] = self.state["status"]
        result["usage"] = self.usage_summary()
        self.state["result"] = result
        self._save()
        return result

    def run(self) -> dict[str, Any]:
        return asyncio.run(self.run_async())


def status(lab: Lab, collab_id: str) -> dict[str, Any]:
    state, _ = load_state(lab, collab_id)
    study_id = state["config"].get("study_id")
    return {
        "collab_id": collab_id,
        "study_id": study_id,
        "status": state["status"],
        "phase": state["phase"],
        "agents": [{k: a[k] for k in ("name", "kind", "model")} for a in state["config"]["agents"]],
        "lead": state["config"]["lead"],
        "tasks": lab.task_list(study_id) if study_id else [],
        "delegations": [
            {k: d[k] for k in ("phase", "agent", "kind", "state", "seconds", "a2a_task_id")}
            for d in state["delegations"]
        ],
        "result": state.get("result"),
    }
