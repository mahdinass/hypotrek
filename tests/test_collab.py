"""Collaboration over A2A: the protocol surface of an agent endpoint, agent identities through MCP,
and a complete two-agent study run by the coordinator with endpoints in separate processes."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("a2a")
httpx = pytest.importorskip("httpx")

from mcp import Client  # noqa: E402

from hypotrek.collab import a2a_client, orchestrator  # noqa: E402
from hypotrek.collab.a2a_server import build_agent_card, serve  # noqa: E402
from hypotrek.errors import IntegrityError  # noqa: E402
from hypotrek.evidence import verify_bundle  # noqa: E402
from hypotrek.lab import Lab  # noqa: E402
from hypotrek.server import build_server  # noqa: E402

TOKEN = "t" * 32
FIXTURE = Path(__file__).parent / "helpers" / "a2a_fixture_agent.py"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def endpoint():
    """A fixture agent served over HTTP by a separate process."""
    port = _port()
    env = {**os.environ, "HYPOTREK_A2A_TOKEN": TOKEN}
    proc = subprocess.Popen(
        [sys.executable, str(FIXTURE), str(port)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            if httpx.get(url + "/.well-known/agent-card.json", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(proc.stdout.read().decode() if proc.stdout else "endpoint exited")
        time.sleep(0.1)
    yield url
    proc.kill()
    proc.wait(timeout=10)


def test_agent_card_is_public_and_declares_bearer_auth(endpoint: str) -> None:
    card = httpx.get(endpoint + "/.well-known/agent-card.json", timeout=5).json()
    assert card["name"] == "fixture"
    assert card["supportedInterfaces"][0]["protocolBinding"] == "JSONRPC"
    assert card["supportedInterfaces"][0]["protocolVersion"] == "1.0"
    assert {s["name"] for s in card["skills"]} == {"explore", "review"}
    assert card["securitySchemes"]["bearer"]["httpAuthSecurityScheme"]["scheme"] == "Bearer"
    assert card["securityRequirements"] == [{"schemes": {"bearer": {}}}]


def test_requests_without_the_bearer_token_are_refused(endpoint: str) -> None:
    body = {"jsonrpc": "2.0", "id": 1, "method": "GetTask", "params": {"id": "x"}}
    assert httpx.post(endpoint + "/", json=body, timeout=5).status_code == 401
    wrong = {"Authorization": "Bearer " + "u" * 32}
    assert httpx.post(endpoint + "/", json=body, headers=wrong, timeout=5).status_code == 401


@pytest.mark.anyio
async def test_task_lifecycle_duplicates_rejection_and_cancellation(endpoint: str) -> None:
    client = a2a_client.AgentClient(endpoint, TOKEN)
    try:
        card = await client.connect()
        assert client.skills() == ["explore", "review"] and card.name == "fixture"

        done = await a2a_client.delegate(
            client, "fixture", {"kind": "explore", "echo": "hi"}, 30, poll_seconds=0.1
        )
        assert done.state == "completed"
        assert done.result["answer"] == {"summary": "did explore", "echo": "hi"}
        assert done.result["usage"]["input_tokens"] == 7
        assert [s for _, s in done.timeline][-1] == "completed"

        # Re-delivering the same message does not run the task again.
        again = await a2a_client.delegate(client, "fixture", {"kind": "explore"}, 30, done.message_id, 0.1)
        assert again.state == "rejected" and again.result == {"duplicate_of": done.a2a_task_id}

        # A task kind the agent does not offer is rejected; a failing task fails with its error.
        bad = await a2a_client.delegate(client, "fixture", {"kind": "finalize"}, 30, poll_seconds=0.1)
        assert bad.state == "rejected"
        failed = await a2a_client.delegate(
            client, "fixture", {"kind": "review", "fail": True}, 30, poll_seconds=0.1
        )
        assert failed.state == "failed" and failed.result["error"] == "asked to fail"

        # A task that overruns its deadline is cancelled on the endpoint.
        slow = await a2a_client.delegate(
            client, "fixture", {"kind": "explore", "sleep": 30}, 1.0, poll_seconds=0.1
        )
        assert slow.state == "timeout"
        final = await client.get(slow.a2a_task_id)
        assert a2a_client.STATE_NAMES[final.status.state] == "canceled"

        # Cancellation on request.
        tid, mid = await client.send({"kind": "explore", "sleep": 30})
        flag = {"stop": False}
        follow = asyncio.create_task(
            a2a_client.follow(client, "fixture", tid, mid, 60, 0.1, should_cancel=lambda: flag["stop"])
        )
        await asyncio.sleep(0.5)
        flag["stop"] = True
        res = await follow
        assert res.state == "cancelled"
    finally:
        await client.close()


def test_endpoints_refuse_non_loopback_addresses() -> None:
    with pytest.raises(SystemExit, match="non-loopback"):
        serve(None, "0.0.0.0", 1)  # type: ignore[arg-type]
    card = build_agent_card("a", "b", "http://127.0.0.1:1/", ["review"])
    assert [s.name for s in card.skills] == ["review"]


# ----------------------------------------------------------------------------------------------
# Identities through MCP
# ----------------------------------------------------------------------------------------------
async def _call(client: Client, name: str, args: dict[str, Any]) -> Any:
    res = await client.call_tool(name, args)
    sc = res.structured_content
    out = sc["result"] if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return res.is_error, (out if not res.is_error else res.content[0].text)


@pytest.mark.anyio
async def test_mcp_server_acts_as_the_token_s_agent(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Lab, "_spawn_worker", lambda self, kind, entity_id, **kw: None)
    lab.register_dataset("iris", "sklearn:iris")
    sid = lab.create_study("t", "o", "iris", "accuracy", governance_settings="managed")["study_id"]
    tok_a = lab.add_agent("ana", ["hypothesize", "experiment", "review"])["token"]
    tok_b = lab.add_agent("ben", ["review"])["token"]
    root = str(lab.root)
    async with Client(build_server(root, actor="spoofed", agent_token=tok_a)) as a:
        err, me = await _call(a, "agents_list", {})
        assert not err and me["you"]["name"] == "ana"
        err, run = await _call(
            a, "experiment_run", {"study_id": sid, "name": "base", "model": "dummy", "idempotency_key": "k1"}
        )
        assert not err
        err, again = await _call(
            a, "experiment_run", {"study_id": sid, "name": "base", "model": "dummy", "idempotency_key": "k1"}
        )
        assert again["idempotent_replay"] and again["run_id"] == run["run_id"]
    assert lab._run(run["run_id"])["actor"] == "ana"
    async with Client(build_server(root, agent_token=tok_b)) as b:
        err, msg = await _call(b, "experiment_run", {"study_id": sid, "name": "x", "model": "linear"})
        assert err and "capabilit" in msg
        err, brief = await _call(b, "study_brief", {"study_id": sid})
        assert not err and brief
    async with Client(build_server(root, agent_token="htk_not_a_token")) as c:
        err, msg = await _call(c, "lab_overview", {})
        assert err and "not valid" in msg
    with pytest.raises(IntegrityError):
        lab.authenticate("htk_not_a_token")


# ----------------------------------------------------------------------------------------------
# A whole collaborative study
# ----------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_two_agents_collaborate_end_to_end_over_a2a(lab: Lab) -> None:
    """The full protocol: every agent in every phase."""
    lab.register_dataset("iris", "sklearn:iris")
    sid = lab.create_study(
        "Collab",
        "Does a tree model beat the majority baseline?",
        "iris",
        "accuracy",
        governance_settings="managed",
    )["study_id"]
    agents = [
        orchestrator.AgentSpec("alpha", "scripted", timeout_minutes=5),
        orchestrator.AgentSpec("beta", "scripted", timeout_minutes=5),
    ]
    setup = orchestrator.init_collaboration(
        lab, sid, agents, answer_schema={"type": "object"}, protocol="full"
    )
    secrets = json.loads((Path(setup["collab_dir"]) / "secrets.json").read_text(encoding="utf-8"))
    assert setup["lead"] == "alpha" and len(secrets["agents"]) == 2
    with pytest.raises(Exception, match="already has a collaboration"):
        orchestrator.init_collaboration(lab, sid, agents)

    result = orchestrator.Coordinator(lab.root, sid, poll_seconds=0.3, log=lambda m: None).run()
    assert result["status"] == "finished", result
    status = orchestrator.status(lab, sid)
    assert status["phase"] == "done"
    states = {(d["phase"], d["agent"]): d["state"] for d in status["delegations"]}
    assert set(states.values()) == {"completed"}, states
    assert {p for p, _ in states} == {
        "explore",
        "review",
        "confirm",
        "finalize",
        "freeze_review",
        "report",
    }
    # Replication is the coordinator's own step, on fresh folds, with no agent session.
    assert {r["hypothesis_id"] for r in orchestrator.load_state(lab, sid)[0]["replications"]} == {
        h["hypothesis_id"] for h in lab.list_hypotheses(sid)
    }

    # The board mirrors every A2A task, attributed to the agent that did it.
    tasks = lab.task_list(sid)
    assert len(tasks) == len(states) and all(t["external_id"] and t["status"] == "completed" for t in tasks)

    # Each agent's hypothesis was approved by the other, run, concluded, and replicated on resampled
    # folds by the coordinator, against the reference re-run on the same folds.
    hyps = lab.list_hypotheses(sid)
    assert len(hyps) == 2 and {h["status"] for h in hyps} == {"supported"}
    for h in hyps:
        rep = lab.replication_status(h["hypothesis_id"])
        assert rep["replicated"], rep
        assert all(a["actor"] != h["actor"] for a in rep["attempts"])
        assert {a["check"] for a in rep["attempts"] if a["designated"]} >= {"resample_robustness"}
        reviewers = {
            r["actor"]
            for r in lab.ledger.query("SELECT actor FROM reviews WHERE target_id = ?", (h["hypothesis_id"],))
        }
        assert reviewers and h["actor"] not in reviewers
    st = lab.study_status(sid)
    assert {f["status"] for f in st["findings"]} == {"confirmed"}
    assert st["final_candidate"][0]["status"] == "approved"

    # The coordinator evaluated the frozen candidate once, then wrote the report and the bundle.
    assert result["holdout"]["status"] == "succeeded"
    assert result["holdout"]["run_id"] == st["final_candidate"][0]["run_id"]
    # The lead's structured final answer comes after the holdout, in the 'report' phase.
    assert result["final_answer"]["final_run_id"] == st["final_candidate"][0]["run_id"]
    report = Path(result["report"]).read_text(encoding="utf-8")
    for section in ("## Collaboration and governance", "### Reviews", "### Replication", "### Task board"):
        assert section in report
    check = verify_bundle(result["evidence_bundle"])
    assert check["ok"], check
    with zipfile.ZipFile(result["evidence_bundle"]) as z:
        names = set(z.namelist())
        assert {
            "records/reviews.json",
            "records/freezes.json",
            "records/tasks.json",
            "records/agents.json",
        } <= names
        assert "token" not in z.read("records/agents.json").decode()
    assert lab.verify()["ok"]

    # Resuming a finished collaboration does no new research work.
    before = len(lab.ledger.query("SELECT id FROM runs WHERE study_id = ?", (sid,)))
    orchestrator.Coordinator(lab.root, sid, poll_seconds=0.3, log=lambda m: None).run()
    assert len(lab.ledger.query("SELECT id FROM runs WHERE study_id = ?", (sid,))) == before


def test_cancel_stops_a_collaboration_before_its_next_phase(lab: Lab) -> None:
    lab.register_dataset("iris", "sklearn:iris")
    sid = lab.create_study("C", "o", "iris", "accuracy", governance_settings="managed")["study_id"]
    orchestrator.init_collaboration(
        lab, sid, [orchestrator.AgentSpec("a", "scripted"), orchestrator.AgentSpec("b", "scripted")]
    )
    coord = orchestrator.Coordinator(lab.root, sid, poll_seconds=0.2, log=lambda m: None)
    orchestrator.request_cancel(lab, sid)
    # run() clears a stale cancel flag first; simulate a cancel arriving once it is running.
    original = coord._run_phases

    async def cancelled_then_run(clients: dict[str, Any]) -> None:
        orchestrator.request_cancel(lab, sid)
        await original(clients)

    coord._run_phases = cancelled_then_run  # type: ignore[method-assign]
    result = coord.run()
    assert result["status"] == "cancelled"
    assert lab.task_list(sid) == []
    assert orchestrator.status(lab, sid)["status"] == "cancelled"


def test_collaboration_needs_managed_governance_and_two_agents(lab: Lab) -> None:
    lab.register_dataset("iris", "sklearn:iris")
    open_sid = lab.create_study("C", "o", "iris", "accuracy")["study_id"]
    with pytest.raises(Exception, match="managed governance"):
        orchestrator.init_collaboration(
            lab, open_sid, [orchestrator.AgentSpec("a", "scripted"), orchestrator.AgentSpec("b", "scripted")]
        )
    sid = lab.create_study("C2", "o", "iris", "accuracy", governance_settings="managed")["study_id"]
    with pytest.raises(Exception, match="at least two"):
        orchestrator.init_collaboration(lab, sid, [orchestrator.AgentSpec("a", "scripted")])
    with pytest.raises(Exception, match="unique"):
        orchestrator.init_collaboration(
            lab, sid, [orchestrator.AgentSpec("a", "scripted"), orchestrator.AgentSpec("a", "scripted")]
        )


def test_a_collaboration_without_a_study_starts_with_the_leads_setup(lab: Lab) -> None:
    agents = [orchestrator.AgentSpec("lead", "scripted"), orchestrator.AgentSpec("partner", "scripted")]
    setup = orchestrator.init_collaboration(
        lab,
        None,
        agents,
        lead="lead",
        answer_schema={"type": "object"},
        collab_id="cb_setup1",
        protocol="full",
    )
    state, secret = orchestrator.load_state(lab, "cb_setup1")
    assert state["phase"] == "setup" and setup["collab_id"] == "cb_setup1"
    cfg, ident = state["config"], {a: v["identity"] for a, v in secret["agents"].items()}
    assert orchestrator.plan_phase(lab, cfg, ident, "setup") == [("lead", "setup")]
    assert orchestrator.plan_phase(lab, cfg, ident, "report") == [("lead", "report")]

    # The lead creates the managed study under its own identity, as its setup task would.
    as_lead = Lab.open(lab.root, create=False)
    as_lead.authenticate(secret["agents"]["lead"]["lab_token"])
    as_lead.register_dataset("iris", "sklearn:iris")
    sid = as_lead.create_study("S", "o", "iris", "accuracy", governance_settings="managed")["study_id"]

    coord = orchestrator.Coordinator(lab.root, "cb_setup1", log=lambda m: None)
    assert coord.study_id is None
    coord._adopt_study()
    assert coord.study_id == sid == coord.cfg["study_id"]
    assert orchestrator.plan_phase(lab, coord.cfg, ident, "explore") == [
        ("lead", "explore"),
        ("partner", "explore"),
    ]
    # Without a final-answer schema there is no report phase.
    cfg2 = {**coord.cfg, "answer_schema": None}
    assert orchestrator.plan_phase(lab, cfg2, ident, "report") == []


def test_legacy_state_files_with_a_phase_index_still_load(lab: Lab) -> None:
    lab.register_dataset("iris", "sklearn:iris")
    sid = lab.create_study("C", "o", "iris", "accuracy", governance_settings="managed")["study_id"]
    agents = [orchestrator.AgentSpec("a", "scripted"), orchestrator.AgentSpec("b", "scripted")]
    setup = orchestrator.init_collaboration(lab, sid, agents)
    p = Path(setup["collab_dir"]) / "state.json"
    st = json.loads(p.read_text(encoding="utf-8"))
    st["phase"] = 2
    del st["config"]["collab_id"]
    p.write_text(json.dumps(st), encoding="utf-8")
    state, _ = orchestrator.load_state(lab, sid)
    assert state["phase"] == "confirm" and state["config"]["collab_id"] == sid


def test_the_adaptive_protocol_uses_a_second_agent_only_where_needed(lab: Lab) -> None:
    lab.register_dataset("iris", "sklearn:iris")
    sid = lab.create_study(
        "Adaptive",
        "Does a tree model beat the majority baseline?",
        "iris",
        "accuracy",
        governance_settings="managed",
    )["study_id"]
    agents = [
        orchestrator.AgentSpec("alpha", "scripted", timeout_minutes=5),
        orchestrator.AgentSpec("beta", "scripted", timeout_minutes=5),
    ]
    orchestrator.init_collaboration(lab, sid, agents, answer_schema={"type": "object"})
    result = orchestrator.Coordinator(lab.root, sid, poll_seconds=0.3, log=lambda m: None).run()
    assert result["status"] == "finished", result
    status = orchestrator.status(lab, sid)
    sessions = [(d["phase"], d["agent"], d["kind"]) for d in status["delegations"]]
    # The lead investigates alone; the critic reviews the plans and the final candidate; software
    # confirms and replicates; no revision round because nothing drew an objection.
    assert sessions == [
        ("explore", "alpha", "investigate"),
        ("review", "beta", "critique"),
        ("finalize", "alpha", "finalize"),
        ("freeze_review", "beta", "final_review"),
        ("report", "alpha", "report"),
    ], sessions
    state, _ = orchestrator.load_state(lab, sid)
    assert [c.get("verdict") for c in state["confirmations"]] == ["supported"]
    hyps = lab.list_hypotheses(sid)
    assert len(hyps) == 1 and hyps[0]["status"] == "supported"
    cand = lab._run(lab._hypothesis(hyps[0]["hypothesis_id"])["verdict"]["candidate_run"])
    assert cand["actor"].startswith("coordinator")  # run exactly as registered, by software
    rep = lab.replication_status(hyps[0]["hypothesis_id"])
    assert rep["status"] == "replicated", rep
    st = lab.study_status(sid)
    assert {f["status"] for f in st["findings"]} == {"confirmed"}
    assert result["holdout"]["status"] == "succeeded"
    # The critic saw the software dossier.
    critique = next(d for d in state["delegations"] if d["kind"] == "critique")
    row = lab.ledger.query("SELECT * FROM tasks WHERE id = ?", (critique["task_id"],))[0]
    assert "Software dossier" in json.dumps(row, default=str)


def test_an_adaptive_collaboration_without_a_study_starts_with_the_leads_investigation(lab: Lab) -> None:
    agents = [orchestrator.AgentSpec("lead", "scripted"), orchestrator.AgentSpec("critic", "scripted")]
    orchestrator.init_collaboration(lab, None, agents, lead="lead", collab_id="cb_adapt1")
    state, secret = orchestrator.load_state(lab, "cb_adapt1")
    cfg, ident = state["config"], {a: v["identity"] for a, v in secret["agents"].items()}
    assert state["phase"] == "explore" and cfg["protocol"] == "adaptive"
    assert orchestrator.plan_phase(lab, cfg, ident, "explore") == [("lead", "investigate")]
    assert "dataset_register" in orchestrator.build_prompt(lab, cfg, "lead", "investigate")
    with pytest.raises(Exception, match="replicates in software"):
        orchestrator.init_collaboration(lab, None, agents, collab_id="cb_adapt2", replication="agents")
