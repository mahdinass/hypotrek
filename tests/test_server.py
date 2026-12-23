"""The MCP surface: schemas, errors, prompts, and a workflow driven entirely through tools."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters

from hypotrek.server import build_server

EXPECTED_TOOLS = {
    "lab_overview",
    "models_catalog",
    "dataset_register",
    "dataset_list",
    "dataset_profile",
    "study_create",
    "study_status",
    "hypothesis_propose",
    "hypothesis_list",
    "hypothesis_conclude",
    "hypothesis_withdraw",
    "study_audit",
    "model_export",
    "model_predict",
    "model_list",
    "experiment_run",
    "run_status",
    "run_list",
    "run_cancel",
    "run_reproduce",
    "runs_compare",
    "run_diagnose",
    "holdout_evaluate",
    "finding_record",
    "note_add",
    "knowledge_search",
    "study_report",
    "ledger_verify",
    # training runs outside the lab
    "training_preflight",
    "training_explain",
    "training_compare",
    # 0.3: collaboration
    "study_brief",
    "overlap_check",
    "review_submit",
    "candidate_freeze",
    "replication_status",
    "task_list",
    "agents_list",
}


async def call(client: Client, name: str, args: dict[str, Any] | None = None) -> Any:
    res = await client.call_tool(name, args or {})
    assert not res.is_error, res.content
    sc = res.structured_content
    return sc["result"] if isinstance(sc, dict) and set(sc) == {"result"} else sc


@pytest.mark.anyio
async def test_tools_schemas_and_errors(tmp_path: Path) -> None:
    async with Client(build_server(str(tmp_path / "lab"), actor="pytest")) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == EXPECTED_TOOLS
        for t in tools.values():
            assert t.description and len(t.description) > 30
            assert "ctx" not in t.input_schema.get("properties", {})
        assert tools["lab_overview"].annotations.read_only_hint is True
        res = await client.call_tool("dataset_profile", {"dataset": "missing"})
        assert res.is_error
        assert "Unknown dataset" in res.content[0].text
        res = await client.call_tool("models_catalog", {"tsk": "binary"})
        assert res.is_error and "unknown argument(s) ['tsk']" in res.content[0].text
        assert "optional ['task']" in res.content[0].text
        prompt = await client.get_prompt("research_session", {"objective": "Find churn drivers"})
        assert "Find churn drivers" in prompt.messages[0].content.text
        resource = await client.read_resource("hypotrek://protocol")
        assert "research protocol" in resource.contents[0].text


@pytest.mark.anyio
@pytest.mark.slow
async def test_workflow_through_mcp(tmp_path: Path) -> None:
    async with Client(build_server(str(tmp_path / "lab"), actor="pytest")) as client:
        reg = await call(
            client,
            "dataset_register",
            {"name": "friedman", "source": "synthetic:friedman", "folds": 3, "repeats": 2},
        )
        assert reg["task"] == "regression"
        prof = await call(client, "dataset_profile", {"dataset": "friedman", "columns": ["x2"]})
        groups = prof["column_analysis"][0]["groups"]
        means = [g["target_mean"] for g in groups]
        assert means[0] > min(means) < means[-1]  # U-shape is visible to the agent
        top = [f["column"] for f in prof["strongest_univariate_features"][:3]]
        assert "x3" in top
        study = await call(
            client,
            "study_create",
            {"title": "Friedman", "objective": "Recover the mechanism", "dataset": "friedman"},
        )
        sid = study["study_id"]
        base = await call(
            client,
            "experiment_run",
            {"study_id": sid, "name": "linear", "model": "linear", "role": "baseline"},
        )
        hyp = await call(
            client,
            "hypothesis_propose",
            {
                "study_id": sid,
                "statement": "A squared term centred on x2 improves the linear model's RMSE",
                "rationale": "dataset_profile shows a U-shaped target response across x2 bins",
                "min_effect": 0.1,
            },
        )
        cand = await call(
            client,
            "experiment_run",
            {
                "study_id": sid,
                "name": "linear + (x2-0.5)^2",
                "model": "linear",
                "role": "candidate",
                "hypothesis_id": hyp["hypothesis_id"],
                "derived_features": {"x2_sq": "(x2 - 0.5) ** 2"},
            },
        )
        done = {}
        for rid in (base["run_id"], cand["run_id"]):
            out = await call(client, "run_status", {"run_id": rid, "wait_seconds": 50})
            while out["status"] in ("queued", "running"):
                out = await call(client, "run_status", {"run_id": rid, "wait_seconds": 50})
            assert out["status"] == "succeeded", out.get("error")
            done[rid] = out
        verdict = await call(
            client,
            "hypothesis_conclude",
            {
                "hypothesis_id": hyp["hypothesis_id"],
                "candidate_run": cand["run_id"],
                "reference_run": base["run_id"],
                "reasoning": "Compare RMSE over identical folds",
            },
        )
        assert verdict["statistical_verdict"] == "supported", verdict
        await call(
            client,
            "finding_record",
            {
                "study_id": sid,
                "statement": "The response is quadratic in x2 around 0.5",
                "evidence_hypotheses": [hyp["hypothesis_id"]],
            },
        )
        hits = await call(client, "knowledge_search", {"query": "quadratic x2"})
        assert hits["results"]
        status = await call(client, "study_status", {"study_id": sid})
        assert status["leaderboard"][0]["run_id"] == cand["run_id"]
        assert status["hypotheses"][0]["status"] == "supported"
        report = await call(client, "study_report", {"study_id": sid})
        assert "SUPPORTED" in report["markdown"]
        assert (await call(client, "ledger_verify"))["ok"]
        runs = await call(client, "run_list", {"study_id": sid})
        assert {r["run_id"] for r in runs} == {base["run_id"], cand["run_id"]}


@pytest.mark.anyio
async def test_stdio_entry_point(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hypotrek", "--lab", str(tmp_path / "lab"), "serve", "--actor", "stdio-test"],
        env={**os.environ},
    )
    async with Client(params) as client:
        overview = await call(client, "lab_overview")
        assert overview["datasets"] == []
        assert "getting_started" in overview


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _finish(client: Client, run_id: str) -> dict:
    out = await call(client, "run_status", {"run_id": run_id, "wait_seconds": 50})
    while out["status"] in ("queued", "running"):
        out = await call(client, "run_status", {"run_id": run_id, "wait_seconds": 50})
    assert out["status"] == "succeeded", out.get("error")
    return out


@pytest.mark.anyio
@pytest.mark.slow
async def test_handoff_between_agents(tmp_path: Path) -> None:
    """One client starts a study and stops mid-way; a second client picks it up from the lab alone."""
    lab = str(tmp_path / "lab")
    async with Client(build_server(lab, actor="first-agent")) as a:
        await call(
            a, "dataset_register", {"name": "bc", "source": "sklearn:breast_cancer", "folds": 3, "repeats": 1}
        )
        sid = (
            await call(a, "study_create", {"title": "BC", "objective": "Classify tumours", "dataset": "bc"})
        )["study_id"]
        base = await call(
            a, "experiment_run", {"study_id": sid, "name": "dummy", "model": "dummy", "role": "baseline"}
        )
        hyp = await call(
            a,
            "hypothesis_propose",
            {
                "study_id": sid,
                "statement": "Logistic regression beats the prior-only baseline on ROC AUC",
                "rationale": "Several features separate the classes in dataset_profile",
                "min_effect": 0.05,
            },
        )
        cand = await call(
            a,
            "experiment_run",
            {"study_id": sid, "name": "linear", "model": "linear", "hypothesis_id": hyp["hypothesis_id"]},
        )
        await call(
            a,
            "note_add",
            {
                "study_id": sid,
                "kind": "todo",
                "text": f"Conclude {hyp['hypothesis_id']} once {cand['run_id']} finishes.",
            },
        )

    async with Client(build_server(lab, actor="second-agent")) as b:
        overview = await call(b, "lab_overview")
        assert [s["study_id"] for s in overview["studies"]] == [sid]
        status = await call(b, "study_status", {"study_id": sid})
        assert any(h["hypothesis_id"] == hyp["hypothesis_id"] for h in status["hypotheses"])
        assert any(cand["run_id"] in n["text"] for n in status["todos"])
        await _finish(b, base["run_id"])
        await _finish(b, cand["run_id"])
        verdict = await call(
            b,
            "hypothesis_conclude",
            {
                "hypothesis_id": hyp["hypothesis_id"],
                "candidate_run": cand["run_id"],
                "reference_run": base["run_id"],
                "reasoning": "Picked up from the first agent's todo note",
            },
        )
        assert verdict["statistical_verdict"] == "supported"
        hold = await call(
            b,
            "holdout_evaluate",
            {
                "run_id": cand["run_id"],
                "justification": "Supported over the baseline; confirm the chosen model once",
            },
        )
        while hold["status"] in ("queued", "running"):
            hold = await call(b, "run_status", {"run_id": hold["holdout_eval_id"], "wait_seconds": 50})
        assert hold["holdout_metrics"]["roc_auc"] > 0.9
        assert (await call(b, "ledger_verify"))["ok"]
        report = (await call(b, "study_report", {"study_id": sid}))["markdown"]
        assert "first-agent" in report and "second-agent" in report
