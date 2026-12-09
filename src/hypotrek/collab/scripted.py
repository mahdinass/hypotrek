"""A deterministic stand-in for a research agent.

It acts on the lab through the same authenticated API an LLM agent's MCP server uses, with its own
agent token, so it exercises identities, the A2A protocol, the task board and every governance gate
end to end without a model. Its "research" is fixed: one baseline, one pre-registered confirmatory
hypothesis, honest reviews of whatever is waiting for it. It is a protocol fixture, not a scientist,
and nothing it produces is evidence about any dataset.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

from hypotrek.lab import Lab

# Each scripted agent proposes a different candidate so their work does not overlap.
CANDIDATES = [
    {"model": "random_forest", "params": {"n_estimators": 60, "max_depth": 4}},
    {"model": "extra_trees", "params": {"n_estimators": 60}},
    {"model": "decision_tree", "params": {"max_depth": 3}},
]
BASELINE = {"model": "dummy", "params": {}}


def _wait(lab: Lab, run_id: str, cancel: threading.Event, limit: float = 600) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        out = lab.run_status(run_id, wait_seconds=2)
        if out["status"] not in ("queued", "running"):
            return out
        if cancel.is_set():
            lab.cancel_run(run_id)
            raise InterruptedError("cancelled")
    raise TimeoutError(run_id)


def _answer(summary: str, **ids: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "summary": summary,
        "hypothesis_ids": [],
        "run_ids": [],
        "review_ids": [],
        "finding_ids": [],
        "freeze_ids": [],
        "concerns": [],
    }
    out.update(ids)
    return out


def run_task(payload: dict[str, Any], cancel: threading.Event, token: str | None = None) -> dict[str, Any]:
    lab = Lab.open(Path(payload["lab"]), create=False)
    lab.authenticate(token or os.environ["HYPOTREK_AGENT_TOKEN"])
    me = lab.actor
    sid = payload["study_id"]
    kind = payload["kind"]
    index = int(payload.get("agent_index", 0))
    key = f"{payload.get('task_id', kind)}"

    # The adaptive protocol's tasks map onto the same scripted behaviour.
    if kind in ("critique", "final_review"):
        kind = "review"
    if kind == "investigate":
        kind = "explore"
    if kind == "refinalize":
        kind = "finalize"

    if kind == "explore":
        base = lab.run_experiment(sid, f"{me} baseline", **BASELINE, idempotency_key=f"{key}:base")
        rid = base.get("run_id") or base.get("duplicate_of")
        _wait(lab, rid, cancel)
        cand = dict(CANDIDATES[index % len(CANDIDATES)])
        h = lab.propose_hypothesis(
            sid,
            f"A {cand['model']} classifier beats the majority-class baseline in accuracy.",
            "Tree ensembles can model the interactions between petal measurements.",
            expect="improvement",
            kind="confirmatory",
            plan={"candidate": cand, "reference_run": rid},
            idempotency_key=f"{key}:hyp",
        )
        return _answer(
            "Ran a baseline and registered one confirmatory hypothesis.",
            run_ids=[rid],
            hypothesis_ids=[h["hypothesis_id"]],
        )

    if kind == "review":
        reviewed = []
        for h in lab.list_hypotheses(sid):
            if h["review_status"] == "pending" and h["actor"] != me:
                rv = lab.review_submit(
                    "hypothesis",
                    h["hypothesis_id"],
                    "approve",
                    "The plan names one candidate and a succeeded reference; the test is specified.",
                )
                reviewed.append(rv["review_id"])
        for f in lab.ledger.query("SELECT id, actor FROM findings WHERE study_id = ?", (sid,)):
            done = lab.ledger.query("SELECT 1 FROM reviews WHERE target_id = ? AND actor = ?", (f["id"], me))
            if f["actor"] != me and not done:
                rv = lab.review_submit(
                    "finding", f["id"], "approve", "The cited evidence supports the statement."
                )
                reviewed.append(rv["review_id"])
        for fz in lab.ledger.query(
            "SELECT id, actor FROM freezes WHERE study_id = ? AND status = 'pending'", (sid,)
        ):
            if fz["actor"] != me:
                rv = lab.review_submit(
                    "freeze",
                    fz["id"],
                    "approve",
                    "The frozen run is the best confirmed candidate and was chosen before the holdout.",
                )
                reviewed.append(rv["review_id"])
        return _answer(f"Reviewed {len(reviewed)} items.", review_ids=reviewed)

    if kind == "confirm":
        runs, hyps, finds = [], [], []
        for h in lab.list_hypotheses(sid):
            if h["actor"] != me or h["kind"] != "confirmatory" or h["review_status"] != "approved":
                continue
            if h["status"] not in ("proposed", "testing"):
                continue
            hid = h["hypothesis_id"]
            b = h["binding"]
            out = lab.run_experiment(
                sid,
                f"{me} confirm {hid}",
                hypothesis_id=hid,
                role="candidate",
                idempotency_key=f"{key}:{hid}",
                **b["candidate"],
            )
            rid = out.get("run_id") or out.get("duplicate_of")
            _wait(lab, rid, cancel)
            c = lab.conclude_hypothesis(
                hid, rid, b["reference_run"], "Concluded by the pre-registered paired test."
            )
            runs.append(rid)
            hyps.append(hid)
            f = lab.record_finding(
                sid,
                f"{b['candidate_model']} vs baseline: {c['verdict']}.",
                evidence_runs=[rid],
                evidence_hypotheses=[hid],
                idempotency_key=f"{key}:f:{hid}",
            )
            finds.append(f["finding_id"])
        return _answer(
            f"Ran and concluded {len(hyps)} confirmatory hypotheses.",
            run_ids=runs,
            hypothesis_ids=hyps,
            finding_ids=finds,
        )

    if kind == "replicate":
        runs = []
        for h in lab.list_hypotheses(sid):
            if h["actor"] == me or h["status"] not in ("supported", "refuted"):
                continue
            v = h["verdict"]
            out = lab.reproduce_run(
                v["candidate_run"], seed=1000 + index, idempotency_key=f"{key}:{h['hypothesis_id']}"
            )
            rid = out.get("run_id") or out.get("duplicate_of")
            _wait(lab, rid, cancel)
            runs.append(rid)
        sub = run_task({**payload, "kind": "review"}, cancel, token)
        return _answer(
            f"Replicated {len(runs)} results; {sub['summary']}", run_ids=runs, review_ids=sub["review_ids"]
        )

    if kind == "finalize":
        run_task({**payload, "kind": "review"}, cancel, token)  # findings waiting for this agent first
        # Concluded hypotheses of this agent without a finding (the coordinator ran the test).
        cited = {
            x
            for f in lab.ledger.query("SELECT evidence FROM findings WHERE study_id = ?", (sid,))
            for x in (f["evidence"] or {}).get("hypotheses", [])
        }
        for h in lab.list_hypotheses(sid):
            if (
                h["actor"] == me
                and h["status"] in ("supported", "refuted", "inconclusive")
                and (h["hypothesis_id"] not in cited)
            ):
                v = lab._hypothesis(h["hypothesis_id"])["verdict"]
                lab.record_finding(
                    sid,
                    f"{h['statement']} Verdict: {h['status']}.",
                    evidence_runs=[v["candidate_run"]],
                    evidence_hypotheses=[h["hypothesis_id"]],
                    idempotency_key=f"{key}:f:{h['hypothesis_id']}",
                )
        best, score = None, None
        metric = lab._study(sid)["metric"]
        for h in lab.list_hypotheses(sid):
            if h["status"] != "supported":
                continue
            r = lab._run(h["verdict"]["candidate_run"])
            m = (r.get("metrics") or {}).get(metric, {}).get("mean")
            if m is not None and (score is None or m > score):
                best, score = r["id"], m
        if best is None:
            return _answer("No supported candidate to freeze.", concerns=["nothing was supported"])
        fz = lab.candidate_freeze(
            best, "Highest mean score among the supported, replicated confirmatory candidates."
        )
        return _answer("Froze the final candidate.", freeze_ids=[fz["freeze_id"]], run_ids=[best])

    if kind == "report":
        st = lab.study_status(sid)
        fz = (st.get("final_candidate") or [{}])[0]
        return {"final_run_id": fz.get("run_id"), "summary": "Final answer of the scripted team."}

    raise ValueError(f"The scripted agent does not handle '{kind}' tasks.")


def runner(token: str | None = None) -> Any:
    def run(
        payload: dict[str, Any], cancel: threading.Event
    ) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
        t0 = time.monotonic()
        try:
            ans = run_task(payload, cancel, token)
            return ans, {"wall_seconds": round(time.monotonic() - t0, 1), "scripted": True}, None
        except InterruptedError:
            return None, {"wall_seconds": round(time.monotonic() - t0, 1)}, "cancelled"
        except Exception as e:  # the coordinator records the failure on the task board
            return None, {"wall_seconds": round(time.monotonic() - t0, 1)}, f"{type(e).__name__}: {e}"

    return run
