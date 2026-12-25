"""Managed studies: identities, capabilities and machine-enforced research gates."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from conftest import fake_success as _fake_success

from hypotrek.errors import HypoTrekError, IntegrityError
from hypotrek.lab import Lab
from hypotrek.lab import ledger as ledger_mod

WHY = "Selected on cross-validation; this is the frozen final candidate for confirmation."


def _open(root: Path, token: str | None = None) -> Lab:
    lab = Lab.open(root, create=False)
    lab._spawn_worker = lambda *a, **k: None  # type: ignore[method-assign]
    if token:
        lab.authenticate(token)
    return lab


@pytest.fixture
def team(offline_lab: Lab) -> dict[str, Any]:
    """A managed study with a coordinator, two researchers and a reviewer-only agent."""
    owner = offline_lab
    reg = owner.register_dataset("iris", "sklearn:iris")
    sid = owner.create_study(
        "Managed",
        "Which model generalizes best?",
        reg["dataset_id"],
        metric="accuracy",
        governance_settings="managed",
    )["study_id"]
    tokens = {
        "coord": owner.add_agent("coord", ["coordinate", "review"])["token"],
        "alice": owner.add_agent("alice", ["hypothesize", "experiment", "review", "replicate"])["token"],
        "bob": owner.add_agent("bob", ["hypothesize", "experiment", "review", "replicate"])["token"],
        "critic": owner.add_agent("critic", ["review"])["token"],
    }
    labs = {k: _open(owner.root, t) for k, t in tokens.items()}
    return {"sid": sid, "labs": labs, "tokens": tokens, "owner": owner}


def _baseline(team: dict[str, Any]) -> str:
    a = team["labs"]["alice"]
    ref = a.run_experiment(team["sid"], "baseline", model="linear", role="baseline")["run_id"]
    _fake_success(a, ref, [0.90, 0.91])
    return ref


def test_managed_study_requires_an_identity(team: dict[str, Any]) -> None:
    with pytest.raises(IntegrityError, match="authenticated agent"):
        team["owner"].run_experiment(team["sid"], "x", model="linear")


def test_capabilities_are_enforced(team: dict[str, Any]) -> None:
    with pytest.raises(IntegrityError, match="capabilities"):
        team["labs"]["critic"].run_experiment(team["sid"], "x", model="linear")
    with pytest.raises(IntegrityError, match="capabilities"):
        team["labs"]["critic"].propose_hypothesis(team["sid"], "A forest beats the linear model here", "r")


def test_revoked_and_unknown_tokens_are_refused(team: dict[str, Any]) -> None:
    team["owner"].add_agent("temp", ["review"])
    with pytest.raises(IntegrityError, match="not valid"):
        _open(team["owner"].root, "htk_not-a-real-token")
    tok = team["owner"].add_agent("temp2", ["review"])["token"]
    from hypotrek.lab import governance

    governance.revoke_agent(team["owner"], "temp2")
    with pytest.raises(IntegrityError, match="not valid"):
        _open(team["owner"].root, tok)


def test_confirmatory_workflow_is_enforced(team: dict[str, Any]) -> None:
    sid, alice, bob = team["sid"], team["labs"]["alice"], team["labs"]["bob"]
    ref = _baseline(team)
    with pytest.raises(HypoTrekError, match="plan"):
        alice.propose_hypothesis(sid, "A random forest beats the linear baseline", "r", kind="confirmatory")
    plan = {"candidate": {"model": "random_forest", "seed": 1}, "reference_run": ref}
    h = alice.propose_hypothesis(
        sid,
        "A random forest beats the linear baseline",
        "nonlinear boundaries",
        kind="confirmatory",
        plan=plan,
    )
    hid = h["hypothesis_id"]
    assert h["review_status"] == "pending"
    # Not before independent approval.
    with pytest.raises(IntegrityError, match="approved"):
        alice.run_experiment(sid, "rf", model="random_forest", seed=1, role="candidate", hypothesis_id=hid)
    with pytest.raises(IntegrityError, match="own work"):
        alice.review_submit("hypothesis", hid, "approve", "I checked my own plan and it looks fine to me.")
    bob.review_submit("hypothesis", hid, "approve", "Plan is specific; reference is the tuned baseline.")
    # Only the registered experiment can be the candidate.
    with pytest.raises(IntegrityError, match="not the experiment registered"):
        alice.run_experiment(sid, "rf2", model="random_forest", seed=2, role="candidate", hypothesis_id=hid)
    cand = alice.run_experiment(sid, "rf", model="random_forest", seed=1, role="candidate", hypothesis_id=hid)
    assert alice._run(cand["run_id"])["evidence_class"] == "confirmatory"
    _fake_success(alice, cand["run_id"], [0.97, 0.98])
    other = alice.run_experiment(sid, "gb", model="hist_gradient_boosting", role="exploration")["run_id"]
    _fake_success(alice, other, [0.99, 0.99])
    with pytest.raises(IntegrityError, match="registered candidate"):
        alice.conclude_hypothesis(hid, other, ref, "swapping in a better run")
    with pytest.raises(IntegrityError, match="statistical verdict"):
        alice.conclude_hypothesis(
            hid,
            cand["run_id"],
            ref,
            "r",
            verdict="inconclusive",
            override_reason="I would rather call it inconclusive for now.",
        )
    out = alice.conclude_hypothesis(hid, cand["run_id"], ref, "forest is better")
    assert out["verdict"] == "supported" and out["kind"] == "confirmatory"


def test_confirmatory_cannot_register_a_known_result(team: dict[str, Any]) -> None:
    sid, alice = team["sid"], team["labs"]["alice"]
    ref = _baseline(team)
    alice.run_experiment(sid, "rf seen", model="random_forest", seed=1)
    with pytest.raises(IntegrityError, match="already run"):
        alice.propose_hypothesis(
            sid,
            "A random forest beats the linear baseline",
            "r",
            kind="confirmatory",
            plan={"candidate": {"model": "random_forest", "seed": 1}, "reference_run": ref},
        )


def test_findings_need_independent_review_and_replication(team: dict[str, Any]) -> None:
    sid, alice, bob = team["sid"], team["labs"]["alice"], team["labs"]["bob"]
    ref = _baseline(team)
    hid = alice.propose_hypothesis(sid, "A random forest beats the linear baseline", "r")["hypothesis_id"]
    cand = alice.run_experiment(sid, "rf", model="random_forest", role="candidate", hypothesis_id=hid)[
        "run_id"
    ]
    _fake_success(alice, cand, [0.97, 0.98])
    alice.conclude_hypothesis(hid, cand, ref, "better")
    f = alice.record_finding(sid, "Forests beat linear models on iris", [cand], [hid], "high")
    assert f["status"] == "provisional"
    status = lambda: next(  # noqa: E731
        x for x in alice.study_status(sid)["findings"] if x["finding_id"] == f["finding_id"]
    )["status"]
    assert status() == "provisional"
    bob.review_submit("finding", f["finding_id"], "approve", "Checked the paired test and the fold scores.")
    assert status() == "reviewed, awaiting replication"
    rep = bob.reproduce_run(cand, seed=7)["run_id"]
    assert bob._run(rep)["evidence_class"] == "independent_seed_robustness"
    _fake_success(bob, rep, [0.97, 0.96])
    # A random forest needs both checks: another training seed and a fresh partition.
    state = alice.replication_status(hid)
    assert state["status"] == "pending" and state["missing_checks"] == ["resample_robustness"]
    assert status() == "reviewed, awaiting replication"
    for run, scores in ((cand, [0.96, 0.97]), (ref, [0.90, 0.90])):
        r = bob.reproduce_run(run, resample_seed=5)["run_id"]
        _fake_success(bob, r, scores, splits_hash="resampled-5")
    assert alice.replication_status(hid)["status"] == "replicated"
    assert status() == "confirmed"


def test_holdout_needs_an_independently_approved_freeze_and_is_used_once(team: dict[str, Any]) -> None:
    _sid, alice, coord, critic = (
        team["sid"],
        team["labs"]["alice"],
        team["labs"]["coord"],
        team["labs"]["critic"],
    )
    ref = _baseline(team)
    with pytest.raises(IntegrityError, match="capabilities"):
        alice.holdout_evaluate(ref, WHY, wait_seconds=0)
    with pytest.raises(IntegrityError, match="frozen"):
        coord.holdout_evaluate(ref, WHY, wait_seconds=0)
    fz = coord.candidate_freeze(ref, WHY)
    assert fz["status"] == "pending"
    with pytest.raises(IntegrityError, match="own work"):
        coord.review_submit("freeze", fz["freeze_id"], "approve", "Approving my own freeze is not allowed.")
    with pytest.raises(IntegrityError, match="frozen"):
        coord.holdout_evaluate(ref, WHY, wait_seconds=0)
    critic.review_submit("freeze", fz["freeze_id"], "approve", "Candidate chosen before any holdout access.")
    with pytest.raises(IntegrityError, match="already has a final candidate"):
        coord.candidate_freeze(ref, WHY)
    he = coord.holdout_evaluate(ref, WHY, wait_seconds=0)
    assert coord.ledger.get("holdout_evals", he["holdout_eval_id"])["independent"] == 1


def test_open_studies_flag_reuse_of_a_revealed_holdout(offline_lab: Lab) -> None:
    reg = offline_lab.register_dataset("iris", "sklearn:iris")
    sid = offline_lab.create_study(
        "s", "o", reg["dataset_id"], metric="accuracy", budget={"max_holdout_evaluations": 3}
    )["study_id"]
    r1 = offline_lab.run_experiment(sid, "a", model="linear", seed=1)["run_id"]
    r2 = offline_lab.run_experiment(sid, "b", model="linear", seed=2)["run_id"]
    _fake_success(offline_lab, r1, [0.9])
    _fake_success(offline_lab, r2, [0.9])
    first = offline_lab.holdout_evaluate(r1, WHY, wait_seconds=0)
    second = offline_lab.holdout_evaluate(r2, WHY, wait_seconds=0)
    assert offline_lab.ledger.get("holdout_evals", first["holdout_eval_id"])["independent"] == 1
    row = offline_lab.ledger.get("holdout_evals", second["holdout_eval_id"])
    assert row["independent"] == 0 and any("not an independent" in n for n in row["notes"])


def test_open_studies_keep_v02_behaviour(offline_lab: Lab) -> None:
    """No identity needed, self-approval is irrelevant, and exploratory work is unchanged."""
    reg = offline_lab.register_dataset("iris", "sklearn:iris")
    sid = offline_lab.create_study("s", "o", reg["dataset_id"], metric="accuracy")["study_id"]
    h = offline_lab.propose_hypothesis(sid, "A random forest beats the linear baseline", "r")
    assert h["kind"] == "exploratory"
    offline_lab.run_experiment(
        sid, "rf", model="random_forest", role="candidate", hypothesis_id=h["hypothesis_id"]
    )


def test_tasks_board_and_brief(team: dict[str, Any]) -> None:
    sid, coord, alice, bob = team["sid"], team["labs"]["coord"], team["labs"]["alice"], team["labs"]["bob"]
    t = coord.task_create(
        sid, "explore", "Find a strong baseline", {"focus": "baselines"}, assigned_to="alice"
    )
    again = coord.task_create(
        sid, "explore", "Find a strong baseline", {}, assigned_to="alice", task_id=t["task_id"]
    )
    assert again.get("idempotent_replay")
    with pytest.raises(IntegrityError, match="coordinator or the assigned"):
        bob.task_update(t["task_id"], "working")
    alice.task_update(t["task_id"], "working")
    alice.task_update(t["task_id"], "completed", result={"run_ids": []})
    with pytest.raises(IntegrityError, match="cannot go"):
        alice.task_update(t["task_id"], "working")
    _baseline(team)
    alice.propose_hypothesis(sid, "A random forest beats the linear baseline", "r")
    b = bob.study_brief(sid)
    assert b["hypotheses"] and b["leaderboard"]
    ov = bob.overlap_check(
        sid, statement="Random forest beats linear baseline", experiment={"model": "linear"}
    )
    assert ov["identical_runs"] and ov["similar_hypotheses"]


def test_v2_labs_are_migrated_to_v3(tmp_path: Path) -> None:
    lab = Lab.open(tmp_path / "lab")
    reg = lab.register_dataset("iris", "sklearn:iris")
    sid = lab.create_study("s", "o", reg["dataset_id"])["study_id"]
    lab._spawn_worker = lambda *a, **k: None  # type: ignore[method-assign]
    rid = lab.run_experiment(sid, "a", model="linear")["run_id"]
    # Turn the database back into a version 2 one: drop the version 3 tables and columns.
    con = sqlite3.connect(lab.paths.db)
    for t in ("agents", "idempotency", "reviews", "freezes", "tasks"):
        con.execute(f"DROP TABLE {t}")
    for table, cols in {
        "runs": ("reserved_seconds", "evidence_class"),
        "models": ("reserved_seconds",),
        "studies": ("governance",),
        "hypotheses": ("kind", "binding", "review_status"),
        "findings": ("status",),
        "holdout_evals": ("reserved_seconds", "independent", "freeze_id"),
    }.items():
        for c in cols:
            con.execute(f"ALTER TABLE {table} DROP COLUMN {c}")
    con.execute("UPDATE meta SET value = '2' WHERE key = 'schema_version'")
    con.commit()
    con.close()
    lab2 = Lab.open(tmp_path / "lab")
    assert lab2.ledger.scalar("SELECT value FROM meta WHERE key = 'schema_version'") == str(
        ledger_mod.SCHEMA_VERSION
    )
    assert lab2._run(rid)["reserved_seconds"] == lab2._run(rid)["spec"]["timeout_seconds"]
    assert lab2._budget_usage(lab2._study(sid))["compute_seconds"]["reserved"] > 0
    assert lab2.verify()["ok"]


def test_resampled_replication_is_paired_with_the_reference_on_the_same_folds(team: dict[str, Any]) -> None:
    sid, alice, bob = team["sid"], team["labs"]["alice"], team["labs"]["bob"]
    ref = _baseline(team)
    hid = alice.propose_hypothesis(sid, "Boosting beats the linear baseline", "r")["hypothesis_id"]
    cand = alice.run_experiment(
        sid, "hgb", model="hist_gradient_boosting", role="candidate", hypothesis_id=hid
    )["run_id"]
    _fake_success(alice, cand, [0.97, 0.98])
    alice.conclude_hypothesis(hid, cand, ref, "better")

    rep = bob.reproduce_run(cand, resample_seed=5)["run_id"]
    assert bob._run(rep)["spec"]["resample_seed"] == 5
    assert bob._run(rep)["evidence_class"] == "independent_resample_robustness"
    _fake_success(bob, rep, [0.96, 0.97], splits_hash="resampled-5")
    # The candidate's re-run cannot be compared with the reference's original folds.
    state = alice.replication_status(hid)
    assert not state["replicated"] and state["attempts"][0]["verdict"] is None

    ref_rep = bob.reproduce_run(ref, resample_seed=5)["run_id"]
    _fake_success(bob, ref_rep, [0.90, 0.90], splits_hash="resampled-5")
    state = alice.replication_status(hid)
    assert state["replicated"]
    assert state["attempts"][0]["resampled"] and state["attempts"][0]["reference_run"] == ref_rep


def test_a_replication_budget_keeps_replications_out_of_the_run_budget(offline_lab: Lab) -> None:
    lab = offline_lab
    lab.register_dataset("iris", "sklearn:iris")
    sid = lab.create_study("B", "o", "iris", "accuracy", budget={"max_runs": 1, "max_replication_runs": 1})[
        "study_id"
    ]
    run = lab.run_experiment(sid, "base", model="linear", role="baseline")["run_id"]
    _fake_success(lab, run, [0.9])
    usage = lab._budget_usage(lab._study(sid))
    assert usage["runs"]["used"] == 1 and usage["replication_runs"] == {"used": 0, "limit": 1}
    lab.reproduce_run(run, resample_seed=3)  # allowed although max_runs is spent
    usage = lab._budget_usage(lab._study(sid))
    assert usage["runs"]["used"] == 1 and usage["replication_runs"]["used"] == 1
    with pytest.raises(Exception, match="Replication budget exhausted"):
        lab.reproduce_run(run, resample_seed=4)
    with pytest.raises(Exception, match="Run budget exhausted"):
        lab.run_experiment(sid, "more", model="dummy")


def _deterministic_claim(team: dict[str, Any]) -> tuple[str, str, str]:
    sid, alice = team["sid"], team["labs"]["alice"]
    ref = _baseline(team)
    hid = alice.propose_hypothesis(sid, "Boosting beats the linear baseline", "r")["hypothesis_id"]
    cand = alice.run_experiment(
        sid, "hgb", model="hist_gradient_boosting", role="candidate", hypothesis_id=hid
    )["run_id"]
    _fake_success(alice, cand, [0.97, 0.98])
    alice.conclude_hypothesis(hid, cand, ref, "better")
    return hid, cand, ref


def test_replication_can_contradict_a_supported_hypothesis(team: dict[str, Any]) -> None:
    sid, alice, bob = team["sid"], team["labs"]["alice"], team["labs"]["bob"]
    hid, cand, ref = _deterministic_claim(team)
    assert alice._hypothesis(hid)["status"] == "supported"
    f = alice.record_finding(sid, "Boosting beats linear models", [cand], [hid], "high")
    bob.review_submit("finding", f["finding_id"], "approve", "Checked the paired test and the fold scores.")
    # On a fresh partition the advantage disappears.
    for run, scores in ((cand, [0.90, 0.91]), (ref, [0.91, 0.90])):
        r = bob.reproduce_run(run, resample_seed=9)["run_id"]
        _fake_success(bob, r, scores, splits_hash="resampled-9")
    state = alice.replication_status(hid)
    assert state["status"] == "contradicted" and not state["replicated"]
    assert state["attempts"][0]["verdict"] != "supported" and not state["attempts"][0]["agrees"]
    found = next(x for x in alice.study_status(sid)["findings"] if x["finding_id"] == f["finding_id"])
    assert found["status"] == "contradicted by replication"


def test_a_later_favourable_rerun_does_not_replace_the_designated_attempt(team: dict[str, Any]) -> None:
    alice, bob = team["labs"]["alice"], team["labs"]["bob"]
    hid, cand, ref = _deterministic_claim(team)
    for seed, scores in ((9, [0.90, 0.91]), (10, [0.97, 0.98])):
        for run, sc in ((cand, scores), (ref, [0.91, 0.90])):
            r = bob.reproduce_run(run, resample_seed=seed)["run_id"]
            _fake_success(bob, r, sc, splits_hash=f"resampled-{seed}")
    state = alice.replication_status(hid)
    assert state["status"] == "contradicted"
    assert [a["designated"] for a in state["attempts"]] == [True, False]


def test_reruns_that_cannot_fail_are_not_replication(team: dict[str, Any]) -> None:
    alice, bob = team["labs"]["alice"], team["labs"]["bob"]
    hid, cand, _ref = _deterministic_claim(team)
    plan = alice.replication_status(hid)
    assert plan["required_checks"] == ["resample_robustness"]
    assert [x["check"] for x in plan["not_available"]] == ["seed_robustness"]
    # An exact rerun is a reproducibility check, reported separately.
    exact = bob.reproduce_run(cand)["run_id"]
    _fake_success(bob, exact, [0.97, 0.98])
    # A deterministic model refitted with another seed gives the same scores: not informative.
    seeded = bob.reproduce_run(cand, seed=99)["run_id"]
    _fake_success(bob, seeded, [0.97, 0.98])
    state = alice.replication_status(hid)
    assert state["status"] == "pending" and not state["replicated"]
    assert state["reproducibility"][0]["reproduced"]
    assert [a["informative"] for a in state["attempts"]] == [False]
