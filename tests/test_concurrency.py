"""Concurrency and resource-accounting regression tests.

Each race test forces the interleaving it is about instead of hoping for it: a barrier is placed
at the point where a check reads shared state, so every competing caller has read that state
before any of them writes. A correct implementation serialises the check with the write, so the
barrier times out for the caller that holds the write lock and the other caller sees its effect.
Either way the test is deterministic.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from conftest import fake_success as _fake_success
from hypotrek.errors import BudgetExceededError, HypoTrekError, IntegrityError
from hypotrek.lab import Lab

BARRIER_TIMEOUT = 2.0


class Gate:
    """Wraps a method so that up to ``parties`` concurrent callers wait for each other."""

    def __init__(self, parties: int = 2):
        self.barrier = threading.Barrier(parties)
        self.waited = 0

    def wrap(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        def inner(*args: Any, **kwargs: Any) -> Any:
            result = fn(*args, **kwargs)
            try:
                self.barrier.wait(timeout=BARRIER_TIMEOUT)
                self.waited += 1
            except threading.BrokenBarrierError:
                pass
            return result

        return inner


def race(*calls: Callable[[], Any]) -> list[Any]:
    """Run the calls in threads at once; returns results or the exceptions they raised."""
    out: list[Any] = [None] * len(calls)

    def target(i: int, fn: Callable[[], Any]) -> None:
        try:
            out[i] = fn()
        except Exception as e:
            out[i] = e

    threads = [threading.Thread(target=target, args=(i, c)) for i, c in enumerate(calls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    return out


@pytest.fixture
def iris_study(offline_lab: Lab) -> tuple[Lab, str]:
    reg = offline_lab.register_dataset("iris", "sklearn:iris")
    sid = offline_lab.create_study("s", "o", reg["dataset_id"], metric="accuracy")["study_id"]
    return offline_lab, sid


def _new_study(lab: Lab, **budget: Any) -> str:
    ds = lab.list_datasets()[0]["dataset_id"]
    return lab.create_study("s", "o", ds, metric="accuracy", budget=budget or None)["study_id"]


# ---------------------------------------------------------------------------------------------
# Admission control
# ---------------------------------------------------------------------------------------------


def test_concurrent_identical_launches_create_one_run(
    iris_study: tuple[Lab, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lab, sid = iris_study
    gate = Gate()
    monkeypatch.setattr(lab, "_budget_usage", gate.wrap(lab._budget_usage))
    a, b = race(
        lambda: lab.run_experiment(sid, "lr", model="linear"),
        lambda: lab.run_experiment(sid, "lr", model="linear"),
    )
    rows = lab.ledger.query("SELECT id FROM runs WHERE study_id = ?", (sid,))
    assert len(rows) == 1, (a, b)
    assert sum("duplicate_of" in x for x in (a, b)) == 1


def test_concurrent_launches_respect_run_budget(offline_lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    offline_lab.register_dataset("iris", "sklearn:iris")
    sid = _new_study(offline_lab, max_runs=1)
    gate = Gate()
    monkeypatch.setattr(offline_lab, "_budget_usage", gate.wrap(offline_lab._budget_usage))
    a, b = race(
        lambda: offline_lab.run_experiment(sid, "a", model="linear", seed=1),
        lambda: offline_lab.run_experiment(sid, "b", model="linear", seed=2),
    )
    assert offline_lab.ledger.scalar("SELECT COUNT(*) FROM runs WHERE study_id = ?", (sid,)) == 1
    assert sum(isinstance(x, BudgetExceededError) for x in (a, b)) == 1


def test_queued_runs_reserve_their_compute(offline_lab: Lab) -> None:
    """Runs that have not finished must hold their maximum compute, or the budget can be overspent."""
    offline_lab.register_dataset("iris", "sklearn:iris")
    sid = _new_study(offline_lab, max_compute_seconds=100, run_timeout_seconds=90)
    first = offline_lab.run_experiment(sid, "a", model="linear", seed=1)
    second = offline_lab.run_experiment(sid, "b", model="linear", seed=2)
    assert first["timeout_seconds"] + second["timeout_seconds"] <= 100
    with pytest.raises(BudgetExceededError):
        offline_lab.run_experiment(sid, "c", model="linear", seed=3)


def test_concurrent_launches_respect_compute_budget(
    offline_lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    offline_lab.register_dataset("iris", "sklearn:iris")
    sid = _new_study(offline_lab, max_compute_seconds=100, run_timeout_seconds=90)
    gate = Gate()
    monkeypatch.setattr(offline_lab, "_budget_usage", gate.wrap(offline_lab._budget_usage))
    a, b = race(
        lambda: offline_lab.run_experiment(sid, "a", model="linear", seed=1),
        lambda: offline_lab.run_experiment(sid, "b", model="linear", seed=2),
    )
    total = sum(x["timeout_seconds"] for x in (a, b) if isinstance(x, dict))
    assert total <= 100, (a, b)


def test_run_cannot_attach_to_a_hypothesis_concluded_meanwhile(
    iris_study: tuple[Lab, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lab, sid = iris_study
    hid = lab.propose_hypothesis(sid, "Gradient boosting beats the linear baseline on iris", "r")[
        "hypothesis_id"
    ]
    ref = lab.run_experiment(sid, "ref", model="linear")["run_id"]
    cand = lab.run_experiment(sid, "cand", model="hist_gradient_boosting", hypothesis_id=hid)["run_id"]
    _fake_success(lab, ref, [0.9])
    _fake_success(lab, cand, [0.95, 0.94])
    original = lab._resolve_features

    def conclude_meanwhile(*a: Any, **k: Any) -> Any:
        if lab._hypothesis(hid)["status"] not in ("supported", "refuted", "inconclusive"):
            lab.conclude_hypothesis(hid, cand, ref, "concluded by another agent meanwhile")
        return original(*a, **k)

    monkeypatch.setattr(lab, "_resolve_features", conclude_meanwhile)
    with pytest.raises(IntegrityError, match="closed"):
        lab.run_experiment(sid, "late", model="random_forest", hypothesis_id=hid)
    assert lab.ledger.scalar("SELECT COUNT(*) FROM runs WHERE hypothesis_id = ?", (hid,)) == 1


# ---------------------------------------------------------------------------------------------
# Hypothesis state transitions
# ---------------------------------------------------------------------------------------------


def test_concurrent_conclusions_record_one_verdict(
    iris_study: tuple[Lab, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lab, sid = iris_study
    hid = lab.propose_hypothesis(sid, "Gradient boosting beats the linear baseline on iris", "r")[
        "hypothesis_id"
    ]
    ref = lab.run_experiment(sid, "ref", model="linear")["run_id"]
    c1 = lab.run_experiment(sid, "c1", model="hist_gradient_boosting", hypothesis_id=hid)["run_id"]
    c2 = lab.run_experiment(sid, "c2", model="random_forest", hypothesis_id=hid)["run_id"]
    _fake_success(lab, ref, [0.90, 0.91])
    _fake_success(lab, c1, [0.99, 0.98])  # clearly better: supported
    _fake_success(lab, c2, [0.80, 0.81])  # clearly worse: refuted
    gate = Gate()
    monkeypatch.setattr(lab, "_paired_test", gate.wrap(lab._paired_test))
    a, b = race(
        lambda: lab.conclude_hypothesis(hid, c1, ref, "agent A"),
        lambda: lab.conclude_hypothesis(hid, c2, ref, "agent B"),
    )
    assert sum(isinstance(x, IntegrityError) for x in (a, b)) == 1, (a, b)
    events = lab.ledger.query(
        "SELECT * FROM events WHERE kind = 'hypothesis.concluded' AND entity_id = ?", (hid,)
    )
    assert len(events) == 1
    winner = a if isinstance(a, dict) else b
    assert lab._hypothesis(hid)["status"] == winner["verdict"]


def test_withdraw_and_conclude_cannot_both_succeed(
    iris_study: tuple[Lab, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lab, sid = iris_study
    hid = lab.propose_hypothesis(sid, "Gradient boosting beats the linear baseline on iris", "r")[
        "hypothesis_id"
    ]
    ref = lab.run_experiment(sid, "ref", model="linear")["run_id"]
    cand = lab.run_experiment(sid, "c", model="hist_gradient_boosting")["run_id"]
    _fake_success(lab, ref, [0.90, 0.91])
    _fake_success(lab, cand, [0.99, 0.98])
    gate = Gate()
    monkeypatch.setattr(lab, "_paired_test", gate.wrap(lab._paired_test))
    orig_hyp = lab._hypothesis

    def hyp(hid_: str) -> dict[str, Any]:
        out = orig_hyp(hid_)
        if threading.current_thread().name.startswith("withdraw"):
            with contextlib.suppress(threading.BrokenBarrierError):
                gate.barrier.wait(timeout=BARRIER_TIMEOUT)
        return out

    monkeypatch.setattr(lab, "_hypothesis", hyp)
    results: dict[str, Any] = {}

    def conclude() -> None:
        try:
            results["conclude"] = lab.conclude_hypothesis(hid, cand, ref, "r")
        except Exception as e:
            results["conclude"] = e

    def withdraw() -> None:
        try:
            results["withdraw"] = lab.withdraw_hypothesis(hid, "the experiment could not be run at all")
        except Exception as e:
            results["withdraw"] = e

    t1 = threading.Thread(target=conclude, name="conclude")
    t2 = threading.Thread(target=withdraw, name="withdraw")
    t1.start()
    t2.start()
    t1.join(60)
    t2.join(60)
    assert sum(isinstance(v, HypoTrekError) for v in results.values()) == 1, results
    kinds = [
        e["kind"]
        for e in lab.ledger.query("SELECT kind FROM events WHERE entity_id = ? ORDER BY seq", (hid,))
    ]
    assert kinds.count("hypothesis.concluded") + kinds.count("hypothesis.withdrawn") == 1


# ---------------------------------------------------------------------------------------------
# Holdout
# ---------------------------------------------------------------------------------------------


def test_concurrent_holdout_requests_respect_budget(
    offline_lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    offline_lab.register_dataset("iris", "sklearn:iris")
    sid = _new_study(offline_lab, max_holdout_evaluations=1)
    r1 = offline_lab.run_experiment(sid, "a", model="linear", seed=1)["run_id"]
    r2 = offline_lab.run_experiment(sid, "b", model="linear", seed=2)["run_id"]
    _fake_success(offline_lab, r1, [0.9])
    _fake_success(offline_lab, r2, [0.91])
    gate = Gate()
    monkeypatch.setattr(offline_lab, "_budget_usage", gate.wrap(offline_lab._budget_usage))
    why = "This is the final candidate selected on cross-validation evidence."
    a, b = race(
        lambda: offline_lab.holdout_evaluate(r1, why, wait_seconds=0),
        lambda: offline_lab.holdout_evaluate(r2, why, wait_seconds=0),
    )
    assert offline_lab.ledger.scalar("SELECT COUNT(*) FROM holdout_evals") == 1, (a, b)
    assert sum(isinstance(x, BudgetExceededError) for x in (a, b)) == 1


def test_concurrent_holdout_requests_for_one_run_create_one_evaluation(
    iris_study: tuple[Lab, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lab, sid = iris_study
    r1 = lab.run_experiment(sid, "a", model="linear")["run_id"]
    _fake_success(lab, r1, [0.9])
    gate = Gate()
    monkeypatch.setattr(lab, "_budget_usage", gate.wrap(lab._budget_usage))
    why = "This is the final candidate selected on cross-validation evidence."
    race(
        lambda: lab.holdout_evaluate(r1, why, wait_seconds=0),
        lambda: lab.holdout_evaluate(r1, why, wait_seconds=0),
    )
    assert lab.ledger.scalar("SELECT COUNT(*) FROM holdout_evals") == 1


# ---------------------------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------------------------


def test_exports_and_failed_runs_count_against_compute(iris_study: tuple[Lab, str]) -> None:
    lab, sid = iris_study
    run = lab.run_experiment(sid, "a", model="linear")["run_id"]
    _fake_success(lab, run, [0.9])  # 1.0 s
    failed = lab.run_experiment(sid, "b", model="linear", seed=5)["run_id"]
    with lab.ledger.tx() as con:
        con.execute("UPDATE runs SET status = 'failed', compute_seconds = 7.0 WHERE id = ?", (failed,))
    lab.export_model(run, wait_seconds=0)
    with lab.ledger.tx() as con:
        con.execute("UPDATE models SET status = 'succeeded', compute_seconds = 5.0")
    usage = lab._budget_usage(lab._study(sid))
    assert usage["compute_seconds"]["used"] == pytest.approx(13.0)


def test_idempotency_key_returns_the_original_launch(iris_study: tuple[Lab, str]) -> None:
    lab, sid = iris_study
    a = lab.run_experiment(sid, "a", model="linear", idempotency_key="msg-1")
    b = lab.run_experiment(sid, "a", model="linear", idempotency_key="msg-1")
    assert b["run_id"] == a["run_id"] and b.get("idempotent_replay") is True
    with pytest.raises(IntegrityError, match="idempotency"):
        lab.run_experiment(sid, "different", model="random_forest", idempotency_key="msg-1")
    assert lab.ledger.scalar("SELECT COUNT(*) FROM runs WHERE study_id = ?", (sid,)) == 1


def test_lab_wide_compute_limit(offline_lab: Lab) -> None:
    offline_lab.register_dataset("iris", "sklearn:iris")
    offline_lab.config["settings"]["lab_limits"] = {"max_compute_seconds": 50}
    s1 = _new_study(offline_lab, run_timeout_seconds=40)
    s2 = _new_study(offline_lab, run_timeout_seconds=40)
    a = offline_lab.run_experiment(s1, "a", model="linear")
    b = offline_lab.run_experiment(s2, "b", model="linear")
    assert a["timeout_seconds"] + b["timeout_seconds"] <= 50
    with pytest.raises(BudgetExceededError, match="lab"):
        offline_lab.run_experiment(s2, "c", model="linear", seed=9)


# ---------------------------------------------------------------------------------------------
# Several processes
# ---------------------------------------------------------------------------------------------

_LAUNCHER = """
import sys, json
from hypotrek.lab import Lab
lab = Lab.open(sys.argv[1], create=False, actor=sys.argv[3])
lab._spawn_worker = lambda *a, **k: None
out = []
for seed in range(int(sys.argv[4]), int(sys.argv[4]) + 4):
    try:
        out.append(lab.run_experiment(sys.argv[2], f"s{seed}", model="linear", seed=seed)["run_id"])
    except Exception as e:
        out.append(type(e).__name__)
print(json.dumps(out))
"""


def test_processes_racing_for_runs_never_exceed_budget(offline_lab: Lab, tmp_path: Path) -> None:
    offline_lab.register_dataset("iris", "sklearn:iris")
    sid = _new_study(offline_lab, max_runs=5)
    script = tmp_path / "launch.py"
    script.write_text(_LAUNCHER, encoding="utf-8")
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(offline_lab.root), sid, f"agent{i}", str(i * 10)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(4)
    ]
    outs = [p.communicate(timeout=300) for p in procs]
    for p, (_, err) in zip(procs, outs):
        assert p.returncode == 0, err
    launched = [x for o, _ in outs for x in json.loads(o) if x.startswith("run_")]
    assert len(launched) == 5
    assert offline_lab.ledger.scalar("SELECT COUNT(*) FROM runs WHERE study_id = ?", (sid,)) == 5
    assert offline_lab.verify()["ok"]


def test_event_chain_survives_concurrent_writers(iris_study: tuple[Lab, str]) -> None:
    lab, sid = iris_study
    race(*[lambda i=i: lab.add_note(sid, f"note {i}") for i in range(12)])
    assert lab.verify()["ok"]
