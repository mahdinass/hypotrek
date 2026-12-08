"""Research rules enforced without executing experiments (workers are not started)."""

from __future__ import annotations

import pytest

from hypotrek.errors import BudgetExceededError, HypoTrekError, IntegrityError
from hypotrek.lab import Lab


@pytest.fixture
def study(offline_lab: Lab) -> str:
    reg = offline_lab.register_dataset("churn", "synthetic:churn")
    return offline_lab.create_study("Churn", "Find drivers of churn", reg["dataset_id"])["study_id"]


def test_metric_must_match_task(offline_lab: Lab) -> None:
    reg = offline_lab.register_dataset("iris", "sklearn:iris")
    with pytest.raises(HypoTrekError, match="not valid"):
        offline_lab.create_study("s", "o", reg["dataset_id"], metric="rmse")


def test_holdout_budget_cap(offline_lab: Lab) -> None:
    reg = offline_lab.register_dataset("iris", "sklearn:iris")
    with pytest.raises(IntegrityError):
        offline_lab.create_study("s", "o", reg["dataset_id"], budget={"max_holdout_evaluations": 50})


def test_duplicate_experiments_are_detected(offline_lab: Lab, study: str) -> None:
    a = offline_lab.run_experiment(study, "lr", model="linear")
    b = offline_lab.run_experiment(study, "lr again", model="linear")
    assert b["duplicate_of"] == a["run_id"]
    c = offline_lab.run_experiment(study, "lr seed 1", model="linear", seed=1)
    assert "run_id" in c


def test_run_budget_enforced(offline_lab: Lab) -> None:
    reg = offline_lab.register_dataset("iris", "sklearn:iris")
    sid = offline_lab.create_study("s", "o", reg["dataset_id"], budget={"max_runs": 2})["study_id"]
    offline_lab.run_experiment(sid, "a", model="linear", seed=1)
    offline_lab.run_experiment(sid, "b", model="linear", seed=2)
    with pytest.raises(BudgetExceededError):
        offline_lab.run_experiment(sid, "c", model="linear", seed=3)


def test_invalid_params_rejected(offline_lab: Lab, study: str) -> None:
    with pytest.raises(HypoTrekError, match="Invalid params"):
        offline_lab.run_experiment(study, "x", model="random_forest", params={"n_trees": 5})
    with pytest.raises(HypoTrekError, match="Unknown model"):
        offline_lab.run_experiment(study, "x", model="transformer9000")


def test_target_cannot_be_feature(offline_lab: Lab, study: str) -> None:
    with pytest.raises(IntegrityError):
        offline_lab.run_experiment(study, "x", model="linear", include_features=["churned", "age"])


def test_leakage_flagged_on_launch(offline_lab: Lab, study: str) -> None:
    out = offline_lab.run_experiment(study, "with leak", model="linear")
    assert any("leakage" in n for n in out["notes"])
    clean = offline_lab.run_experiment(
        study, "without leak", model="linear", exclude_features=["retention_offer_accepted"]
    )
    assert "notes" not in clean


def test_leaky_runs_rank_below_clean_runs(offline_lab: Lab, study: str) -> None:
    leaky = offline_lab.run_experiment(study, "with leak", model="linear")["run_id"]
    clean = offline_lab.run_experiment(
        study, "without leak", model="linear", exclude_features=["retention_offer_accepted"]
    )["run_id"]
    # Simulate finished runs: the leaky one scores far higher.
    with offline_lab.ledger.tx() as con:
        for run_id, auc in ((leaky, 0.98), (clean, 0.84)):
            con.execute(
                "UPDATE runs SET status = 'succeeded', metrics = ? WHERE id = ?",
                (f'{{"roc_auc": {{"mean": {auc}, "std": 0.01}}}}', run_id),
            )
    board = offline_lab.study_status(study)["leaderboard"]
    assert [r["run_id"] for r in board] == [clean, leaky]
    assert "warning" in board[1] and "warning" not in board[0]


@pytest.mark.parametrize(
    "expr",
    ["__import__('os').system('echo hi')", "age.__class__", "open('x')", "unknown_column + 1", "lambda: 1"],
)
def test_derived_feature_expressions_are_sandboxed(offline_lab: Lab, study: str, expr: str) -> None:
    with pytest.raises(HypoTrekError):
        offline_lab.run_experiment(study, "x", model="linear", derived_features={"f": expr})


def test_derived_feature_ok(offline_lab: Lab, study: str) -> None:
    out = offline_lab.run_experiment(
        study,
        "x",
        model="linear",
        derived_features={"calls_x_charges": "support_calls * log1p(monthly_charges)"},
    )
    assert out["status"] == "queued"


def test_code_mode_requires_build_model(offline_lab: Lab, study: str) -> None:
    with pytest.raises(HypoTrekError, match="build_model"):
        offline_lab.run_experiment(study, "x", code="def fit():\n    pass\n")
    with pytest.raises(HypoTrekError, match="syntax"):
        offline_lab.run_experiment(study, "x", code="def build_model(:\n")
    with pytest.raises(HypoTrekError, match="exactly one"):
        offline_lab.run_experiment(
            study, "x", model="linear", code="def build_model(p, s):\n    return None\n"
        )


def test_hypothesis_similarity_and_refutation_warning(offline_lab: Lab, study: str) -> None:
    h1 = offline_lab.propose_hypothesis(
        study, "Support calls interact with contract type to drive churn", "profile shows it"
    )
    assert "similar_existing_hypotheses" not in h1
    h2 = offline_lab.propose_hypothesis(
        study, "Support calls interact with the contract type to drive customer churn", "again"
    )
    assert h2["similar_existing_hypotheses"][0]["hypothesis_id"] == h1["hypothesis_id"]


def test_conclude_requires_succeeded_runs(offline_lab: Lab, study: str) -> None:
    h = offline_lab.propose_hypothesis(study, "Gradient boosting beats the linear baseline here", "nonlinear")
    a = offline_lab.run_experiment(study, "a", model="linear")
    b = offline_lab.run_experiment(study, "b", model="hist_gradient_boosting")
    with pytest.raises(HypoTrekError, match="succeeded"):
        offline_lab.conclude_hypothesis(h["hypothesis_id"], b["run_id"], a["run_id"], "r")


def test_findings_need_evidence(offline_lab: Lab, study: str) -> None:
    with pytest.raises(IntegrityError):
        offline_lab.record_finding(study, "Tenure matters", [], [])


def test_knowledge_search_ranks_relevant_items(offline_lab: Lab, study: str) -> None:
    offline_lab.add_note(
        study, "Month-to-month contracts churn far more than two-year contracts", "observation"
    )
    offline_lab.add_note(study, "Remember to try calibration later", "todo")
    offline_lab.propose_hypothesis(study, "Contract length moderates the effect of support calls", "notes")
    res = offline_lab.knowledge_search("contract churn")
    assert res["results"][0]["type"] in ("note", "hypothesis")
    assert all("contract" in (r.get("text") or r.get("statement") or "").lower() for r in res["results"][:2])


def test_study_status_hints_missing_baseline(offline_lab: Lab, study: str) -> None:
    status = offline_lab.study_status(study)
    assert any("baseline" in h for h in status["hints"])
