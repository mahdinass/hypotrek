"""Verdicts must follow the evidence: no cause without its signals, and "unknown" is allowed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypotrek.causes import BY_ID, CAUSES, SIGNALS
from hypotrek.cli import main
from hypotrek.errors import HypoTrekError, NotFoundError
from hypotrek.explain import compare, explain, preflight, to_markdown, write_note

GOAL = {"metric": "val_acc", "better": "higher", "target": 0.9, "baseline": 0.5}


def make(
    path: Path,
    acc: float = 0.7,
    loss=None,
    val=None,
    goal=GOAL,
    signals: bool = True,
    layer: dict | None = None,
    row: dict | None = None,
    model: dict | None = None,
    evals: list[dict] | None = None,
) -> Path:
    """A healthy recorded run that misses its goal, unless changed."""
    path.mkdir()
    loss = loss or [0.7 * 0.97**i + 0.1 for i in range(100)] + [0.13] * 60
    val = val or [x * 1.05 for x in loss[::10]]
    static = {"layers": ["a", "b", "c"], "parameters_not_in_optimizer": [], "parameters_without_grad": []}
    run = {
        "status": "completed",
        "goal": goal,
        "config": {},
        "models": {"model": {**static, **(model or {})}},
    }
    (path / "run.json").write_text(json.dumps(run))
    rows = [{"step": i, "train_loss": x} for i, x in enumerate(loss)]
    rows += [{"step": i * 10, "val_loss": x, "val_acc": acc} for i, x in enumerate(val)]
    (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if signals:
        base = {
            "grad_norm": 0.5,
            "update_ratio": 0.004,
            "weight_norm": 5,
            "in_nonfinite": 0,
            "in_inactive": 0.05,
        }
        table = {"features": 2, "feature_mean": [0, 0], "feature_sd": [1, 1], "nonfinite": 0, "max_abs": 3}
        table |= {"feature_sd_min": 1, "feature_sd_max": 1}
        out = {
            "mean_abs": 1,
            "sd_between_samples": 0.8,
            "top_class_share": 0.6,
            "classes": 2,
            "probabilities": False,
        }
        sig = [
            {"update": u, "model": "model", "carried_grad": False, "input": table, "output": out}
            | {"layers": [{"name": n, **base, "in_rank": 20, **(layer or {})} for n in "abc"]}
            | (row or {})
            for u in range(0, 160, 5)
        ]
        ev = evals if evals is not None else [{"eval_mode": True, "eval_input": table}]
        sig += [{"update": 100, "model": "model", **e} for e in ev]
        (path / "signals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sig))
    return path


def causes(path: Path) -> list[str]:
    return [c["id"] for c in explain(path)["causes"]]


def test_a_failed_run_that_fits_nothing_is_unknown(tmp_path: Path) -> None:
    steps = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2] * 30  # noisy, no plateau, no trend
    out = explain(make(tmp_path / "r", loss=steps, val=[0.45] * 10))
    assert out["causes"] == []
    assert out["verdict"] in ("unknown", "open")
    assert out["next_test"]


def test_missing_signals_are_never_evidence(tmp_path: Path) -> None:
    out = explain(make(tmp_path / "r", signals=False))
    unseen = {f["id"] for f in out["not_recorded"]}
    assert {c.id for c in CAUSES if "layers" in c.needs or "input" in c.needs} <= unseen
    assert not unseen & {f["id"] for f in out["ruled_out"]}
    assert out["verdict"] == "open"


def test_goal_decides_whether_it_worked(tmp_path: Path) -> None:
    assert explain(make(tmp_path / "a", acc=0.95))["verdict"] == "worked"
    lower = {"metric": "val_loss", "better": "lower", "target": 0.5}
    assert explain(make(tmp_path / "b", goal=lower))["verdict"] == "worked"
    out = explain(make(tmp_path / "c", goal={}))
    assert out["goal_met"] is None and "no goal" in out["note"]


def test_a_run_that_worked_still_reports_a_bug(tmp_path: Path) -> None:
    out = explain(make(tmp_path / "r", acc=0.95, row={"carried_grad": True}))
    assert out["verdict"] == "worked"
    assert [w["id"] for w in out["warnings"]] == ["leftover_gradients"]
    assert out["causes"] == []


@pytest.mark.parametrize(
    "cause,change",
    [
        ("leftover_gradients", {"row": {"carried_grad": True}}),
        ("frozen_layers", {"model": {"parameters_not_in_optimizer": ["a.weight"]}}),
        ("steps_too_large", {"layer": {"update_ratio": 0.8}, "loss": [0.7, 3, 9, 5, 4, 6] * 20}),
        ("steps_too_small", {"layer": {"update_ratio": 1e-6}, "loss": [0.7 - 1e-4 * i for i in range(120)]}),
        ("inactive_units", {"layer": {"in_inactive": 0.97}, "loss": [0.69] * 120}),
        ("eval_in_training_mode", None),
    ],
)
def test_each_signature_is_recognized(tmp_path: Path, cause: str, change: dict | None) -> None:
    if change is None:
        table = {"features": 2, "feature_mean": [0, 0], "feature_sd": [1, 1], "nonfinite": 0, "max_abs": 3}
        change = {
            "model": {"has_dropout_or_batchnorm": True},
            "evals": [{"eval_mode": False, "eval_input": table}],
        }
    assert causes(make(tmp_path / "r", **change)) == [cause]


def edit_signals(run: Path, change) -> Path:
    rows = [json.loads(line) for line in (run / "signals.jsonl").read_text().splitlines()]
    (run / "signals.jsonl").write_text("".join(json.dumps(change(r)) + "\n" for r in rows))
    return run


def test_overflow_is_named_only_after_growth(tmp_path: Path) -> None:
    """A single bad value also ends in NaN, so NaN alone does not show that numbers grew too large."""

    def breaks(growth: float):
        def change(r: dict) -> dict:
            for la in r.get("layers", []):
                la["grad_norm"] = 0.5 * growth ** (r["update"] / 50) if r["update"] < 100 else "nan"
            return r

        return change

    assert causes(edit_signals(make(tmp_path / "grew"), breaks(1000))) == ["overflow"]
    sudden = explain(edit_signals(make(tmp_path / "sudden"), breaks(1)))
    assert sudden["causes"] == []
    assert "overflow" in {c["id"] for c in sudden["still_possible"]}


def test_a_bad_row_in_an_unsampled_batch_is_still_found(tmp_path: Path) -> None:
    run = make(tmp_path / "r", row={"bad_input_so_far": True}, layer={"grad_norm": "nan"})
    assert causes(run) == ["bad_data_values"]


def test_nothing_is_ruled_out_on_updates_that_were_never_finite(tmp_path: Path) -> None:
    out = explain(make(tmp_path / "r", layer={"grad_norm": "nan", "update_ratio": "nan"}))
    assert not {"steps_too_large", "steps_too_small"} & {f["id"] for f in out["ruled_out"]}


def test_a_huge_first_loss_does_not_hide_steps_that_are_too_large(tmp_path: Path) -> None:
    # The loss falls by over 90%, but only from a height that the first updates caused.
    loss = [5.0] + [900 * 0.93**i + 1.3 for i in range(159)]

    def first_steps(r: dict) -> dict:
        for la in r.get("layers", []):
            la["update_ratio"] = 9.0 if r["update"] < 3 else 0.0005
        return r

    out = explain(edit_signals(make(tmp_path / "r", acc=0.5, loss=loss), first_steps))
    assert [c["id"] for c in out["causes"]] == ["steps_too_large"]


def test_an_unstable_loss_is_not_called_memorizing(tmp_path: Path) -> None:
    loss = [3.0] * 10 + [0.4] * 100 + [0.9] * 50
    out = explain(make(tmp_path / "r", loss=loss, val=[2, 1, 0.8, 1, 2, 3, 3, 3, 3, 3]))
    assert "overfitting" not in {c["id"] for c in out["causes"]}


def test_fading_gradients_are_named_even_if_the_last_layers_learn(tmp_path: Path) -> None:
    def fade(r: dict) -> dict:
        for la, g in zip(r.get("layers", []), (1e-9, 1e-4, 1.0)):
            la["grad_norm"] = g
        return r

    assert causes(edit_signals(make(tmp_path / "r", acc=0.75), fade)) == ["vanishing_gradients"]


def test_overfitting_needs_validation_loss(tmp_path: Path) -> None:
    val = [0.6, 0.4, 0.35, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0, 1.1]
    assert causes(make(tmp_path / "r", val=val)) == ["overfitting"]


def test_side_effects_are_listed_under_their_cause(tmp_path: Path) -> None:
    run = make(
        tmp_path / "r",
        row={"carried_grad": True},
        layer={"update_ratio": 0.9, "in_inactive": 0.99},
        loss=[0.7, 3, 9, 5, 4, 6] * 20,
    )
    out = explain(run)
    assert [c["id"] for c in out["causes"]] == ["leftover_gradients"]
    assert {"steps_too_large", "inactive_units"} <= {s["id"] for s in out["side_effects"]}
    assert all(s["follows_from"] for s in out["side_effects"])


def test_table_of_causes_is_consistent() -> None:
    for c in CAUSES:
        assert set(c.needs) <= set(SIGNALS), c.id
        assert set(c.produces) <= set(BY_ID) - {c.id}, c.id
        assert c.test.endswith(".")
        # No two causes may each claim to produce the other.
        assert not [p for p in c.produces if c.id in BY_ID[p].produces], c.id


def test_preflight_names_blind_spots_and_the_fix(tmp_path: Path) -> None:
    out = preflight(recorded=["train_loss", "val_loss"])
    assert not out["ready"]
    assert "vanishing_gradients" in {c["id"] for c in out["could_not_explain"]}
    assert {a["signal"] for a in out["add_before_running"]} >= {"layers", "input"}
    assert preflight(recorded=list(SIGNALS))["ready"]
    assert preflight(run=make(tmp_path / "r"))["ready"]
    with pytest.raises(HypoTrekError, match="Unknown signals"):
        preflight(recorded=["gradients"])
    with pytest.raises(HypoTrekError, match="either"):
        preflight()


def test_compare_finds_the_separating_signal_and_warns_about_luck(tmp_path: Path) -> None:
    weak = [make(tmp_path / f"w{i}", layer={"in_rank": 2 + i}) for i in range(2)]
    good = [make(tmp_path / f"g{i}", layer={"in_rank": 40 + i}) for i in range(2)]
    out = compare(weak, good)
    assert out["leads"][0]["signal"].endswith("in_rank")
    assert out["leads"][0]["since_update"] == 0
    assert out["separating_signals"] == 3
    assert "33%" in out["reading"]
    with pytest.raises(HypoTrekError):
        compare(weak, [])


def test_note_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = make(tmp_path / "r", row={"carried_grad": True})
    result, note = write_note(run)
    text = note.read_text()
    assert text == to_markdown(result, "r")
    assert text.startswith("---\ntype: run\nverdict: explained\ncauses: [leftover_gradients]\n---\n# r\n")
    assert "To confirm: Call optimizer.zero_grad()" in text
    assert main(["explain", str(run)]) == 0
    assert "Gradients are not cleared" in capsys.readouterr().out
    assert main(["preflight", "--recorded", "train_loss"]) == 1
    assert "rec.watch(model, optimizer)" in capsys.readouterr().out
    with pytest.raises(NotFoundError):
        explain(tmp_path / "missing")


def test_a_line_cut_off_by_a_killed_run_is_skipped(tmp_path: Path) -> None:
    run = make(tmp_path / "r")
    with open(run / "signals.jsonl", "a") as f:
        f.write('{"update": 170, "lay')
    assert explain(run)["verdict"]


def test_the_input_that_differs_in_evaluation_is_named(tmp_path: Path) -> None:
    # Feature 0 never changes in training, so positions among the live features are not feature numbers.
    train = {"features": 4, "feature_mean": [0, 0, 0, 0], "feature_sd": [0, 1, 1, 1], "nonfinite": 0}
    train |= {"max_abs": 3, "feature_sd_min": 1, "feature_sd_max": 1}
    evals = [{"eval_mode": True, "eval_input": {**train, "feature_mean": [0, 0.1, 7.5, 0]}}]
    out = explain(make(tmp_path / "r", row={"input": train}, evals=evals))
    found = next(f for f in out["still_possible"] if f["id"] == "eval_input_differs")
    assert "Input feature 2 " in " ".join(found["evidence"]) and "7.5" in " ".join(found["evidence"])
