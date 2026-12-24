"""The adviser: which change to try next, learned from the notes of earlier setups."""

import json
import math
import random

import pytest

from hypotrek.adviser import FEW, advise, draft, shape, tell
from hypotrek.brain import base_log, main, notes, save
from hypotrek.why import before, check_plan, conclude


def earlier(n=16, luck=0):
    """Dropout helps where the gap between the losses is large. Width always helps a little."""
    r, out = random.Random(luck), []
    for _ in range(n):
        gap, rows = r.choice([1.1, 1.2, 3.0, 4.0]), r.randint(200, 9000)
        log = shape([{"train_loss": [1.0, 0.5], "val_loss": [1.0, 0.5 * gap]}])
        for name, gain in (("dropout", 0.1 if gap > 2 else -0.1), ("wider", 0.02)):
            gain += r.gauss(0, 0.005)
            effect = "helps" if gain > 0 else "hurts"
            note = {"run": name, "change": f"More {name}", "gain": gain, "effect": effect, "log": log}
            out.append(note | {"setup": {"rows": rows, "data": r.choice("ab"), "fixed": True}})
    return out


@pytest.mark.parametrize(("val", "best"), [(1.75, "dropout"), (0.55, "wider")])
def test_the_advice_depends_on_what_the_base_version_logged(val, best):
    today = shape([{"train_loss": [1.0, 0.5], "val_loss": [1.0, val]}])
    found = advise(earlier(), {"rows": 1000, "data": "a", "fixed": True}, today)
    assert found[0]["run"] == best
    dropout = next(f for f in found if f["run"] == "dropout")
    assert "val_loss" in dropout["relation"]["fact"]
    assert dropout["relation"]["today_high"] == (val > 1)
    assert f"Try first: {best}" in tell(found, "acc", 16)


def test_no_relation_is_named_when_there_is_none():
    named = 0
    for luck in range(20):
        r, made = random.Random(luck), earlier(12, luck)
        for n in made:
            n["gain"] = r.gauss(0, 0.1)
        named += sum(f["relation"] is not None for f in advise(made, {"rows": 1000, "data": "a"}, {}))
    assert named <= 9  # 1 in 10 of 40 is expected


def test_few_notes_give_the_average_and_missing_facts_do_no_harm():
    few = earlier(FEW - 1)
    found = advise(few, {"other": "x"}, {})
    for f in found:
        mean = sum(n["gain"] for n in few if n["run"] == f["run"]) / (FEW - 1)
        assert f["expected"] == pytest.approx(mean) and f["relation"] is None
    assert all(math.isfinite(f["expected"]) for f in advise(earlier(), {"other": "x"}, {}))
    assert "fewer than" in tell(found, "acc", FEW - 1)
    assert advise([], {"rows": 1}, {}) == []
    assert "No earlier changes" in tell([], "acc", 0)


def test_one_collapsed_run_does_not_decide():
    made = earlier()
    next(n for n in made if n["run"] == "wider")["gain"] = -1e6
    wider = next(f for f in advise(made, {"rows": 1000}, {}) if f["run"] == "wider")
    assert wider["expected"] > -0.1


def test_when_nothing_is_expected_to_help_that_is_said():
    made = [n | {"gain": -abs(n["gain"])} for n in earlier()]
    assert "None of these" in tell(advise(made, {"rows": 1000}, {}), "acc", 16)


def test_the_next_map_starts_from_earlier_maps():
    plan = draft(advise(earlier(), {"rows": 1000}, {}), "acc", "higher")
    text = before(check_plan(plan))
    assert "From earlier maps: helped in 16 of 16 setups and hurt in 0." in text


def test_from_notes_to_the_next_map(tmp_path, capsys):
    plan = {
        "question": "Why?",
        "metric": "acc",
        "base": "old",
        "against": "new",
        "seeds": [0, 1, 2],
        "reasons": [{"title": "Noise", "run": "noise", "change": "Add noise"}],
    }
    for i in range(3):
        rows = ["run,seed,acc,loss"]
        for name, y in {"old": 0.7, "new": 0.8, "noise": 0.8 + i / 100}.items():
            rows += [f"{name},{s},{y + s / 1000 - early},{1 + early}" for s in range(3) for early in (0.1, 0)]
        table = tmp_path / f"r{i}.csv"
        table.write_text("\n".join(rows))
        result, log = conclude(plan, [table]), base_log([table], "old", [0, 1, 2])
        save(check_plan(plan), result, {"rows": 100 * i}, tmp_path / "brain", log)
    first = notes(tmp_path / "brain")[0]
    assert first["log"]["loss"] == {"end": 1.0, "lowest": 1.0, "highest": 1.1, "before": 1.1}
    (tmp_path / "setup.json").write_text('{"rows": 250}')
    ask = [
        "next",
        "--setup",
        str(tmp_path / "setup.json"),
        "--brain",
        str(tmp_path / "brain"),
        "--metric",
        "acc",
    ]
    ask += ["--map", str(tmp_path / "why.json"), "--log", str(tmp_path / "r0.csv")]
    assert main(ask) == 2  # which of the three versions is today's?
    assert "--base" in capsys.readouterr().err
    assert main([*ask, "--base", "old"]) == 0
    out = capsys.readouterr().out
    assert "Learned from 3 earlier setups" in out and "Try first: noise." in out
    assert check_plan(json.loads((tmp_path / "why.json").read_text()))["reasons"][0]["run"] == "noise"
    assert main([*ask, "--base", "old"]) == 2  # a map is never overwritten
