"""The brain: conclusions with their setup, and which of them need a new test today."""

import json

import pytest

from hypotrek.brain import HOLDS, RECHECK, check, main, notes, save
from hypotrek.why import check_plan, conclude

PLAN = {
    "question": "Why?",
    "metric": "acc",
    "base": "old",
    "against": "new",
    "seeds": [0, 1, 2],
    "reasons": [{"title": n, "run": n, "change": f"Only {n}"} for n in ("noise", "width")],
}
SETUP = {"train_rows": 400, "lr": 0.001}


def conclusion(tmp_path, noise=0.8):
    rows = ["run,seed,acc"]
    for n, y in {"old": 0.7, "new": 0.8, "noise": noise, "width": 0.7}.items():
        rows += [f"{n},{s},{y + s / 1000 + (0.002 * (-1) ** s if n == 'width' else 0)}" for s in range(3)]
    (tmp_path / "r.csv").write_text("\n".join(rows))
    return conclude(PLAN, [tmp_path / "r.csv"])


def test_a_conclusion_expires_when_the_setup_changes(tmp_path):
    brain = tmp_path / "brain"
    save(check_plan(PLAN), conclusion(tmp_path), SETUP, brain)
    assert {n["run"]: n["effect"] for n in notes(brain)} == {"noise": "helps", "width": "no clear effect"}
    assert {n["status"] for n in check(brain, SETUP)} == {HOLDS}
    now = SETUP | {"train_rows": 8000}
    found = check(brain, now)
    assert {n["status"] for n in found} == {RECHECK}
    assert found[0]["differs"] == {"train_rows": (400, 8000)}
    # Tested again today: the new note speaks, and the old one stays on disk.
    save(check_plan(PLAN), conclusion(tmp_path, noise=0.6), now, brain)
    assert {n["run"]: (n["effect"], n["status"]) for n in check(brain, now)}["noise"] == ("hurts", HOLDS)
    assert len(notes(brain)) == 4


def test_a_setting_that_was_never_noted_does_not_make_a_conclusion_expire(tmp_path):
    save(check_plan(PLAN), conclusion(tmp_path), SETUP, tmp_path / "brain")
    found = check(tmp_path / "brain", SETUP | {"model": "mlp"})
    assert {(n["status"], tuple(n["missing"])) for n in found} == {(HOLDS, ("model",))}
    assert {n["status"] for n in check(tmp_path / "brain", {"model": "mlp"})} == {RECHECK}


def test_command_line(tmp_path, capsys):
    conclusion(tmp_path)
    for name, data in (
        ("why.json", PLAN),
        ("setup.json", SETUP),
        ("now.json", {"train_rows": 1}),
        ("bad.json", {}),
    ):
        (tmp_path / name).write_text(json.dumps(data))
    where = ["--brain", str(tmp_path / "brain")]
    save_it = ["save", str(tmp_path / "why.json"), str(tmp_path / "r.csv"), "--setup"]
    assert main([*save_it, str(tmp_path / "setup.json"), *where]) == 0
    assert main(["check", "--setup", str(tmp_path / "now.json"), *where]) == 0
    text = capsys.readouterr().out
    assert "noise: helps, acc by 0.1. Check again." in text
    assert "train_rows was 400, now 1." in text
    assert "described only then or only now: lr." in text
    assert '{"title": "noise still matters today", "run": "noise", "change": "Only noise"}' in text
    assert main(["check", "--setup", str(tmp_path / "bad.json"), *where]) == 2


@pytest.mark.parametrize("text", ["ends --> here", "two -- dashes", "ünï"])
def test_any_text_survives_in_a_note(tmp_path, text):
    save(check_plan(PLAN), conclusion(tmp_path), {"note": text}, tmp_path / "brain")
    assert notes(tmp_path / "brain")[0]["setup"] == {"note": text}


def test_a_note_broken_by_hand_is_skipped(tmp_path):
    (tmp_path / "x.md").write_text("# mine\n<!-- hypotrek {oops -->\n")
    assert notes(tmp_path) == []
