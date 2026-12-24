"""The failure map: every cause has a place in it, and a project's own risks are checked like the rest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypotrek.causes import BY_ID, SIGNALS
from hypotrek.errors import HypoTrekError
from hypotrek.explain import explain, preflight
from hypotrek.failure_map import SEEN_AS, SIGNAL_NAMES, SYMPTOMS, build_map, check_risks, to_html, write_map
from test_explain import make

RISK = {
    "title": "Some cells are in both training and validation",
    "seen_as": "too_good",
    "log": "cells_in_both",
    "bad_when": "> 0",
    "test": "Split by cell and count the overlap.",
}


def with_risk(run: Path, value: float | str | None, **change: str) -> Path:
    data = json.loads((run / "run.json").read_text())
    data["risks"] = check_risks([RISK | change])
    (run / "run.json").write_text(json.dumps(data))
    if value is not None:
        with open(run / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": 0, "cells_in_both": value}) + "\n")
    return run


def test_every_cause_and_signal_is_on_the_map() -> None:
    assert set(SEEN_AS) == set(BY_ID)
    assert {s for seen in SEEN_AS.values() for s in seen} <= set(SYMPTOMS)
    assert set(SIGNAL_NAMES) == set(SIGNALS)


@pytest.mark.parametrize(
    "value,part", [(3, "still_possible"), (0, "ruled_out"), (None, "not_recorded"), ("nan", "still_possible")]
)
def test_a_risk_is_judged_by_its_own_number(tmp_path: Path, value: float | str | None, part: str) -> None:
    out = explain(with_risk(make(tmp_path / "r"), value))
    assert out[part][0]["id"] == "risk1"
    assert "risk1" not in [c["id"] for c in out["causes"]]


def test_a_risk_is_reported_even_when_the_run_worked(tmp_path: Path) -> None:
    """A leak makes the score look good, so a good score is no reason to keep quiet."""
    out = explain(with_risk(make(tmp_path / "r", acc=0.95), 3))
    assert out["verdict"] == "worked"
    assert [w["id"] for w in out["warnings"]] == ["risk1"]


def test_preflight_asks_for_the_number_behind_a_risk(tmp_path: Path) -> None:
    out = preflight(with_risk(make(tmp_path / "a"), None))
    assert not out["ready"] and "cells_in_both" in out["add_before_running"][-1]["how"]
    assert preflight(with_risk(make(tmp_path / "b"), 0))["ready"]


@pytest.mark.parametrize("change", [{"bad_when": "high"}, {"seen_as": "bad"}, {"log": ""}])
def test_an_unusable_risk_is_refused_before_the_run(change: dict) -> None:
    with pytest.raises(HypoTrekError, match="Risk 1"):
        check_risks([RISK | change])


def test_the_map_shows_what_logging_adds(tmp_path: Path) -> None:
    m = build_map(with_risk(make(tmp_path / "r"), 3))
    ready = [sum(c["states"][i] != "blind" for c in m["causes"]) for i in range(2)]
    assert ready[0] < ready[1] == len(m["causes"]) == len(BY_ID) + 1
    own = next(c for c in m["causes"] if c["own"])
    assert own["states"] == ["blind", "ready", "possible"]


def test_map_files(tmp_path: Path) -> None:
    run = with_risk(make(tmp_path / "r"), 3, title="</script><b>x")
    html, canvas = write_map(run)
    assert "</script><b>" not in html.read_text() and "/*MAP*/null" not in html.read_text()
    board = json.loads(canvas.read_text())
    ids = [n["id"] for n in board["nodes"]]
    assert len(ids) == len(set(ids)) and len({e["id"] for e in board["edges"]}) == len(board["edges"])
    assert all(e["fromNode"] in ids and e["toNode"] in ids for e in board["edges"])
    assert to_html(build_map(run)).startswith("<!DOCTYPE html>")
