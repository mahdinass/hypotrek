from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypotrek.experience import main, page, read_project, single_changes

START = {"loss": "mse", "epochs": 20, "noise": 0}


def project(root: Path, name: str, runs: list[tuple[dict, float]], best: dict, **elsewhere: object) -> None:
    folder = root / name
    (folder / "runs").mkdir(parents=True)
    (folder / "recipes").mkdir()
    rows = [json.dumps({"recipe": r, "seed": 0, "val_error": e}) for r, e in runs]
    (folder / "runs" / "log.jsonl").write_text("\n".join([*rows, "broken"]), encoding="utf-8")
    (folder / "recipes" / "start.json").write_text(json.dumps(START), encoding="utf-8")
    (folder / "recipes" / "best.json").write_text(json.dumps(best), encoding="utf-8")
    if elsewhere:
        (folder / "elsewhere.json").write_text(json.dumps(elsewhere), encoding="utf-8")


@pytest.fixture
def earlier(tmp_path: Path) -> Path:
    root = tmp_path / "earlier"
    l1, long = {"loss": "l1"}, {"loss": "l1", "epochs": 60}
    runs = [(START, 100.0), (l1, 90.0), (long, 80.0), ({"loss": "l1", "epochs": 60, "noise": 0.1}, 88.0)]
    project(root, "own-only", runs, long)
    travels = [{"place": "b", "gain": 0.3}, {"place": "c", "gain": 0.1}]
    project(root, "travels", runs[:3], long, results=travels)
    project(root, "breaks", runs, {"noise": 0.1}, results=[{"place": "b", "gain": -0.5}])
    project(root, "leaks", [(START, 100.0), (l1, 5.0)], l1, trains_on_validation=True)
    return root


def test_starts_from_what_worked_on_other_data(earlier: Path) -> None:
    text = page(earlier, "val_error", "lower")
    first = next(x for x in text.splitlines() if x.startswith("1. "))
    assert "travels" in first and "+20% on average, +10% at worst (2 tests)" in first
    assert "Do not trust the scores of leaks" in text
    assert "Worse than its first version on some other data: breaks" in text
    assert "leaks" not in "".join(x for x in text.splitlines() if x[:2] in ("1.", "2.", "3."))
    assert "`noise`: 0.1 in breaks" in text


def test_single_changes_come_from_clean_pairs(earlier: Path) -> None:
    projects = [read_project(earlier / n, "val_error", -1) for n in ("own-only", "travels")]
    found = {(c["setting"], c["what"]): c for c in single_changes(projects, -1)}  # type: ignore[arg-type]
    assert found["loss", "mse to l1"]["median"] == pytest.approx(0.1)
    assert found["epochs", "higher"]["helped"] == 2
    assert ("noise", "switched on") not in found  # one pair only is an anecdote


def test_runs_seen_from_the_side_of_the_first_version(tmp_path: Path) -> None:
    runs = [
        ({"epochs": 60}, 80.0),
        (START, 100.0),
        ({"epochs": 60, "loss": "l1"}, 70.0),
        ({"loss": "l1"}, 90.0),
    ]
    project(tmp_path / "e", "p", runs, {"epochs": 60})
    p = read_project(tmp_path / "e" / "p", "val_error", -1)
    found = {(c["setting"], c["what"]): c["median"] for c in single_changes([p], -1)}  # type: ignore[list-item]
    assert found["epochs", "higher"] > 0 and ("epochs", "lower") not in found


def test_off_is_written_in_many_ways(tmp_path: Path) -> None:
    for i, off in enumerate((None, False, 0)):
        project(
            tmp_path / "e", f"p{i}", [(START | {"trend": off}, 100.0), (START | {"trend": 20}, 90.0)], START
        )
    found = [read_project(tmp_path / "e" / f"p{i}", "val_error", -1) for i in range(3)]
    (only,) = single_changes(found, -1)  # type: ignore[arg-type]
    assert (only["what"], only["pairs"], only["helped"]) == ("switched on", 3, 3)


def test_scores_on_data_it_trained_on_do_not_count(tmp_path: Path) -> None:
    long = {"epochs": 60}
    project(
        tmp_path,
        "p",
        [(START, 100.0), (long, 80.0), (long | {"all_data": True}, 3.0)],
        long | {"all_data": True},
    )
    p = read_project(tmp_path / "p", "val_error", -1)
    assert p is not None and p["own"] == pytest.approx(0.2) and p["changed"] == {"epochs": 60}


def test_command(earlier: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "brain" / "EXPERIENCE.md"
    assert main([str(earlier), "--metric", "val_error", "--better", "lower", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# What earlier projects know")
    assert main([str(tmp_path / "none"), "--metric", "val_error", "--better", "lower"]) == 2
    assert "no folder" in capsys.readouterr().err
