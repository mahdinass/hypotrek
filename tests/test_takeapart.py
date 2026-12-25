from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from hypotrek.takeapart import Run, conclude, main, next_runs, take_apart, undo

CHANGES = ["big", "backup_a", "backup_b", "nothing_1", "nothing_2", "nothing_3"]


def error(undone: frozenset[str], seed: int) -> float:
    """``big`` is needed. The backups cover for each other. The rest does nothing."""
    luck = random.Random(f"{seed}{sorted(undone)}").gauss(0, 0.6) + random.Random(seed).gauss(0, 0.6)
    return 80 + 12 * ("big" in undone) + 8 * ({"backup_a", "backup_b"} <= undone) + luck


def test_changes_that_cover_for_each_other_are_not_dropped_together() -> None:
    runs: list[Run] = []
    while todo := next_runs(CHANGES, runs, 32 - len(runs)):
        runs += [Run(s, seed, error(s, seed)) for s, seed in todo]
    said = conclude(CHANGES, runs)
    assert said["main"] == "big" and said["settings"]["big"]["says"] == "matters"
    assert all(said["settings"][c]["says"] == "does not matter" for c in CHANGES[3:])
    assert {"nothing_1", "nothing_2", "nothing_3"} <= set(said["drop"])
    assert not {"backup_a", "backup_b"} <= set(said["drop"]) and "big" not in said["drop"]
    assert len({(r.undone, r.seed) for r in runs}) == len(runs) == 32


def test_much_luck_gives_unknown_and_not_a_guess() -> None:
    runs = [
        Run(s, seed, random.Random(f"{seed}{sorted(s)}").gauss(20.0 * (len(s) == 6), 15))
        for s in (frozenset[str](), frozenset(CHANGES), *(frozenset([c]) for c in CHANGES))
        for seed in (0, 1)
    ]
    said = conclude(CHANGES, runs)
    assert sum(x["says"] == "unknown" for x in said["settings"].values()) >= 4
    assert said["main"] == "unknown"


def test_a_change_that_cannot_be_undone_is_left_out(tmp_path: Path) -> None:
    first, final = {"a": 0, "b": 0, "c": 0}, {"a": 1, "b": 1, "c": 1, "same": 1}
    first["same"] = 1

    def train(s: dict, seed: int, name: str) -> float | None:
        if s["c"] == 0 and s["a"] == 1:
            return None
        return 100 - 20 * s["a"] - 10 * s["c"] + 0.1 * seed

    log = tmp_path / "runs.jsonl"
    said, broken, used = take_apart(first, final, train, 12, log)
    assert broken == ["c"] and used == 12 and said["settings"]["a"]["says"] == "matters"
    again = take_apart(first, final, lambda *_: pytest.fail("no run is left"), 12, log)
    assert again[0] == said


def test_undo() -> None:
    assert undo({"a": 1}, {"a": 2, "new": 3}, frozenset({"a", "new"})) == {"a": 1}


def test_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    Path("train.py").write_text(
        "import json, sys\nr = json.load(open(sys.argv[1]))\nopen('p.csv', 'w').write('x')\n"
        "print(f\"seed {sys.argv[2]}: val_acc {0.5 + 0.3 * r['a'] + 0.0001 * int(sys.argv[2])} done\")\n"
    )
    Path("first.json").write_text(json.dumps({"a": 0, "b": 0}))
    Path("final.json").write_text(json.dumps({"a": 1, "b": 1}))
    command = ["first.json", "final.json", "--run", "python train.py {settings} {seed}", "--score", "val_acc"]
    command += ["--better", "higher", "--runs", "8", "--keep", "p.csv"]
    assert main(command) == 0
    out = capsys.readouterr().out
    assert "| `a` | 0 | 1 | " in out and "tested together: `b`" in out
    assert len(list(Path("takeapart/kept").glob("*.csv"))) == 8
    Path("first.json").write_text("[]")
    assert main(command) == 2
