from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from hypotrek.errors import HypoTrekError
from hypotrek.experience import inherit, main

TRAIN = """
import argparse, csv, json, pathlib
p = argparse.ArgumentParser()
for x in ("--recipe", "--seed", "--predict"):
    p.add_argument(x)
a = p.parse_args()
r = json.loads(pathlib.Path(a.recipe).read_text())
train = list(csv.DictReader(open("data/train.csv")))
level = sum(float(x["y"]) for x in train) / len(train) + r["add"] + int(a.seed)
rows = list(csv.DictReader(open(a.predict)))
assert "y" not in rows[0] and len({x["cell"] for x in rows}) == 2
with open("predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cell", "t", "predicted"])
    w.writerows([x["cell"], float(x["t"]), level + float(x["t"])] for x in reversed(rows))
"""


@pytest.fixture
def today(tmp_path: Path) -> Path:
    for i, name in enumerate(("a", "b", "c")):
        folder = tmp_path / "earlier" / name
        (folder / "runs").mkdir(parents=True)
        (folder / "recipes").mkdir()
        (folder / "train.py").write_text(
            TRAIN if name != "c" else "raise SystemExit('broken')", encoding="utf-8"
        )
        rows = [{"recipe": {"add": 0}, "err": 10}, {"recipe": {"add": 10 * (i + 1)}, "err": 5 + i}]
        (folder / "runs" / "log.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        (folder / "recipes" / "best.json").write_text(json.dumps({"add": 10 * (i + 1), "all_data": True}))
    work = tmp_path / "today"
    work.mkdir()
    (work / "train.csv").write_text("cell,t,y\nx,1,100\nx,2,102\n", encoding="utf-8")
    (work / "val.csv").write_text("cell,t,y\nz,1,7\nz,2,8\n", encoding="utf-8")
    (work / "new.csv").write_text("cell,t\nz,5\n", encoding="utf-8")
    return work


def load(work: Path) -> ModuleType:
    """The copy in the project, as its training script imports it."""
    spec = importlib.util.spec_from_file_location("inherited_copy", work / "inherited.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_earlier_models_train_on_today_s_data(today: Path) -> None:
    assert inherit(today.parent / "earlier", "err", "lower", today, count=2) == ["a", "b"]
    copy = load(today)
    data = {"train.csv": today / "train.csv", "val.csv": today / "val.csv"}
    tables = [today / "val.csv", today / "new.csv"]
    found = copy.predict(["a", "b"], 1, data, tables, group="cell", target="y")
    assert found == {"a": [[113.0, 114.0], [117.0]], "b": [[123.0, 124.0], [127.0]]}
    assert copy.combine(found) == [[118.0, 119.0], [122.0]]
    assert copy.combine(found | {"wild": [[1e11, 1.0], [1e11]]}) == [[123.0, 114.0], [127.0]]
    assert copy.predict([], 1, data, tables) == {}


def test_a_broken_model_is_named(today: Path) -> None:
    inherit(today.parent / "earlier", "err", "lower", today)
    with pytest.raises(RuntimeError, match="c could not be trained: broken"):
        load(today).predict(
            ["a", "c"], 0, {"train.csv": today / "train.csv"}, [today / "new.csv"] * 2, group="cell"
        )


def test_command_puts_them_in_and_never_overwrites(today: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command = [
        str(today.parent / "earlier"),
        "--metric",
        "err",
        "--better",
        "lower",
        "--into",
        str(today),
        "--count",
        "1",
    ]
    assert main(command) == 0
    assert "Put into" in capsys.readouterr().out
    recipe = json.loads((today / "inherited" / "a" / "inherited_recipe.json").read_text(encoding="utf-8"))
    assert recipe == {"add": 10} and not (today / "inherited" / "a" / "runs").exists()
    assert main(command) == 2
    with pytest.raises(HypoTrekError):
        inherit(today.parent / "earlier", "err", "lower", today)


def test_the_same_projects_as_on_the_page_when_the_notes_are_gone(
    today: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    earlier = today.parent / "earlier"
    for name, gain, leaks in (("a", 0.1, True), ("b", 0.1, False), ("c", 0.3, False)):
        more = {"results": [{"place": "x", "gain": gain}], "trains_on_validation": leaks}
        (earlier / name / "elsewhere.json").write_text(json.dumps(more), encoding="utf-8")
    command = [str(earlier), "--metric", "err", "--better", "lower"]
    out = today / "brain" / "EXPERIENCE.md"
    assert main([*command, "--out", str(out)]) == 0
    before = capsys.readouterr().out
    for f in earlier.glob("*/elsewhere.json"):
        f.unlink()
    assert main([*command, "--into", str(today), "--count", "2"]) == 0
    assert capsys.readouterr().out.startswith(before.rstrip())
    assert json.loads((today / "inherited" / "members.json").read_text(encoding="utf-8"))["members"] == [
        "c",
        "b",
    ]
