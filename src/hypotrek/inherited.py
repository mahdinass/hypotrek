"""Models from earlier projects, trained again on today's data.

``python -m hypotrek.experience earlier/ ... --into .`` puts a copy of this file in your project, next to ``inherited/``, which holds
the code and the best settings of the earlier projects that do best on other data. The copy needs nothing but Python. In
your training script:

    import inherited
    found = inherited.predict(["project-05", "project-06"], seed, {"train.csv": train, "val.csv": val}, [val, new],
                              group="cell", target="cycles_left")
    found["project-05"][0]          # what this model predicts for val, one number for each row
    inherited.combine(found)[1]     # the middle of the models' predictions, for new

Every model trains in a folder of its own, all at the same time, through the command in ``inherited/members.json``. ``group``
is a column that says which rows belong together, so that two tables may use the same names. ``target`` is left out of the
tables that are predicted.
"""

from __future__ import annotations

import csv
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

FOLDER = Path(__file__).resolve().parent / "inherited"


def _save(table: Any, path: Path) -> None:
    """A table is a file, or anything with ``to_csv``, such as a pandas table."""
    if hasattr(table, "to_csv"):
        table.to_csv(path, index=False)
    else:
        shutil.copyfile(table, path)


def _key(x: str) -> str:
    try:
        return repr(float(x))
    except ValueError:
        return x


def _rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return list(reader.fieldnames or []), rows


def _member(
    name: str, seed: int, tables: Path, rows: list[dict[str, str]], how: dict[str, str], timeout: float
) -> list[float]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp) / "project"
        shutil.copytree(FOLDER / name, work)
        shutil.copytree(tables / "data", work / how["data"], dirs_exist_ok=True)
        shutil.copyfile(tables / "new.csv", work / "new.csv")
        words = {"recipe": "inherited_recipe.json", "seed": str(seed), "new": "new.csv"}
        command = [sys.executable, *(w.format(**words) for w in how["command"].split())]
        done = subprocess.run(
            command, cwd=work, capture_output=True, text=True, errors="replace", timeout=timeout
        )
        out = work / how["predictions"]
        if done.returncode or not out.exists():
            raise RuntimeError(f"{name} could not be trained: {(done.stderr or done.stdout)[-800:]}")
        columns, found = _rows(out)
    ids = [c for c in columns if c != how["column"] and rows and c in rows[0]]
    by_id = {tuple(_key(r[c]) for c in ids): float(r[how["column"]]) for r in found}
    if ids and len(by_id) == len(found):
        try:
            return [by_id[tuple(_key(r[c]) for c in ids)] for r in rows]
        except KeyError as e:
            raise RuntimeError(f"{name} predicts nothing for the row {e}") from None
    if len(found) != len(rows):
        raise RuntimeError(f"{name} gives {len(found)} predictions for {len(rows)} rows")
    return [float(r[how["column"]]) for r in found]


def predict(
    names: Sequence[str],
    seed: int,
    data: dict[str, Any],
    new: Sequence[Any],
    group: str | None = None,
    target: str | None = None,
    timeout: float = 3600,
) -> dict[str, list[list[float]]]:
    """Train the named projects on ``data``. For each: its predictions for every table in ``new``."""
    how = json.loads((FOLDER / "members.json").read_text(encoding="utf-8"))
    if not names:
        return {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tables = Path(tmp)
        (tables / "data").mkdir()
        for file, table in data.items():
            _save(table, tables / "data" / file)
        columns: list[str] = []
        rows: list[dict[str, str]] = []
        sizes = []
        for i, table in enumerate(new):
            _save(table, tables / "part.csv")
            header, part = _rows(tables / "part.csv")
            columns = columns or [c for c in header if c != target]
            for r in part:
                if group:
                    r[group] = f"{i}/{r[group]}"
            rows += part
            sizes.append(len(part))
        with (tables / "new.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        with ThreadPoolExecutor(len(names)) as pool:
            found = list(pool.map(lambda n: _member(n, seed, tables, rows, how, timeout), names))
    out: dict[str, list[list[float]]] = {}
    for name, all_rows in zip(names, found, strict=True):
        ends = [sum(sizes[: i + 1]) for i in range(len(sizes))]
        out[name] = [all_rows[end - size : end] for size, end in zip(sizes, ends, strict=True)]
    return out


def combine(found: dict[str, list[list[float]]]) -> list[list[float]]:
    """One prediction out of all models, for every table: the median, so that one model that runs wild cannot spoil it."""
    return [
        [statistics.median(x) for x in zip(*parts, strict=True)]
        for parts in zip(*found.values(), strict=True)
    ]
