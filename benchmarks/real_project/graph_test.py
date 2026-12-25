"""Does the memory answer better as a graph? Hide one laboratory, ask about its projects, and look at what really happened.

usage: graph_test.py OUT_DIR [--names names.json] [--known 10] [--without TJU-r2-plain,...]

Uses the logs of finished sessions, without Claude and without training. For every project, the memory holds only projects on
batteries of the other laboratories. Every pair of versions of the project that differ in one setting is a question: how much
better or worse is the second? Four ways to answer:

- table: the median effect of that change wherever two versions differed in nothing else, as on today's page
- graph, no pairs: all runs, but each change has one effect, whatever it is combined with
- graph: all runs, with interactions
- graph, own runs: the same, when the project's first runs (--known) are in the memory too, judged on the later versions

Two numbers for each project. *Order*: the rank correlation between answer and truth over its questions. *Choice*: from every
version from which at least three single changes were tried, the real gain of the change that the answer puts first, less the
average gain of those changes. Then the differences between the ways, over the projects.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hypotrek.experience import read_project
from hypotrek.graph import Graph, features


def ranks(x: list[float]) -> np.ndarray:
    values = np.array(x)
    return np.array([(values < v).sum() + (values == v).sum() / 2 for v in values])


def order(said: list[float], true: list[float]) -> float | None:
    if len(true) < 4:
        return None
    a, b = ranks(said), ranks(true)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else 0.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--names", type=Path)
    p.add_argument("--known", type=int, default=10)
    p.add_argument("--without", default="")
    a = p.parse_args()
    names = json.loads(a.names.read_text(encoding="utf-8")) if a.names else {}
    projects = {}
    for folder in sorted(a.out.glob("*/handed_in")):
        name = folder.parent.name
        if name not in a.without.split(",") and (found := read_project(folder, "val_error", -1)):
            projects[name] = [
                (features(s, found["start"], names.get(name)), e) for s, e in found["runs"] if e > 0
            ]
    print(f"{len(projects)} projects, {sum(map(len, projects.values()))} versions")

    def questions(name: str, later: int = 0) -> list[tuple[int, int, dict, dict, float]]:
        """Pairs that differ in one feature, always from the version with fewer changes, or the earlier one."""
        out = []
        runs = projects[name]
        for i, (x, e) in enumerate(runs):
            for j, (z, f) in enumerate(runs[i + 1 :], i + 1):
                differ = [k for k in {**x, **z} if x.get(k) != z.get(k)]
                ideas = {
                    k.split(" = ")[0].removesuffix(" on").removesuffix(" off").split(",")[0] for k in differ
                }
                if len(ideas) == 1 and j >= later:
                    one, two = ((i, x, e), (j, z, f)) if len(x) <= len(z) else ((j, z, f), (i, x, e))
                    out.append((one[0], two[0], one[1], two[1], math.log(one[2] / two[2])))
        return out

    def table_of(memory: list[str]) -> dict:
        found: dict[str, list[float]] = {}
        for name in memory:
            for _, _, x, z, gain in questions(name):
                for k in {**x, **z}:
                    step = z.get(k, 0) - x.get(k, 0)
                    if step:
                        found.setdefault(k, []).append(gain / step)
        return {k: st.median(v) for k, v in found.items() if len(v) >= 2}

    def judge(asked: list, answer) -> tuple[float | None, float | None]:
        said = [answer(x, z) for _, _, x, z, _ in asked]
        true = [q[4] for q in asked]
        by_base: dict[int, list[tuple[float, float]]] = {}
        for (i, j, *_), s, t in zip(asked, said, true):
            by_base.setdefault(i, []).append((s, t))
            by_base.setdefault(j, []).append((-s, -t))  # taking a change out is a choice as well
        choices = [
            st.fmean(t for s, t in x if s == max(s for s, _ in x)) - st.fmean(t for _, t in x)
            for x in by_base.values()
            if len(x) >= 3
        ]
        return order(said, true), st.fmean(choices) if choices else None

    labs = sorted({n.split("-")[0] for n in projects})
    results: dict[str, dict[str, tuple]] = {}
    late: dict[str, dict[str, tuple]] = {}
    for lab in labs:
        memory = [n for n in projects if not n.startswith(lab)]
        if not memory:
            continue
        table = table_of(memory)
        points = [(n, x, e) for n in memory for x, e in projects[n]]
        graph = Graph(points)
        flat = Graph(points, (graph.parts[0], 0.0, *graph.parts[2:]))
        print(
            f"{lab}: {len(points)} points, {len(graph.columns)} kinds of change, parts {graph.parts}",
            flush=True,
        )

        def by_table(x: dict, z: dict, table=table) -> float:
            return sum(table.get(k, 0.0) * (z.get(k, 0) - x.get(k, 0)) for k in {**x, **z})

        for name in (n for n in projects if n.startswith(lab)):
            ways = {
                "table": by_table,
                "graph, no pairs": lambda x, z, g=flat: g.gain(x, z)[0],
                "graph": lambda x, z, g=graph: g.gain(x, z)[0],
            }
            results[name] = {w: judge(questions(name), f) for w, f in ways.items()}
            own = [(name, x, e) for x, e in projects[name][: a.known]]
            both, only = Graph(points + own, graph.parts), Graph(own, graph.parts)
            ways |= {
                "graph, own runs": lambda x, z, g=both, n=name: g.gain(x, z, n)[0],
                "own runs only": lambda x, z, g=only, n=name: g.gain(x, z, n)[0],
            }
            late[name] = {w: judge(questions(name, a.known), f) for w, f in ways.items()}

    for title, found in (("All questions", results), (f"Only versions after the first {a.known}", late)):
        ways = list(next(iter(found.values())))
        print(f"\n{title}\n\n| Way | Order | Choice, gain over an average change |\n|---|---|---|")
        for w in ways:
            both = [[r[w][i] for r in found.values() if r[w][i] is not None] for i in (0, 1)]
            print(
                f"| {w} | " + " | ".join(f"{st.fmean(x):+.3f} ({len(x)} projects)" for x in both if x) + " |"
            )
        for one, two in (("table", w) for w in ways[1:]):
            for i, what in enumerate(("order", "choice")):
                d = [r[two][i] - r[one][i] for r in found.values() if None not in (r[one][i], r[two][i])]
                if len(d) > 1:
                    se = st.stdev(d) / len(d) ** 0.5
                    won = f"better in {sum(x > 0 for x in d)}, worse in {sum(x < 0 for x in d)} of {len(d)}"
                    print(f"{two} against {one}, {what}: {st.fmean(d):+.3f}, standard error {se:.3f}, {won}")


if __name__ == "__main__":
    main()
