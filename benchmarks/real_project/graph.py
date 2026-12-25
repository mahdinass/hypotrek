"""An experiment that did not pass (see PROTOCOL.md), so it is not a part of HypoTrek.

The memory as a graph: every version of every project is a point, and what changed between two versions connects them.

Nobody should have to read that graph. It is asked one question: *from the version I have now, what is worth trying?* The answer
is a few changes, each with the gain to expect, how sure that is, and where it comes from.

Three things make a plain table of effects misleading, and the graph is there for them:

- **Interactions.** A change helps on top of some changes and hurts on top of others. Every run says something about that, also
  the many that changed several things at once and that a table of clean pairs must leave out.
- **Projects differ.** What holds in one project may not hold in the next. The spread between projects is part of the answer.
- **The same idea has many names.** ``names`` says which settings mean the same: ``{"project-05": {"n_models": "ensemble"}}``.

The arithmetic is a Gaussian process over the changes from the first version: a part that all projects share, a part for
pairs of changes, a part that belongs to one project, and luck. How big each part is, is learned from the memory.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

SHARED, PAIRS, OWN, LUCK = (0.01, 0.03, 0.1), (0.0, 0.003, 0.01), (0.003, 0.01, 0.03), (0.03, 0.06, 0.1)
ANY_LEVEL = 25.0  # every project has a level of error of its own, about which nothing is assumed


def features(
    settings: dict[str, Any], start: dict[str, Any], names: dict[str, Any] | None = None
) -> dict[str, float]:
    """What separates a version from the first one, in words that mean the same in every project."""
    out: dict[str, float] = {}
    for k, v in settings.items():
        old = start.get(k)
        if v == old or k == "all_data":
            continue
        said = (names or {}).get(k, k)
        idea, values = (said, {}) if isinstance(said, str) else (said.get("idea", k), said.get("values", {}))
        number = all(isinstance(x, int | float) and not isinstance(x, bool) for x in (v, old))
        if str(v) in values:
            out[f"{idea} = {values[str(v)]}"] = 1.0
        elif number and v > 0 and old > 0:
            out[f"{idea}, size"] = max(-3.0, min(3.0, math.log2(v / old)))
        elif isinstance(v, str):
            out[f"{idea} = {v}"] = 1.0
        else:
            out[f"{idea} {'on' if v else 'off'}"] = 1.0
    return out


class Graph:
    """``points``: (project, features, error). Lower error is better, and errors are compared as shares, not amounts."""

    def __init__(
        self, points: list[tuple[str, dict[str, float], float]], parts: tuple[float, ...] | None = None
    ):
        import numpy as np

        self.points = [p for p in points if p[2] > 0 and math.isfinite(p[2])]
        self.columns = sorted({f for _, x, _ in self.points for f in x})
        self.y = np.array([math.log(e) for _, _, e in self.points])
        self.x = self._matrix([x for _, x, _ in self.points])
        self.project = np.array([p for p, _, _ in self.points])
        self.parts = parts or self._learn()
        self._solve(self.parts)

    def _matrix(self, rows: list[dict[str, float]]) -> Any:
        import numpy as np

        return np.array([[r.get(c, 0.0) for c in self.columns] for r in rows]).reshape(
            len(rows), len(self.columns)
        )

    @staticmethod
    def _kernel(parts: tuple[float, ...], a: Any, b: Any, same: Any) -> Any:
        shared, pairs, own, _ = parts
        inner = a @ b.T
        both = (inner**2 - (a**2) @ (b**2).T) / 2
        return shared * inner + pairs * both + same * (own * inner + ANY_LEVEL)

    def _solve(self, parts: tuple[float, ...]) -> float:
        import numpy as np

        same = self.project[:, None] == self.project[None, :]
        k = self._kernel(parts, self.x, self.x, same) + parts[3] ** 2 * np.eye(len(self.y))
        self.half = np.linalg.cholesky(k)
        z = np.linalg.solve(self.half, self.y)
        self.weights = np.linalg.solve(self.half.T, z)
        return float(-z @ z / 2 - np.log(np.diag(self.half)).sum())

    def _learn(self) -> tuple[float, ...]:
        """How big each part is: what makes the memory least surprising."""
        return max(itertools.product(SHARED, PAIRS, OWN, LUCK), key=self._solve)

    def gain(
        self, before: dict[str, float], after: dict[str, float], project: str = ""
    ) -> tuple[float, float]:
        """How much lower the error should become (0.1 is about 10%), and the standard error of that."""
        import numpy as np

        two = self._matrix([before, after])
        same = np.repeat((self.project == project)[None, :], 2, axis=0)
        k = self._kernel(self.parts, two, self.x, same)
        # A change that no version in the memory has is outside the columns: it is unknown, and not "no effect".
        new = {
            f for f in {**before, **after} if f not in self.columns and before.get(f, 0) != after.get(f, 0)
        }
        prior = self._kernel(self.parts, two, two, np.ones((2, 2)))
        v = np.linalg.solve(self.half, k.T)
        cov = prior - v.T @ v
        mean = k @ self.weights
        var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1] + len(new) * (self.parts[0] + self.parts[2])
        return float(mean[0] - mean[1]), math.sqrt(max(float(var), 1e-12))
