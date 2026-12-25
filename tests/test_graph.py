from __future__ import annotations

import math

import pytest

from hypotrek.graph import Graph, features


def test_one_idea_under_many_names() -> None:
    names = {"n_models": "ensemble", "loss": {"idea": "loss", "values": {"mae": "absolute"}}}
    start = {"n_models": 0, "loss": "mse", "width": 64, "seedless": False}
    x = features(
        {"n_models": 5, "loss": "mae", "width": 128, "seedless": True, "all_data": True}, start, names
    )
    assert x == {"ensemble on": 1.0, "loss = absolute": 1.0, "width, size": 1.0, "seedless on": 1.0}
    assert features(start, start, names) == {}


def world(x: dict[str, float]) -> float:
    """``a`` helps, ``b`` hurts alone but helps on top of ``a``."""
    a, b = x.get("a", 0), x.get("b", 0)
    return 100 * math.exp(-(0.2 * a - 0.15 * b + 0.4 * a * b))


def test_the_graph_knows_that_changes_work_together() -> None:
    versions = [{}, {"a": 1.0}, {"b": 1.0}, {"a": 1.0, "b": 1.0}]
    points = [(p, x, level * world(x)) for p, level in (("p", 1.0), ("q", 3.0), ("r", 0.5)) for x in versions]
    g = Graph(points)
    alone, on_top = g.gain({}, {"b": 1.0})[0], g.gain({"a": 1.0}, {"a": 1.0, "b": 1.0})[0]
    assert alone < -0.05 and on_top > 0.1
    known, unknown = g.gain({}, {"a": 1.0}), g.gain({}, {"new": 1.0})
    assert unknown[0] == pytest.approx(0) and unknown[1] > known[1]


def test_own_runs_change_the_answer() -> None:
    points = [(p, x, 100 * math.exp(-0.2 * x.get("a", 0))) for p in "pqr" for x in ({}, {"a": 1.0})]
    here = [("today", x, 100 * math.exp(0.2 * x.get("a", 0))) for x in ({}, {"a": 1.0})]
    parts = (0.03, 0.0, 0.03, 0.03)
    before = Graph(points, parts).gain({}, {"a": 1.0}, "today")[0]
    assert Graph(points + here, parts).gain({}, {"a": 1.0}, "today")[0] < before
