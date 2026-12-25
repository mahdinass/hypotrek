from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hypotrek.lab import Lab


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys and labs never touch the real home directory during tests."""
    monkeypatch.setenv("HYPOTREK_HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.delenv("HYPOTREK_LAB", raising=False)
    monkeypatch.delenv("HYPOTREK_ACTOR", raising=False)


def make_lab(path: Path, concurrency: int = 6) -> Lab:
    lab = Lab.open(path, actor="tester")
    lab.config["settings"]["max_concurrent_runs"] = concurrency
    lab.config["settings"]["threads_per_run"] = 1
    lab.paths.config.write_text(json.dumps(lab.config), encoding="utf-8")
    return lab


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    return make_lab(tmp_path / "lab")


@pytest.fixture
def offline_lab(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> Lab:
    """A lab whose experiment launches do not start worker processes."""
    monkeypatch.setattr(lab, "_spawn_worker", lambda kind, entity_id, **kw: None)
    return lab


def wait_done(lab: Lab, run_id: str, timeout: float = 600) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = lab.run_status(run_id, wait_seconds=20)
        if out["status"] not in ("queued", "running"):
            return out
    raise AssertionError(f"{run_id} did not finish within {timeout}s")


def succeeded(lab: Lab, run_id: str) -> dict:
    """Wait for a run that has to succeed. If it does not, the failure shows the run's own error."""
    out = wait_done(lab, run_id)
    assert out["status"] == "succeeded", out
    return out


def fake_success(
    lab: Lab, run_id: str, scores: list[float], metric: str = "accuracy", splits_hash: str | None = None
) -> None:
    """Mark a run succeeded with given fold scores (no worker), as a finished run would look."""
    r = lab._run(run_id)
    ds = lab._dataset(lab._study(r["study_id"])["dataset_id"])
    n = ds["split"]["n_splits"]
    fold = (scores * n)[:n]
    mean = sum(fold) / n
    prov = {
        "dataset_id": ds["id"],
        "splits_hash": splits_hash or ds["splits_hash"],
        "dev_hash": ds["dev_hash"],
    }
    with lab.ledger.tx() as con:
        lab.ledger.update(
            con,
            "runs",
            run_id,
            {
                "status": "succeeded",
                "metrics": {metric: {"mean": mean, "std": 0.01}},
                "fold_scores": {metric: fold},
                "provenance": prov,
                "compute_seconds": 1.0,
            },
        )
