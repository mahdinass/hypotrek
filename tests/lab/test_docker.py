"""The container sandbox. Runs only where Docker and the sandbox image are available:

docker build -t hypotrek-sandbox:latest -f docker/Dockerfile .
HYPOTREK_TEST_DOCKER=1 pytest tests/lab/test_docker.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_lab, wait_done

from hypotrek.lab import Lab

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("HYPOTREK_TEST_DOCKER") != "1", reason="set HYPOTREK_TEST_DOCKER=1"),
]

PROBE_MODEL = """
import socket
from pathlib import Path
from sklearn.linear_model import LogisticRegression

def build_model(params, schema):
    results = {}
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=3).close()
        results["network"] = "reachable"
    except OSError as e:
        results["network"] = "blocked"
    for target in ("/etc/hypotrek-probe", "/usr/hypotrek-probe"):
        try:
            Path(target).write_text("x")
            results[target] = "written"
        except OSError:
            results[target] = "refused"
    results["home_listing"] = sorted(p.name for p in Path("/home").iterdir()) if Path("/home").exists() else []
    Path("probe.json").write_text(__import__("json").dumps(results))
    if results["network"] != "blocked" or "written" in results.values():
        raise RuntimeError(f"sandbox escape: {results}")
    return LogisticRegression(max_iter=500)
"""


@pytest.fixture
def docker_lab(tmp_path: Path) -> Lab:
    lab = make_lab(tmp_path / "lab")
    lab.config["settings"]["sandbox_backend"] = "docker"
    lab.config["settings"]["memory_limit_mb"] = 1024
    lab.paths.config.write_text(json.dumps(lab.config), encoding="utf-8")
    return lab


def test_runs_export_and_predict_in_a_container(docker_lab: Lab, tmp_path: Path) -> None:
    lab = docker_lab
    reg = lab.register_dataset("bc", "sklearn:breast_cancer", folds=3, repeats=1)
    sid = lab.create_study("docker", "o", reg["dataset_id"])["study_id"]
    declarative = wait_done(lab, lab.run_experiment(sid, "hgb", model="hist_gradient_boosting")["run_id"])
    assert declarative["status"] == "succeeded", declarative
    probe = wait_done(lab, lab.run_experiment(sid, "probe", code=PROBE_MODEL)["run_id"])
    assert probe["status"] == "succeeded", (
        probe
    )  # the model raises if it could reach the network or write outside
    m = wait_done(lab, lab.export_model(probe["run_id"], wait_seconds=0)["model_id"])
    assert m["status"] == "succeeded", m
    X, _ = __import__("sklearn.datasets", fromlist=["x"]).load_breast_cancer(return_X_y=True, as_frame=True)
    out = pd.read_csv(lab.predict(m["model_id"], X.head(20), str(tmp_path / "p.csv"))["output"])
    assert len(out) == 20
    assert lab.verify()["ok"]


MEMORY_HOG = """
import numpy as np
from sklearn.dummy import DummyClassifier

class Hog(DummyClassifier):
    def fit(self, X, y):
        self.blob = np.ones((300, 1024, 1024))  # 2.4 GB, over the 1 GB container limit
        return super().fit(X, y)

def build_model(params, schema):
    return Hog()
"""


def test_container_memory_limit(docker_lab: Lab) -> None:
    lab = docker_lab
    reg = lab.register_dataset("bc", "sklearn:breast_cancer", folds=2, repeats=1)
    sid = lab.create_study("mem", "o", reg["dataset_id"])["study_id"]
    out = wait_done(lab, lab.run_experiment(sid, "hog", code=MEMORY_HOG)["run_id"])
    assert out["status"] == "failed"
