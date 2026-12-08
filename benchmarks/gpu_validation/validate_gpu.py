"""End-to-end check of HypoTrek's PyTorch support on a CUDA GPU.

    python validate_gpu.py --out gpu_results.json

Run on a machine with an NVIDIA GPU and HypoTrek installed with the torch extra. It checks that:

1. PyTorch sees the GPU and HypoTrek reports it (``lab_overview`` compute section).
2. A ``torch_mlp`` study runs on the GPU inside HypoTrek's sandbox, and GPU fits of a larger
   network are faster than CPU fits of the same network (evidence the GPU is actually used).
3. A custom convolutional network (code mode, ``TorchClassifier``) trains on the GPU and beats a
   linear baseline under HypoTrek's paired test.
4. A model exported on the GPU predicts correctly when no GPU is visible.
5. ``run_reproduce`` on GPU runs: whether repeated GPU fits give identical fold scores.

Every number in the output comes from code run by this script.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

CNN_MODEL = '''
import torch
from torch import nn
from hypotrek.torch_models import TorchClassifier


class SmallCNN(nn.Module):
    """8x8 digit images arrive as 64 columns; reshape and convolve."""

    def __init__(self, n_outputs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, n_outputs),
        )

    def forward(self, x):
        return self.net(x.view(-1, 1, 8, 8))


def make_cnn(n_inputs, n_outputs):
    return SmallCNN(n_outputs)


def build_model(params, schema):
    return TorchClassifier(module=make_cnn, max_epochs=params.get("epochs", 60), batch_size=64,
                           learning_rate=2e-3, device=params.get("device", "auto"),
                           random_state=schema["seed"])
'''


GPU = "cuda"
N_ROWS = 40000


def wait(lab, entity_id: str, timeout: float = 1800) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        out = lab.run_status(entity_id, wait_seconds=30)
        if out["status"] not in ("queued", "running"):
            return out
    raise TimeoutError(entity_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gpu_results.json")
    ap.add_argument(
        "--cpu-smoke", action="store_true", help="check the script itself on a machine without a GPU"
    )
    args = ap.parse_args()
    global GPU, N_ROWS
    if args.cpu_smoke:
        GPU, N_ROWS = "cpu", 3000

    import torch
    from sklearn.datasets import load_digits, make_classification

    from hypotrek import __version__
    from hypotrek.lab import Lab

    results: dict = {
        "hypotrek": __version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
    }
    assert args.cpu_smoke or torch.cuda.is_available(), "no CUDA device visible"
    root = Path(tempfile.mkdtemp())
    os.environ["HYPOTREK_HOME"] = str(root / "home")
    lab = Lab.open(root / "lab", actor="gpu-validation")
    lab.config["settings"]["max_concurrent_runs"] = 1
    lab.config["settings"]["threads_per_run"] = 4
    lab.paths.config.write_text(json.dumps(lab.config), encoding="utf-8")
    results["overview_compute"] = lab.overview()["compute"]

    # 2. Larger tabular problem: CPU vs GPU fits of the same network, inside the sandbox.
    X, y = make_classification(n_samples=N_ROWS, n_features=60, n_informative=30, random_state=0)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(60)]).assign(target=y)
    path = root / "tabular.csv"
    df.to_csv(path, index=False)
    reg = lab.register_dataset("tabular", str(path), target="target", folds=3, repeats=1)
    sid = lab.create_study("gpu tabular", "CPU vs GPU fits", reg["dataset_id"])["study_id"]
    timing = {}
    for device in ("cpu", GPU):
        params = {"hidden_sizes": [512, 512, 256], "max_epochs": 15, "patience": 100, "device": device}
        r = wait(
            lab,
            lab.run_experiment(sid, f"mlp-{device}", model="torch_mlp", params=params, allow_duplicate=True)[
                "run_id"
            ],
        )
        assert r["status"] == "succeeded", r
        timing[device] = {
            "run_id": r["run_id"],
            "roc_auc": r["metrics"]["roc_auc"]["mean"],
            "compute_seconds": r["compute_seconds"],
        }
    timing["speedup"] = timing["cpu"]["compute_seconds"] / timing[GPU]["compute_seconds"]
    results["tabular_cpu_vs_gpu"] = timing

    # 5. Determinism of GPU fits.
    rep = wait(lab, lab.reproduce_run(timing[GPU]["run_id"])["run_id"])
    results["gpu_reproduce"] = rep.get("replication")

    # 3. Custom CNN in code mode on image data.
    digits = load_digits()
    ddf = pd.DataFrame(digits.data, columns=[f"p{i}" for i in range(64)]).assign(digit=digits.target)
    dpath = root / "digits.csv"
    ddf.to_csv(dpath, index=False)
    dreg = lab.register_dataset("digits", str(dpath), target="digit", folds=5, repeats=1)
    dsid = lab.create_study(
        "digits cnn", "Does a CNN beat a linear model?", dreg["dataset_id"], metric="accuracy"
    )["study_id"]
    base = wait(lab, lab.run_experiment(dsid, "linear", model="linear", role="baseline")["run_id"])
    hyp = lab.propose_hypothesis(
        dsid,
        "A small convolutional network beats multinomial logistic regression on accuracy",
        "Pixels have spatial structure that convolutions can exploit",
        min_effect=0.0,
    )["hypothesis_id"]
    cnn = wait(
        lab,
        lab.run_experiment(
            dsid,
            "cnn",
            code=CNN_MODEL,
            params={"device": GPU, "epochs": 60 if GPU == "cuda" else 3},
            hypothesis_id=hyp,
        )["run_id"],
    )
    assert cnn["status"] == "succeeded", cnn
    verdict = lab.conclude_hypothesis(
        hyp, cnn["run_id"], base["run_id"], reasoning="paired over identical folds"
    )
    metric = cnn["primary_metric"]
    results["digits_cnn"] = {
        "metric": metric,
        "linear": base["metrics"][metric]["mean"],
        "cnn": cnn["metrics"][metric]["mean"],
        "cnn_compute_seconds": cnn["compute_seconds"],
        "verdict": verdict["verdict"],
        "p_value": verdict["test"]["p_value"],
    }

    # 4. Export on the GPU, then predict with no GPU visible.
    m = wait(lab, lab.export_model(cnn["run_id"], wait_seconds=0)["model_id"])
    assert m["status"] == "succeeded", m
    sample = ddf.drop(columns="digit").head(200)
    gpu_pred = lab.predict_frame(m["model_id"], sample)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cpu_pred = lab.predict_frame(m["model_id"], sample)
    del os.environ["CUDA_VISIBLE_DEVICES"]
    pa, pb = gpu_pred.filter(like="proba_").to_numpy(), cpu_pred.filter(like="proba_").to_numpy()
    results["export_then_cpu_predict"] = {
        "rows": len(sample),
        "accuracy_on_rows": float(
            (cpu_pred["prediction"].astype(int).to_numpy() == digits.target[:200]).mean()
        ),
        "max_abs_probability_difference_gpu_vs_cpu": float(np.abs(pa - pb).max()),
        "same_predicted_class": bool((gpu_pred["prediction"] == cpu_pred["prediction"]).all()),
    }
    results["ledger_ok"] = lab.verify()["ok"]
    Path(args.out).write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
