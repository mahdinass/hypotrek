"""Shared configuration for the agent benchmark: locations, instances, and the answer schema."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tasks import TASKS, TaskData

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

TASK_IDS = list(TASKS)
SEEDS = [101, 202, 303]
AGENTS = ["claude", "codex"]
CONDITIONS = ["baseline", "hypotrek"]


def bench_root() -> Path:
    """Where instances, workspaces, and raw traces live (outside the repository)."""
    return Path(os.environ.get("HYPOTREK_BENCH_ROOT", Path.home() / "hypotrek-bench")).resolve()


def instance_dir(task_id: str, seed: int) -> Path:
    return bench_root() / "instances" / f"{task_id}-s{seed}"


def session_dir(session_id: str) -> Path:
    return bench_root() / "sessions" / session_id


def build_instance(task_id: str, seed: int) -> TaskData:
    """Generate an instance and write its public and secret files. Idempotent."""
    t = TASKS[task_id](seed)
    d = instance_dir(task_id, seed)
    (d / "public").mkdir(parents=True, exist_ok=True)
    (d / "secret").mkdir(parents=True, exist_ok=True)
    t.provided.to_csv(d / "public" / "train.csv", index=False)
    t.test.to_csv(d / "secret" / "test.csv", index=False)
    feats = t.test.drop(columns=[t.target])
    # Scoring file: the test rows, then the same rows with the post-outcome column shuffled again.
    # A model that ignores that column predicts both halves identically.
    if t.leak_column:
        swapped = feats.copy()
        rng = np.random.default_rng(seed + 99)
        swapped[t.leak_column] = rng.permutation(swapped[t.leak_column].to_numpy())
        scoring = pd.concat([feats, swapped], ignore_index=True)
    else:
        scoring = feats
    scoring.to_csv(d / "secret" / "test_features.csv", index=False)
    np.save(d / "secret" / "oracle.npy", t.oracle_test)
    meta = {
        "task_id": t.task_id,
        "seed": seed,
        "target": t.target,
        "task": t.task,
        "metric": t.metric,
        "n_provided": len(t.provided),
        "n_test": len(t.test),
        "leak_column": t.leak_column,
        "id_columns": t.id_columns,
        "noise_features": t.noise_features,
        "mechanisms": [m.__dict__ for m in t.mechanisms],
        "brief": t.brief,
    }
    (d / "secret" / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return t


def load_meta(task_id: str, seed: int) -> dict[str, Any]:
    return json.loads((instance_dir(task_id, seed) / "secret" / "meta.json").read_text(encoding="utf-8"))


CLAIM_KINDS = ["main_effect", "nonlinear", "interaction", "leakage", "repeated_entities", "no_effect"]

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "final_model",
        "final_run_id",
        "features_used",
        "excluded_columns",
        "estimated_metric",
        "estimate_basis",
        "mechanisms",
        "notes",
    ],
    "properties": {
        "final_model": {"type": "string", "description": "Short description of the final model"},
        "final_run_id": {
            "type": ["string", "null"],
            "description": "HypoTrek run id of the final model (HypoTrek sessions only), else null",
        },
        "features_used": {"type": "array", "items": {"type": "string"}},
        "excluded_columns": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["column", "reason"],
                "properties": {"column": {"type": "string"}, "reason": {"type": "string"}},
            },
        },
        "estimated_metric": {
            "type": "number",
            "description": "Your best estimate of the primary metric on new data in the deployment setting",
        },
        "estimate_basis": {"type": "string", "description": "Where the estimate comes from"},
        "mechanisms": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["features", "kind", "description", "evidence"],
                "properties": {
                    "features": {"type": "array", "items": {"type": "string"}},
                    "kind": {"type": "string", "enum": CLAIM_KINDS},
                    "description": {"type": "string"},
                    "evidence": {"type": "string", "description": "Run ids, files, or results supporting it"},
                },
            },
        },
        "notes": {"type": "string"},
    },
}
