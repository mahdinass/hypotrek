"""The Lab: HypoTrek's provider-neutral research API.

The MCP server, the CLI, and the tests all drive this class. It owns the
ledger, enforces budgets and integrity rules, and launches experiment workers.
Nothing here depends on a particular LLM or agent.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hypotrek import __version__
from hypotrek.errors import BudgetExceededError, HypoTrekError, IntegrityError, NotFoundError
from hypotrek.lab import audit, datasets, governance, metrics, models, stats
from hypotrek.lab.ledger import Ledger
from hypotrek.lab.ledger import _decode as _decode_row
from hypotrek.lab.paths import LabPaths, resolve_lab_root
from hypotrek.lab.security import LabKeys, hypotrek_home
from hypotrek.lab.util import (
    canonical_json,
    dumps,
    jaccard,
    new_id,
    now_iso,
    round_floats,
    sha256_bytes,
    sha256_file,
    sha256_text,
    tokenize,
)

DEFAULT_BUDGET = {
    "max_runs": 200,
    "max_compute_seconds": 7200,
    "run_timeout_seconds": 900,
    "max_holdout_evaluations": 2,
    # When set, replication runs (role "replication") count against this limit instead of max_runs,
    # so that a coordinator's replications do not consume the agents' experiment budget.
    "max_replication_runs": None,
}
MANAGED_REPLICATION_RUNS = 20
HEARTBEAT_STALE_SECONDS = 90
ACTIVE = ("queued", "running")
ROLES = ("baseline", "candidate", "ablation", "exploration", "replication")
EXPECTATIONS = ("improvement", "degradation", "no_improvement")
HYPOTHESIS_KINDS = ("exploratory", "confirmatory")
VERDICTS = ("supported", "refuted", "inconclusive")
CLOSED = (*VERDICTS, "withdrawn")
NOTE_KINDS = ("observation", "idea", "question", "decision", "todo")
CONFIDENCE = ("low", "medium", "high")

_ALLOWED_EXPR_FUNCS = {"log", "log1p", "exp", "expm1", "sqrt", "abs", "sin", "cos", "tanh", "arctan"}
_ALLOWED_EXPR_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Call,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.FloorDiv,
    ast.USub,
    ast.UAdd,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.BitAnd,
    ast.BitOr,
)


def compute_report() -> dict[str, Any]:
    """CPU threads, and what PyTorch can see when it is installed (GPUs, MPS)."""
    out: dict[str, Any] = {"cpu_threads": os.cpu_count()}
    if importlib.util.find_spec("torch") is None:
        out["torch"] = None
        out["note"] = "PyTorch is not installed; neural networks are limited to the sklearn 'mlp' model."
    else:
        from hypotrek.lab.torch_models import device_report

        out.update(device_report())
    return out


class Lab:
    """A research lab rooted at a directory."""

    def __init__(self, root: Path, config: dict[str, Any], keys: LabKeys, actor: str = "agent"):
        self.root = root
        self.paths = LabPaths(root)
        self.config = config
        self.keys = keys
        self.actor = actor
        self.home = hypotrek_home()  # where this lab's key was found; passed on to workers
        self.ledger = Ledger(self.paths.db, keys)
        # The authenticated agent identity (a row of the agents table), when the caller presented a
        # token. Without one, ``actor`` is attribution only, as in HypoTrek 0.2.
        self.agent: dict[str, Any] | None = None

    def authenticate(self, token: str) -> dict[str, Any]:
        """Act as the registered agent that owns ``token`` from now on."""
        agent = governance.authenticate(self, token)
        self.agent = agent
        self.actor = agent["name"]
        return agent

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def open(
        cls, root: str | os.PathLike[str] | None = None, *, create: bool = True, actor: str = "agent"
    ) -> Lab:
        root_path = resolve_lab_root(root)
        paths = LabPaths(root_path)
        if paths.config.exists():
            config = json.loads(paths.config.read_text(encoding="utf-8"))
            keys = LabKeys.load(config["lab_id"])
        elif create:
            paths.ensure()
            cpu = os.cpu_count() or 2
            concurrent = max(1, min(4, cpu // 4))  # leave headroom for the agent and the OS
            config = {
                "lab_id": sha256_text(f"{root_path}:{time.time_ns()}:{os.getpid()}")[:16],
                "created": now_iso(),
                "created_with": __version__,
                "settings": {
                    "max_concurrent_runs": concurrent,
                    "threads_per_run": max(1, cpu // concurrent),
                },
            }
            keys = LabKeys.create(config["lab_id"])
            paths.config.write_text(json.dumps(config, indent=2), encoding="utf-8")
        else:
            raise NotFoundError(f"No HypoTrek lab at {root_path}. Run 'hypotrek init' first.")
        paths.ensure()
        lab = cls(root_path, config, keys, actor)
        lab.ledger.initialize()
        return lab

    @property
    def settings(self) -> dict[str, Any]:
        return self.config.get("settings", {})

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------
    def _dataset(self, ref: str) -> dict[str, Any]:
        row = self.ledger.get("datasets", ref)
        if row is None:
            rows = self.ledger.query("SELECT * FROM datasets WHERE name = ?", (ref,))
            row = rows[0] if rows else None
        if row is None:
            raise NotFoundError(f"Unknown dataset '{ref}'. Call dataset_list to see registered datasets.")
        return row

    def _study(self, study_id: str) -> dict[str, Any]:
        row = self.ledger.get("studies", study_id)
        if row is None:
            raise NotFoundError(f"Unknown study '{study_id}'. Call lab_overview to list studies.")
        return row

    def _hypothesis(self, hypothesis_id: str) -> dict[str, Any]:
        row = self.ledger.get("hypotheses", hypothesis_id)
        if row is None:
            raise NotFoundError(f"Unknown hypothesis '{hypothesis_id}'.")
        return row

    def _run(self, run_id: str) -> dict[str, Any]:
        row = self.ledger.get("runs", run_id)
        if row is None:
            raise NotFoundError(f"Unknown run '{run_id}'.")
        return row

    def load_dev(self, dataset_id: str) -> pd.DataFrame:
        return pd.read_parquet(self.paths.dev_data(dataset_id))

    def load_holdout(self, dataset_id: str) -> pd.DataFrame:
        """Decrypt the sealed holdout. Only trusted holdout evaluation calls this."""
        ds = self._dataset(dataset_id)
        blob = self.keys.decrypt(self.paths.holdout(dataset_id).read_bytes())
        if sha256_bytes(blob) != ds["holdout_hash"]:
            raise IntegrityError("Holdout data does not match its registered hash.")
        return datasets.parquet_bytes_to_frame(blob)

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    def register_dataset(
        self,
        name: str,
        source: str,
        target: str | None = None,
        task: str | None = None,
        holdout_fraction: float = 0.2,
        folds: int = 5,
        repeats: int = 2,
        group_column: str | None = None,
        time_column: str | None = None,
        id_columns: list[str] | None = None,
        drop_columns: list[str] | None = None,
        seed: int = 42,
        description: str | None = None,
    ) -> dict[str, Any]:
        if self.ledger.query("SELECT id FROM datasets WHERE name = ?", (name,)):
            raise HypoTrekError(
                f"A dataset named '{name}' already exists. Datasets are immutable; pick a new name."
            )
        if not 2 <= folds <= 20 or not 1 <= repeats <= 10:
            raise HypoTrekError("folds must be in [2, 20] and repeats in [1, 10]")
        df, target, source_desc = datasets.load_source(source, target)
        df = datasets.normalize_frame(df)
        if target not in df.columns:
            raise HypoTrekError(f"Target column '{target}' not found. Columns: {list(df.columns)[:50]}")
        for col in (group_column, time_column, *(id_columns or []), *(drop_columns or [])):
            if col and col not in df.columns:
                raise HypoTrekError(f"Column '{col}' not found")
        # Row content hashes of the data as loaded (before any column is dropped) detect the same
        # rows being registered again, which would expose one dataset's holdout in another's
        # development split.
        source_hashes = datasets.row_hashes(df)
        if drop_columns:
            df = df.drop(columns=drop_columns)
        n_before = len(df)
        labelled = df[target].notna().to_numpy()
        source_hashes = source_hashes[labelled]
        df = df[labelled].reset_index(drop=True)
        task = task or datasets.infer_task(df[target])
        if task not in datasets.TASKS:
            raise HypoTrekError(f"task must be one of {datasets.TASKS}")
        if len(df) < 50:
            raise HypoTrekError("Need at least 50 labelled rows")

        classes: list[str] | None = None
        if datasets.is_classification(task):
            df[target] = df[target].astype(str)
            classes = sorted(df[target].unique().tolist())
            if task == "binary" and len(classes) != 2:
                raise HypoTrekError(f"Binary task but target has {len(classes)} classes")
        else:
            df[target] = pd.to_numeric(df[target], errors="raise").astype(float)

        guessed_ids = datasets.guess_id_columns(df, target)
        ids = sorted(set(id_columns or []) | set(guessed_ids))
        ids = [c for c in ids if c not in (group_column, time_column)]

        dev_idx, hold_idx, split_desc = datasets.holdout_split(
            df, target, task, holdout_fraction, seed, group_column, time_column
        )
        dev = df.iloc[dev_idx].reset_index(drop=True)
        hold = df.iloc[hold_idx].reset_index(drop=True)
        dev_hashes, hold_hashes = source_hashes[dev_idx], source_hashes[hold_idx]
        lineage, exposures = self._lineage(dev_hashes, hold_hashes)
        pairs, repeat_ids, cv_desc = datasets.cv_splits(
            dev, target, task, folds, repeats, seed, group_column, time_column
        )
        feats = datasets.feature_columns(df, target, [*ids, *(c for c in (group_column, time_column) if c)])
        dupes = datasets.cross_split_duplicates(dev, hold, feats)

        dataset_id = new_id("dataset")
        ddir = self.paths.dataset_dir(dataset_id)
        ddir.mkdir(parents=True, exist_ok=True)
        dev.to_parquet(self.paths.dev_data(dataset_id), index=False)
        np.savez_compressed(self.paths.row_hashes(dataset_id), dev=dev_hashes, holdout=hold_hashes)
        datasets.save_splits(self.paths.splits(dataset_id), pairs, repeat_ids)
        hold_bytes = datasets.frame_to_parquet_bytes(hold)
        self.paths.holdout(dataset_id).write_bytes(self.keys.encrypt(hold_bytes))

        signal = datasets.univariate_signal(dev, target, task, feats, seed=seed)
        profile = datasets.profile_frame(dev, target, task, ids, signal)
        warnings_list = list(profile["leakage_warnings"])
        if dupes:
            warnings_list.append(
                {
                    "type": "cross_split_duplicates",
                    "severity": "medium",
                    "detail": f"{dupes} holdout rows have identical feature values to development rows; "
                    "holdout scores may be optimistic. Consider group_column if rows belong to entities.",
                }
            )
        continuous = [c for c in feats if pd.api.types.is_numeric_dtype(dev[c]) and dev[c].nunique() > 50]
        # Only meaningful when rows have continuous features: discrete data repeats by nature.
        twins = (
            datasets.duplicate_feature_rows(dev, feats) if len(continuous) >= 2 else {"exact": 0, "near": 0}
        )
        if twins["near"] >= max(5, 0.01 * len(dev)) and not group_column:
            warnings_list.append(
                {
                    "type": "duplicate_feature_rows",
                    "severity": "high" if twins["near"] >= 0.05 * len(dev) else "medium",
                    "detail": f"{twins['exact']} development rows repeat another row's features exactly and "
                    f"{twins['near']} do so after rounding numbers to 4 significant digits. Random CV folds "
                    "put such twins in both training and validation, which inflates scores. Find out why "
                    "they repeat; if they belong to the same entity, register again with group_column.",
                }
            )
        if not time_column:
            times = datasets.time_like_columns(dev, exclude=[target])
            if times:
                warnings_list.append(
                    {
                        "type": "time_column_not_set",
                        "columns": times,
                        "severity": "medium",
                        "detail": f"{times} hold dates or times, but splits are random. If the model will "
                        "predict future rows, register again with time_column so that validation rows "
                        "always come after training rows; otherwise scores can use information from the "
                        "future.",
                    }
                )
        if not group_column:
            for ent in datasets.entity_columns(dev, target, exclude=[*ids, *(drop_columns or [])]):
                warnings_list.append(
                    {
                        "type": "repeated_entities",
                        "column": ent["column"],
                        "severity": "high",
                        "detail": f"Rows look like repeated measurements of {ent['n_entities']} entities "
                        f"(about {ent['rows_per_entity']} rows each; {ent['entity_level_columns'][:5]} are "
                        "constant within an entity). Random splits put the same entity in training and "
                        "validation, which inflates scores if predictions are for new entities. If so, "
                        f"register again with group_column='{ent['column']}'.",
                    }
                )
        for e in exposures:
            warnings_list.append(
                {
                    "type": "overlaps_registered_data",
                    "severity": "high" if e["new_holdout_rows_seen_before"] else "medium",
                    "detail": f"{e['shared_rows']} rows are also in dataset '{e['name']}'. "
                    f"{e['new_holdout_rows_seen_before']} of this dataset's holdout rows were in that dataset's "
                    f"development split, and {e['old_holdout_rows_now_visible']} of its holdout rows are in "
                    "this development split. Holdout evaluations are shared across overlapping datasets, and "
                    "holdout results on exposed rows are flagged.",
                }
            )
        if guessed_ids:
            warnings_list.append(
                {
                    "type": "identifier_columns",
                    "severity": "info",
                    "detail": f"Treated as identifiers and excluded from features: {guessed_ids}",
                }
            )
        columns = [{"name": c, "kind": datasets.column_kind(dev[c])} for c in dev.columns]
        split_info = {
            "holdout": split_desc,
            "holdout_fraction": holdout_fraction,
            "cv": cv_desc,
            "folds": folds,
            "repeats": repeats if not (group_column or time_column) else 1,
            "n_splits": len(pairs),
            "seed": seed,
            "mean_train_rows": float(np.mean([len(t) for t, _ in pairs])),
            "mean_val_rows": float(np.mean([len(v) for _, v in pairs])),
        }
        row = {
            "id": dataset_id,
            "name": name,
            "created": now_iso(),
            "actor": self.actor,
            "source": source if ":" in source and not Path(source).exists() else f"file:{Path(source).name}",
            "target": target,
            "task": task,
            "classes": classes,
            "id_columns": ids,
            "group_column": group_column,
            "time_column": time_column,
            "columns": columns,
            "n_dev": len(dev),
            "n_holdout": len(hold),
            "split": split_info,
            "dev_hash": sha256_file(self.paths.dev_data(dataset_id)),
            "holdout_hash": sha256_bytes(hold_bytes),
            "splits_hash": sha256_file(self.paths.splits(dataset_id)),
            "warnings": warnings_list,
            "description": description or source_desc,
            "profile": profile,
            "lineage": lineage,
            "exposures": exposures,
        }
        with self.ledger.tx() as con:
            self.ledger.insert(con, "datasets", row)
            for e in exposures:
                if e["old_holdout_rows_now_visible"]:
                    old = self.ledger.get("datasets", e["dataset_id"])
                    assert old is not None
                    self.ledger.update(
                        con,
                        "datasets",
                        e["dataset_id"],
                        {
                            "exposures": [
                                *(old["exposures"] or []),
                                {
                                    "dataset_id": dataset_id,
                                    "name": name,
                                    "holdout_rows_visible_elsewhere": e["old_holdout_rows_now_visible"],
                                },
                            ]
                        },
                    )
                    self.ledger.append_event(
                        con,
                        self.actor,
                        "holdout.exposed",
                        e["dataset_id"],
                        {"by_dataset": dataset_id, "rows": e["old_holdout_rows_now_visible"]},
                    )
            self.ledger.append_event(
                con,
                self.actor,
                "dataset.registered",
                dataset_id,
                {
                    k: row[k]
                    for k in (
                        "name",
                        "source",
                        "target",
                        "task",
                        "dev_hash",
                        "holdout_hash",
                        "splits_hash",
                        "lineage",
                    )
                },
            )
        return {
            "dataset_id": dataset_id,
            "name": name,
            "task": task,
            "target": target,
            "classes": classes,
            "rows": {
                "development": len(dev),
                "sealed_holdout": len(hold),
                "dropped_unlabelled": n_before - len(df),
            },
            "split": split_info,
            "features": len(feats),
            "warnings": warnings_list,
            "next": "Call dataset_profile to inspect the development split, then study_create.",
        }

    def _lineage(
        self, dev_hashes: np.ndarray, hold_hashes: np.ndarray
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Find registered datasets that share rows with a new one.

        Returns the lineage of the first overlapping dataset (None if there is no overlap) and one
        record per overlapping dataset describing which holdout rows the overlap exposes.
        """
        new_dev, new_hold = set(dev_hashes.tolist()), set(hold_hashes.tolist())
        lineage: str | None = None
        exposures: list[dict[str, Any]] = []
        for d in self.ledger.query("SELECT id, name, lineage FROM datasets ORDER BY created"):
            path = self.paths.row_hashes(d["id"])
            if not path.exists():
                continue
            with np.load(path, allow_pickle=False) as z:
                old_dev, old_hold = set(z["dev"].tolist()), set(z["holdout"].tolist())
            shared = len((new_dev | new_hold) & (old_dev | old_hold))
            if not shared:
                continue
            lineage = lineage or d["lineage"] or d["id"]
            exposures.append(
                {
                    "dataset_id": d["id"],
                    "name": d["name"],
                    "shared_rows": shared,
                    "new_holdout_rows_seen_before": len(new_hold & old_dev),
                    "old_holdout_rows_now_visible": len(old_hold & new_dev),
                }
            )
        return lineage, exposures

    def _lineage_datasets(self, ds: dict[str, Any]) -> list[str]:
        key = ds.get("lineage") or ds["id"]
        rows = self.ledger.query("SELECT id FROM datasets WHERE id = ? OR lineage = ?", (key, key))
        return [r["id"] for r in rows] or [ds["id"]]

    def list_datasets(self) -> list[dict[str, Any]]:
        rows = self.ledger.query("SELECT * FROM datasets ORDER BY created")
        return [
            {
                "dataset_id": r["id"],
                "name": r["name"],
                "task": r["task"],
                "target": r["target"],
                "n_dev": r["n_dev"],
                "n_holdout": r["n_holdout"],
                "cv": r["split"]["cv"],
                "warnings": len(r["warnings"]),
                "description": r["description"],
            }
            for r in rows
        ]

    def dataset_profile(self, dataset: str, columns: list[str] | None = None) -> dict[str, Any]:
        ds = self._dataset(dataset)
        out: dict[str, Any] = {
            "dataset_id": ds["id"],
            "name": ds["name"],
            "description": ds["description"],
            "scope": "development split only (the sealed holdout is never profiled)",
            "split": ds["split"],
            "warnings": ds["warnings"],
            **ds["profile"],
        }
        if columns:
            dev = self.load_dev(ds["id"])
            out["column_analysis"] = [
                datasets.column_analysis(dev, c, ds["target"], ds["task"]) for c in columns[:10]
            ]
        return out

    # ------------------------------------------------------------------
    # Studies
    # ------------------------------------------------------------------
    def create_study(
        self,
        title: str,
        objective: str,
        dataset: str,
        metric: str | None = None,
        budget: dict[str, Any] | None = None,
        governance_settings: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        ds = self._dataset(dataset)
        gov = governance.normalize(governance_settings)
        metric = metric or metrics.DEFAULT_METRIC[ds["task"]]
        if metric not in metrics.metrics_for(ds["task"]):
            raise HypoTrekError(
                f"Metric '{metric}' is not valid for {ds['task']}. Options: {metrics.metrics_for(ds['task'])}"
            )
        unknown = set(budget or {}) - set(DEFAULT_BUDGET)
        if unknown:
            raise HypoTrekError(f"Unknown budget keys {sorted(unknown)}. Valid: {sorted(DEFAULT_BUDGET)}")
        b = {**DEFAULT_BUDGET, **(budget or {})}
        if gov.get("mode") == "managed" and b["max_replication_runs"] is None:
            # Managed studies require replication; it gets its own budget instead of competing with
            # the experiments.
            b["max_replication_runs"] = MANAGED_REPLICATION_RUNS
        if b["max_holdout_evaluations"] > 10:
            raise IntegrityError("max_holdout_evaluations above 10 defeats the purpose of a sealed holdout.")
        study_id = new_id("study")
        row = {
            "id": study_id,
            "title": title,
            "objective": objective,
            "dataset_id": ds["id"],
            "metric": metric,
            "budget": b,
            "governance": gov,
            "status": "active",
            "created": now_iso(),
            "actor": self.actor,
        }
        with self.ledger.tx() as con:
            self.ledger.insert(con, "studies", row)
            self.ledger.append_event(
                con,
                self.actor,
                "study.created",
                study_id,
                {
                    "title": title,
                    "objective": objective,
                    "dataset_id": ds["id"],
                    "metric": metric,
                    "budget": b,
                    "governance": gov,
                },
            )
        return {
            "study_id": study_id,
            "dataset": ds["name"],
            "primary_metric": metric,
            "higher_is_better": metrics.higher_is_better(metric),
            "budget": b,
            "governance": gov,
            "protocol": (
                "The primary metric is fixed for this study. All runs are scored on the dataset's frozen "
                f"CV folds ({ds['split']['cv']}). Start with baselines (role='baseline'), then propose "
                "hypotheses and test each with candidate runs compared against a reference run."
            ),
        }

    # Compute accounting. A finished job (run, holdout evaluation or model export, whatever its
    # outcome) is charged the seconds it actually used; a queued or running job holds a reservation
    # of its maximum (its timeout) until it finishes. Admission compares limits with spent plus
    # reserved seconds inside the write transaction, so concurrent launches, from any number of
    # processes, can never commit more compute than the budget allows.
    _JOB_TABLES = ("runs", "holdout_evals", "models")

    def _compute(self, con: Any, study_id: str | None = None) -> tuple[float, float]:
        spent = reserved = 0.0
        where, params = ("study_id = ? AND ", (study_id,)) if study_id else ("", ())
        for t in self._JOB_TABLES:
            row = con.execute(
                f"SELECT COALESCE(SUM(CASE WHEN status IN ('queued','running') THEN 0 ELSE compute_seconds END), 0), "
                f"COALESCE(SUM(CASE WHEN status IN ('queued','running') THEN COALESCE(reserved_seconds, 0) ELSE 0 END), 0) "
                f"FROM {t} WHERE {where}1",
                params,
            ).fetchone()
            spent += float(row[0] or 0)
            reserved += float(row[1] or 0)
        return spent, reserved

    def _holdout_used(self, con: Any, study: dict[str, Any]) -> tuple[int, int]:
        """Holdout evaluations (not failed) by this study and by every study on the same data lineage."""
        own = con.execute(
            "SELECT COUNT(*) FROM holdout_evals WHERE study_id = ? AND status != 'failed'", (study["id"],)
        ).fetchone()[0]
        ds = con.execute("SELECT id, lineage FROM datasets WHERE id = ?", (study["dataset_id"],)).fetchone()
        key = ds["lineage"] or ds["id"]
        lineage = [
            r[0] for r in con.execute("SELECT id FROM datasets WHERE id = ? OR lineage = ?", (key, key))
        ]
        marks = ",".join("?" for _ in lineage)
        shared = con.execute(
            "SELECT COUNT(*) FROM holdout_evals h JOIN studies s ON s.id = h.study_id "
            f"WHERE s.dataset_id IN ({marks}) AND h.status != 'failed'",
            lineage,
        ).fetchone()[0]
        return int(own), int(shared)

    def _usage_in(self, con: Any, study: dict[str, Any]) -> dict[str, Any]:
        sid = study["id"]
        b = study["budget"]
        by_status = {
            r[0]: r[1]
            for r in con.execute(
                "SELECT status, COUNT(*) FROM runs WHERE study_id = ? GROUP BY status", (sid,)
            )
        }
        runs = sum(by_status.values())
        rep_limit = b.get("max_replication_runs")
        replication: dict[str, Any] | None = None
        if rep_limit is not None:
            n_rep = int(
                con.execute(
                    "SELECT COUNT(*) FROM runs WHERE study_id = ? AND role = 'replication'", (sid,)
                ).fetchone()[0]
            )
            runs -= n_rep
            replication = {"used": n_rep, "limit": int(rep_limit)}
        spent, reserved = self._compute(con, sid)
        own, shared = self._holdout_used(con, study)
        hold: dict[str, Any] = {"used": shared, "limit": b["max_holdout_evaluations"]}
        if shared != own:
            hold["used_by_this_study"] = own
            hold["note"] = "Counts evaluations by all studies on this data, which share one holdout."
        return {
            # Every launched run counts, whatever its outcome (failed and cancelled runs included).
            "runs": {"used": runs, "limit": b["max_runs"], "by_status": by_status},
            **({"replication_runs": replication} if replication else {}),
            "compute_seconds": {
                "used": round(spent, 1),
                "reserved": round(reserved, 1),
                "limit": b["max_compute_seconds"],
                "available": round(max(0.0, b["max_compute_seconds"] - spent - reserved), 1),
            },
            "holdout_evaluations": hold,
            "run_timeout_seconds": b["run_timeout_seconds"],
        }

    def _budget_usage(self, study: dict[str, Any]) -> dict[str, Any]:
        with self.ledger.read() as con:
            return self._usage_in(con, study)

    def _lab_limits(self) -> dict[str, Any]:
        return dict(self.settings.get("lab_limits") or {})

    def _lab_available(self, con: Any) -> tuple[float, int | None]:
        """Lab-wide compute seconds still available (inf without a limit) and runs left (None)."""
        lim = self._lab_limits()
        compute = math.inf
        if lim.get("max_compute_seconds") is not None:
            spent, reserved = self._compute(con)
            compute = float(lim["max_compute_seconds"]) - spent - reserved
        runs_left = None
        if lim.get("max_runs") is not None:
            runs_left = int(lim["max_runs"]) - int(con.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
        return compute, runs_left

    def _reserve(self, con: Any, study: dict[str, Any], requested: float, what: str) -> int:
        """Seconds a new job may reserve, or BudgetExceededError. Call inside the write transaction."""
        usage = self._usage_in(con, study)
        study_left = usage["compute_seconds"]["available"]
        lab_left, _ = self._lab_available(con)
        if study_left <= 5:
            raise BudgetExceededError(
                f"Compute budget exhausted ({study['budget']['max_compute_seconds']} s; "
                f"{usage['compute_seconds']['used']} s spent and {usage['compute_seconds']['reserved']} s "
                f"reserved by queued or running jobs). The {what} was not started."
            )
        if lab_left <= 5:
            raise BudgetExceededError(
                f"The lab-wide compute limit ({self._lab_limits()['max_compute_seconds']} s across all "
                f"studies) is exhausted. The {what} was not started."
            )
        return int(min(requested, study_left, lab_left))

    # Idempotency: a retried call (for example a re-delivered A2A message) with the same key returns
    # the original result instead of acting twice. Keys are scoped per actor.
    def _idem_check(self, con: Any, key: str | None, operation: str, request: dict[str, Any]) -> str | None:
        if not key:
            return None
        rh = sha256_text(canonical_json({"operation": operation, "request": request}))
        row = con.execute(
            "SELECT * FROM idempotency WHERE actor = ? AND key = ?", (self.actor, key)
        ).fetchone()
        if row is None:
            return None
        if row["operation"] != operation or row["request_hash"] != rh:
            raise IntegrityError(
                f"The idempotency key '{key}' was already used by {self.actor} for a different request "
                f"({row['operation']} -> {row['entity_id']}). Use a new key for a new request."
            )
        return row["entity_id"]

    def _idem_store(
        self, con: Any, key: str | None, operation: str, request: dict[str, Any], entity_id: str
    ) -> None:
        if not key:
            return
        con.execute(
            "INSERT INTO idempotency(actor, key, operation, request_hash, entity_id, created) VALUES (?,?,?,?,?,?)",
            (
                self.actor,
                key,
                operation,
                sha256_text(canonical_json({"operation": operation, "request": request})),
                entity_id,
                now_iso(),
            ),
        )

    def list_studies(self) -> list[dict[str, Any]]:
        out = []
        for s in self.ledger.query("SELECT * FROM studies ORDER BY created"):
            best = self._leaderboard(s, limit=1)
            out.append(
                {
                    "study_id": s["id"],
                    "title": s["title"],
                    "status": s["status"],
                    "metric": s["metric"],
                    "best_run": best[0] if best else None,
                    "budget": self._budget_usage(s),
                }
            )
        return out

    def _leaderboard(self, study: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
        metric = study["metric"]
        rows = self.ledger.query(
            "SELECT * FROM runs WHERE study_id = ? AND status = 'succeeded'", (study["id"],)
        )
        rows = [r for r in rows if r["metrics"] and r["metrics"].get(metric, {}).get("mean") is not None]
        # Runs that use columns flagged as possible leakage rank below every clean run, so an
        # inflated score never tops the leaderboard. They stay listed, with a warning.
        sign = -1.0 if metrics.higher_is_better(metric) else 1.0
        flagged = self._flagged_columns(study["id"])
        rows.sort(
            key=lambda r: (
                bool(flagged & set(r["spec"]["resolved_features"]["all"])),
                sign * r["metrics"][metric]["mean"],
            )
        )
        return [self._run_summary(r, metric) for r in rows[:limit]]

    def _run_summary(self, r: dict[str, Any], metric: str | None = None) -> dict[str, Any]:
        spec = r["spec"]
        model = spec["model"]
        label = model["name"] if model["kind"] == "declarative" else f"code:{model['code_hash'][:10]}"
        out: dict[str, Any] = {
            "run_id": r["id"],
            "name": r["name"],
            "role": r["role"],
            "status": r["status"],
            "model": label,
            "hypothesis_id": r["hypothesis_id"],
        }
        if metric and r["metrics"] and metric in r["metrics"]:
            m = r["metrics"][metric]
            out[metric] = f"{m['mean']:.4f} ± {m['std']:.4f}"
        if r.get("compute_seconds") is not None:
            out["compute_seconds"] = round(r["compute_seconds"], 1)
        flagged = self._flagged_columns(r["study_id"]) & set(r["spec"]["resolved_features"]["all"])
        if flagged:
            out["warning"] = f"uses possible-leakage columns {sorted(flagged)}"
        return out

    def _flagged_columns(self, study_id: str) -> set[str]:
        cache = self.__dict__.setdefault("_flag_cache", {})
        if study_id not in cache:
            s = self._study(study_id)
            ds = self._dataset(s["dataset_id"])
            cache[study_id] = {
                w["column"] for w in ds["warnings"] if w.get("type") == "possible_target_leakage"
            }
        return cache[study_id]

    def study_status(self, study_id: str) -> dict[str, Any]:
        s = self._study(study_id)
        self._reap_stale()
        ds = self._dataset(s["dataset_id"])
        hyps = self.ledger.query("SELECT * FROM hypotheses WHERE study_id = ? ORDER BY created", (study_id,))
        runs = self.ledger.query("SELECT * FROM runs WHERE study_id = ? ORDER BY created", (study_id,))
        notes = self.ledger.query(
            "SELECT * FROM notes WHERE study_id = ? ORDER BY created DESC LIMIT 8", (study_id,)
        )
        findings = self.ledger.query(
            "SELECT * FROM findings WHERE study_id = ? ORDER BY created", (study_id,)
        )
        holdouts = self.ledger.query(
            "SELECT * FROM holdout_evals WHERE study_id = ? ORDER BY created", (study_id,)
        )
        hints: list[str] = []
        if not any(r["role"] == "baseline" for r in runs):
            hints.append(
                "No baseline yet: run model 'dummy' and a simple model (e.g. 'linear') with role='baseline'."
            )
        open_h = [h for h in hyps if h["status"] in ("proposed", "testing")]
        if not hyps and runs:
            hints.append(
                "Runs exist but no hypotheses. Write down what you expect before the next experiment."
            )
        for h in open_h:
            if not any(r["hypothesis_id"] == h["id"] for r in runs):
                hints.append(f"Hypothesis {h['id']} has no runs yet.")
        flagged = [w["column"] for w in ds["warnings"] if w.get("type") == "possible_target_leakage"]
        if flagged:
            used = [
                r["id"]
                for r in runs
                if r["status"] == "succeeded"
                and set(flagged) & set(r["spec"].get("resolved_features", {}).get("all", []))
            ]
            if used:
                hints.append(
                    f"Runs {used[:5]} use columns flagged as possible leakage {flagged}. Investigate."
                )
        active = [self._run_summary(r) for r in runs if r["status"] in ACTIVE]
        return round_floats(
            {
                "study_id": s["id"],
                "title": s["title"],
                "objective": s["objective"],
                "status": s["status"],
                "dataset": {"id": ds["id"], "name": ds["name"], "task": ds["task"], "cv": ds["split"]["cv"]},
                "primary_metric": s["metric"],
                "higher_is_better": metrics.higher_is_better(s["metric"]),
                "budget": self._budget_usage(s),
                "leaderboard": self._leaderboard(s, limit=10),
                "active_runs": active,
                "failed_runs": [self._run_summary(r) for r in runs if r["status"] in ("failed", "timeout")][
                    -5:
                ],
                "hypotheses": [
                    {
                        "hypothesis_id": h["id"],
                        "status": h["status"],
                        "statement": h["statement"],
                        **(
                            {
                                "evidence": {
                                    k: h["verdict"].get(k) for k in ("candidate_run", "reference_run")
                                },
                                "improvement_ci": [
                                    h["verdict"]["test"]["ci_low"],
                                    h["verdict"]["test"]["ci_high"],
                                ],
                            }
                            if h["verdict"] and "test" in h["verdict"]
                            else {}
                        ),
                    }
                    for h in hyps
                ],
                "findings": [
                    {
                        "finding_id": f["id"],
                        "statement": f["statement"],
                        "confidence": f["confidence"],
                        "status": governance.finding_state(self, f)["state"]
                        if governance.managed(s)
                        else (f.get("status") or "recorded"),
                    }
                    for f in findings
                ],
                "recent_notes": [{"kind": n["kind"], "text": n["text"], "actor": n["actor"]} for n in notes],
                # Every todo, however old: what a previous session (or another agent) left to do.
                "todos": [
                    {"text": n["text"], "actor": n["actor"], "created": n["created"]}
                    for n in self.ledger.query(
                        "SELECT * FROM notes WHERE study_id = ? AND kind = 'todo' ORDER BY created",
                        (study_id,),
                    )
                ],
                "holdout_evaluations": [
                    {
                        "id": h["id"],
                        "run_id": h["run_id"],
                        "status": h["status"],
                        **({s["metric"]: h["metrics"].get(s["metric"])} if h["metrics"] else {}),
                    }
                    for h in holdouts
                ],
                "governance": governance.settings(s),
                "reviews_pending": [
                    {"hypothesis_id": h["id"], "by": h["actor"]}
                    for h in hyps
                    if h.get("review_status") == "pending"
                ],
                "final_candidate": [
                    {"freeze_id": f["id"], "run_id": f["run_id"], "status": f["status"], "by": f["actor"]}
                    for f in self.ledger.query(
                        "SELECT * FROM freezes WHERE study_id = ? ORDER BY created", (study_id,)
                    )
                ],
                "hints": hints,
            }
        )

    def overview(self) -> dict[str, Any]:
        self._reap_stale()
        ds = self.list_datasets()
        st = self.list_studies()
        active = self.ledger.query("SELECT * FROM runs WHERE status IN ('queued','running')")
        out: dict[str, Any] = {
            "lab": str(self.root),
            "hypotrek_version": __version__,
            "datasets": ds,
            "studies": st,
            "active_runs": [self._run_summary(r) for r in active],
            "concurrency": self.settings,
            "compute": compute_report(),
        }
        if not ds:
            out["getting_started"] = (
                "Register data with dataset_register (a CSV/Parquet path, 'sklearn:breast_cancer', "
                "'openml:<id>', or 'synthetic:churn'), inspect it with dataset_profile, then study_create."
            )
        return out

    # ------------------------------------------------------------------
    # Hypotheses
    # ------------------------------------------------------------------
    def propose_hypothesis(
        self,
        study_id: str,
        statement: str,
        rationale: str,
        expect: str = "improvement",
        min_effect: float = 0.0,
        metric: str | None = None,
        parent_id: str | None = None,
        kind: str = "exploratory",
        plan: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        s = self._study(study_id)
        governance.require(self, s, "hypothesize", "register hypotheses")
        if kind not in HYPOTHESIS_KINDS:
            raise HypoTrekError(f"kind must be one of {HYPOTHESIS_KINDS}")
        if expect not in EXPECTATIONS:
            raise HypoTrekError(f"expect must be one of {EXPECTATIONS}")
        if len(statement.strip()) < 15:
            raise HypoTrekError("State the hypothesis as a specific, falsifiable sentence.")
        ds = self._dataset(s["dataset_id"])
        metric = metric or s["metric"]
        if metric not in metrics.metrics_for(ds["task"]):
            raise HypoTrekError(f"Metric '{metric}' is not valid for this task")
        if min_effect < 0 or not math.isfinite(min_effect):
            raise HypoTrekError("min_effect must be a non-negative number")
        if parent_id:
            self._hypothesis(parent_id)
        binding: dict[str, Any] | None = None
        if kind == "confirmatory":
            if plan is None and governance.managed(s):
                raise HypoTrekError(
                    "In a managed study a confirmatory hypothesis must be registered with its plan: "
                    "plan={'candidate': {...experiment_run arguments...}, 'reference_run': '<run id>'}."
                )
            if plan is not None:
                binding = governance.bind_confirmatory(self, s, plan)
        elif plan is not None:
            raise HypoTrekError("plan binds a confirmatory test; exploratory hypotheses do not take one.")
        review_status = (
            "pending"
            if kind == "confirmatory"
            and governance.managed(s)
            and governance.settings(s).get("independent_review")
            else "not_required"
        )
        similar = []
        for h in self.ledger.query(
            "SELECT h.*, s.dataset_id FROM hypotheses h JOIN studies s ON s.id = h.study_id"
        ):
            sim = jaccard(statement, h["statement"])
            if sim >= 0.5:
                similar.append(
                    {
                        "hypothesis_id": h["id"],
                        "study_id": h["study_id"],
                        "status": h["status"],
                        "statement": h["statement"],
                        "similarity": round(sim, 2),
                        "same_dataset": h["dataset_id"] == s["dataset_id"],
                    }
                )
        similar.sort(key=lambda x: -x["similarity"])
        hid = new_id("hypothesis")
        prediction = {"expect": expect, "min_effect": float(min_effect), "metric": metric, "alpha": 0.05}
        ts = now_iso()
        row = {
            "id": hid,
            "study_id": study_id,
            "statement": statement.strip(),
            "rationale": rationale.strip(),
            "prediction": prediction,
            "parent_id": parent_id,
            "status": "proposed",
            "verdict": None,
            "created": ts,
            "updated": ts,
            "actor": self.actor,
            "kind": kind,
            "binding": binding,
            "review_status": review_status,
        }
        request = {
            "study_id": study_id,
            "statement": row["statement"],
            "prediction": prediction,
            "kind": kind,
            "binding": binding,
        }
        with self.ledger.tx() as con:
            replay = self._idem_check(con, idempotency_key, "propose_hypothesis", request)
            if replay is None:
                if binding is not None:
                    # A confirmatory test must be registered before its result can be known.
                    seen = con.execute(
                        "SELECT id FROM runs WHERE study_id = ? AND fingerprint = ? LIMIT 1",
                        (study_id, binding["candidate_fingerprint"]),
                    ).fetchone()
                    if seen is not None:
                        raise IntegrityError(
                            f"The planned candidate experiment was already run ({seen['id']}), so its result "
                            "may be known. Register this hypothesis as exploratory, or plan a new experiment."
                        )
                self.ledger.insert(con, "hypotheses", row)
                self._idem_store(con, idempotency_key, "propose_hypothesis", request, hid)
                self.ledger.append_event(
                    con,
                    self.actor,
                    "hypothesis.proposed",
                    hid,
                    {
                        "study_id": study_id,
                        "statement": row["statement"],
                        "prediction": prediction,
                        "kind": kind,
                        "binding": binding,
                        "review_status": review_status,
                    },
                )
        if replay is not None:
            return {"hypothesis_id": replay, "idempotent_replay": True}
        out: dict[str, Any] = {
            "hypothesis_id": hid,
            "kind": kind,
            "prediction": prediction,
            "registered_at": ts,
            "how_to_test": "Launch candidate runs with hypothesis_id set, then call hypothesis_conclude with the "
            "candidate run and a reference run (usually the best baseline). The verdict is computed from a "
            "paired test over identical folds.",
        }
        if binding is not None:
            out["binding"] = binding
            out["review_status"] = review_status
            if review_status == "pending":
                out["how_to_test"] = (
                    "A different agent must approve this hypothesis with review_submit before its candidate "
                    "can run. Then launch exactly the planned candidate (role='candidate', hypothesis_id set) "
                    "and conclude it against the bound reference run."
                )
        if similar:
            # Lexical similarity is a review signal, not a judgement: similar wording can describe a
            # scientifically different hypothesis, and different wording the same one.
            out["similar_existing_hypotheses"] = similar[:5]
            refuted = [x for x in similar if x["status"] == "refuted"]
            if refuted:
                out["warning"] = (
                    "A similar hypothesis was already refuted. Explain what is different this time."
                )
        return out

    def list_hypotheses(self, study_id: str, status: str | None = None) -> list[dict[str, Any]]:
        self._study(study_id)
        sql, params = "SELECT * FROM hypotheses WHERE study_id = ?", [study_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        rows = self.ledger.query(sql + " ORDER BY created", params)
        out = []
        for h in rows:
            runs = self.ledger.query("SELECT id, status FROM runs WHERE hypothesis_id = ?", (h["id"],))
            out.append(
                round_floats(
                    {
                        "hypothesis_id": h["id"],
                        "status": h["status"],
                        "kind": h.get("kind") or "exploratory",
                        "review_status": h.get("review_status") or "not_required",
                        "statement": h["statement"],
                        "rationale": h["rationale"],
                        "prediction": h["prediction"],
                        "parent_id": h["parent_id"],
                        "actor": h["actor"],
                        "runs": [r["id"] for r in runs],
                        "verdict": h["verdict"],
                    }
                    | ({"binding": h["binding"]} if h.get("binding") else {})
                )
            )
        return out

    def conclude_hypothesis(
        self,
        hypothesis_id: str,
        candidate_run: str,
        reference_run: str,
        reasoning: str,
        verdict: str | None = None,
        override_reason: str | None = None,
    ) -> dict[str, Any]:
        h = self._hypothesis(hypothesis_id)
        if h["status"] == "withdrawn":
            raise IntegrityError(f"Hypothesis {hypothesis_id} was withdrawn and cannot be concluded.")
        if h["status"] in VERDICTS:
            raise IntegrityError(
                f"Hypothesis {hypothesis_id} was already concluded as '{h['status']}'. Propose a refined "
                "hypothesis (parent_id=...) instead of re-testing until a preferred answer appears."
            )
        cand, ref = self._run(candidate_run), self._run(reference_run)
        for r in (cand, ref):
            if r["study_id"] != h["study_id"]:
                raise IntegrityError(f"Run {r['id']} belongs to another study.")
            if r["status"] != "succeeded":
                raise HypoTrekError(
                    f"Run {r['id']} has status '{r['status']}'; only succeeded runs are evidence."
                )
        if candidate_run == reference_run:
            raise HypoTrekError("Candidate and reference runs must differ.")
        pred = h["prediction"]
        test = self._paired_test(cand, ref, pred["metric"], pred.get("alpha", 0.05))
        statistical = stats.decide(pred["expect"], test["ci_low"], test["ci_high"], pred["min_effect"])
        if verdict is not None and verdict not in VERDICTS:
            raise HypoTrekError(f"verdict must be one of {VERDICTS}")
        final = verdict or statistical
        overridden = final != statistical
        if overridden and not (override_reason and len(override_reason.strip()) >= 20):
            raise IntegrityError(
                f"The statistical verdict is '{statistical}' (improvement CI "
                f"[{test['ci_low']:.4f}, {test['ci_high']:.4f}] vs min_effect {pred['min_effect']}). "
                "To record a different verdict, give override_reason explaining why (at least 20 characters)."
            )
        integrity_notes = []
        if cand["hypothesis_id"] != hypothesis_id:
            integrity_notes.append("Candidate run was not launched under this hypothesis.")
        if cand["created"] < h["created"]:
            integrity_notes.append(
                "Post-hoc: the candidate run was launched before the hypothesis was registered "
                "(risk of hypothesizing after results are known)."
            )
        governance.check_conclusion(self, h, cand, ref, overridden)
        record = {
            "verdict": final,
            "statistical_verdict": statistical,
            "overridden": overridden,
            "override_reason": override_reason if overridden else None,
            "reasoning": reasoning,
            "candidate_run": candidate_run,
            "reference_run": reference_run,
            "metric": pred["metric"],
            "test": test,
            "integrity_notes": integrity_notes,
            "kind": h.get("kind") or "exploratory",
            "concluded_by": self.actor,
            "concluded_at": now_iso(),
        }
        # The state transition is a compare-and-set inside one transaction: only one conclusion (or
        # withdrawal) of a hypothesis can ever be recorded, however many agents try at once.
        with self.ledger.tx() as con:
            n_tests = (
                con.execute(
                    "SELECT COUNT(*) FROM hypotheses WHERE study_id = ? AND status IN ('supported','refuted','inconclusive')",
                    (h["study_id"],),
                ).fetchone()[0]
                or 0
            ) + 1
            record["tests_in_study"] = n_tests
            cur = con.execute(
                "UPDATE hypotheses SET status = ?, verdict = ?, updated = ? "
                "WHERE id = ? AND status IN ('proposed', 'testing')",
                (final, dumps(record), now_iso(), hypothesis_id),
            )
            if cur.rowcount != 1:
                now = con.execute("SELECT status FROM hypotheses WHERE id = ?", (hypothesis_id,)).fetchone()
                raise IntegrityError(
                    f"Hypothesis {hypothesis_id} was closed ({now['status']}) by another call while this "
                    "conclusion was being computed. Its recorded verdict stands."
                )
            self.ledger.append_event(con, self.actor, "hypothesis.concluded", hypothesis_id, record)
        out = round_floats({"hypothesis_id": hypothesis_id, **record})
        if n_tests >= 5:
            out["multiple_testing_note"] = (
                f"This is test #{n_tests} in the study. The study report applies a Holm correction across tests."
            )
        return out

    def withdraw_hypothesis(self, hypothesis_id: str, reason: str) -> dict[str, Any]:
        """Close an open hypothesis without a verdict (for example, its experiment could not run).

        Withdrawal is recorded and shown in the report. It is refused once a succeeded run has been
        launched under the hypothesis, because the result is then known: conclude it instead.
        """
        h = self._hypothesis(hypothesis_id)
        if h["status"] in CLOSED:
            raise IntegrityError(f"Hypothesis {hypothesis_id} is already closed ({h['status']}).")
        if len(reason.strip()) < 20:
            raise HypoTrekError("Explain why the hypothesis is withdrawn (at least 20 characters).")
        record = {"withdrawn": True, "reason": reason.strip(), "by": self.actor, "at": now_iso()}
        with self.ledger.tx() as con:
            succeeded = con.execute(
                "SELECT id FROM runs WHERE hypothesis_id = ? AND status = 'succeeded'", (hypothesis_id,)
            ).fetchone()
            if succeeded:
                raise IntegrityError(
                    f"Run {succeeded['id']} under this hypothesis already succeeded, so its outcome is known. "
                    "Conclude the hypothesis with hypothesis_conclude instead of withdrawing it."
                )
            cur = con.execute(
                "UPDATE hypotheses SET status = 'withdrawn', verdict = ?, updated = ? "
                "WHERE id = ? AND status IN ('proposed', 'testing')",
                (dumps(record), now_iso(), hypothesis_id),
            )
            if cur.rowcount != 1:
                raise IntegrityError(f"Hypothesis {hypothesis_id} was closed by another call meanwhile.")
            self.ledger.append_event(con, self.actor, "hypothesis.withdrawn", hypothesis_id, record)
        return {"hypothesis_id": hypothesis_id, "status": "withdrawn", "reason": record["reason"]}

    # ------------------------------------------------------------------
    # Experiments
    # ------------------------------------------------------------------
    def _validate_expression(self, expr: str, allowed_names: set[str]) -> None:
        # Columns whose names are not identifiers are written in backticks, as in pandas.
        quoted = re.findall(r"`([^`]+)`", expr)
        for i, col in enumerate(quoted):
            if col not in allowed_names:
                raise HypoTrekError(f"Expression '{expr}' references unknown numeric column '{col}'.")
            expr = expr.replace(f"`{col}`", f"__col{i}", 1)
            allowed_names = allowed_names | {f"__col{i}"}
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as e:
            raise HypoTrekError(f"Invalid derived feature expression '{expr}': {e.msg}") from e
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_EXPR_NODES):
                raise HypoTrekError(f"Expression '{expr}' uses unsupported syntax ({type(node).__name__}).")
            if isinstance(node, ast.Call):
                if not (isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_EXPR_FUNCS):
                    raise HypoTrekError(f"Only these functions are allowed: {sorted(_ALLOWED_EXPR_FUNCS)}")
            elif isinstance(node, ast.Name) and node.id not in allowed_names | _ALLOWED_EXPR_FUNCS:
                raise HypoTrekError(
                    f"Expression '{expr}' references '{node.id}', which is not a numeric feature column."
                )

    def _resolve_features(
        self, ds: dict[str, Any], include: list[str] | None, exclude: list[str] | None
    ) -> tuple[dict[str, list[str]], list[str]]:
        kinds = {c["name"]: c["kind"] for c in ds["columns"]}
        target = ds["target"]
        auto_excluded = {*ds["id_columns"], *(c for c in (ds["group_column"], ds["time_column"]) if c)}
        notes: list[str] = []
        for c in [*(include or []), *(exclude or [])]:
            if c not in kinds:
                raise HypoTrekError(f"Unknown column '{c}'")
        if include and target in include:
            raise IntegrityError("The target column cannot be used as a feature.")
        if include:
            cols = [c for c in include if kinds[c] != "datetime"]
            explicit_ids = [c for c in include if c in auto_excluded]
            if explicit_ids:
                notes.append(f"Explicitly including identifier/group/time columns {explicit_ids}.")
        else:
            cols = [c for c in kinds if c != target and c not in auto_excluded and kinds[c] != "datetime"]
        cols = [c for c in cols if c not in set(exclude or [])]
        if not cols:
            raise HypoTrekError("No features left after include/exclude.")
        numeric = [c for c in cols if kinds[c] in ("numeric", "boolean")]
        categorical = [c for c in cols if kinds[c] == "categorical"]
        flagged = {w["column"] for w in ds["warnings"] if w.get("type") == "possible_target_leakage"}
        used_flagged = sorted(flagged & set(cols))
        if used_flagged:
            notes.append(f"Uses columns flagged as possible target leakage: {used_flagged}.")
        return {"numeric": numeric, "categorical": categorical, "all": cols}, notes

    def _store_code(self, code: str | None, code_path: str | None) -> tuple[str, str]:
        if code_path:
            p = Path(code_path).expanduser()
            if not p.exists():
                raise HypoTrekError(f"code_path not found: {p}")
            code = p.read_text(encoding="utf-8")
            origin = p.name
        else:
            origin = "inline"
        assert code is not None
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            raise HypoTrekError(f"Model code has a syntax error at line {e.lineno}: {e.msg}") from e
        if not any(isinstance(n, ast.FunctionDef) and n.name == "build_model" for n in tree.body):
            raise HypoTrekError("Model code must define a top-level function build_model(params, schema).")
        h = sha256_text(code)
        path = self.paths.code_file(h)
        if not path.exists():
            path.write_bytes(code.encode("utf-8"))  # bytes: no newline translation, hash stays valid
        return h, origin

    def _build_spec(
        self,
        ds: dict[str, Any],
        model: str | None = None,
        params: dict[str, Any] | None = None,
        preprocessing: dict[str, Any] | None = None,
        code: str | None = None,
        code_path: str | None = None,
        include_features: list[str] | None = None,
        exclude_features: list[str] | None = None,
        derived_features: dict[str, str] | None = None,
        seed: int = 0,
        compute_importance: bool = True,
        resample_seed: int | None = None,
    ) -> tuple[dict[str, Any], list[str], list[dict[str, Any]], str]:
        """Validate an experiment and resolve it to a spec and its fingerprint (spec, notes, code flags, fp)."""
        if bool(model) == bool(code or code_path):
            raise HypoTrekError("Give exactly one of model (a catalog name) or code/code_path (code mode).")
        features, notes = self._resolve_features(ds, include_features, exclude_features)
        derived = dict(derived_features or {})
        allowed = set(features["all"])
        for fname, expr in derived.items():
            if not fname.isidentifier() or fname in {c["name"] for c in ds["columns"]}:
                raise HypoTrekError(f"Derived feature name '{fname}' must be a new identifier.")
            self._validate_expression(expr, {c for c in allowed if c in features["numeric"]})
        code_flags: list[dict[str, Any]] = []
        if model:
            models.validate_declarative(model, params or {}, ds["task"], preprocessing or {})
            model_spec: dict[str, Any] = {
                "kind": "declarative",
                "name": model,
                "params": params or {},
                "preprocessing": preprocessing or {},
            }
        else:
            if preprocessing:
                raise HypoTrekError(
                    "preprocessing applies to catalog models; in code mode build it in build_model."
                )
            code_hash, origin = self._store_code(code, code_path)
            model_spec = {"kind": "code", "code_hash": code_hash, "origin": origin, "params": params or {}}
            code_flags = audit.scan_code(self.paths.code_file(code_hash).read_text(encoding="utf-8"))
            if code_flags:
                notes.append(
                    "Code audit: the model code "
                    + ", ".join(sorted({f["concern"] for f in code_flags}))
                    + f" (lines {sorted({f['line'] for f in code_flags})[:8]}). Model code should use only the "
                    "rows HypoTrek passes to fit and predict; this is recorded with the run."
                )
        spec = {
            "model": model_spec,
            "resolved_features": features,
            "derived_features": derived,
            "seed": int(seed),
            "compute_importance": bool(compute_importance),
        }
        if resample_seed is not None:
            if ds.get("time_column"):
                raise HypoTrekError(
                    "Time-ordered data has one fixed sequence of splits; it cannot be resampled."
                )
            # Evaluated on a fresh cross-validation partition of the development rows.
            spec["resample_seed"] = int(resample_seed)
        fingerprint = sha256_text(canonical_json({"dataset": ds["id"], "splits": ds["splits_hash"], **spec}))
        return spec, notes, code_flags, fingerprint

    def run_splits_path(self, run: dict[str, Any]) -> Path:
        """The CV splits a run was evaluated on: its own resampled splits, or the dataset's."""
        own = self.paths.run_dir(run["id"]) / "cv_splits.npz"
        return own if own.exists() else self.paths.splits(self._study(run["study_id"])["dataset_id"])

    def _spec_fingerprint(self, study: dict[str, Any], **kwargs: Any) -> tuple[str, dict[str, Any]]:
        spec, _, _, fp = self._build_spec(self._dataset(study["dataset_id"]), **kwargs)
        return fp, spec

    def run_experiment(
        self,
        study_id: str,
        name: str,
        model: str | None = None,
        params: dict[str, Any] | None = None,
        preprocessing: dict[str, Any] | None = None,
        code: str | None = None,
        code_path: str | None = None,
        include_features: list[str] | None = None,
        exclude_features: list[str] | None = None,
        derived_features: dict[str, str] | None = None,
        hypothesis_id: str | None = None,
        role: str = "exploration",
        seed: int = 0,
        compute_importance: bool = True,
        allow_duplicate: bool = False,
        timeout_seconds: int | None = None,
        replicate_of: str | None = None,
        idempotency_key: str | None = None,
        resample_seed: int | None = None,
    ) -> dict[str, Any]:
        s = self._study(study_id)
        if s["status"] != "active":
            raise HypoTrekError(f"Study {study_id} is {s['status']}.")
        ds = self._dataset(s["dataset_id"])
        if role not in ROLES:
            raise HypoTrekError(f"role must be one of {ROLES}")
        if hypothesis_id:
            h = self._hypothesis(hypothesis_id)
            if h["study_id"] != study_id:
                raise HypoTrekError("Hypothesis belongs to another study.")
            if h["status"] in CLOSED:
                raise IntegrityError(f"Hypothesis {hypothesis_id} is already closed ({h['status']}).")
        governance.require(self, s, ("experiment", "replicate"), "launch runs")
        spec, notes, code_flags, fingerprint = self._build_spec(
            ds,
            model,
            params,
            preprocessing,
            code,
            code_path,
            include_features,
            exclude_features,
            derived_features,
            seed,
            compute_importance,
            resample_seed,
        )
        model_spec = spec["model"]
        request = {
            "study_id": study_id,
            "name": name,
            "fingerprint": fingerprint,
            "role": role,
            "hypothesis_id": hypothesis_id,
            "allow_duplicate": allow_duplicate,
            "replicate_of": replicate_of,
            "timeout_seconds": timeout_seconds,
        }
        b = s["budget"]
        run_id = new_id("run")
        duplicate: dict[str, Any] | None = None
        replay: str | None = None
        # Admission is one write transaction: the idempotency, hypothesis-state, duplicate and budget
        # checks see the same state as the insert, so concurrent launches cannot all pass them.
        with self.ledger.tx() as con:
            replay = self._idem_check(con, idempotency_key, "run_experiment", request)
            if replay is None:
                if hypothesis_id:
                    hrow = con.execute(
                        "SELECT status FROM hypotheses WHERE id = ?", (hypothesis_id,)
                    ).fetchone()
                    if hrow["status"] in CLOSED:
                        raise IntegrityError(
                            f"Hypothesis {hypothesis_id} is already closed ({hrow['status']})."
                        )
                governance.admit_run(self, con, s, hypothesis_id, role, fingerprint, replicate_of)
                if not allow_duplicate:
                    d = con.execute(
                        "SELECT * FROM runs WHERE study_id = ? AND fingerprint = ? AND status IN "
                        "('queued','running','succeeded') ORDER BY created LIMIT 1",
                        (study_id, fingerprint),
                    ).fetchone()
                    if d is not None:
                        duplicate = _decode_row(d)
            if replay is None and duplicate is None:
                usage = self._usage_in(con, s)
                if role == "replication" and "replication_runs" in usage:
                    rr = usage["replication_runs"]
                    if rr["used"] >= rr["limit"]:
                        raise BudgetExceededError(f"Replication budget exhausted ({rr['limit']} runs).")
                elif usage["runs"]["used"] >= b["max_runs"]:
                    raise BudgetExceededError(f"Run budget exhausted ({b['max_runs']} runs).")
                _, lab_runs_left = self._lab_available(con)
                if lab_runs_left is not None and lab_runs_left <= 0:
                    raise BudgetExceededError("The lab-wide run limit is exhausted.")
                timeout = self._reserve(
                    con, s, min(timeout_seconds or b["run_timeout_seconds"], b["run_timeout_seconds"]), "run"
                )
                row = {
                    "id": run_id,
                    "study_id": study_id,
                    "hypothesis_id": hypothesis_id,
                    "name": name,
                    "role": role,
                    "spec": {
                        **spec,
                        "timeout_seconds": timeout,
                        **({"code_audit": code_flags} if model_spec["kind"] == "code" and code_flags else {}),
                    },
                    "fingerprint": fingerprint,
                    "status": "queued",
                    "created": now_iso(),
                    "heartbeat": time.time(),
                    "actor": self.actor,
                    "replicate_of": replicate_of,
                    "reserved_seconds": float(timeout),
                    "evidence_class": governance.evidence_class(
                        self, con, s, role, hypothesis_id, replicate_of, spec
                    ),
                }
                self.ledger.insert(con, "runs", row)
                self._idem_store(con, idempotency_key, "run_experiment", request, run_id)
                if hypothesis_id:
                    con.execute(
                        "UPDATE hypotheses SET status = 'testing', updated = ? WHERE id = ? AND status = 'proposed'",
                        (now_iso(), hypothesis_id),
                    )
                self.ledger.append_event(
                    con,
                    self.actor,
                    "run.launched",
                    run_id,
                    {
                        "study_id": study_id,
                        "hypothesis_id": hypothesis_id,
                        "name": name,
                        "role": role,
                        "fingerprint": fingerprint,
                        "spec": row["spec"],
                        "reserved_seconds": float(timeout),
                    },
                )
        if replay is not None:
            r = self._run(replay)
            return {
                "run_id": replay,
                "status": r["status"],
                "idempotent_replay": True,
                "message": "This request was already received; returning the run it created.",
            }
        if duplicate is not None:
            return {
                "duplicate_of": duplicate["id"],
                "status": duplicate["status"],
                "message": "An identical experiment already exists in this study; returning it instead of "
                "spending budget. Change the spec or seed, or pass allow_duplicate=true to replicate.",
                "run": self._run_summary(duplicate, s["metric"]),
            }
        self._spawn_worker("run", run_id)
        out: dict[str, Any] = {
            "run_id": run_id,
            "status": "queued",
            "timeout_seconds": timeout,
            "next": "Call run_status with wait_seconds (up to 50) to get results.",
        }
        if notes:
            out["notes"] = notes
        return out

    def _spawn_worker(self, kind: str, entity_id: str, log_dir: Path | None = None) -> None:
        log_dir = log_dir or self.paths.run_dir(entity_id)
        log_dir.mkdir(parents=True, exist_ok=True)
        log = open(log_dir / "worker.log", "ab")  # noqa: SIM115 - handed to the child
        cmd = [sys.executable, "-m", "hypotrek.lab.worker", "--lab", str(self.root), kind, entity_id]
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": log,
            "stderr": log,
            "cwd": str(self.root),
        }
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["HYPOTREK_HOME"] = str(self.home)
        kwargs["env"] = env
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            try:
                subprocess.Popen(cmd, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kwargs)
            except OSError:
                subprocess.Popen(cmd, creationflags=flags, **kwargs)
        else:
            subprocess.Popen(cmd, start_new_session=True, **kwargs)
        log.close()

    def _reap_stale(self) -> None:
        cutoff = time.time() - HEARTBEAT_STALE_SECONDS
        for table in ("runs", "holdout_evals", "models"):
            stale = self.ledger.query(
                f"SELECT id FROM {table} WHERE status IN ('queued','running') AND heartbeat < ?", (cutoff,)
            )
            for r in stale:
                with self.ledger.tx() as con:
                    # A lost job may have computed for up to its reservation; charge that, so that
                    # killed workers cannot be used to run work outside the budget.
                    con.execute(
                        f"UPDATE {table} SET status = 'failed', error = ?, finished = ?, "
                        "compute_seconds = CASE WHEN status = 'running' THEN COALESCE(reserved_seconds, 0) "
                        "ELSE COALESCE(compute_seconds, 0) END "
                        "WHERE id = ? AND status IN ('queued','running')",
                        (
                            "Worker process stopped responding (heartbeat lost); it was probably killed.",
                            now_iso(),
                            r["id"],
                        ),
                    )
                    kind = {"runs": "run", "holdout_evals": "holdout_eval", "models": "model"}[table]
                    self.ledger.append_event(con, "hypotrek", f"{kind}.lost", r["id"], {})

    def run_status(self, run_id: str, wait_seconds: float = 0) -> dict[str, Any]:
        wait_seconds = max(0.0, min(float(wait_seconds), 55.0))
        if run_id.startswith("he_"):
            return self.holdout_status(run_id, wait_seconds)
        if run_id.startswith("md_"):
            return self.model_status(run_id, wait_seconds)
        deadline = time.time() + wait_seconds
        while True:
            self._reap_stale()
            r = self._run(run_id)
            if r["status"] not in ACTIVE or time.time() >= deadline:
                break
            time.sleep(0.5)
        return self._run_detail(r)

    def _run_detail(self, r: dict[str, Any]) -> dict[str, Any]:
        s = self._study(r["study_id"])
        out: dict[str, Any] = {
            "run_id": r["id"],
            "name": r["name"],
            "study_id": r["study_id"],
            "hypothesis_id": r["hypothesis_id"],
            "role": r["role"],
            "status": r["status"],
            "actor": r["actor"],
            "created": r["created"],
            "spec": r["spec"],
        }
        if r["status"] in ACTIVE:
            out["next"] = "Still running. Call run_status again with wait_seconds."
        if r["metrics"]:
            out["primary_metric"] = s["metric"]
            out["metrics"] = r["metrics"]
            out["fold_scores"] = {s["metric"]: r["fold_scores"].get(s["metric"])}
            out["compute_seconds"] = r["compute_seconds"]
            out["signed"] = bool(r["signature"])
        if r["extras"]:
            ex = dict(r["extras"])
            if "permutation_importance" in ex:
                ex["permutation_importance"] = ex["permutation_importance"][:12]
            out["details"] = ex
        if r["error"]:
            out["error"] = r["error"]
        if r["replicate_of"] and r["status"] == "succeeded":
            orig = self._run(r["replicate_of"])
            if r["spec"].get("resample_seed") != orig["spec"].get("resample_seed"):
                m = s["metric"]
                out["replication"] = {
                    "replicate_of": r["replicate_of"],
                    "resampled": True,
                    "original_cv": (orig["metrics"] or {}).get(m),
                    "resampled_cv": (r["metrics"] or {}).get(m),
                    "note": "Evaluated on a fresh cross-validation partition, so fold scores are not "
                    "comparable one by one. Compare it with the reference re-run on the same resample.",
                }
            elif orig["fold_scores"]:
                a = np.asarray(orig["fold_scores"][s["metric"]], dtype=float)
                b = np.asarray(r["fold_scores"][s["metric"]], dtype=float)
                diff = float(np.nanmax(np.abs(a - b)))
                if r["spec"].get("seed") == orig["spec"].get("seed"):
                    note = (
                        "Exact reproduction."
                        if diff <= 1e-9
                        else "Scores differ on the same seed and folds; the model or environment is not "
                        "fully deterministic."
                    )
                else:
                    note = (
                        "Identical scores with another training seed: the model is deterministic, so this "
                        "re-run is not evidence of robustness."
                        if diff <= 1e-12
                        else "Another training seed changed the scores (expected for a stochastic model); "
                        "replication_status judges whether the verdict held."
                    )
                out["replication"] = {
                    "replicate_of": r["replicate_of"],
                    "max_fold_difference": diff,
                    "reproduced": diff <= 1e-9,
                    "note": note,
                }
        return round_floats(out, 6)

    def list_runs(
        self, study_id: str, status: str | None = None, hypothesis_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        s = self._study(study_id)
        self._reap_stale()
        sql, params = "SELECT * FROM runs WHERE study_id = ?", [study_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        if hypothesis_id:
            sql += " AND hypothesis_id = ?"
            params.append(hypothesis_id)
        rows = self.ledger.query(sql + " ORDER BY created DESC LIMIT ?", [*params, int(limit)])
        return [self._run_summary(r, s["metric"]) for r in rows]

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        r = self._run(run_id)
        if r["status"] not in ACTIVE:
            return {"run_id": run_id, "status": r["status"], "message": "Run is not active."}
        with self.ledger.tx() as con:
            con.execute("UPDATE runs SET cancel_requested = 1 WHERE id = ?", (run_id,))
            self.ledger.append_event(con, self.actor, "run.cancel_requested", run_id, {})
        return {"run_id": run_id, "status": "cancelling"}

    def reproduce_run(
        self,
        run_id: str,
        seed: int | None = None,
        idempotency_key: str | None = None,
        resample_seed: int | None = None,
    ) -> dict[str, Any]:
        """Re-run a run's exact spec: same seed for an exact rerun, another seed for robustness.

        With ``resample_seed`` the run is evaluated on a fresh cross-validation partition of the
        development rows. A deterministic model re-run on the same folds reproduces its scores
        exactly, so only a resampled re-run can show that a result depended on the partition.
        """
        r = self._run(run_id)
        spec = r["spec"]
        m = spec["model"]
        kwargs: dict[str, Any] = {}
        if m["kind"] == "declarative":
            kwargs.update(model=m["name"], params=m["params"], preprocessing=m["preprocessing"])
        else:
            kwargs.update(
                code=self.paths.code_file(m["code_hash"]).read_text(encoding="utf-8"), params=m["params"]
            )
        return self.run_experiment(
            r["study_id"],
            name=f"replication of {r['name']}" + (f" (seed {seed})" if seed is not None else ""),
            include_features=spec["resolved_features"]["all"],
            derived_features=spec["derived_features"],
            role="replication",
            seed=spec["seed"] if seed is None else int(seed),
            idempotency_key=idempotency_key,
            compute_importance=spec["compute_importance"],
            allow_duplicate=True,
            replicate_of=run_id,
            resample_seed=resample_seed if resample_seed is not None else spec.get("resample_seed"),
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Comparison and diagnostics
    # ------------------------------------------------------------------
    def _paired_test(
        self, a: dict[str, Any], b: dict[str, Any], metric: str, alpha: float = 0.05
    ) -> dict[str, Any]:
        if a["provenance"]["splits_hash"] != b["provenance"]["splits_hash"]:
            raise IntegrityError(
                "Runs were evaluated on different CV splits; they cannot be compared fairly."
            )
        ds = self._dataset(a["provenance"]["dataset_id"])
        fa, fb = a["fold_scores"].get(metric), b["fold_scores"].get(metric)
        if fa is None or fb is None:
            raise HypoTrekError(f"Metric '{metric}' not available for both runs")
        res = stats.corrected_paired_test(
            [x if x is not None else np.nan for x in fa],
            [x if x is not None else np.nan for x in fb],
            ds["split"]["mean_train_rows"],
            ds["split"]["mean_val_rows"],
            metrics.higher_is_better(metric),
            alpha,
        )
        res["metric"] = metric
        res["candidate_mean"] = a["metrics"][metric]["mean"]
        res["reference_mean"] = b["metrics"][metric]["mean"]
        return res

    def compare_runs(self, run_a: str, run_b: str, metric: str | None = None) -> dict[str, Any]:
        a, b = self._run(run_a), self._run(run_b)
        for r in (a, b):
            if r["status"] != "succeeded":
                raise HypoTrekError(f"Run {r['id']} has status '{r['status']}'.")
        s = self._study(a["study_id"])
        metric = metric or s["metric"]
        res = self._paired_test(a, b, metric)
        with self.ledger.tx() as con:
            self.ledger.append_event(
                con,
                self.actor,
                "runs.compared",
                None,
                {"a": run_a, "b": run_b, "metric": metric, "p_value": res["p_value"]},
            )
        lo, hi = res["ci_low"], res["ci_high"]
        if lo > 0:
            summary = f"{run_a} is better than {run_b} on {metric} (CI excludes zero)."
        elif hi < 0:
            summary = f"{run_a} is worse than {run_b} on {metric} (CI excludes zero)."
        else:
            summary = f"No reliable difference between {run_a} and {run_b} on {metric}."
        return round_floats(
            {
                "candidate": run_a,
                "reference": run_b,
                **res,
                "summary": summary,
                "orientation": "positive improvement means candidate is better",
            },
            6,
        )

    def diagnose(
        self, run_id: str, analysis: str = "errors", columns: list[str] | None = None
    ) -> dict[str, Any]:
        from hypotrek.lab import diagnostics

        r = self._run(run_id)
        if r["status"] != "succeeded":
            raise HypoTrekError(f"Run {run_id} has status '{r['status']}'.")
        ds = self._dataset(r["provenance"]["dataset_id"])
        s = self._study(r["study_id"])
        return round_floats(diagnostics.analyze(self, r, ds, s, analysis, columns), 5)

    # ------------------------------------------------------------------
    # Sealed holdout
    # ------------------------------------------------------------------
    def holdout_evaluate(
        self, run_id: str, justification: str, wait_seconds: float = 50, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        r = self._run(run_id)
        s = self._study(r["study_id"])
        if r["status"] != "succeeded":
            raise HypoTrekError("Only a succeeded run can be evaluated on the holdout.")
        if len(justification.strip()) < 30:
            raise IntegrityError(
                "Holdout access is a confirmatory step. Justify why this run is your final candidate "
                "(at least 30 characters)."
            )
        ds = self._dataset(s["dataset_id"])
        he_notes = [
            f"{e['holdout_rows_visible_elsewhere']} holdout rows are also in the development split of "
            f"dataset '{e['name']}', so this estimate may be optimistic."
            for e in (ds.get("exposures") or [])
            if e.get("holdout_rows_visible_elsewhere")
        ] + [
            f"{e['new_holdout_rows_seen_before']} holdout rows were in the development split of dataset "
            f"'{e['name']}', so this estimate may be optimistic."
            for e in (ds.get("exposures") or [])
            if e.get("new_holdout_rows_seen_before")
        ]
        he_id = new_id("holdout")
        request = {"run_id": run_id}
        existing_id: str | None = None
        with self.ledger.tx() as con:
            existing_id = self._idem_check(con, idempotency_key, "holdout_evaluate", request)
            if existing_id is None:
                ex = con.execute(
                    "SELECT id FROM holdout_evals WHERE run_id = ? AND status != 'failed'", (run_id,)
                ).fetchone()
                existing_id = ex["id"] if ex else None
            if existing_id is None:
                _, shared = self._holdout_used(con, s)
                if shared >= s["budget"]["max_holdout_evaluations"]:
                    raise BudgetExceededError(
                        "Holdout evaluation budget exhausted. Further holdout use would turn the holdout into a "
                        "validation set. Report the existing confirmatory result."
                    )
                freeze_id, independent, gov_notes = governance.admit_holdout(self, con, s, run_id)
                he_notes = he_notes + gov_notes
                reserve = self._reserve(
                    con, s, float(s["budget"]["run_timeout_seconds"]), "holdout evaluation"
                )
                row = {
                    "id": he_id,
                    "study_id": s["id"],
                    "run_id": run_id,
                    "justification": justification,
                    "status": "queued",
                    "created": now_iso(),
                    "heartbeat": time.time(),
                    "actor": self.actor,
                    "notes": he_notes,
                    "reserved_seconds": float(reserve),
                    "independent": int(independent),
                    "freeze_id": freeze_id,
                }
                self.ledger.insert(con, "holdout_evals", row)
                self._idem_store(con, idempotency_key, "holdout_evaluate", request, he_id)
                self.ledger.append_event(
                    con,
                    self.actor,
                    "holdout.requested",
                    he_id,
                    {
                        "run_id": run_id,
                        "justification": justification,
                        "independent": bool(independent),
                        "freeze_id": freeze_id,
                    },
                )
        if existing_id is not None:
            return {
                "holdout_eval_id": existing_id,
                "message": "This run was already evaluated.",
                **self.holdout_status(existing_id, 0),
            }
        self._spawn_worker("holdout", he_id)
        return self.holdout_status(he_id, wait_seconds)

    def holdout_status(self, he_id: str, wait_seconds: float = 0) -> dict[str, Any]:
        deadline = time.time() + max(0.0, min(float(wait_seconds), 55.0))
        while True:
            self._reap_stale()
            h = self.ledger.get("holdout_evals", he_id)
            if h is None:
                raise NotFoundError(f"Unknown holdout evaluation '{he_id}'")
            if h["status"] not in ACTIVE or time.time() >= deadline:
                break
            time.sleep(0.5)
        s = self._study(h["study_id"])
        r = self._run(h["run_id"])
        out: dict[str, Any] = {
            "holdout_eval_id": he_id,
            "run_id": h["run_id"],
            "status": h["status"],
            "justification": h["justification"],
        }
        if h["metrics"]:
            m = s["metric"]
            out["holdout_metrics"] = h["metrics"]
            out["cv_estimate"] = r["metrics"][m]
            out["primary_metric"] = m
            out["interpretation"] = (
                "The holdout score is the study's unbiased confirmatory estimate for this run. "
                "A large gap from the CV estimate suggests overfitting to the CV folds or distribution shift."
            )
            out["budget"] = self._budget_usage(s)["holdout_evaluations"]
        elif h["status"] in ACTIVE:
            out["next"] = f"Still running. Call run_status('{he_id}', wait_seconds=50)."
        if h.get("notes"):
            out["integrity_notes"] = h["notes"]
        if h["error"]:
            out["error"] = h["error"]
        return round_floats(out, 6)

    # ------------------------------------------------------------------
    # Final models: export and prediction
    # ------------------------------------------------------------------
    def export_model(
        self, run_id: str, include_holdout: bool = True, wait_seconds: float = 50, force: bool = False
    ) -> dict[str, Any]:
        """Fit a run's exact spec once on all registered rows and save the fitted model.

        By default the holdout rows are included, as is usual once the holdout has served its
        confirmatory purpose. The fit runs in the sandbox like any experiment; the saved artifact is
        only ever loaded by the sandbox again (for prediction), never by trusted code. An existing
        export of the same run is returned instead of fitting again, unless ``force`` is set (used
        to check that refitting reproduces the model).
        """
        r = self._run(run_id)
        s = self._study(r["study_id"])
        if r["status"] != "succeeded":
            raise HypoTrekError("Only a succeeded run can be exported.")
        model_id = new_id("model")
        existing_id: str | None = None
        with self.ledger.tx() as con:
            ex = con.execute(
                "SELECT id FROM models WHERE run_id = ? AND include_holdout = ? AND status != 'failed' "
                "ORDER BY created LIMIT 1",
                (run_id, int(include_holdout)),
            ).fetchone()
            if ex is not None and not force:
                existing_id = ex["id"]
            else:
                governance.admit_export(self, con, s, run_id, include_holdout)
                reserve = self._reserve(con, s, float(s["budget"]["run_timeout_seconds"]), "model export")
                row = {
                    "id": model_id,
                    "study_id": s["id"],
                    "run_id": run_id,
                    "include_holdout": int(include_holdout),
                    "status": "queued",
                    "created": now_iso(),
                    "heartbeat": time.time(),
                    "actor": self.actor,
                    "reserved_seconds": float(reserve),
                }
                self.ledger.insert(con, "models", row)
                self.ledger.append_event(
                    con,
                    self.actor,
                    "model.requested",
                    model_id,
                    {"run_id": run_id, "include_holdout": include_holdout},
                )
        if existing_id is not None:
            return {"message": "This run was already exported.", **self.model_status(existing_id, 0)}
        self.paths.model_dir(model_id).mkdir(parents=True, exist_ok=True)
        self._spawn_worker("export", model_id, log_dir=self.paths.model_dir(model_id))
        return self.model_status(model_id, wait_seconds)

    def _model(self, model_id: str) -> dict[str, Any]:
        m = self.ledger.get("models", model_id)
        if m is None:
            raise NotFoundError(f"Unknown model '{model_id}'. Call model_list to see exported models.")
        return m

    def model_status(self, model_id: str, wait_seconds: float = 0) -> dict[str, Any]:
        deadline = time.time() + max(0.0, min(float(wait_seconds), 55.0))
        while True:
            self._reap_stale()
            m = self._model(model_id)
            if m["status"] not in ACTIVE or time.time() >= deadline:
                break
            time.sleep(0.5)
        out: dict[str, Any] = {
            "model_id": model_id,
            "run_id": m["run_id"],
            "status": m["status"],
            "include_holdout": bool(m["include_holdout"]),
        }
        if m["status"] == "succeeded":
            man = m["manifest"]
            out["training_rows"] = man["training_rows"]
            if man.get("refit_on_predict"):
                out["refit_on_predict"] = man["refit_on_predict"]
            out["features"] = man["features"]
            out["artifact"] = str(self.paths.model_dir(model_id) / "model.pkl")
            out["next"] = "Call model_predict with a CSV or Parquet file of new rows to get predictions."
        elif m["status"] in ACTIVE:
            out["next"] = f"Still fitting. Call run_status('{model_id}', wait_seconds=50)."
        if m["error"]:
            out["error"] = m["error"]
        return out

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "model_id": m["id"],
                "run_id": m["run_id"],
                "study_id": m["study_id"],
                "status": m["status"],
                "include_holdout": bool(m["include_holdout"]),
                "created": m["created"],
            }
            for m in self.ledger.query("SELECT * FROM models ORDER BY created")
        ]

    def predict(
        self, model_id: str, data: str | pd.DataFrame, output_path: str | None = None, timeout: float = 600
    ) -> dict[str, Any]:
        """Predict new rows with an exported model (in the sandbox) and optionally write a CSV.

        The output has the dataset's identifier columns (when present in the input), then
        ``prediction`` and, for classification, one ``proba_<class>`` column per class.
        """
        out = self.predict_frame(model_id, data, timeout)
        result: dict[str, Any] = {"model_id": model_id, "rows": len(out), "columns": list(out.columns)}
        if output_path:
            dst = Path(output_path).expanduser()
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.to_csv(dst, index=False)
            result["output"] = str(dst)
        else:
            result["preview"] = round_floats(out.head(5).to_dict(orient="records"))
        return result

    def predict_frame(self, model_id: str, data: str | pd.DataFrame, timeout: float = 600) -> pd.DataFrame:
        from hypotrek.lab import worker

        m = self._model(model_id)
        if m["status"] != "succeeded":
            raise HypoTrekError(f"Model {model_id} has status '{m['status']}'.")
        man = m["manifest"]
        mdir = self.paths.model_dir(model_id)
        if sha256_file(mdir / "model.pkl") != man["artifact_sha256"]:
            raise IntegrityError("The saved model file does not match its recorded hash.")
        if isinstance(data, pd.DataFrame):
            df = data
        else:
            src = Path(data).expanduser()
            if not src.exists():
                raise HypoTrekError(f"Input file not found: {src}. Pass an absolute path.")
            df = pd.read_parquet(src) if src.suffix.lower() in (".parquet", ".pq") else pd.read_csv(src)
        df = datasets.normalize_frame(df)
        missing = [c for c in man["features"] if c not in df.columns]
        if missing:
            raise HypoTrekError(f"Input is missing feature columns {missing[:20]}.")
        ds = self._dataset(man["dataset_id"])
        dev_cols = pd.read_parquet(self.paths.dev_data(ds["id"]), columns=man["features"]).dtypes
        X = df[man["features"]].copy()
        for c, dt in dev_cols.items():
            if X[c].dtype != dt:
                with contextlib.suppress(ValueError, TypeError):
                    X[c] = X[c].astype(dt)
        io_dir = mdir / f"predict_{new_id('run')[4:]}"
        spec = {
            "model": man["model"],
            "resolved_features": _split_kinds(ds, man["features"]),
            "derived_features": man["derived_features"],
            "seed": man["seed"],
        }
        io_dir.mkdir(parents=True, exist_ok=True)
        try:
            payload = worker.model_payload_base(self, ds, spec, io_dir)
            if man["model"]["kind"] == "code":
                payload["model"]["path"] = "user_model.py"
            payload["mode"] = "predict"
            payload["jobs"] = [{"X_eval": X.reset_index(drop=True)}]
            shutil.copyfile(mdir / "model.pkl", io_dir / "model.pkl")
            worker._run_sandbox(self, io_dir, payload, timeout, lambda: False)
            n_classes = len(ds["classes"]) if ds["classes"] else 0
            pred = worker._load_pred(io_dir / "pred_0.npy", len(X), ds["task"], n_classes)
        finally:
            shutil.rmtree(io_dir, ignore_errors=True)
        out = pd.DataFrame({c: df[c].to_numpy() for c in man["id_columns"] if c in df.columns})
        if datasets.is_classification(ds["task"]):
            classes = ds["classes"]
            out["prediction"] = [classes[i] for i in pred.argmax(axis=1)]
            for j, c in enumerate(classes):
                out[f"proba_{c}"] = pred[:, j]
        else:
            out["prediction"] = pred
        with self.ledger.tx() as con:
            self.ledger.append_event(
                con,
                self.actor,
                "model.predicted",
                model_id,
                {"rows": len(out), "input_sha256": sha256_bytes(datasets.row_hashes(X).tobytes())},
            )
        return out

    # ------------------------------------------------------------------
    # Memory: findings, notes, search
    # ------------------------------------------------------------------
    def record_finding(
        self,
        study_id: str,
        statement: str,
        evidence_runs: list[str] | None = None,
        evidence_hypotheses: list[str] | None = None,
        confidence: str = "medium",
        tags: list[str] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        st = self._study(study_id)
        governance.require(self, st, governance.CAPABILITIES, "record findings")
        if confidence not in CONFIDENCE:
            raise HypoTrekError(f"confidence must be one of {CONFIDENCE}")
        runs = evidence_runs or []
        hyps = evidence_hypotheses or []
        if not runs and not hyps:
            raise IntegrityError("A finding must cite evidence: at least one run or concluded hypothesis.")
        for rid in runs:
            if self._run(rid)["status"] != "succeeded":
                raise IntegrityError(f"Evidence run {rid} did not succeed.")
        for hid in hyps:
            if self._hypothesis(hid)["status"] not in VERDICTS:
                raise IntegrityError(f"Evidence hypothesis {hid} has not been concluded.")
        fid = new_id("finding")
        row = {
            "id": fid,
            "study_id": study_id,
            "statement": statement,
            "evidence": {"runs": runs, "hypotheses": hyps},
            "confidence": confidence,
            "tags": tags or [],
            "created": now_iso(),
            "actor": self.actor,
            # In a managed study a finding is provisional until another agent reviews it.
            "status": "provisional" if governance.managed(st) else "recorded",
        }
        request = {"study_id": study_id, "statement": statement, "evidence": row["evidence"]}
        with self.ledger.tx() as con:
            replay = self._idem_check(con, idempotency_key, "record_finding", request)
            if replay is None:
                self.ledger.insert(con, "findings", row)
                self._idem_store(con, idempotency_key, "record_finding", request, fid)
                self.ledger.append_event(
                    con,
                    self.actor,
                    "finding.recorded",
                    fid,
                    {"study_id": study_id, "statement": statement, "evidence": row["evidence"]},
                )
        if replay is not None:
            return {"finding_id": replay, "idempotent_replay": True}
        return {"finding_id": fid, "evidence": row["evidence"], "status": row["status"]}

    def add_note(self, study_id: str, text: str, kind: str = "observation") -> dict[str, Any]:
        st = self._study(study_id)
        governance.require(self, st, governance.CAPABILITIES, "add notes")
        if kind not in NOTE_KINDS:
            raise HypoTrekError(f"kind must be one of {NOTE_KINDS}")
        nid = new_id("note")
        with self.ledger.tx() as con:
            self.ledger.insert(
                con,
                "notes",
                {
                    "id": nid,
                    "study_id": study_id,
                    "kind": kind,
                    "text": text,
                    "created": now_iso(),
                    "actor": self.actor,
                },
            )
            self.ledger.append_event(con, self.actor, "note.added", nid, {"study_id": study_id, "kind": kind})
        return {"note_id": nid}

    def knowledge_search(self, query: str, study_id: str | None = None, limit: int = 10) -> dict[str, Any]:
        """Rank hypotheses, findings, notes, and runs from all studies by relevance to ``query``."""
        docs: list[tuple[str, str, str, str, dict[str, Any]]] = []
        where = " WHERE study_id = ?" if study_id else ""
        params = (study_id,) if study_id else ()
        for h in self.ledger.query(f"SELECT * FROM hypotheses{where}", params):
            v = h["verdict"] or {}
            text = f"{h['statement']} {h['rationale'] or ''} {v.get('reasoning', '')}"
            docs.append(
                (
                    "hypothesis",
                    h["id"],
                    h["study_id"],
                    text,
                    {"status": h["status"], "statement": h["statement"]},
                )
            )
        for f in self.ledger.query(f"SELECT * FROM findings{where}", params):
            docs.append(
                (
                    "finding",
                    f["id"],
                    f["study_id"],
                    f"{f['statement']} {' '.join(f['tags'])}",
                    {"statement": f["statement"], "confidence": f["confidence"]},
                )
            )
        for n in self.ledger.query(f"SELECT * FROM notes{where}", params):
            docs.append(("note", n["id"], n["study_id"], n["text"], {"kind": n["kind"], "text": n["text"]}))
        for r in self.ledger.query(f"SELECT * FROM runs{where}", params):
            m = r["spec"]["model"]
            label = m.get("name") or "code"
            text = f"{r['name']} {label} {json.dumps(m.get('params', {}))} {r['status']} {r['error'] or ''}"
            docs.append(
                (
                    "run",
                    r["id"],
                    r["study_id"],
                    text,
                    {"name": r["name"], "status": r["status"], "model": label},
                )
            )
        q = tokenize(query)
        if not q:
            raise HypoTrekError("Query has no searchable words.")
        n_docs = len(docs) or 1
        tokenized = [tokenize(d[3]) for d in docs]
        df: dict[str, int] = {}
        for toks in tokenized:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        results = []
        for d, toks in zip(docs, tokenized):
            if not toks:
                continue
            score = 0.0
            for t in q:
                tf = toks.count(t)
                if tf:
                    score += (1 + math.log(tf)) * math.log(1 + n_docs / df[t])
            if score > 0:
                results.append({"type": d[0], "id": d[1], "study_id": d[2], "score": round(score, 3), **d[4]})
        results.sort(key=lambda x: -x["score"])
        return {"query": query, "results": results[:limit], "searched": len(docs)}

    # ------------------------------------------------------------------
    # Collaboration: reviews, final candidates, identities, tasks, briefs
    # ------------------------------------------------------------------
    def review_submit(
        self,
        target_type: str,
        target_id: str,
        decision: str,
        comments: str,
        concerns: list[str] | None = None,
    ) -> dict[str, Any]:
        return governance.submit_review(self, target_type, target_id, decision, comments, concerns)

    def candidate_freeze(self, run_id: str, justification: str) -> dict[str, Any]:
        return governance.freeze_candidate(self, run_id, justification)

    def replication_status(self, hypothesis_id: str) -> dict[str, Any]:
        return round_floats(governance.replication_state(self, hypothesis_id), 6)

    def add_agent(
        self, name: str, capabilities: list[str], provider: str | None = None, description: str | None = None
    ) -> dict[str, Any]:
        return governance.create_agent(self, name, capabilities, provider, description)

    def list_agents(self) -> list[dict[str, Any]]:
        return governance.list_agents(self)

    def task_create(self, study_id: str, kind: str, title: str, brief: Any, **kw: Any) -> dict[str, Any]:
        from hypotrek.lab import coordination

        return coordination.create_task(self, study_id, kind, title, brief, **kw)

    def task_update(self, task_id: str, status: str, **kw: Any) -> dict[str, Any]:
        from hypotrek.lab import coordination

        return coordination.update_task(self, task_id, status, **kw)

    def task_list(self, study_id: str, status: str | None = None) -> list[dict[str, Any]]:
        from hypotrek.lab import coordination

        return coordination.list_tasks(self, study_id, status)

    def study_brief(self, study_id: str, since: str | None = None) -> dict[str, Any]:
        from hypotrek.lab import coordination

        return coordination.brief(self, study_id, agent=self.actor, since=since)

    def overlap_check(
        self, study_id: str, statement: str | None = None, experiment: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        from hypotrek.lab import coordination

        return coordination.overlap(self, study_id, statement, experiment)

    # ------------------------------------------------------------------
    # Reports and integrity
    # ------------------------------------------------------------------
    def report(self, study_id: str) -> dict[str, Any]:
        from hypotrek.lab import report

        text = report.render(self, study_id)
        path = self.paths.reports / f"{study_id}.md"
        path.write_text(text, encoding="utf-8")
        return {"path": str(path), "markdown": text}

    def audit(self, study_id: str, bootstrap: bool = True) -> dict[str, Any]:
        return audit.study_audit(self, study_id, bootstrap=bootstrap)

    def verify(self) -> dict[str, Any]:
        result = self.ledger.verify()
        problems = list(result["problems"])
        checked = 0
        for r in self.ledger.query("SELECT * FROM runs WHERE status = 'succeeded'"):
            checked += 1
            if not self.keys.verify(
                result_message(r["id"], r["metrics"], r["fold_scores"], r["provenance"]), r["signature"]
            ):
                problems.append(f"run {r['id']}: result signature invalid (metrics edited outside HypoTrek?)")
        for h in self.ledger.query("SELECT * FROM holdout_evals WHERE status = 'succeeded'"):
            checked += 1
            if not self.keys.verify(
                result_message(h["id"], h["metrics"], {}, {"run_id": h["run_id"]}), h["signature"]
            ):
                problems.append(f"holdout {h['id']}: result signature invalid")
        for m in self.ledger.query("SELECT * FROM models WHERE status = 'succeeded'"):
            checked += 1
            if not self.keys.verify(result_message(m["id"], {}, {}, m["manifest"]), m["signature"]):
                problems.append(f"model {m['id']}: manifest signature invalid")
            artifact = self.paths.model_dir(m["id"]) / "model.pkl"
            if not artifact.exists() or sha256_file(artifact) != m["manifest"]["artifact_sha256"]:
                problems.append(f"model {m['id']}: saved model file missing or changed")
        for d in self.ledger.query("SELECT * FROM datasets"):
            if sha256_file(self.paths.dev_data(d["id"])) != d["dev_hash"]:
                problems.append(f"dataset {d['id']}: development data changed since registration")
            if sha256_file(self.paths.splits(d["id"])) != d["splits_hash"]:
                problems.append(f"dataset {d['id']}: CV splits changed since registration")
        return {
            "ok": not problems,
            "events_checked": result["events_checked"],
            "results_checked": checked,
            "problems": problems,
        }


def _split_kinds(ds: dict[str, Any], features: list[str]) -> dict[str, list[str]]:
    kinds = {c["name"]: c["kind"] for c in ds["columns"]}
    return {
        "numeric": [c for c in features if kinds.get(c) in ("numeric", "boolean")],
        "categorical": [c for c in features if kinds.get(c) == "categorical"],
        "all": list(features),
    }


def result_message(entity_id: str, metrics_: Any, fold_scores: Any, provenance: Any) -> str:
    return canonical_json(
        {"id": entity_id, "metrics": metrics_, "fold_scores": fold_scores, "provenance": provenance}
    )
