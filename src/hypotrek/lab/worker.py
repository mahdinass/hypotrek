"""Trusted experiment worker.

Launched as a detached process for each run or holdout evaluation, so that
long experiments survive the MCP request that started them (and even the agent
session). The worker:

1. waits for a free concurrency slot;
2. verifies dataset and split hashes;
3. hands training rows (with labels) and evaluation rows (without labels) to an
   untrusted sandbox subprocess, under a timeout and a scrubbed environment;
4. scores the returned predictions against labels it never shared;
5. signs the result and writes it to the ledger.

Usage: ``python -m hypotrek.lab.worker --lab <dir> run|holdout <id>``
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pickle
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hypotrek import __version__
from hypotrek.errors import HypoTrekError, IntegrityError
from hypotrek.lab import datasets, limits, metrics
from hypotrek.lab.core import Lab, result_message
from hypotrek.lab.security import sandbox_env
from hypotrek.lab.util import now_iso, sha256_file

MAX_IMPORTANCE_FEATURES = 60


class Heartbeat:
    def __init__(self, lab: Lab, table: str, entity_id: str, interval: float = 3.0):
        self.lab, self.table, self.entity_id, self.interval = lab, table, entity_id, interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            with contextlib.suppress(Exception), self.lab.ledger.tx() as con:
                con.execute(
                    f"UPDATE {self.table} SET heartbeat = ? WHERE id = ?", (time.time(), self.entity_id)
                )

    def __enter__(self) -> Heartbeat:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def _package_versions() -> dict[str, str]:
    out = {}
    for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "lightgbm", "torch"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            out[pkg] = metadata.version(pkg)
    return out


def _kill_tree(proc: subprocess.Popen[bytes], container: str | None = None) -> None:
    if container:
        # Killing the docker client does not stop the container.
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False)
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.wait(timeout=10)


def _wait_for_slot(lab: Lab, table: str, entity_id: str) -> None:
    limit = int(lab.settings.get("max_concurrent_runs", 2))
    while True:
        if table == "runs" and lab.ledger.scalar(
            "SELECT cancel_requested FROM runs WHERE id = ?", (entity_id,)
        ):
            # Record outside the slot transaction: raising inside it would roll the update back.
            _finish(lab, "runs", entity_id, "cancelled", "Cancelled before it started.")
            raise _Cancelled()
        with lab.ledger.tx() as con:
            row = con.execute(f"SELECT status FROM {table} WHERE id = ?", (entity_id,)).fetchone()
            if row is None or row["status"] != "queued":
                raise HypoTrekError(f"{entity_id} is no longer queued")
            running = con.execute(
                "SELECT (SELECT COUNT(*) FROM runs WHERE status = 'running') + "
                "(SELECT COUNT(*) FROM holdout_evals WHERE status = 'running') + "
                "(SELECT COUNT(*) FROM models WHERE status = 'running')"
            ).fetchone()[0]
            if running < limit:
                con.execute(
                    f"UPDATE {table} SET status = 'running', heartbeat = ? WHERE id = ?",
                    (time.time(), entity_id),
                )
                if table == "runs":
                    con.execute("UPDATE runs SET started = ? WHERE id = ?", (now_iso(), entity_id))
                return
            con.execute(f"UPDATE {table} SET heartbeat = ? WHERE id = ?", (time.time(), entity_id))
        time.sleep(1.0)


class _Cancelled(Exception):
    pass


class _Timeout(Exception):
    pass


DEFAULT_DOCKER_IMAGE = "hypotrek-sandbox:latest"


def docker_command(
    lab: Lab, io_dir: Path, env: dict[str, str], threads: int, memory_limit: int, name: str
) -> list[str]:
    """Run the sandbox in a container with no network, a read-only root filesystem, and only the
    run's own I/O directory mounted. Needs an image with HypoTrek installed (docker/Dockerfile)."""
    docker = shutil.which("docker")
    if docker is None:
        raise HypoTrekError("sandbox_backend is 'docker' but the docker command was not found.")
    image = lab.settings.get("docker_image", DEFAULT_DOCKER_IMAGE)
    cmd = [
        docker,
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,size=1g",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "512",
        "--cpus",
        str(threads),
        "-v",
        f"{io_dir.resolve()}:/io:rw",
        "-w",
        "/io",
    ]
    if memory_limit:
        cmd += ["--memory", f"{memory_limit // 2**20}m"]
    if hasattr(os, "getuid"):
        cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
        "PYTHONHASHSEED",
        "PYTHONDONTWRITEBYTECODE",
        "HYPOTREK_SANDBOX",
    ):
        if k in env:
            cmd += ["-e", f"{k}={env[k]}"]
    cmd += [
        "-e",
        "HOME=/tmp",
        "-e",
        "MPLCONFIGDIR=/tmp",
        image,
        "python",
        "-m",
        "hypotrek.lab.sandbox",
        "/io",
    ]
    return cmd


def _run_sandbox(
    lab: Lab, io_dir: Path, payload: dict[str, Any], timeout: float, cancel_check: Any
) -> tuple[float, dict[str, Any]]:
    io_dir.mkdir(parents=True, exist_ok=True)
    with open(io_dir / "task.pkl", "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    threads = int(lab.settings.get("threads_per_run", 2))
    limit_mb = lab.settings.get("memory_limit_mb")
    if limit_mb is None:
        limit_mb = limits.default_memory_limit_mb(int(lab.settings.get("max_concurrent_runs", 2)))
    memory_limit = int(limit_mb) * 2**20 if limit_mb else 0
    env = sandbox_env(io_dir, threads, int(payload["seed"]))
    log_path = io_dir.parent / "sandbox.log"
    backend = lab.settings.get("sandbox_backend", "process")
    container = None
    if backend == "docker":
        container = f"hypotrek-{io_dir.parent.name}-{io_dir.name}-{os.getpid()}"[:120]
        cmd = docker_command(lab, io_dir, env, threads, memory_limit, container)
        memory_limit = 0  # enforced by the container runtime instead
    elif backend == "process":
        cmd = [sys.executable, "-m", "hypotrek.lab.sandbox", str(io_dir)]
    else:
        raise HypoTrekError(f"Unknown sandbox_backend '{backend}' in lab.json (use 'process' or 'docker').")
    t0 = time.perf_counter()
    with open(log_path, "wb") as log:
        kwargs: dict[str, Any] = {
            "cwd": str(io_dir),
            "env": env,
            "stdout": log,
            "stderr": log,
            "stdin": subprocess.DEVNULL,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kwargs)
        last_check = 0.0
        peak, last_mem = 0, -1.0
        while proc.poll() is None:
            elapsed = time.perf_counter() - t0
            if elapsed > timeout:
                _kill_tree(proc, container)
                raise _Timeout(f"Run exceeded its {timeout:.0f} s timeout and was stopped.")
            rss = 0
            if elapsed - last_mem >= 1.0:
                last_mem = elapsed
                rss = limits.tree_rss_bytes(proc.pid) or 0
                peak = max(peak, rss)
            if memory_limit and rss > memory_limit:
                _kill_tree(proc)
                raise HypoTrekError(
                    f"Run used {rss / 2**20:.0f} MB of memory, over the lab's limit of "
                    f"{memory_limit / 2**20:.0f} MB, and was stopped. Reduce the data the model holds "
                    "(fewer features, smaller ensembles, no dense one-hot of high-cardinality columns), "
                    "or raise settings.memory_limit_mb in lab.json."
                )
            if elapsed - last_check > 2.0:
                last_check = elapsed
                if cancel_check():
                    _kill_tree(proc, container)
                    raise _Cancelled()
            time.sleep(0.2)
    seconds = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-25:]
        raise HypoTrekError("Experiment code failed:\n" + "\n".join(tail))
    meta_path = io_dir / "sandbox_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if peak:
        meta["peak_memory_mb"] = round(peak / 2**20, 1)
    return seconds, meta


def _load_pred(path: Path, n_rows: int, task: str, n_classes: int) -> np.ndarray:
    if not path.exists():
        raise HypoTrekError(f"Sandbox did not produce {path.name}")
    pred = np.load(path, allow_pickle=False)
    expected = (n_rows,) if task == "regression" else (n_rows, n_classes)
    if pred.shape != expected:
        raise HypoTrekError(f"Predictions have shape {pred.shape}, expected {expected}")
    if not np.all(np.isfinite(pred)):
        raise HypoTrekError("Predictions contain NaN or infinite values")
    return pred.astype(float)


def _encode_target(ds: dict[str, Any], y: pd.Series) -> np.ndarray:
    if datasets.is_classification(ds["task"]):
        mapping = {c: i for i, c in enumerate(ds["classes"])}
        return y.astype(str).map(mapping).to_numpy(dtype=np.int64)
    return y.to_numpy(dtype=float)


def _model_payload(lab: Lab, spec: dict[str, Any], io_dir: Path) -> dict[str, Any]:
    m = spec["model"]
    if m["kind"] == "declarative":
        return dict(m)
    src = lab.paths.code_file(m["code_hash"])
    if sha256_file(src) != m["code_hash"]:
        raise IntegrityError("Stored model code does not match its hash")
    io_dir.mkdir(parents=True, exist_ok=True)
    dst = io_dir / "user_model.py"
    shutil.copyfile(src, dst)
    # Relative to the sandbox's working directory, so it also resolves inside a container.
    return {"kind": "code", "path": dst.name, "params": m.get("params", {})}


def _verify_dataset(lab: Lab, ds: dict[str, Any]) -> None:
    if sha256_file(lab.paths.dev_data(ds["id"])) != ds["dev_hash"]:
        raise IntegrityError("Development data changed since registration")
    if sha256_file(lab.paths.splits(ds["id"])) != ds["splits_hash"]:
        raise IntegrityError("CV splits changed since registration")


def execute_run(lab: Lab, run_id: str) -> None:
    r = lab._run(run_id)
    s = lab._study(r["study_id"])
    ds = lab._dataset(s["dataset_id"])
    run_dir = lab.paths.run_dir(run_id)
    io_dir = run_dir / "io"

    def cancel_check() -> bool:
        return bool(lab.ledger.scalar("SELECT cancel_requested FROM runs WHERE id = ?", (run_id,)))

    with Heartbeat(lab, "runs", run_id):
        try:
            _wait_for_slot(lab, "runs", run_id)
        except _Cancelled:
            return
        t_slot = time.perf_counter()
        try:
            _verify_dataset(lab, ds)
            spec = r["spec"]
            task = ds["task"]
            n_classes = len(ds["classes"]) if ds["classes"] else 0
            feats = spec["resolved_features"]
            cols = feats["all"]
            dev = lab.load_dev(ds["id"])
            y = _encode_target(ds, dev[ds["target"]])
            X = dev[cols]
            splits_hash = ds["splits_hash"]
            if spec.get("resample_seed") is not None:
                split = ds["split"]
                pairs, repeat_ids, _ = datasets.cv_splits(
                    dev,
                    ds["target"],
                    task,
                    int(split["folds"]),
                    int(split["repeats"]),
                    int(spec["resample_seed"]),
                    ds.get("group_column"),
                    None,
                    shuffle_groups=True,
                )
                run_dir.mkdir(parents=True, exist_ok=True)
                datasets.save_splits(run_dir / "cv_splits.npz", pairs, repeat_ids)
                splits_hash = sha256_file(run_dir / "cv_splits.npz")
            else:
                pairs, repeat_ids = datasets.load_splits(lab.paths.splits(ds["id"]))
            perm_cols = cols if spec["compute_importance"] and len(cols) <= MAX_IMPORTANCE_FEATURES else []
            jobs = []
            for i, (tr, va) in enumerate(pairs):
                jobs.append(
                    {
                        "X_train": X.iloc[tr].reset_index(drop=True),
                        "y_train": y[tr],
                        "X_eval": X.iloc[va].reset_index(drop=True),
                        "permute_columns": perm_cols if i == 0 else [],
                    }
                )
            payload = {
                "task": task,
                "n_classes": n_classes,
                "seed": spec["seed"],
                "model": _model_payload(lab, spec, io_dir),
                "numeric": feats["numeric"],
                "categorical": feats["categorical"],
                "derived": spec["derived_features"],
                "schema": {
                    "task": task,
                    "classes": ds["classes"],
                    "n_classes": n_classes,
                    "target": ds["target"],
                },
                "jobs": jobs,
            }
            seconds, meta = _run_sandbox(lab, io_dir, payload, spec["timeout_seconds"], cancel_check)

            per_metric: dict[str, list[float | None]] = {m: [] for m in metrics.metrics_for(task)}
            preds: dict[str, np.ndarray] = {}
            for i, (_, va) in enumerate(pairs):
                pred = _load_pred(io_dir / f"pred_{i}.npy", len(va), task, n_classes)
                preds[f"pred_{i}"] = pred
                scores = metrics.compute(task, y[va], pred, n_classes)
                for m in per_metric:
                    v = scores.get(m)
                    per_metric[m].append(v if v is not None and np.isfinite(v) else None)
            summary = {}
            for m, vals in per_metric.items():
                arr = np.array([v for v in vals if v is not None], dtype=float)
                summary[m] = {
                    "mean": float(arr.mean()) if len(arr) else None,
                    "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                }
            extras: dict[str, Any] = {
                "fit_seconds_mean": float(np.mean([j["fit_seconds"] for j in meta.get("jobs", [])] or [0])),
                "n_model_inputs": (meta.get("jobs") or [{}])[0].get("n_model_inputs"),
                "sandbox_warnings": meta.get("warnings", []),
                "peak_memory_mb": meta.get("peak_memory_mb"),
                "evaluated_splits": len(pairs),
            }
            if perm_cols:
                _, va0 = pairs[0]
                primary = s["metric"]
                base = metrics.compute(task, y[va0], preds["pred_0"], n_classes)[primary]
                hib = metrics.higher_is_better(primary)
                imp = []
                for j, col in enumerate(perm_cols):
                    p = _load_pred(io_dir / f"pred_0_perm_{j}.npy", len(va0), task, n_classes)
                    v = metrics.compute(task, y[va0], p, n_classes)[primary]
                    drop = (base - v) if hib else (v - base)
                    imp.append({"feature": col, "importance": float(drop)})
                imp.sort(key=lambda d: -d["importance"])
                extras["permutation_importance"] = imp
                extras["importance_note"] = (
                    f"Drop in {primary} on split 0 when the column is shuffled (positive = the model relies on it)."
                )
            with open(run_dir / "predictions.npz", "wb") as f:
                np.savez_compressed(f, repeat_ids=np.asarray(repeat_ids), **preds)
            provenance = {
                "dataset_id": ds["id"],
                "dev_hash": ds["dev_hash"],
                "splits_hash": splits_hash,
                "spec_fingerprint": r["fingerprint"],
                "code_hash": spec["model"].get("code_hash"),
                "seed": spec["seed"],
                "hypotrek": __version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "packages": _package_versions(),
                "predictions_sha256": sha256_file(run_dir / "predictions.npz"),
            }
            sig = lab.keys.sign(result_message(run_id, summary, per_metric, provenance))
            with lab.ledger.tx() as con:
                lab.ledger.update(
                    con,
                    "runs",
                    run_id,
                    {
                        "status": "succeeded",
                        "finished": now_iso(),
                        "metrics": summary,
                        "fold_scores": per_metric,
                        "extras": extras,
                        "compute_seconds": seconds,
                        "provenance": provenance,
                        "signature": sig,
                    },
                )
                lab.ledger.append_event(
                    con,
                    "worker",
                    "run.succeeded",
                    run_id,
                    {"metrics": summary, "signature": sig, "compute_seconds": round(seconds, 3)},
                )
        # Failed and cancelled runs are charged the time they ran: compute that produced no result
        # was still spent.
        except _Cancelled:
            _finish(
                lab,
                "runs",
                run_id,
                "cancelled",
                "Cancelled on request.",
                seconds=time.perf_counter() - t_slot,
            )
        except _Timeout as e:
            _finish(lab, "runs", run_id, "timeout", str(e), seconds=float(r["spec"]["timeout_seconds"]))
        except Exception as e:
            msg = (
                str(e)
                if isinstance(e, HypoTrekError)
                else f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
            )
            _finish(lab, "runs", run_id, "failed", msg, seconds=time.perf_counter() - t_slot)
        finally:
            shutil.rmtree(io_dir, ignore_errors=True)


def _finish(
    lab: Lab, table: str, entity_id: str, status: str, error: str, seconds: float | None = None
) -> None:
    with lab.ledger.tx() as con:
        values: dict[str, Any] = {
            "status": status,
            "finished": now_iso(),
            "error": error[:4000],
            "compute_seconds": float(seconds or 0.0),
        }
        lab.ledger.update(con, table, entity_id, values)
        kind = {"runs": "run", "holdout_evals": "holdout_eval", "models": "model"}[table]
        lab.ledger.append_event(con, "worker", f"{kind}.{status}", entity_id, {"error": error[:500]})


def execute_holdout(lab: Lab, he_id: str) -> None:
    h = lab.ledger.get("holdout_evals", he_id)
    assert h is not None
    r = lab._run(h["run_id"])
    s = lab._study(r["study_id"])
    ds = lab._dataset(s["dataset_id"])
    io_dir = lab.paths.run_dir(he_id) / "io"
    with Heartbeat(lab, "holdout_evals", he_id):
        _wait_for_slot(lab, "holdout_evals", he_id)
        t_slot = time.perf_counter()
        try:
            _verify_dataset(lab, ds)
            spec = r["spec"]
            task = ds["task"]
            n_classes = len(ds["classes"]) if ds["classes"] else 0
            feats = spec["resolved_features"]
            cols = feats["all"]
            dev = lab.load_dev(ds["id"])
            hold = lab.load_holdout(ds["id"])
            y_dev = _encode_target(ds, dev[ds["target"]])
            y_hold = _encode_target(ds, hold[ds["target"]])
            payload = {
                "task": task,
                "n_classes": n_classes,
                "seed": spec["seed"],
                "model": _model_payload(lab, spec, io_dir),
                "numeric": feats["numeric"],
                "categorical": feats["categorical"],
                "derived": spec["derived_features"],
                "schema": {
                    "task": task,
                    "classes": ds["classes"],
                    "n_classes": n_classes,
                    "target": ds["target"],
                },
                "jobs": [
                    {
                        "X_train": dev[cols],
                        "y_train": y_dev,
                        "X_eval": hold[cols].reset_index(drop=True),
                        "permute_columns": [],
                    }
                ],
            }
            timeout = float(s["budget"]["run_timeout_seconds"])
            seconds, _ = _run_sandbox(lab, io_dir, payload, timeout, lambda: False)
            pred = _load_pred(io_dir / "pred_0.npy", len(hold), task, n_classes)
            scores = metrics.compute(task, y_hold, pred, n_classes)
            scores["n_rows"] = len(hold)
            sig = lab.keys.sign(result_message(he_id, scores, {}, {"run_id": r["id"]}))
            with lab.ledger.tx() as con:
                lab.ledger.update(
                    con,
                    "holdout_evals",
                    he_id,
                    {
                        "status": "succeeded",
                        "finished": now_iso(),
                        "metrics": scores,
                        "compute_seconds": seconds,
                        "signature": sig,
                    },
                )
                lab.ledger.append_event(
                    con,
                    "worker",
                    "holdout.succeeded",
                    he_id,
                    {"run_id": r["id"], "metrics": scores, "signature": sig},
                )
        except _Timeout as e:
            _finish(lab, "holdout_evals", he_id, "failed", str(e), seconds=time.perf_counter() - t_slot)
        except Exception as e:
            msg = str(e) if isinstance(e, HypoTrekError) else f"{type(e).__name__}: {e}"
            _finish(lab, "holdout_evals", he_id, "failed", msg, seconds=time.perf_counter() - t_slot)
        finally:
            shutil.rmtree(io_dir, ignore_errors=True)


def model_payload_base(lab: Lab, ds: dict[str, Any], spec: dict[str, Any], io_dir: Path) -> dict[str, Any]:
    task = ds["task"]
    n_classes = len(ds["classes"]) if ds["classes"] else 0
    return {
        "task": task,
        "n_classes": n_classes,
        "seed": spec["seed"],
        "model": _model_payload(lab, spec, io_dir),
        "numeric": spec["resolved_features"]["numeric"],
        "categorical": spec["resolved_features"]["categorical"],
        "derived": spec["derived_features"],
        "schema": {"task": task, "classes": ds["classes"], "n_classes": n_classes, "target": ds["target"]},
    }


def execute_export(lab: Lab, model_id: str) -> None:
    m = lab.ledger.get("models", model_id)
    assert m is not None
    r = lab._run(m["run_id"])
    s = lab._study(r["study_id"])
    ds = lab._dataset(s["dataset_id"])
    out_dir = lab.paths.model_dir(model_id)
    io_dir = out_dir / "io"
    with Heartbeat(lab, "models", model_id):
        _wait_for_slot(lab, "models", model_id)
        t_slot = time.perf_counter()
        try:
            _verify_dataset(lab, ds)
            spec = r["spec"]
            cols = spec["resolved_features"]["all"]
            data = lab.load_dev(ds["id"])
            if m["include_holdout"]:
                data = pd.concat([data, lab.load_holdout(ds["id"])], ignore_index=True)
            payload = model_payload_base(lab, ds, spec, io_dir)
            payload["mode"] = "export"
            payload["jobs"] = [{"X_train": data[cols], "y_train": _encode_target(ds, data[ds["target"]])}]
            timeout = float(s["budget"]["run_timeout_seconds"])
            seconds, export_meta = _run_sandbox(lab, io_dir, payload, timeout, lambda: False)
            n_classes = payload["n_classes"]
            _load_pred(io_dir / "pred_0.npy", len(data), ds["task"], n_classes)
            artifact = io_dir / "model.pkl"
            if not artifact.exists():
                raise HypoTrekError("The sandbox did not save a model.")
            shutil.move(str(artifact), str(out_dir / "model.pkl"))
            if spec["model"]["kind"] == "code":
                shutil.copyfile(lab.paths.code_file(spec["model"]["code_hash"]), out_dir / "model_code.py")
            manifest = {
                "model_id": model_id,
                "run_id": r["id"],
                "study_id": s["id"],
                "dataset_id": ds["id"],
                "dataset_name": ds["name"],
                "task": ds["task"],
                "target": ds["target"],
                "classes": ds["classes"],
                "id_columns": ds["id_columns"],
                "features": cols,
                "model": spec["model"],
                "derived_features": spec["derived_features"],
                "seed": spec["seed"],
                "training_rows": len(data),
                "include_holdout": bool(m["include_holdout"]),
                "dev_hash": ds["dev_hash"],
                "holdout_hash": ds["holdout_hash"] if m["include_holdout"] else None,
                "artifact_sha256": sha256_file(out_dir / "model.pkl"),
                "refit_on_predict": export_meta.get("refit_on_predict"),
                "hypotrek": __version__,
                "python": platform.python_version(),
                "packages": _package_versions(),
                "cv_metrics": r["metrics"],
            }
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            sig = lab.keys.sign(result_message(model_id, {}, {}, manifest))
            with lab.ledger.tx() as con:
                lab.ledger.update(
                    con,
                    "models",
                    model_id,
                    {
                        "status": "succeeded",
                        "finished": now_iso(),
                        "compute_seconds": seconds,
                        "manifest": manifest,
                        "signature": sig,
                    },
                )
                lab.ledger.append_event(
                    con,
                    "worker",
                    "model.exported",
                    model_id,
                    {"run_id": r["id"], "artifact_sha256": manifest["artifact_sha256"], "signature": sig},
                )
        except _Timeout as e:
            _finish(lab, "models", model_id, "failed", str(e), seconds=time.perf_counter() - t_slot)
        except Exception as e:
            msg = str(e) if isinstance(e, HypoTrekError) else f"{type(e).__name__}: {e}"
            _finish(lab, "models", model_id, "failed", msg, seconds=time.perf_counter() - t_slot)
        finally:
            shutil.rmtree(io_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hypotrek.lab.worker")
    parser.add_argument("--lab", required=True)
    parser.add_argument("kind", choices=["run", "holdout", "export"])
    parser.add_argument("entity_id")
    args = parser.parse_args(argv)
    lab = Lab.open(args.lab, create=False, actor="worker")
    if args.kind == "run":
        execute_run(lab, args.entity_id)
    elif args.kind == "export":
        execute_export(lab, args.entity_id)
    else:
        execute_holdout(lab, args.entity_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
