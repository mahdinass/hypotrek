"""A flight recorder for PyTorch training: keeps the signals that explain a run afterwards.

    from hypotrek.recorder import Recorder

    rec = Recorder("runs/deep-net", goal={"metric": "val_acc", "better": "higher", "target": 0.9})
    rec.watch(model, optimizer)
    ...
    rec.log(step, train_loss=loss.item())   # any numbers you already compute
    rec.log(step, val_loss=..., val_acc=...)
    rec.finish()

Nothing else in the training loop changes. The recorder reads through hooks, uses no random numbers,
and never writes to a parameter or gradient, so a run with it follows the same path as one without.
Steps are sampled more and more sparsely, and sampling pauses while it would exceed ``budget``.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from hypotrek.failure_map import usable_risks

FORMAT = 1
MAX_ROWS = 512  # rows of an activation matrix used for statistics
MAX_RANK = 256  # units (and rows) used for the effective rank
SMALL_LAYER = 4  # layers with fewer inputs than this get no rank or inactivity figures


def _weight(layer: Any) -> Any:
    """The matrix that stands for a layer: its weight, or the input weights of a recurrent or attention
    layer. None for modules without one."""
    for name in ("weight", "weight_ih_l0", "in_proj_weight"):
        w = getattr(layer, name, None)
        if hasattr(w, "dim") and w.dim() >= 2:
            return w
    return None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _num(x: float) -> float | str:
    """JSON has no NaN or infinity, and a non-finite value is exactly what a reader must see."""
    x = float(x)
    if math.isfinite(x):
        return x
    return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return value
    try:
        return _num(value)
    except (TypeError, ValueError):
        return str(value)


class _Watched:
    def __init__(self, name: str, model: Any, optimizer: Any, layers: list[tuple[str, Any]]):
        self.name = name
        self.model = model
        self.optimizer = optimizer
        self.layers = layers
        self.updates = 0
        self.next_sample = 0
        self.handles: list[Any] = []
        self.seen: dict[str, dict[str, Any]] = {}
        self.train_input: dict[str, Any] | None = None
        self.output: dict[str, Any] | None = None
        self.train_mode: bool | None = None
        self.incoming: list[Any] = []
        self.before: dict[str, Any] = {}
        self.row: dict[str, Any] | None = None
        self.next_eval = 0
        self.input_sum: Any = None


class Recorder:
    def __init__(
        self,
        path: str | os.PathLike[str],
        config: dict[str, Any] | None = None,
        goal: dict[str, Any] | None = None,
        budget: float = 0.03,
        grace: float = 2.0,
        snapshots: bool = True,
        report: bool = True,
        risks: list[dict[str, Any]] | None = None,
    ):
        """``goal`` names the metric that decides success: ``metric``, ``better`` ("higher" or
        "lower"), and optionally ``target`` and ``baseline`` (the score of a trivial predictor). ``budget`` is the
        share of the run's time that recording may take, after ``grace`` seconds are used up. With
        ``report``, finishing writes the verdict to ``verdict.md`` and prints a summary. ``risks`` are
        ways this particular project could fail, each with a number to log that would show it; see
        ``hypotrek.failure_map.RISK``."""
        self.path = Path(path)
        if (self.path / "run.json").exists():
            raise FileExistsError(f"{self.path} already holds a recorded run; use a new folder per run")
        self.path.mkdir(parents=True, exist_ok=True)
        self.budget = budget
        self.grace = grace
        self.snapshots = snapshots
        self.report = report
        self._watched: list[_Watched] = []
        self._started = time.perf_counter()
        self._spent = 0.0
        self._flushed = 0.0
        self._best: float | None = None
        self._goal = goal or {}
        self._closed = False
        good_risks, bad_risks = usable_risks(risks or [])
        for problem in bad_risks:
            print(f"HypoTrek ignores a risk. {problem}", file=sys.stderr, flush=True)
        self.run: dict[str, Any] = {
            "format": FORMAT,
            "status": "running",
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": _clean(config or {}),
            "goal": _clean(self._goal),
            "risks": good_risks,
            "unusable_risks": bad_risks,
            "command": [Path(sys.argv[0]).name, *sys.argv[1:]] if sys.argv else [],
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "models": {},
        }
        self._metrics = open(self.path / "metrics.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._signals = open(self.path / "signals.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._write_run()
        # A script that crashes or forgets finish() still leaves a run that can be explained.
        self._pid = os.getpid()
        atexit.register(self._at_exit)

    # ------------------------------------------------------------------ public
    def watch(self, model: Any, optimizer: Any, name: str | None = None) -> None:
        """Record this model's layers. Call it once per model, after creating the optimizer. One
        optimizer may be watched with several models."""
        import torch

        name = name or ("model" if not self._watched else f"model{len(self._watched) + 1}")
        if any(w.name == name for w in self._watched):
            raise ValueError(f"a model named '{name}' is already watched")
        # A layer here is anything that owns a weight matrix; its inputs are the previous layer's
        # activations, whatever function produced them.
        layers = [
            (n or "layer", m)
            for n, m in model.named_modules()
            if _weight(m) is not None and not isinstance(m, torch.nn.Embedding | torch.nn.EmbeddingBag)
        ]
        w = _Watched(name, model, optimizer, layers)
        in_optimizer = {id(p) for g in optimizer.param_groups for p in g["params"]}
        params = list(model.named_parameters())
        self.run["torch"] = str(torch.__version__)
        self.run["models"][name] = {
            "class": type(model).__name__,
            "layers": [n for n, _ in layers],
            "parameters": sum(p.numel() for _, p in params),
            "optimizer": type(optimizer).__name__,
            "learning_rate": [_num(g["lr"]) for g in optimizer.param_groups if "lr" in g],
            "weight_decay": [_num(g.get("weight_decay", 0)) for g in optimizer.param_groups],
            "parameters_not_in_optimizer": [n for n, p in params if id(p) not in in_optimizer],
            "parameters_without_grad": [n for n, p in params if not p.requires_grad],
            "has_dropout_or_batchnorm": any(
                isinstance(m, torch.nn.modules.dropout._DropoutNd | torch.nn.modules.batchnorm._BatchNorm)
                for m in model.modules()
            ),
        }
        self._write_run()
        self._watched.append(w)
        model.register_forward_pre_hook(lambda m, args: self._on_eval_input(w, m, args))
        optimizer.register_step_pre_hook(lambda *_: self._before_step(w))
        optimizer.register_step_post_hook(lambda *_: self._after_step(w))
        self._arm(w)

    def log(self, step: int, **metrics: Any) -> None:
        """Record numbers you already compute. Useful names: ``train_loss``, ``val_loss``,
        ``train_acc``, ``val_acc``, and whatever ``goal["metric"]`` names."""
        row = {"step": int(step), **{k: _clean(v) for k, v in metrics.items()}}
        self._metrics.write(json.dumps(row) + "\n")
        now = time.perf_counter()
        if now - self._flushed > 1:  # a killed run loses at most the last second
            self._metrics.flush()
            self._flushed = now
        key = self._goal.get("metric")
        value = row.get(key) if key else None
        if self.snapshots and isinstance(value, int | float) and not isinstance(value, bool):
            sign = -1 if self._goal.get("better") == "lower" else 1
            if self._best is None or sign * value > sign * self._best:
                self._best = value
                self._snapshot("best", step)

    def finish(self, status: str = "completed", error: str | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        if self.snapshots:
            self._snapshot("last", None)
        elapsed = time.perf_counter() - self._started
        self.run.update(
            status=status,
            error=error,
            seconds=round(elapsed, 3),
            recorder_seconds=round(self._spent, 3),
        )
        for w in self._watched:
            self.run["models"][w.name]["updates"] = w.updates
            self._disarm(w)
        self._write_run()
        self._metrics.close()
        self._signals.close()
        atexit.unregister(self._at_exit)
        if self.report:
            self._report()

    def _at_exit(self) -> None:
        if os.getpid() == self._pid:  # not in a forked data worker
            self.finish("stopped", "the script ended before finish() was called")

    def _report(self) -> None:
        try:
            from hypotrek.explain import summary, write_note

            print(summary(*write_note(self.path)), flush=True)
        except Exception as e:  # a training run must never fail because of its report
            print(f"HypoTrek could not explain this run: {type(e).__name__}: {e}", file=sys.stderr)

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, kind: Any, exc: BaseException | None, tb: Any) -> None:
        self.finish("failed" if exc else "completed", f"{type(exc).__name__}: {exc}" if exc else None)

    # ------------------------------------------------------------------ sampling
    def _arm(self, w: _Watched) -> None:
        """Attach the layer hooks for the next update only, so other updates cost nothing."""
        self._disarm(w)
        w.seen, w.train_input, w.output, w.incoming = {}, None, None, []
        for name, layer in w.layers:
            w.handles.append(layer.register_forward_pre_hook(self._layer_hook(w, name)))
        w.handles.append(w.model.register_forward_hook(lambda m, a, out: self._on_output(w, m, out)))
        probe = self._probe_weight(w)
        if probe is not None:
            w.handles.append(probe.register_hook(lambda g: w.incoming.append(g.detach().clone())))

    def _disarm(self, w: _Watched) -> None:
        for h in w.handles:
            h.remove()
        w.handles = []

    @staticmethod
    def _probe_weight(w: _Watched) -> Any:
        trained = {id(p) for g in w.optimizer.param_groups for p in g["params"]}
        weights = [_weight(la) for _, la in w.layers]
        return next((p for p in weights if p.requires_grad and id(p) in trained), None)

    def _carried_grad(self, w: _Watched) -> bool | None:
        """Does this update contain gradient from before the previous update? True when the gradient
        about to be applied is not the sum of the most recent backward passes. Only the direction is
        compared, so clipping and loss scaling do not matter."""
        probe = self._probe_weight(w)
        if probe is None or probe.grad is None or not w.incoming:
            return None
        grad, total = probe.grad.flatten(), None
        size = float(grad.norm())
        if size == 0 or not math.isfinite(size):
            return None
        for g in reversed(w.incoming):
            total = g if total is None else total + g
            size = float(grad.norm() * total.norm())
            if size > 0 and float(grad @ total.flatten()) / size > 0.999:
                return False
        return True

    def _layer_hook(self, w: _Watched, name: str) -> Any:
        def hook(layer: Any, args: tuple[Any, ...]) -> None:
            import torch

            if not torch.is_grad_enabled() or not args or not torch.is_tensor(args[0]):
                return
            t = time.perf_counter()
            stats = self._activation_stats(layer, args[0])
            if stats is not None:
                w.seen.pop(name, None)  # keep execution order; the last training pass wins
                w.seen[name] = stats
            self._spent += time.perf_counter() - t

        return hook

    def _before_step(self, w: _Watched) -> None:
        if w.updates < w.next_sample or not w.handles:
            return
        import torch

        t = time.perf_counter()
        with torch.no_grad():
            carried = self._carried_grad(w)
            grads, rows = {}, {}
            for name, layer in w.layers:
                weight = _weight(layer)
                g = weight.grad
                grads[name] = None if g is None else _num(g.norm())
                rows[name] = weight.detach().clone()
        w.before = rows
        w.row = {
            "update": w.updates,
            "model": w.name,
            "seconds": round(t - self._started, 3),
            "training_mode": w.train_mode,
            "carried_grad": carried,
            "bad_input_so_far": None if w.input_sum is None else not math.isfinite(float(w.input_sum)),
            "input": w.train_input,
            "output": w.output,
            "layers": [{"name": n, "grad_norm": grads[n], **w.seen.get(n, {})} for n in self._order(w)],
        }
        self._spent += time.perf_counter() - t

    def _after_step(self, w: _Watched) -> None:
        w.updates += 1
        if w.row is None and w.updates < w.next_sample:
            return  # most updates end here
        import torch

        t = time.perf_counter()
        if w.row is not None:
            with torch.no_grad():
                weights = {n: _weight(layer) for n, layer in w.layers}
                for r in w.row["layers"]:
                    old = w.before[r["name"]]
                    size = old.norm()
                    r["weight_norm"] = _num(size)
                    r["update_ratio"] = _num((weights[r["name"]] - old).norm() / size.clamp_min(1e-12))
            self._signals.write(json.dumps(w.row) + "\n")
            self._signals.flush()
            w.row, w.before = None, {}
            # Every update at first, then every 10% more updates: about 25 samples per tenfold growth.
            w.next_sample = w.updates if w.updates < 20 else math.ceil(w.updates * 1.1)
            self._disarm(w)
        self._spent += time.perf_counter() - t
        if w.updates >= w.next_sample and not w.handles:
            over = self._spent > self.grace + self.budget * (time.perf_counter() - self._started)
            if over and w.updates > 20:
                w.next_sample = w.updates + 1
            else:
                self._arm(w)

    # ------------------------------------------------------------------ measurements
    def _order(self, w: _Watched) -> list[str]:
        ran = list(w.seen)
        return ran + [n for n, _ in w.layers if n not in w.seen]

    def _matrix(self, layer: Any, x: Any) -> Any:
        """Rows of samples, columns of units. Convolutions count each position as a sample."""
        import torch

        x = x.detach()
        if not x.is_floating_point() or x.dim() < 2:
            return None
        if isinstance(layer, torch.nn.modules.conv._ConvNd):
            x = x.movedim(1, -1)
        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] > MAX_ROWS:
            x = x[:: math.ceil(x.shape[0] / MAX_ROWS)]
        return x.float()

    def _activation_stats(self, layer: Any, x: Any) -> dict[str, Any] | None:
        import torch

        with torch.no_grad():
            m = self._matrix(layer, x)
            if m is None or m.shape[0] < 2:
                return None
            out: dict[str, Any] = {"in_units": m.shape[1]}
            finite = torch.isfinite(m)
            out["in_nonfinite"] = _num(1 - finite.float().mean())
            if not bool(finite.all()):
                return out
            out["in_mean_abs"] = _num(m.abs().mean())
            # How much the layer's input changes from sample to sample, relative to its size.
            out["in_variation"] = _num(m.std(0).norm() / m.norm(dim=1).mean().clamp_min(1e-12))
            if m.shape[1] >= SMALL_LAYER:
                out["in_inactive"] = _num((m == 0).all(0).float().mean())
                k = m[:MAX_RANK, :MAX_RANK]
                s = torch.linalg.svdvals((k - k.mean(0)).cpu())
                total = s.sum()
                out["in_rank"] = (
                    int((s.cumsum(0) < 0.99 * total).sum()) + 1 if float(total) > 1e-8 * k.numel() else 0
                )
                out["in_rank_max"] = min(k.shape)
        return out

    def _table_stats(self, x: Any) -> dict[str, Any] | None:
        """Mean and spread of what enters the model, overall and between features."""
        import torch

        if not torch.is_tensor(x) or x.dim() < 2 or x.shape[0] < 2:
            return None
        if not x.is_floating_point():  # token ids: their size and spread mean nothing
            return {"rows": int(x.shape[0]), "whole_numbers": True, "nonfinite": 0.0}
        with torch.no_grad():
            x = x.detach().float()
            features = x.reshape(-1, x.shape[-1]) if x.dim() <= 3 else x.movedim(1, -1).flatten(0, -2)
            if features.shape[0] > MAX_ROWS:
                features = features[:: math.ceil(features.shape[0] / MAX_ROWS)]
            mean, sd = features.mean(0), features.std(0)
            live = sd[sd > 0]
            out = {
                "rows": int(x.shape[0]),
                "features": int(features.shape[1]),
                "mean": _num(mean.mean()),
                "sd": _num(features.std()),
                "max_abs": _num(features.abs().max()),
                "nonfinite": _num((~torch.isfinite(x)).float().mean()),
            }
            if live.numel():
                out["feature_sd_min"], out["feature_sd_max"] = _num(live.min()), _num(live.max())
            if features.shape[1] <= 512:
                out["feature_mean"] = [_num(v) for v in mean]
                out["feature_sd"] = [_num(v) for v in sd]
        return out

    def _on_eval_input(self, w: _Watched, model: Any, args: tuple[Any, ...]) -> None:
        import torch

        if not args or not torch.is_tensor(args[0]):
            return
        if torch.is_grad_enabled():
            if args[0].is_floating_point():
                # Every batch counts here: one bad row is enough. A running sum keeps NaN and infinity
                # once it has met them. It stays on the device and is only read at sampled updates, so
                # this never makes a GPU wait. Half precision would overflow in the sum.
                x = args[0].detach()
                total = x.sum(dtype=torch.float32) if x.dtype.itemsize < 4 else x.sum()
                w.input_sum = total if w.input_sum is None else w.input_sum.add_(total)
            if w.handles:
                t = time.perf_counter()
                w.train_input = self._table_stats(args[0]) or w.train_input
                w.train_mode = bool(model.training)
                self._spent += time.perf_counter() - t
            return
        if w.updates < w.next_eval or w.updates == 0 or args[0].shape[0] < 8:
            return
        t = time.perf_counter()
        stats = self._table_stats(args[0])
        if stats is not None:
            row = {"update": w.updates, "model": w.name, "eval_input": stats, "eval_mode": not model.training}
            self._signals.write(json.dumps(row) + "\n")
            self._signals.flush()
            w.next_eval = max(w.updates + 1, math.ceil(w.updates * 1.1))
        self._spent += time.perf_counter() - t

    def _on_output(self, w: _Watched, model: Any, out: Any) -> None:
        import torch

        if not torch.is_grad_enabled():
            return
        out = out[0] if isinstance(out, tuple | list) and out else out
        if not torch.is_tensor(out) or not out.is_floating_point() or out.dim() < 1 or out.shape[0] < 2:
            return
        t = time.perf_counter()
        with torch.no_grad():
            o = out.detach().float()
            o = o.reshape(o.shape[0], -1) if o.dim() <= 2 else o.reshape(-1, o.shape[-1])
            w.output = {"mean_abs": _num(o.abs().mean()), "sd_between_samples": _num(o.std(0).mean())}
            if o.shape[1] > 1:
                counts = o.argmax(1).bincount(minlength=o.shape[1])
                w.output["top_class_share"] = _num(counts.max() / o.shape[0])
                w.output["classes"] = int(o.shape[1])
                w.output["probabilities"] = bool((o >= 0).all() and ((o.sum(1) - 1).abs() < 1e-3).all())
        self._spent += time.perf_counter() - t

    # ------------------------------------------------------------------ files
    def _snapshot(self, tag: str, step: int | None) -> None:
        """The models' weights, so that a new question can be answered without training again."""
        if not self._watched:
            return
        import torch

        t = time.perf_counter()
        folder = self.path / "snapshots"
        folder.mkdir(exist_ok=True)
        state = {w.name: w.model.state_dict() for w in self._watched}
        tmp = folder / f"{tag}.tmp"
        torch.save({"step": step, "models": state}, tmp)
        os.replace(tmp, folder / f"{tag}.pt")
        self._spent += time.perf_counter() - t

    def _write_run(self) -> None:
        tmp = self.path / "run.json.tmp"
        tmp.write_text(json.dumps(self.run, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path / "run.json")
