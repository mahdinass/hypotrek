"""Known reasons for a poor training run, and the signals that tell them apart.

Every cause declares what must have been recorded to judge it, a rule that reads those signals, the
other causes it would produce as side effects, and the cheapest test that would confirm it. The
pre-run check, the verdict and the documentation all read this one table.

The thresholds are heuristics chosen from typical healthy values (for example, weight updates of
about 0.1% to 1% of the weights per step). They are deliberately strict for ``supported``: a missed
cause costs one more test, a wrong one sends the project in the wrong direction.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

SUPPORTED, POSSIBLE, RULED_OUT, NOT_RECORDED = "supported", "possible", "ruled_out", "not_recorded"

SIGNALS = {
    "train_loss": "log the training loss: rec.log(step, train_loss=...)",
    "val_loss": "log the loss on validation data: rec.log(step, val_loss=...)",
    "layers": "call rec.watch(model, optimizer) before training",
    "input": "call rec.watch(model, optimizer), and call the model as model(x) with a tensor",
    "output": "call rec.watch(model, optimizer), and call the model as model(x) in training",
    "eval_input": "evaluate the watched model under torch.no_grad() as model(x) with a tensor",
    "carried_grad": "call rec.watch(model, optimizer) before training",
    "baseline": 'give goal["baseline"], the score of a trivial predictor (the cheapest control)',
}


def number(x: Any) -> float:
    if isinstance(x, str):
        return {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}.get(x, math.nan)
    return math.nan if x is None else float(x)


def median(values: list[float]) -> float:
    values = [v for v in values if math.isfinite(v)]
    return statistics.median(values) if values else math.nan


def fmt(x: float) -> str:
    if not math.isfinite(x):
        return str(x)
    if x == 0 or 0.001 <= abs(x) < 100000:
        return f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"
    return f"{x:.1e}"


Judgement = tuple[str, list[str]]


class View:
    """The recorded run as the rules read it."""

    def __init__(self, run: dict[str, Any], metrics: list[dict[str, Any]], signals: list[dict[str, Any]]):
        self.run = run
        self.goal = run.get("goal") or {}
        self.models: dict[str, Any] = run.get("models") or {}
        self.updates = [r for r in signals if "layers" in r]
        self.evals = [r for r in signals if "eval_input" in r]
        self.metrics: dict[str, list[tuple[int, float]]] = {}
        for row in metrics:
            for k, v in row.items():
                if k != "step" and v is not None and not isinstance(v, bool | list | dict):
                    self.metrics.setdefault(k, []).append((row["step"], number(v)))
        self.train_loss = self._series("train_loss", "loss", "training_loss")
        self.val_loss = self._series("val_loss", "valid_loss", "validation_loss", "eval_loss", "test_loss")

    def _series(self, *names: str) -> list[float]:
        return next(([v for _, v in self.metrics[n]] for n in names if n in self.metrics), [])

    # -- recorded signals
    def available(self) -> set[str]:
        rows = self.updates
        have = {
            "train_loss": len(self.train_loss) >= 5,
            "val_loss": len(self.val_loss) >= 3,
            "layers": bool(rows),
            "input": any(r.get("input") for r in rows),
            "output": any(r.get("output") for r in rows),
            "carried_grad": any(r.get("carried_grad") is not None for r in rows),
            "eval_input": bool(self.evals),
            "baseline": self.goal.get("baseline") is not None,
        }
        return {k for k, v in have.items() if v}

    def rows(self, part: str = "all", model: str | None = None) -> list[dict[str, Any]]:
        rows = [r for r in self.updates if model in (None, r["model"])]
        if not rows or part == "all":
            return rows
        end = rows[-1]["update"]
        if part == "late":  # the last 30% of training
            return [r for r in rows if r["update"] >= 0.7 * end]
        return [r for r in rows if r["update"] <= 0.3 * end]

    def layer_values(self, key: str, part: str, model: str) -> dict[str, float]:
        """Median over time of one figure, for each layer in execution order."""
        out: dict[str, list[float]] = {}
        for r in self.rows(part, model):
            for layer in r["layers"]:
                if layer.get(key) is not None:
                    out.setdefault(layer["name"], []).append(number(layer[key]))
        return {k: median(v) for k, v in out.items()}

    def step_size(self, part: str) -> float:
        """Typical size of one update relative to the weights, over trained layers."""
        values = [
            v for m in self.models for v in self.layer_values("update_ratio", part, m).values() if v > 0
        ]
        return median(values)

    # -- loss curves
    @staticmethod
    def smooth_ends(series: list[float]) -> tuple[float, float]:
        k = max(1, len(series) // 10)
        return median(series[:k]), median(series[-k:])

    def train_drop(self) -> float:
        """Share of the initial training loss that was removed; negative when it rose."""
        first, last = self.smooth_ends(self.train_loss)
        return (first - last) / abs(first) if first and math.isfinite(first) else math.nan

    def poor(self) -> bool:
        """Did the run learn little? Judged by the goal when it allows that: the first loss can be so
        high that a useless model still removes most of it."""
        metric, base, target = (self.goal.get(k) for k in ("metric", "baseline", "target"))
        values = [x for _, x in self.metrics.get(metric, []) if math.isfinite(x)]
        if base is not None and target is not None and number(target) != number(base) and values:
            k = max(1, len(values) // 5)
            return not (median(values[-k:]) - number(base)) / (number(target) - number(base)) > 0.5
        return not self.train_drop() > 0.5

    def loss_is_steady(self) -> bool:
        """The training loss ends near its best level, rather than jumping about or climbing."""
        s = [x for x in self.train_loss if math.isfinite(x)]
        k = max(1, len(s) // 10)
        best = min(median(s[i : i + k]) for i in range(0, len(s) - k + 1))
        return median(s[-max(1, len(s) // 4) :]) <= 1.3 * best

    def still_falling(self) -> float:
        """Share of the total fall in training loss that happened in the last fifth of training."""
        s = [v for v in self.train_loss if math.isfinite(v)]
        if len(s) < 10:
            return math.nan
        k = max(1, len(s) // 10)
        first, before, last = median(s[:k]), median(s[-3 * k : -2 * k]), median(s[-k:])
        total = first - last
        return (before - last) / total if total > 0.02 * abs(first) else math.nan

    def beats_baseline(self) -> bool | None:
        """Did validation ever get clearly better than a trivial predictor?"""
        metric, base = self.goal.get("metric"), self.goal.get("baseline")
        if base is None or metric not in self.metrics:
            return None
        values = [v for _, v in self.metrics[metric] if math.isfinite(v)]
        if not values:
            return None
        base = number(base)
        k = max(1, len(values) // 10)
        # A few lucky evaluations should not count, so use the best stretch, not the best point.
        runs = [median(values[i : i + k]) for i in range(0, len(values) - k + 1)]
        target = self.goal.get("target")
        margin = 0.1 * abs(number(target) - base) if target is not None else 0.05 * abs(base)
        if self.goal.get("better") == "lower":
            return min(runs) < base - margin
        return max(runs) > base + margin


@dataclass(frozen=True)
class Cause:
    id: str
    title: str
    needs: tuple[str, ...]
    rule: Callable[[View], Judgement]
    test: str
    produces: tuple[str, ...] = field(default=())


# ---------------------------------------------------------------------------------------------- rules
def _bad_data_values(v: View) -> Judgement:
    for r in v.updates:
        if r.get("bad_input_so_far"):
            return SUPPORTED, [
                f"By update {r['update']}, at least one training batch of {r['model']} held NaN or infinity."
            ]
        share = number((r.get("input") or {}).get("nonfinite", 0))
        if share > 0:
            return SUPPORTED, [
                f"At update {r['update']}, {share:.2%} of the values entering {r['model']} were NaN or infinite."
            ]
    return RULED_OUT, ["Every recorded training batch had only finite values."]


def _overflow(v: View) -> Judgement:
    status, facts = _first_nonfinite(v)
    if status != SUPPORTED:
        return status, facts
    # Growth before the break is what tells an overflow from a single bad operation or value.
    sizes = [
        max(
            (abs(number(la.get(k, 0))) for la in r["layers"] for k in ("grad_norm", "weight_norm")), default=0
        )
        for r in v.updates
    ]
    sizes = [s for s in sizes if math.isfinite(s) and s > 0]
    grew = max(sizes) / sizes[0] if sizes else math.nan
    if grew > 100:
        return SUPPORTED, [*facts, f"Gradients or weights had grown {fmt(grew)} times before that."]
    return POSSIBLE, [*facts, "It came suddenly: gradients and weights had not grown much before that."]


def _first_nonfinite(v: View) -> Judgement:
    bad_loss = next((i for i, x in enumerate(v.train_loss) if not math.isfinite(x)), None)
    for r in v.updates:
        for layer in r["layers"]:
            broken = [k for k in ("grad_norm", "weight_norm", "update_ratio") if layer.get(k) is not None]
            broken = [k for k in broken if not math.isfinite(number(layer[k]))]
            if broken or number(layer.get("in_nonfinite", 0)) > 0:
                return SUPPORTED, [
                    f"NaN or infinity first seen at update {r['update']}, layer {layer['name']}."
                ]
    if bad_loss is not None:
        return SUPPORTED, [f"The training loss became NaN or infinite at logged value {bad_loss + 1}."]
    return RULED_OUT, ["No NaN or infinity in the losses, gradients, weights or activations."]


def _steps_too_large(v: View) -> Judgement:
    steps = [
        (r["update"], median([number(layer.get("update_ratio")) for layer in r["layers"]])) for r in v.updates
    ]
    largest = max((s for _, s in steps if math.isfinite(s)), default=math.nan)
    sizes = [s for u, s in steps if u >= 3 and math.isfinite(s)]
    k = max(1, len(sizes) // 5)
    peak = max((median(sizes[i : i + k]) for i in range(0, len(sizes) - k + 1)), default=math.nan)
    if not math.isfinite(largest):
        return NOT_RECORDED, ["No update of a finite size was recorded."]
    finite = [x for x in v.train_loss if math.isfinite(x)]
    rose = bool(finite) and max(finite) > 3 * abs(v.smooth_ends(v.train_loss)[0])
    facts = [
        f"Updates changed the weights by up to {fmt(100 * peak)}% for a stretch, and {fmt(100 * largest)}% "
        "at most (about 0.1% to 1% is usual)."
    ]
    if rose:
        facts.append("The training loss at some point rose to over three times its starting value.")
    poor = v.poor()
    if (peak > 0.1 or largest > 1) and (poor or rose):
        return SUPPORTED, facts
    if peak > 0.03 and (poor or rose):
        return POSSIBLE, facts
    return RULED_OUT, facts


def _steps_too_small(v: View) -> Judgement:
    size, falling = v.step_size("all"), v.still_falling()
    facts = [f"A typical update changed the weights by {fmt(100 * size)}% (about 0.1% to 1% is usual)."]
    if not math.isfinite(size):
        return NOT_RECORDED, ["No update of a finite, measurable size was recorded."]
    slow = not v.train_drop() > 0.5 or falling > 0.1
    if size < 1e-4 and slow:
        return SUPPORTED, facts
    if size < 3e-4 and slow:
        return POSSIBLE, facts
    return RULED_OUT, facts


def _stopped_early(v: View) -> Judgement:
    share = v.still_falling()
    if not math.isfinite(share):
        return RULED_OUT, ["The training loss had not fallen enough to say that it was still falling."]
    facts = [f"{share:.0%} of the fall in training loss came in the last fifth of training."]
    val = [x for x in v.val_loss if math.isfinite(x)]
    if len(val) >= 5 and min(val[-max(1, len(val) // 5) :]) > min(val):
        return RULED_OUT, [*facts, "The validation loss was already past its best value."]
    if share > 0.15:
        return SUPPORTED, facts
    return (POSSIBLE if share > 0.07 else RULED_OUT), facts


def _vanishing_gradients(v: View) -> Judgement:
    worst, facts = math.inf, []
    for m in v.models:
        grads = v.layer_values("grad_norm", "early", m)
        grads = {k: g for k, g in grads.items() if g > 0}
        if len(grads) < 3:
            continue
        names = list(grads)
        ratio = grads[names[0]] / max(grads.values())
        if ratio < worst:
            worst = ratio
            facts = [
                f"In {m}, the first layer's gradient was {fmt(ratio)} times the largest layer's "
                "early in training."
            ]
    if not facts:
        return RULED_OUT, ["Fewer than three trained layers, so gradients have no depth to fade over."]
    poor = v.poor()
    if worst < 1e-4 or (worst < 1e-3 and poor):
        return SUPPORTED, facts
    return (POSSIBLE if worst < 1e-2 and poor else RULED_OUT), facts


def _inactive_units(v: View) -> Judgement:
    worst, facts = 0.0, ["No layer had a notable share of units that stayed at zero."]
    for m in v.models:
        # The first layer's inputs are data, not units.
        for name, share in list(v.layer_values("in_inactive", "late", m).items())[1:]:
            if share > worst:
                worst = share
                facts = [f"{share:.0%} of the units feeding layer {name} of {m} were zero for every input."]
    poor = v.poor()
    if worst >= 0.9 and poor:
        return SUPPORTED, facts
    return (POSSIBLE if worst >= 0.5 and poor else RULED_OUT), facts


def _same_output(v: View) -> Judgement:
    late = [r["output"] for r in v.rows("late") if r.get("output")]
    spread = median([number(o["sd_between_samples"]) / max(number(o["mean_abs"]), 1e-12) for o in late])
    top = median([number(o["top_class_share"]) for o in late if "top_class_share" in o])
    facts = [f"The output varied between inputs by {fmt(100 * spread)}% of its size late in training."]
    if math.isfinite(top):
        facts.append(f"The most common predicted class covered {top:.0%} of a batch.")
    # This describes how the run failed, not why, so it is never more than a lead.
    return (POSSIBLE if spread < 0.05 or top > 0.98 else RULED_OUT), facts


def _frozen_layers(v: View) -> Judgement:
    facts = []
    for name, m in v.models.items():
        missing = m.get("parameters_not_in_optimizer") or []
        fixed = m.get("parameters_without_grad") or []
        # A layer that gets a gradient of exactly zero is connected but inactive; that is another cause.
        reached = {
            la["name"] for r in v.rows("all", name) for la in r["layers"] if la["grad_norm"] is not None
        }
        still = [
            k
            for k in m.get("layers", [])
            if v.rows("all", name)
            and k not in reached
            and not any(p.startswith(f"{k}.") for p in [*missing, *fixed])
        ]
        for what, names in (
            ("are not in the optimizer", missing),
            ("are set to not train", fixed),
            ("never received a gradient", still),
        ):
            if names:
                shown = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
                facts.append(f"In {name}, {shown} {what}.")
    if not facts:
        return RULED_OUT, ["Every weight is in the optimizer and changed during training."]
    if (v.run.get("config") or {}).get("frozen_on_purpose"):
        return RULED_OUT, [*facts, "The run's config says this is on purpose."]
    return SUPPORTED, facts


def _leftover_gradients(v: View) -> Judgement:
    seen = [r["carried_grad"] for r in v.updates if r.get("carried_grad") is not None and r["update"] >= 2]
    share = sum(seen) / len(seen) if seen else 0.0
    facts = [f"{share:.0%} of the checked updates included gradient from before the previous update."]
    return (SUPPORTED if share > 0.5 else POSSIBLE if share > 0.1 else RULED_OUT), facts


def _input_scale(v: View) -> Judgement:
    rows = [r["input"] for r in v.updates if r.get("input")]
    if any(i.get("whole_numbers") for i in rows):
        return RULED_OUT, ["The inputs are whole numbers such as token ids, which have no scale."]
    high = median([number(i.get("feature_sd_max")) for i in rows])
    low = median([number(i.get("feature_sd_min")) for i in rows])
    size = median([number(i["max_abs"]) for i in rows])
    ratio = high / low if low and low > 0 else math.nan
    facts = [f"Input values reach {fmt(size)}; feature spreads run from {fmt(low)} to {fmt(high)}."]
    poor = v.poor() or v.step_size("early") > 0.03
    if high > 100 and (ratio > 1000 or poor):
        return SUPPORTED, facts
    return (POSSIBLE if high > 20 else RULED_OUT), facts


def _eval_input_differs(v: View) -> Judgement:
    worst, facts, compared = 0.0, [], False
    for m in v.models:
        train = [r["input"] for r in v.rows("all", m) if (r.get("input") or {}).get("feature_mean")]
        evals = [r["eval_input"] for r in v.evals if r["model"] == m and r["eval_input"].get("feature_mean")]
        if not train or not evals or train[0]["features"] != evals[0]["features"]:
            continue
        compared = True

        def feature(rows: list[dict[str, Any]], key: str) -> list[float]:
            return [median([number(r[key][i]) for r in rows]) for i in range(rows[0]["features"])]

        tm, ts, em, es = (
            feature(train, "feature_mean"),
            feature(train, "feature_sd"),
            feature(evals, "feature_mean"),
            feature(evals, "feature_sd"),
        )
        live = [i for i in range(len(tm)) if ts[i] > 0]
        shift = [abs(em[i] - tm[i]) / ts[i] for i in live]
        scale = [abs(math.log(max(es[i], 1e-9) / ts[i])) for i in live]
        # A few features may drift; a processing mistake moves many of them.
        far = [i for i, (a, b) in enumerate(zip(shift, scale)) if a > 1 or b > math.log(3)]
        share = len(far) / len(live) if live else 0.0
        if share >= worst:
            worst = share
            facts = [
                f"{share:.0%} of the input features of {m} have a clearly different centre or spread in "
                f"evaluation than in training (typical shift {fmt(median(shift))} training spreads)."
            ]
            if far:
                i = max(far, key=lambda j: shift[j])
                k = live[i]
                facts.append(
                    f"Input feature {k} (counting from 0) differs most: centre {fmt(em[k])} and spread "
                    f"{fmt(es[k])} in evaluation, against {fmt(tm[k])} and {fmt(ts[k])} in training."
                )
    if not compared:
        return NOT_RECORDED, ["Training and evaluation inputs could not be compared feature by feature."]
    return (SUPPORTED if worst >= 0.5 else POSSIBLE if worst >= 0.1 else RULED_OUT), facts


def _eval_in_training_mode(v: View) -> Judgement:
    sensitive = {n for n, m in v.models.items() if m.get("has_dropout_or_batchnorm")}
    if not sensitive:
        return RULED_OUT, ["The model has no dropout or batch normalization, so its mode does not matter."]
    rows = [r for r in v.evals if r["model"] in sensitive]
    wrong = sum(not r["eval_mode"] for r in rows)
    facts = [f"{wrong} of {len(rows)} recorded evaluations ran with the model in training mode."]
    return (SUPPORTED if rows and wrong > len(rows) / 2 else RULED_OUT), facts


def _overfitting(v: View) -> Judgement:
    val = [x for x in v.val_loss if math.isfinite(x)]
    if len(val) < 3:
        return NOT_RECORDED, ["Too few finite validation losses."]
    last_train, best = v.smooth_ends(v.train_loss)[1], min(val)
    last_val = median(val[-max(2, len(val) // 4) :])
    if not v.loss_is_steady():
        return RULED_OUT, [
            "The training loss itself was unstable or rising, which memorizing does not cause."
        ]
    facts = [
        f"Final loss: {fmt(last_train)} on training data, {fmt(last_val)} on validation data "
        f"(best validation loss {fmt(best)})."
    ]
    if last_val > 1.1 * best and last_train < 0.7 * last_val and v.train_drop() > 0.3:
        return SUPPORTED, facts
    return (POSSIBLE if last_train < 0.7 * last_val and v.train_drop() > 0.3 else RULED_OUT), facts


def _labels_unrelated(v: View) -> Judgement:
    if v.beats_baseline() is None:
        return NOT_RECORDED, ["The goal metric was not logged, so it cannot be compared with the baseline."]
    if v.beats_baseline():
        return RULED_OUT, ["Validation got clearly better than the trivial baseline."]
    facts = ["Validation never got clearly better than the trivial baseline."]
    val = [x for x in v.val_loss if math.isfinite(x)]
    train = v.smooth_ends(v.train_loss)[1]
    if not val:
        return POSSIBLE, [
            *facts,
            "Without a validation loss, it is unclear whether the model fitted anything.",
        ]
    if v.train_drop() > 0.3 and train < 0.7 * median(val[-max(2, len(val) // 4) :]):
        return SUPPORTED, [
            *facts,
            "The model did fit its training data, far better than the validation data.",
        ]
    return POSSIBLE, [*facts, "The model did not fit its training data either."]


def _too_simple(v: View) -> Judgement:
    drop, falling = v.train_drop(), v.still_falling()
    facts = [f"The training loss fell {drop:.0%} and then levelled off."]
    level = not falling > 0.07
    val = [x for x in v.val_loss if math.isfinite(x)]
    gap = v.smooth_ends(val)[1] / max(v.smooth_ends(v.train_loss)[1], 1e-12) if val else math.nan
    if level and drop > 0.02 and not gap > 1.4:
        return POSSIBLE, facts  # noise in the labels looks the same, so never more than possible
    return RULED_OUT, [f"The training loss fell {drop:.0%}, and this was not a shared plateau."]


def _softmax_twice(v: View) -> Judgement:
    rows = [r["output"] for r in v.updates if r.get("output")]
    probs = [o for o in rows if o.get("probabilities")]
    if not probs or len(probs) < len(rows) / 2:
        return RULED_OUT, ["The model's outputs are not probabilities."]
    k = probs[0]["classes"]
    # Cross entropy of a second softmax can only take values between these two.
    low, high = math.log(math.e + k - 1) - 1, math.log(math.e + k - 1)
    loss = [x for x in v.train_loss if math.isfinite(x)]
    inside = bool(loss) and min(loss) >= low - 0.01 and max(loss) <= high + 0.01
    facts = [f"The model already outputs probabilities over {k} classes."]
    if inside:
        return SUPPORTED, [
            *facts,
            f"The loss stayed between {low:.2f} and {high:.2f}, the only range possible when softmax is "
            "applied a second time inside the loss.",
        ]
    return RULED_OUT, [*facts, "The loss took values that a second softmax would not allow."]


CAUSES: tuple[Cause, ...] = (
    Cause(
        "bad_data_values",
        "The training data contains NaN or infinite values",
        ("input",),
        _bad_data_values,
        "Find and fix the bad rows, then repeat the first few hundred updates.",
        ("overflow", "steps_too_large", "same_output", "inactive_units", "labels_unrelated", "too_simple"),
    ),
    Cause(
        "leftover_gradients",
        "Gradients are not cleared between updates",
        ("carried_grad",),
        _leftover_gradients,
        "Call optimizer.zero_grad() once per update and repeat a short run.",
        (
            "steps_too_large",
            "overflow",
            "inactive_units",
            "same_output",
            "overfitting",
            "stopped_early",
            "too_simple",
            "labels_unrelated",
            "vanishing_gradients",
        ),
    ),
    Cause(
        "frozen_layers",
        "Part of the model is not being trained",
        ("layers",),
        _frozen_layers,
        "Give the optimizer every parameter and repeat a short run. If it is on purpose, set "
        "config={'frozen_on_purpose': True}.",
        (
            "too_simple",
            "stopped_early",
            "steps_too_small",
            "vanishing_gradients",
            "same_output",
            "inactive_units",
        ),
    ),
    Cause(
        "softmax_twice",
        "Softmax is applied twice: in the model and in the loss",
        ("output", "train_loss"),
        _softmax_twice,
        "Remove the softmax from the model's output and repeat a short run.",
        ("too_simple", "stopped_early", "steps_too_small", "vanishing_gradients", "labels_unrelated"),
    ),
    Cause(
        "input_scale",
        "The input features are not on a common, moderate scale",
        ("input", "layers", "train_loss"),
        _input_scale,
        "Standardize the inputs with training statistics and repeat a short run.",
        (
            "steps_too_large",
            "overflow",
            "inactive_units",
            "same_output",
            "vanishing_gradients",
            "too_simple",
            "stopped_early",
            "labels_unrelated",
            "overfitting",
        ),
    ),
    Cause(
        "steps_too_large",
        "The learning rate is too high",
        ("layers", "train_loss"),
        _steps_too_large,
        "Repeat the first tenth of training with a learning rate ten times lower.",
        (
            "overflow",
            "inactive_units",
            "same_output",
            "too_simple",
            "labels_unrelated",
            "vanishing_gradients",
            "stopped_early",
            "overfitting",
        ),
    ),
    Cause(
        "overflow",
        "Numbers grew until they became NaN or infinite",
        ("layers",),
        _overflow,
        "Repeat with gradient clipping and a lower learning rate, watching the layer named above.",
        ("same_output", "inactive_units", "too_simple", "labels_unrelated", "stopped_early"),
    ),
    Cause(
        "vanishing_gradients",
        "The gradient fades out before it reaches the first layers",
        ("layers", "train_loss"),
        _vanishing_gradients,
        "Repeat a short run with residual connections or normalization, and compare the first layer's gradient.",
        ("same_output", "too_simple", "labels_unrelated", "stopped_early", "steps_too_small"),
    ),
    Cause(
        "inactive_units",
        "Most units in a layer have stopped responding",
        ("layers", "train_loss"),
        _inactive_units,
        "Repeat a short run with a lower learning rate or a leaky activation, and compare the inactive share.",
        ("same_output", "vanishing_gradients", "too_simple", "labels_unrelated"),
    ),
    Cause(
        "steps_too_small",
        "The learning rate is too low",
        ("layers", "train_loss"),
        _steps_too_small,
        "Repeat the first tenth of training with a learning rate ten times higher.",
        ("stopped_early", "too_simple", "same_output", "labels_unrelated"),
    ),
    Cause(
        "eval_input_differs",
        "Evaluation data is processed differently from training data",
        ("input", "eval_input"),
        _eval_input_differs,
        "Send the same rows through both pipelines and compare the numbers. No training is needed.",
        ("overfitting", "labels_unrelated"),
    ),
    Cause(
        "eval_in_training_mode",
        "The model is evaluated in training mode",
        ("eval_input",),
        _eval_in_training_mode,
        "Call model.eval() and evaluate the saved weights again. No training is needed.",
        ("overfitting", "labels_unrelated"),
    ),
    Cause(
        "labels_unrelated",
        "What the model learns does not carry over: labels are mixed up, or the inputs hold no signal",
        ("train_loss", "baseline"),
        _labels_unrelated,
        "Check 20 rows by hand from raw file to label, then fit a simple model on the same data.",
        ("overfitting", "too_simple", "same_output"),
    ),
    Cause(
        "overfitting",
        "The model memorizes the training data",
        ("train_loss", "val_loss"),
        _overfitting,
        "Evaluate the snapshot from the best validation step, then repeat with more data or regularization.",
    ),
    Cause(
        "stopped_early",
        "Training stopped while the model was still improving",
        ("train_loss",),
        _stopped_early,
        "Continue from the last snapshot for as long again.",
        ("too_simple",),
    ),
    Cause(
        "too_simple",
        "The model is too simple, or the labels are too noisy to do better",
        ("train_loss",),
        _too_simple,
        "Try to fit 100 training rows perfectly. If that works, repeat with a larger model.",
    ),
    Cause(
        "same_output",
        "The model gives nearly the same answer for every input",
        ("output",),
        _same_output,
        "Check the class balance, and compare the output spread with a short run of a small, simple model.",
    ),
)

BY_ID = {c.id: c for c in CAUSES}
