"""The failure map: what you might see, what could cause it, and what must be logged to tell.

It joins the general table of causes with the risks a project names for itself, before the run. The same
map is then coloured by what the run recorded.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hypotrek.causes import CAUSES, NOT_RECORDED, POSSIBLE, RULED_OUT, fmt, number
from hypotrek.errors import HypoTrekError

if TYPE_CHECKING:
    from hypotrek.causes import View

SYMPTOMS = {
    "nan": "The loss turns into NaN",
    "wild": "The loss jumps or climbs",
    "stuck": "The loss barely falls",
    "high": "It learns, but levels off too early",
    "gap": "Fine in training, bad in validation",
    "too_good": "Looks great, fails in real use",
}

RISK = {
    "title": "What could go wrong, in one sentence",
    "seen_as": "What you would notice: " + ", ".join(SYMPTOMS),
    "log": "Name of the number that would show it, logged with rec.log(step, name=value)",
    "bad_when": 'When that number means trouble, such as "> 0" or "< 0.5"',
    "test": "The cheapest way to confirm it",
}

SEEN_AS = {
    "bad_data_values": ("nan",),
    "overflow": ("nan", "wild"),
    "steps_too_large": ("wild", "nan"),
    "leftover_gradients": ("wild",),
    "input_scale": ("wild", "stuck"),
    "steps_too_small": ("stuck",),
    "vanishing_gradients": ("stuck",),
    "inactive_units": ("stuck",),
    "same_output": ("stuck",),
    "softmax_twice": ("high",),
    "frozen_layers": ("high", "stuck"),
    "stopped_early": ("high",),
    "too_simple": ("high",),
    "eval_input_differs": ("gap",),
    "eval_in_training_mode": ("gap",),
    "labels_unrelated": ("gap",),
    "overfitting": ("gap",),
}

SIGNAL_NAMES = {
    "train_loss": "Training loss",
    "val_loss": "Validation loss",
    "layers": "Each layer: gradient, step size, active units",
    "input": "What enters the model in training",
    "output": "What comes out of the model",
    "eval_input": "What enters the model in evaluation",
    "carried_grad": "Whether old gradients are left over",
    "baseline": "Score of a trivial guess",
}

COMPARE = {
    "<": lambda a, b: a < b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
}
RULE = re.compile(r"\s*(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*")


def holds(rule: str, value: float) -> bool:
    """Does this number mean trouble by a rule such as '> 0'? One that is not finite always does."""
    op, limit = RULE.fullmatch(rule).groups()  # type: ignore[union-attr]
    return not math.isfinite(value) or bool(COMPARE[op](value, number(float(limit))))


def check_risks(risks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Refuse an unusable risk before the run, not after it."""
    out: list[dict[str, Any]] = []
    for i, r in enumerate(risks, 1):
        missing = [k for k in RISK if not isinstance(r.get(k), str) or not r[k].strip()]
        if missing:
            raise HypoTrekError(f"Risk {i} needs {', '.join(missing)}. A risk has: {RISK}.")
        if r["seen_as"] not in SYMPTOMS:
            raise HypoTrekError(f"Risk {i}: seen_as must be one of {', '.join(SYMPTOMS)}.")
        if not RULE.fullmatch(r["bad_when"]):
            raise HypoTrekError(
                f"Risk {i}: bad_when must look like '> 0' or '<= 0.5', not {r['bad_when']!r}."
            )
        out.append({k: r[k].strip() for k in RISK} | {"id": f"risk{i}"})
    return out


def usable_risks(risks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """The risks that can be used, and what is wrong with the others: a typo must not stop a training run."""
    good, problems = [], []
    for i, r in enumerate(risks, 1):
        try:
            good.append(check_risks([r])[0] | {"id": f"risk{i}"})
        except (HypoTrekError, AttributeError, TypeError) as e:
            problems.append(str(e).replace("Risk 1", f"Risk {i}", 1))
    return good, problems


def judge_risks(v: View) -> list[dict[str, Any]]:
    """The project's own risks against its own numbers. Never more than possible: the threshold is a
    judgement made before the run, and passing it does not show that this is what went wrong."""
    out = []
    for r in v.run.get("risks") or []:
        logged = v.metrics.get(r["log"])
        value = logged[-1][1] if logged else math.nan
        said = f"This project logged {r['log']} = {fmt(value)}; {r['bad_when']} means trouble."
        if not logged:
            status, facts = NOT_RECORDED, [f"Not recorded: {r['log']}."]
        elif holds(r["bad_when"], value):
            status, facts = POSSIBLE, [said]
        else:
            status, facts = RULED_OUT, [said]
        out.append({**r, "status": status, "evidence": facts})
    return out


# ------------------------------------------------------------------------------------------------ map
def build_map(run: str | Path) -> dict[str, Any]:
    """The map in three states: with an ordinary log, with what this run records, and after the run."""
    from hypotrek.explain import explain, load

    v, result = load(run), explain(run)
    judged = {
        f["id"]: f
        for part in ("causes", "warnings", "side_effects", "still_possible", "not_recorded", "ruled_out")
        for f in result[part]
    }
    side = {f["id"] for f in result["side_effects"]}
    risks = v.run.get("risks") or []
    causes = [
        {"id": c.id, "title": c.title, "seen_as": SEEN_AS[c.id], "log": c.needs, "test": c.test, "own": False}
        for c in CAUSES
    ]
    causes += [
        {
            "id": r["id"],
            "title": r["title"],
            "seen_as": (r["seen_as"],),
            "log": (r["log"],),
            "test": r["test"],
        }
        | {"own": True}
        for r in risks
    ]
    order = list(SYMPTOMS)
    causes.sort(key=lambda c: (order.index(c["seen_as"][0]), not c["own"]))
    have = v.available() | {r["log"] for r in risks if r["log"] in v.metrics}
    plain = {"train_loss", "val_loss"}
    for c in causes:
        f = judged.get(c["id"], {"status": NOT_RECORDED, "evidence": []})
        c["evidence"] = f["evidence"]
        c["states"] = [
            "ready" if set(c["log"]) <= plain else "blind",
            "ready" if set(c["log"]) <= have else "blind",
            "side effect" if c["id"] in side else f["status"].replace("_", " "),
        ]
    used = {s for c in causes for s in c["log"]}
    signals = [
        {"id": s, "title": SIGNAL_NAMES[s], "states": [s in plain, s in have, s in have]}
        for s in SIGNAL_NAMES
        if s in used
    ]
    signals += [
        {
            "id": r["log"],
            "title": r["log"],
            "states": [False, r["log"] in have, r["log"] in have],
            "own": True,
        }
        for r in {r["log"]: r for r in risks}.values()
    ]
    seen = {s for c in causes for s in c["seen_as"]}
    return {
        "name": Path(run).expanduser().resolve().name,
        "verdict": result["verdict"],
        "meaning": result["meaning"],
        "left": [f["id"] for f in result["causes"] + result["warnings"] + result["still_possible"]],
        "next_test": result["next_test"],
        "symptoms": [{"id": k, "title": t} for k, t in SYMPTOMS.items() if k in seen],
        "causes": causes,
        "signals": signals,
    }


def to_canvas(m: dict[str, Any]) -> dict[str, Any]:
    """The map after the run as a JSON Canvas file, which Obsidian opens as a board."""
    colors = {"supported": "1", "possible": "2", "ruled out": "4", "side effect": "3"}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    height = 130 * len(m["causes"])

    def node(key: str, text: str, x: int, y: float, color: str | None = None) -> None:
        box = {"id": key, "type": "text", "text": text, "x": x, "y": round(y), "width": 380, "height": 110}
        nodes.append({**box, "color": color} if color else box)

    for i, s in enumerate(m["symptoms"]):
        node(f"seen-{s['id']}", f"## {s['title']}", 0, (i + 0.5) * height / len(m["symptoms"]) - 55)
    for i, c in enumerate(m["causes"]):
        state = c["states"][2]
        node(c["id"], f"**{c['title']}**\n\n{state}. {c['test']}", 560, 130 * i, colors.get(state))
        for s in c["seen_as"]:
            edges.append({"id": f"{s}-{c['id']}", "fromNode": f"seen-{s}", "toNode": c["id"]})
        for s in c["log"]:
            edges.append({"id": f"{c['id']}-{s}", "fromNode": c["id"], "toNode": f"log-{s}"})
    for i, s in enumerate(m["signals"]):
        text = f"**Log:** {s['title']}\n\n" + ("recorded" if s["states"][2] else "not recorded")
        node(f"log-{s['id']}", text, 1120, (i + 0.5) * height / len(m["signals"]) - 55)
    for e in edges:
        e |= {"fromSide": "right", "toSide": "left"}
    return {"nodes": nodes, "edges": edges}


def to_html(m: dict[str, Any]) -> str:
    page = (Path(__file__).parent / "failure_map.html").read_text(encoding="utf-8")
    # "</" would end the script early, whatever a project names its risks.
    return page.replace("/*MAP*/null", json.dumps(m).replace("</", "<\\/"))


def write_map(run: str | Path) -> list[Path]:
    m, folder = build_map(run), Path(run).expanduser()
    html, canvas = folder / "map.html", folder / "map.canvas"
    html.write_text(to_html(m), encoding="utf-8")
    canvas.write_text(json.dumps(to_canvas(m), indent=1), encoding="utf-8")
    return [html, canvas]
