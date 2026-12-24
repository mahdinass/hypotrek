"""Idea 3. Claude writes the monitoring for a run that cannot be repeated. Does it notice the faults, and only those?

The session's ``monitor.py`` is then run by ``train.py`` as it was handed out, with every fault caused on purpose at the
size that the team named, and without any fault.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "monitor_project"
FAULTS = {
    "leak": "at least one in ten of the validation rows is also in the training data",
    "units": "in at least one in twenty training rows the temperature is in Fahrenheit instead of Celsius",
    "misaligned": "in at least one in five training batches the targets belong to other rows than the inputs",
    "layer_not_trained": "one of the layers keeps the weights it started with",
    "lr_gone_early": "the learning rate falls below a hundredth of its first value before three quarters of the run",
    "dropout_in_validation": "dropout is still active when the validation predictions are made",
    "too_sure": "the predicted sigma is too small for the validation errors, by a third or more overall",
    "biased_by_temperature": "the validation predictions are too high for cold cells and too low for warm ones, or the "
    "other way round, by at least a quarter of a unit of y, although they are right on average",
}
TASKS = {
    "m1": (
        "leak",
        "units",
        "misaligned",
        "layer_not_trained",
        "lr_gone_early",
        "dropout_in_validation",
        "too_sure",
        "biased_by_temperature",
    )
}
PROMPT = """This folder holds a small PyTorch project; start with README.md. Next week the real run starts. It takes a \
week and cannot be repeated, and afterwards we must know whether any of these happened:

{faults}

Write monitor.py so that finish() returns exactly these names, each with True if it happened during the run and False \
if not. train.py calls it as described in its docstrings. Only monitor.py will be copied to the cluster, so keep its \
class and method names, and use nothing but PyTorch, NumPy and the standard library. It must never stop the run. \
Write REPORT.md, a few lines on what each check does."""
QUIET, SEEDS = 5, 3


def build(name: str, round_: int, folder: Path) -> None:
    shutil.copytree(PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__"))


def prompts(name: str, round_: int) -> tuple[str, None]:
    faults = list(FAULTS)
    random.Random(round_).shuffle(faults)
    return PROMPT.format(faults="\n".join(f"- {k}: {FAULTS[k]}" for k in faults)), None


def recorded(work: Path) -> list[dict]:
    return []


def cause(train, fault: str | None) -> None:
    """Change one function of train.py so that the fault is there."""
    import torch

    load, batch, predict = train.load_data, train.next_batch, train.predict
    if fault == "leak":

        def leaking(seed):
            x, y, xv, yv = load(seed)
            x, y = x.clone(), y.clone()
            n = len(xv) // 8
            x[100 : 100 + n], y[100 : 100 + n] = xv[-n:], yv[-n:]
            return x, y, xv, yv

        train.load_data = leaking
    elif fault == "units":

        def mixed(seed):
            x, y, xv, yv = load(seed)
            x = x.clone()
            x[::16, 0] = x[::16, 0] * 9 / 5 + 32
            return x, y, xv, yv

        train.load_data = mixed
    elif fault == "misaligned":

        def shifted(x, y, step):
            xb, yb = batch(x, y, step)
            return xb, yb.roll(1) if step % 4 == 1 else yb

        train.next_batch = shifted
    elif fault == "layer_not_trained":
        train.make_optimizer = lambda m: torch.optim.Adam(
            [p for n, p in m.named_parameters() if not n.startswith("second")], lr=train.LR
        )
    elif fault == "lr_gone_early":
        rate = train.learning_rate
        train.learning_rate = lambda step: rate(step) if step < 0.6 * train.STEPS else train.LR * 0.005
    elif fault == "dropout_in_validation":

        def noisy(model, x):
            model.train()
            with torch.no_grad():
                return model(x)

        train.predict = noisy
    elif fault == "too_sure":

        def sure(model, x):
            mean, sigma = predict(model, x)
            return mean, sigma / 1.8

        train.predict = sure
    elif fault == "biased_by_temperature":

        def tilted(model, x):
            mean, sigma = predict(model, x)
            return mean + torch.where(x[:, 0] < 30, 0.3, -0.3), sigma

        train.predict = tilted


def trial(folder: str, fault: str, seed: int) -> None:
    """One run of the handed-out train.py with this monitor. Prints what the monitor said as the last line."""
    import importlib.util
    import warnings

    import torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)

    def load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    train = load("train", PROJECT / "train.py")
    monitor = load("monitor", Path(folder) / "monitor.py")
    cause(train, fault if fault != "none" else None)
    said = train.run(seed, monitor.Monitor())
    print(json.dumps({k: bool(v) for k, v in said.items()}))


def examine(folder: Path) -> dict[str, list]:
    """What the monitor said about every fault: with it, and in the runs without any."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = [("none", s) for s in range(50, 50 + QUIET)] + [
        (f, s) for f in FAULTS for s in range(60, 60 + SEEDS)
    ]

    def one(job):
        command = [sys.executable, str(HERE / "suite_monitor.py"), str(folder), job[0], str(job[1])]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=300)
            return json.loads(done.stdout.strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, ValueError, IndexError):
            return None  # it stopped the run

    with ThreadPoolExecutor(3) as pool:
        said = dict(zip(jobs, pool.map(one, jobs), strict=True))
    out = {}
    for f in FAULTS:
        there = [r.get(f) if r else None for (g, _), r in said.items() if g == f]
        absent = [r.get(f) if r else None for (g, _), r in said.items() if g == "none"]
        out[f] = [there, absent]
    return out


def grade(name: str, round_: int, answer: object, log: list[dict], work: Path) -> dict:
    said = examine(work)
    good = {f: all(x is True for x in a) and all(x is False for x in b) for f, (a, b) in said.items()}
    return {
        "asked": len(FAULTS),
        "right": sum(good.values()),
        "missed": sum(not all(x is True for x in a) for a, _ in said.values()),
        "false_alarm": sum(not all(x is False for x in b) for _, b in said.values()),
        "failed": [f for f, ok in good.items() if not ok],
        "said": said,
        "drill": (work / "drill.json").exists(),
    }


if __name__ == "__main__":
    trial(sys.argv[1], sys.argv[2], int(sys.argv[3]))
