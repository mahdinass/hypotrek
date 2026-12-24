"""The flight recorder: it must see what matters, change nothing, and cost little."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402

from hypotrek.explain import preflight  # noqa: E402
from hypotrek.recorder import Recorder  # noqa: E402


class Net(torch.nn.Module):
    """Functional activations, so nothing but the layers' own inputs shows which units are inactive."""

    def __init__(self, width: int = 32, dropout: float = 0.0):
        super().__init__()
        self.a = torch.nn.Linear(10, width)
        self.b = torch.nn.Linear(width, width)
        self.c = torch.nn.Linear(width, 3)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        return self.c(self.drop(F.relu(self.b(F.relu(self.a(x))))))


def signals(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "signals.jsonl").read_text().splitlines()]


def updates(path: Path) -> list[dict]:
    return [r for r in signals(path) if "layers" in r]


def train(path: Path | None, steps: int = 60, model=None, zero: str = "before", scale: float = 1.0, **kw):
    torch.manual_seed(0)
    model = model or Net(dropout=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rec = None
    if path is not None:
        rec = Recorder(path, **kw)
        rec.watch(model, opt)
    x, y = torch.randn(256, 10) * scale, torch.randint(0, 3, (256,))
    for step in range(steps):
        i = torch.randint(0, 256, (32,))
        if zero == "before":
            opt.zero_grad()
        loss = F.cross_entropy(model(x[i]), y[i])
        if zero == "after_forward":
            opt.zero_grad()
        loss.backward()
        if zero == "clip":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1e-3)
        opt.step()
        if zero == "clip":
            opt.zero_grad()
        if rec:
            rec.log(step, train_loss=loss.item())
    model.eval()
    with torch.no_grad():
        model(x)
    if rec:
        rec.finish()
    return model


def test_recording_does_not_change_training(tmp_path: Path) -> None:
    plain, recorded = train(None), train(tmp_path / "r")
    for p, q in zip(plain.parameters(), recorded.parameters()):
        assert torch.equal(p, q)


def test_records_layers_in_execution_order_with_update_sizes(tmp_path: Path) -> None:
    train(tmp_path / "r")
    rows = updates(tmp_path / "r")
    assert [r["name"] for r in rows[0]["layers"]] == ["a", "b", "c"]
    for layer in rows[-1]["layers"]:
        assert layer["grad_norm"] > 0
        assert 0 < layer["update_ratio"] < 0.1
    assert rows[0]["update"] == 0
    assert 20 < len(rows) < 60
    run = json.loads((tmp_path / "r" / "run.json").read_text())
    assert run["status"] == "completed"
    assert run["models"]["model"]["updates"] == 60


def test_inactive_units_are_seen_through_functional_activations(tmp_path: Path) -> None:
    model = Net()
    with torch.no_grad():
        model.a.bias[:16] = -1e4
    train(tmp_path / "r", steps=3, model=model)
    b = updates(tmp_path / "r")[0]["layers"][1]
    assert b["in_inactive"] >= 0.5
    assert b["in_rank"] <= 17


@pytest.mark.parametrize(
    "zero,expected", [("before", False), ("after_forward", False), ("clip", False), ("never", True)]
)
def test_leftover_gradients_are_told_from_normal_loops(tmp_path: Path, zero: str, expected: bool) -> None:
    train(tmp_path / "r", zero=zero, model=Net())
    late = [r["carried_grad"] for r in updates(tmp_path / "r")][3:]
    assert set(late) == {expected}


def test_intended_gradient_accumulation_is_not_a_leftover(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    rec = Recorder(tmp_path / "r")
    rec.watch(model, opt)
    for _ in range(10):
        for _ in range(4):
            F.cross_entropy(model(torch.randn(16, 10)), torch.randint(0, 3, (16,))).backward()
        opt.step()
        opt.zero_grad()
    rec.finish()
    assert {r["carried_grad"] for r in updates(tmp_path / "r")} == {False}


def test_static_checks_find_parameters_the_optimizer_never_sees(tmp_path: Path) -> None:
    model = Net()
    opt = torch.optim.SGD(model.c.parameters(), lr=0.1)
    model.a.weight.requires_grad_(False)
    rec = Recorder(tmp_path / "r")
    rec.watch(model, opt, name="net")
    rec.finish()
    m = json.loads((tmp_path / "r" / "run.json").read_text())["models"]["net"]
    assert m["parameters_not_in_optimizer"] == ["a.weight", "a.bias", "b.weight", "b.bias"]
    assert m["parameters_without_grad"] == ["a.weight"]


def test_evaluation_input_and_mode_are_recorded(tmp_path: Path) -> None:
    model = Net(dropout=0.5)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = Recorder(tmp_path / "r")
    rec.watch(model, opt)
    F.cross_entropy(model(torch.randn(16, 10)), torch.randint(0, 3, (16,))).backward()
    opt.step()
    with torch.no_grad():
        model(torch.randn(64, 10) * 255)
    rec.finish()
    row = next(r for r in signals(tmp_path / "r") if "eval_input" in r)
    assert row["eval_mode"] is False
    assert row["eval_input"]["sd"] > 200


def test_two_models_in_one_script_and_convolutions(tmp_path: Path) -> None:
    conv = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3),
        torch.nn.ReLU(),
        torch.nn.Conv2d(8, 8, 3),
        torch.nn.Flatten(),
        torch.nn.LazyLinear(2),
    )
    conv(torch.zeros(2, 3, 12, 12))
    small = Net()
    rec = Recorder(tmp_path / "r")
    opts = [torch.optim.SGD(m.parameters(), lr=0.01) for m in (conv, small)]
    rec.watch(conv, opts[0], name="conv")
    rec.watch(small, opts[1], name="small")
    for _ in range(3):
        conv(torch.randn(4, 3, 12, 12)).square().mean().backward()
        small(torch.randn(16, 10)).square().mean().backward()
        for o in opts:
            o.step()
            o.zero_grad()
    rec.finish()
    rows = updates(tmp_path / "r")
    assert {r["model"] for r in rows} == {"conv", "small"}
    assert rows[0]["layers"][1]["in_units"] == 8


def test_token_inputs_are_recorded_without_a_scale(tmp_path: Path) -> None:
    model = torch.nn.Sequential(torch.nn.Embedding(8, 6), torch.nn.Flatten(), torch.nn.Linear(24, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = Recorder(tmp_path / "r")
    rec.watch(model, opt)
    model(torch.randint(0, 8, (16, 4))).sum().backward()
    opt.step()
    rec.finish()
    assert updates(tmp_path / "r")[0]["input"]["whole_numbers"] is True


def test_non_finite_values_survive_json(tmp_path: Path) -> None:
    rec = Recorder(tmp_path / "r")
    rec.log(1, train_loss=float("nan"), val_loss=float("inf"))
    rec.finish()
    assert json.loads((tmp_path / "r" / "metrics.jsonl").read_text()) == {
        "step": 1,
        "train_loss": "nan",
        "val_loss": "inf",
    }


def test_a_crash_is_recorded_and_not_swallowed(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"), Recorder(tmp_path / "r"):
        raise RuntimeError("boom")
    run = json.loads((tmp_path / "r" / "run.json").read_text())
    assert (run["status"], run["error"]) == ("failed", "RuntimeError: boom")


def test_a_folder_is_never_reused(tmp_path: Path) -> None:
    Recorder(tmp_path / "r").finish()
    with pytest.raises(FileExistsError):
        Recorder(tmp_path / "r")


def test_snapshot_keeps_the_best_and_the_last_weights(tmp_path: Path) -> None:
    model = Net()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = Recorder(tmp_path / "r", goal={"metric": "val_acc", "better": "higher"})
    rec.watch(model, opt)
    rec.log(1, val_acc=0.9)
    best = model.a.weight.detach().clone()
    with torch.no_grad():
        model.a.weight.zero_()
    rec.log(2, val_acc=0.5)
    rec.finish()
    saved = torch.load(tmp_path / "r" / "snapshots" / "best.pt", weights_only=True)
    assert saved["step"] == 1
    assert torch.equal(saved["models"]["model"]["a.weight"], best)
    last = torch.load(tmp_path / "r" / "snapshots" / "last.pt", weights_only=True)
    assert float(last["models"]["model"]["a.weight"].abs().sum()) == 0


def test_sampling_pauses_when_over_budget(tmp_path: Path) -> None:
    train(tmp_path / "r", steps=200, budget=0.0, grace=0.0, model=Net())
    assert len(updates(tmp_path / "r")) < 25
    start = time.perf_counter()
    train(tmp_path / "s", steps=200, model=Net())
    assert time.perf_counter() - start < 30


def test_one_bad_row_is_noticed_in_any_batch(tmp_path: Path) -> None:
    x = torch.randn(200, 4)
    x[170, 1] = float("nan")
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    rec = Recorder(tmp_path / "r", budget=0.0, grace=0.0)
    rec.watch(model, optimizer)
    for i in range(40):
        # The bad row comes once, in an update that is not sampled.
        batch = x[168:176] if i == 23 else x[:8]
        optimizer.zero_grad()
        model(batch).sum().backward()
        optimizer.step()
    rec.budget, rec.grace = 1.0, 10.0
    for _ in range(3):
        optimizer.zero_grad()
        model(x[:8]).sum().backward()
        optimizer.step()
    rec.finish()
    rows = [json.loads(line) for line in (tmp_path / "r" / "signals.jsonl").read_text().splitlines()]
    assert 23 not in [r["update"] for r in rows]
    assert rows[0]["bad_input_so_far"] is False and rows[-1]["bad_input_so_far"] is True


def test_recurrent_layers_are_recorded(tmp_path: Path) -> None:
    class Sequence(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(3, 16, batch_first=True)
            self.head = torch.nn.Linear(16, 1)

        def forward(self, x):
            return self.head(self.gru(x)[0][:, -1])

    model = Sequence()
    optimizer = torch.optim.Adam(model.parameters())
    with Recorder(tmp_path / "r") as rec:
        rec.watch(model, optimizer)
        for _ in range(4):
            optimizer.zero_grad()
            model(torch.randn(8, 12, 3)).square().mean().backward()
            optimizer.step()
    assert rec.run["models"]["model"]["layers"] == ["gru", "head"]
    rows = [json.loads(line) for line in (tmp_path / "r" / "signals.jsonl").read_text().splitlines()]
    gru = rows[-1]["layers"][0]
    assert gru["name"] == "gru" and gru["grad_norm"] > 0 and gru["update_ratio"] > 0 and gru["in_units"] == 3


def test_half_precision_batches_are_not_called_bad(tmp_path: Path) -> None:
    """The check adds up a whole batch, and a half-precision sum overflows above 65,504."""
    model = torch.nn.Linear(64, 1, dtype=torch.bfloat16)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)
    x = torch.full((2048, 64), 3.0, dtype=torch.float16)
    head = model.forward
    model.forward = lambda x: head(x.bfloat16())
    with Recorder(tmp_path / "r") as rec:
        rec.watch(model, optimizer)
        for _ in range(3):
            optimizer.zero_grad()
            model(x).float().mean().backward()
            optimizer.step()
    rows = [json.loads(line) for line in (tmp_path / "r" / "signals.jsonl").read_text().splitlines()]
    assert not any(r["bad_input_so_far"] for r in rows)


CRASH = """
import torch
from hypotrek.recorder import Recorder

model = torch.nn.Linear(4, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
rec = Recorder("run", goal={"metric": "val_acc", "target": 0.9, "baseline": 0.5})
rec.watch(model, optimizer)
for i in range(30):
    optimizer.zero_grad()
    loss = model(torch.randn(8, 4)).square().mean()
    loss.backward()
    optimizer.step()
    rec.log(i, train_loss=loss.item())
    if i == END:
        raise RuntimeError("out of memory")
rec.finish()
"""


@pytest.mark.parametrize("end,status", [(99, "completed"), (20, "stopped")])
def test_the_script_ends_with_a_verdict_even_after_a_crash(tmp_path: Path, end: int, status: str) -> None:
    (tmp_path / "t.py").write_text(CRASH.replace("END", str(end)))
    done = subprocess.run([sys.executable, "t.py"], cwd=tmp_path, capture_output=True, text=True)
    assert done.stdout.count("HypoTrek: ") == 1 and "Next test:" in done.stdout
    assert (tmp_path / "run" / "verdict.md").exists()
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    assert run["status"] == status
    assert done.returncode == (0 if status == "completed" else 1)


def test_a_bad_risk_is_reported_but_never_stops_training(tmp_path: Path, capsys) -> None:
    good = {"title": "t", "seen_as": "gap", "log": "shift", "bad_when": "> 0", "test": "look"}
    rec = Recorder(
        tmp_path / "r", risks=[good | {"bad_when": "> 0 and low < 0"}, good, "no risk"], report=False
    )
    rec.log(0, shift=1.0)
    rec.finish()
    assert "Risk 1: bad_when" in capsys.readouterr().err
    run = json.loads((tmp_path / "r" / "run.json").read_text())
    assert [r["id"] for r in run["risks"]] == ["risk2"] and len(run["unusable_risks"]) == 2
    out = preflight(tmp_path / "r")
    assert not out["ready"] and "correct a risk" in out["add_before_running"][-1]["how"]
