"""The fire drill: a check is trusted only if it notices the fault and stays quiet without it."""

import json

import pytest

from hypotrek.drill import CRIES, MISSES, UNSURE, UNTESTED, WORKS, check_drill, judge, main
from hypotrek.errors import HypoTrekError

CHECK = {
    "title": "Frozen layer",
    "log": "change",
    "bad_when": "< 0.01",
    "run": "frozen",
    "plant": "Freeze it",
}


def table(tmp_path, frozen, healthy):
    rows = [f"{n},{s},{y}" for n, v in (("frozen", frozen), ("healthy", healthy)) for s, y in enumerate(v)]
    (tmp_path / "d.csv").write_text("\n".join(["run,seed,change", *rows]))
    return [tmp_path / "d.csv"]


@pytest.mark.parametrize(
    ("frozen", "healthy", "status"),
    [
        ([0, 0, 0], [1, 1, 1], WORKS),
        ([1, 1, 1], [1, 1, 1], MISSES),
        ([0, 0, 0], [0, 0, 0], CRIES),
        ([0, 0, 1], [1, 1, 1], UNSURE),
        ([0, 0, 0], [1, 0, 1], UNSURE),
        ([0], [1, 1, 1], UNTESTED),
    ],
)
def test_what_a_drill_says(tmp_path, frozen, healthy, status):
    assert [c["status"] for c in judge({"checks": [CHECK]}, table(tmp_path, frozen, healthy))] == [status]


def test_a_wrong_yardstick_is_found_on_a_healthy_model(tmp_path):
    """Comparing the errors with the mean predicted sigma, not the root mean square, calls a perfect model overconfident."""
    import random

    rows = ["run,seed,wrong,right"]
    for name, factor in (("healthy", 1.0), ("too_sure", 1.5)):
        for seed in range(3):
            r = random.Random(seed)
            sigma = [2.718 ** r.gauss(0, 0.9) for _ in range(4000)]
            error = [factor * s * r.gauss(0, 1) for s in sigma]
            rms = (sum(e * e for e in error) / len(error)) ** 0.5
            wrong = rms / (sum(sigma) / len(sigma))
            right = (sum((e / s) ** 2 for e, s in zip(error, sigma, strict=True)) / len(error)) ** 0.5
            rows.append(f"{name},{seed},{wrong},{right}")
    (tmp_path / "d.csv").write_text("\n".join(rows))
    same = {"title": "Too sure", "bad_when": "> 1.2", "run": "too_sure", "plant": "Errors 1.5 times larger"}
    found = judge({"checks": [same | {"log": "wrong"}, same | {"log": "right"}]}, [tmp_path / "d.csv"])
    assert [c["status"] for c in found] == [CRIES, WORKS]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"checks": [CHECK | {"bad_when": "low"}]},
        {"checks": [CHECK | {"run": "healthy"}]},
        {"checks": [{}]},
    ],
)
def test_an_unusable_drill_is_refused(bad):
    with pytest.raises(HypoTrekError):
        check_drill(bad)


def test_command_line(tmp_path, capsys):
    p = tmp_path / "drill.json"
    p.write_text(json.dumps({"checks": [CHECK]}))
    assert main([str(p)]) == 0 and "frozen: Freeze it" in capsys.readouterr().out
    assert main([str(p), *map(str, table(tmp_path, [0, 0], [1, 1]))]) == 0
    assert main([str(p), *map(str, table(tmp_path, [1, 1], [1, 1]))]) == 1
    assert "0 of 1 checks can be trusted" in capsys.readouterr().out
    assert main([str(tmp_path / "none.json")]) == 2
