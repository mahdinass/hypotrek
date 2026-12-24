"""The reason map: a conclusion needs a side run, a real difference and a signal that moved."""

import json
import random

import pytest

from hypotrek.errors import HypoTrekError
from hypotrek.why import (
    CARRIES,
    HINT,
    HOW,
    NOT_HOW,
    NOT_SETTLED,
    RULED_OUT,
    SUPPORTED,
    UNCLEAR,
    before,
    check_plan,
    conclude,
    main,
)

SEEDS = [0, 1, 2, 3]


def plan(**changes):
    reasons = [
        {"title": "A", "log": "sig_a", "expect": "higher", "run": "only_a", "change": "Only A"},
        {"title": "B", "log": "sig_b", "expect": "lower", "run": "only_b", "change": "Only B"},
        {"title": "C", "log": "sig_c", "expect": "higher"},
    ]
    base = {"question": "Why?", "metric": "acc", "base": "old", "against": "new", "seeds": SEEDS}
    return base | {"reasons": reasons} | changes


def record(root, name, seed, **metrics):
    d = root / f"{name}_{seed}"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"config": {"run": name, "seed": seed}}))
    (d / "metrics.jsonl").write_text(json.dumps({"step": 1, **metrics}) + "\n")
    return d


def runs(root, only_a=0.89, only_b=0.71, new=0.9, sig_a=2.0, noise=0.01):
    rng, out = random.Random(0), []
    moved = {"new": (2.0, 1.0), "only_a": (sig_a, 3.0), "only_b": (1.0, 1.0), "old": (1.0, 3.0)}
    for name, mean in {"old": 0.7, "new": new, "only_a": only_a, "only_b": only_b}.items():
        for s in SEEDS:
            a, b = (x + rng.gauss(0, 0.05) for x in moved[name])
            out.append(record(root, name, s, acc=mean + rng.gauss(0, noise), sig_a=a, sig_b=b, sig_c=a))
    return out


def statuses(result):
    return {r["title"]: r["status"] for r in result["reasons"]}


def test_side_runs_settle_reasons_and_a_log_alone_is_a_hint(tmp_path):
    result = conclude(plan(), runs(tmp_path))
    assert statuses(result) == {"A": SUPPORTED, "B": RULED_OUT, "C": HINT}
    assert result["conclusion"].startswith("new is better than old by 0.198.")
    assert result["conclusion"].endswith("Supported: A. Ruled out as the main reason: B.")


def test_a_change_that_helps_without_moving_its_signal_is_not_a_reason(tmp_path):
    assert statuses(conclude(plan(), runs(tmp_path, sig_a=1.0)))["A"] == UNCLEAR


def test_half_of_the_difference_settles_nothing(tmp_path):
    assert statuses(conclude(plan(), runs(tmp_path, only_a=0.8)))["A"] == NOT_SETTLED


def test_no_real_difference_means_nothing_to_explain(tmp_path):
    result = conclude(plan(), runs(tmp_path, new=0.7, noise=0.05))
    assert set(statuses(result).values()) == {NOT_SETTLED}
    assert "do not differ" in result["conclusion"]


def test_a_bad_result_can_be_explained_against_the_score_hoped_for(tmp_path):
    result = conclude(plan(against=0.9), [d for d in runs(tmp_path) if not d.name.startswith("new")])
    assert statuses(result) == {"A": SUPPORTED, "B": RULED_OUT, "C": HINT}


def test_lower_is_better(tmp_path):
    flipped = [
        record(tmp_path, n, s, acc=x + s / 1000, sig_a=a, sig_b=1)
        for n, x, a in (("old", 5.0, 1), ("new", 2.0, 2), ("only_a", 2.1, 2), ("only_b", 5.0, 1))
        for s in SEEDS
    ]
    assert statuses(conclude(plan(better="lower"), flipped))["A"] == SUPPORTED


def test_missing_runs_are_named_and_not_guessed(tmp_path):
    kept = [d for d in runs(tmp_path) if d.name not in ("only_a_0", "only_a_1")]
    result = conclude(plan(), kept)
    assert statuses(result)["A"] == NOT_SETTLED
    assert "no result for only_a, seed 0, 1" in result["problems"]


@pytest.mark.parametrize(
    "bad",
    [
        {"seeds": [1, 2]},
        {"against": "old"},
        {"reasons": []},
        {"better": "up"},
        {"question": ""},
        {"against": True},
        {"reasons": [{"title": "A", "log": "x", "expect": "higher", "run": "old", "change": "c"}]},
        {"reasons": [{"title": "A"}]},
        {"reasons": [{"title": "A", "log": "x", "expect": "more"}]},
    ],
)
def test_a_plan_that_could_not_conclude_is_refused(bad):
    with pytest.raises(HypoTrekError):
        check_plan(plan(**bad))


def test_before_says_what_can_be_concluded_and_what_to_run():
    text = before(plan())
    assert "this can only become a hint" in text and "Runs: 16" in text


def test_command_line_writes_the_map(tmp_path, capsys):
    p = tmp_path / "why.json"
    p.write_text(json.dumps(plan(question="Why </script>?")))
    assert main([str(p)]) == 0
    assert "</script>?" not in (tmp_path / "why.html").read_text()
    assert main([str(p), *map(str, runs(tmp_path))]) == 0
    assert "Supported: A" in (tmp_path / "why.md").read_text()
    assert main([str(tmp_path / "none.json")]) == 2
    assert "Cannot read the plan" in capsys.readouterr().err


def test_works_with_the_recorder_and_the_example_in_the_guide(tmp_path):
    from hypotrek import why
    from hypotrek.recorder import Recorder

    text = why.__doc__
    example = json.loads(text[text.index("    {") : text.index("``base``")])
    folders = []
    for name, error, step in (("wide", 3.0, 0.3), ("narrow", 1.0, 0.1), ("wide_small_steps", 1.1, 0.1)):
        for seed in example["seeds"]:
            folders.append(tmp_path / f"{name}{seed}")
            rec = Recorder(folders[-1], config={"run": name, "seed": seed}, report=False)
            rec.log(1, val_error=error + seed / 100, step_size=step)
            rec.finish()
    assert [r["status"] for r in conclude(example, folders)["reasons"]] == [SUPPORTED]


def test_the_winner_need_not_be_known_beforehand(tmp_path):
    result = conclude(plan(), runs(tmp_path, new=0.5, only_a=0.52, only_b=0.69))
    assert statuses(result)["A"] == SUPPORTED and statuses(result)["B"] == RULED_OUT
    assert result["conclusion"].startswith("new is worse than old by")


def test_earlier_plans_still_work(tmp_path):
    old = plan(worse="old", best="new")
    del old["base"], old["against"]
    assert statuses(conclude(old, runs(tmp_path)))["A"] == SUPPORTED


@pytest.mark.parametrize("kind", ["csv", "jsonl"])
def test_a_plain_table_and_no_signal_are_enough_to_say_which_change(tmp_path, kind):
    reasons = [{"title": n, "run": n, "change": f"Only {n}"} for n in ("a", "b")]
    rows = [
        {"run": n, "seed": s, "acc": round(y + s / 1000, 4), "note": "x"}
        for n, y in (("old", 0.7), ("new", 0.9), ("a", 0.89), ("b", 0.7))
        for s in SEEDS
    ]
    table = tmp_path / f"results.{kind}"
    if kind == "csv":
        lines = ["run,seed,acc,note"] + [",".join(map(str, r.values())) for r in rows]
    else:
        lines = [json.dumps(r) for r in rows]
    table.write_text("\n".join(lines))
    assert statuses(conclude(plan(reasons=reasons), [table])) == {"a": UNCLEAR, "b": RULED_OUT}
    assert "how it works is not shown: a" in conclude(plan(reasons=reasons), [table])["conclusion"]


def test_an_unusable_table_is_explained(tmp_path):
    (tmp_path / "r.csv").write_text("name,acc\nold,1\n")
    with pytest.raises(HypoTrekError, match="run and seed"):
        conclude(plan(), [tmp_path / "r.csv"])


def test_when_no_change_does_it_alone_that_is_said(tmp_path):
    result = conclude(plan(reasons=plan()["reasons"][:2]), runs(tmp_path, only_a=0.71))
    assert set(statuses(result).values()) == {RULED_OUT}
    assert "No change in the map does it alone" in result["conclusion"]


def table(tmp_path, runs):
    """Scores and one logged number: {run: (score, number)}, the same for every seed apart from a little noise."""
    path = tmp_path / "results.csv"
    rows = [f"{n},{s},{y + s / 1000},{x + s / 1000}" for n, (y, x) in runs.items() for s in SEEDS]
    path.write_text("\n".join(["run,seed,acc,step", *rows]))
    return path


def how(**changes):
    reason = {
        "title": "Smaller steps",
        "of": "new",
        "run": "small",
        "change": "c",
        "log": "step",
        "expect": "lower",
    }
    return plan(reasons=[reason | changes])


@pytest.mark.parametrize(
    ("score", "step", "hold", "status"),
    [
        (0.89, 0.5, False, HOW),  # the effect alone brings the gain
        (0.71, 0.5, False, NOT_HOW),
        (0.80, 0.5, False, NOT_SETTLED),
        (0.71, 0.9, False, NOT_SETTLED),  # a side run that hardly moved the number rules nothing out
        (0.71, 1.0, True, HOW),  # the change without its effect loses the gain
        (0.89, 1.0, True, NOT_HOW),
        (0.89, 0.5, True, NOT_SETTLED),  # the effect was not taken away
    ],
)
def test_how_a_change_works(tmp_path, score, step, hold, status):
    runs = {"old": (0.7, 1.0), "new": (0.9, 0.5), "small": (score, step)}
    result = conclude(how(hold=hold), [table(tmp_path, runs)])
    assert statuses(result) == {"Smaller steps": status}
    assert ("How new works" in result["conclusion"]) == (status != NOT_SETTLED)


def test_how_one_of_several_changes_works(tmp_path):
    which = {"title": "A", "run": "only_a", "change": "Only A"}
    small = {
        "title": "Steps",
        "of": "only_a",
        "run": "small",
        "change": "c",
        "log": "step",
        "expect": "lower",
    }
    runs = {"old": (0.7, 1.0), "new": (0.9, 0.5), "only_a": (0.88, 0.5), "small": (0.7, 0.5)}
    result = conclude(plan(reasons=[which, small]), [table(tmp_path, runs)])
    assert statuses(result) == {"A": UNCLEAR, "Steps": NOT_HOW}


def test_the_conclusion_does_not_say_both_that_how_is_shown_and_that_it_is_not(tmp_path):
    which = {"title": "A", "run": "only_a", "change": "Only A"}
    small = {"title": "Steps", "of": "only_a", "run": "small", "change": "c", "log": "step"}
    runs = {"old": (0.7, 1.0), "new": (0.9, 0.5), "only_a": (0.88, 0.5), "small": (0.88, 0.5)}
    result = conclude(plan(reasons=[which, small]), [table(tmp_path, runs)])
    assert statuses(result) == {"A": CARRIES, "Steps": HOW}
    assert "One change carries most of it: A. How only_a works" in result["conclusion"]
    assert "not shown" not in result["conclusion"]


@pytest.mark.parametrize("bad", [{"of": "other"}, {"of": "small"}, {"hold": "yes"}])
def test_a_plan_for_how_that_could_not_work_is_refused(bad):
    with pytest.raises(HypoTrekError):
        check_plan(how(**bad))


@pytest.mark.parametrize(("new", "real"), [(0.7, False), (0.65, True)])
def test_a_good_change_in_a_version_that_is_no_better_is_found(tmp_path, new, real):
    reasons = [{"title": n, "run": n, "change": n} for n in ("good", "bad", "idle")]
    wobble = {"old": 0, "new": 0.004, "good": 0, "bad": 0, "idle": 0.004}  # what luck adds or takes, by seed
    rows = ["run,seed,acc"]
    for n, y in {"old": 0.7, "new": new, "good": 0.8, "bad": 0.6, "idle": 0.7}.items():
        rows += [f"{n},{s},{y + s / 1000 + wobble[n] * (-1) ** s}" for s in SEEDS]
    (tmp_path / "r.csv").write_text("\n".join(rows))
    result = conclude(plan(reasons=reasons), [tmp_path / "r.csv"])
    assert result["difference_is_real"] == real
    assert [r["alone"]["effect"] for r in result["reasons"]] == ["helps", "hurts", "no clear effect"]
    assert "Helps when made alone: good (by 0.1). Hurts when made alone: bad (by 0.1)" in result["conclusion"]


def test_a_wrong_guess_about_the_direction_does_not_stop_the_conclusion(tmp_path):
    runs = {"old": (0.7, 1.0), "new": (0.9, 0.5), "small": (0.89, 0.5)}
    result = conclude(how(expect="higher"), [table(tmp_path, runs)])
    assert statuses(result) == {"Smaller steps": HOW}
    assert "it was expected to be higher" in result["reasons"][0]["because"]


def test_a_folder_of_recorded_runs_is_enough(tmp_path):
    runs(tmp_path)
    assert statuses(conclude(plan(), [tmp_path])) == {"A": SUPPORTED, "B": RULED_OUT, "C": HINT}
