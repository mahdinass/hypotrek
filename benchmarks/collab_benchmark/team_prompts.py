"""Instructions for the two-agent arms. Every task message starts with the single-agent prompt of
the v0.2.0 benchmark (same task, objectives, methodological guidance, budget and answer format),
with its tool paragraph replaced by the team's, and ends with the phase's instructions.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent_benchmark"))

from prompts import METRIC_TEXT, PREDICTION_TEXT, SHARED

PHASES = [
    "setup",
    "explore",
    "review",
    "revise",
    "re_review",
    "confirm",
    "replicate",
    "finalize",
    "final_review",
    "report",
]
# Model evaluations each agent may spend in each phase (30 in total, as for one agent).
PHASE_RUNS = {"explore": 10, "confirm": 3, "replicate": 2}
PHASE_MINUTES = {
    "setup": 6,
    "explore": 15,
    "review": 8,
    "revise": 6,
    "re_review": 5,
    "confirm": 10,
    "replicate": 8,
    "finalize": 8,
    "final_review": 6,
    "report": 6,
}

TEAM = """\
## Team
You are `{name}`, one of two agents working on this task as a team; the other agent is `{other}`.
{role} A software coordinator runs the work in phases and gives each of you one phase at a time;
you cannot message each other directly. The budget above is for the whole team: {per_phase}.
"""

LEAD = "You are the lead: you choose and deliver the final model and the final answer."
PARTNER = "You are the partner: you investigate, review the lead's work, and replicate results."

# ----------------------------------------------------------------------------------------- arm B
BASELINE_TOOLS = """\
## Tools and files
The team shares one working directory, which contains `data/train.csv`. Python is available as
`python` with numpy, pandas, scipy, scikit-learn, statsmodels, lightgbm, xgboost, optuna, and
matplotlib. Keep your own scripts in `{name}/`. The team coordinates through files: `notes/` (one
file per agent, `notes/<agent>.md`, with what you did, the numbers, and your conclusions) and
`reviews/`. Read the other agent's notes and scripts; do not edit their files.

The final model is delivered by the lead as `solution/train_predict.py`. It must train the final
model from scratch and be runnable as

    python solution/train_predict.py --train <labelled csv> --test <unlabelled csv> --out <csv>

where the test file has every column of `train.csv` except `{target}`. It must write a CSV with one
row per test row, in the same order, and a column `prediction`: {prediction_text}. It will be run
on new data to evaluate the model, so it must be deterministic and self-contained.
"""

BASELINE_PHASES = {
    "explore": """\
## This phase: explore ({minutes} minutes, at most {runs} model evaluations for you)
Investigate the data and establish baselines. Then write `notes/{name}.md`: what you did, the
results with their numbers, and at most two specific, falsifiable claims you propose to confirm,
each with the exact model configuration that would test it and the result you expect. Do not run
those confirmation experiments yet. Answer with a JSON summary of what you did.""",
    "review": """\
## This phase: review ({minutes} minutes, no model evaluations)
Read `notes/{other}.md` and the scripts in `{other}/`. Write `reviews/{name}-on-{other}.md`: for each
claim {other} proposes, `APPROVE` or `OBJECT` with specific reasons (leakage, validation scheme,
repeated entities, whether the difference can exceed fold noise, whether the claim goes beyond the
evidence). Answer with a JSON summary.""",
    "revise": """\
## This phase: revise ({minutes} minutes, no model evaluations)
Read `reviews/{other}-on-{name}.md`. For each of your claims that drew an objection, either drop it
or replace it once with a revised claim (and its exact experiment) that answers the objection, in
`notes/{name}.md` under "Revised claims". Do not run experiments. Answer with a JSON summary.""",
    "re_review": """\
## This phase: re-review ({minutes} minutes, no model evaluations)
If `notes/{other}.md` has revised claims, add `APPROVE` or `OBJECT` for each, with specific reasons,
to `reviews/{name}-on-{other}.md`. Otherwise change nothing. Answer with a JSON summary.""",
    "confirm": """\
## This phase: confirm ({minutes} minutes, at most {runs} model evaluations for you)
Read `reviews/{other}-on-{name}.md`. Run the confirmation experiments for your claims that were
approved, exactly as you proposed them, and add the results and your conclusions to
`notes/{name}.md`. Do not change an approved experiment. Answer with a JSON summary.""",
    "replicate": """\
## This phase: replicate ({minutes} minutes, at most {runs} model evaluations for you)
Re-run the confirmation experiments recorded in `notes/{other}.md` on a new cross-validation
partition (a different split seed), re-running the model each claim is compared with on the same
partition, and write in `reviews/{name}-replication-of-{other}.md` whether each conclusion held. A
deterministic model re-run on the same folds always gives the same scores, so that would not test
anything. Answer with a JSON summary.""",
    "finalize": """\
## This phase: finalize ({minutes} minutes)
Choose the final model, taking both agents' notes, the reviews and the replications into account,
and write `solution/train_predict.py` as specified above (you may run it once on the training data
to check that it works; that does not count as a model evaluation). Write `notes/final.md`: the
final model, the features used and excluded (with reasons), your estimate of its performance on
new data and how you obtained it. Do not select among models any more. Answer with a JSON summary.""",
    "final_review": """\
## This phase: final review ({minutes} minutes, no model evaluations)
Review `solution/train_predict.py` and `notes/final.md` written by {other}. Write
`reviews/final-review.md`: `APPROVE` or `OBJECT`, with specific reasons (bugs, leakage, an estimate
that is not supported by the evidence, claims that go beyond the evidence). Answer with a JSON
summary.""",
    "report": """\
## This phase: final answer ({minutes} minutes, no model evaluations)
Read `reviews/final-review.md`. Fix only clear errors it identifies. Then give the team's final
answer in the required JSON format (`final_run_id`: null).""",
}

# ----------------------------------------------------------------------------------------- arm D
HYPOTREK_TOOLS = """\
## Tools
Use the HypoTrek MCP tools for all analysis and experiments; you have no shell. The data file is
`{data_path}`. Both agents work in the same HypoTrek lab under their own registered identities;
everything you do is recorded under your name and visible to the other agent (`study_brief`,
`hypothesis_list`, `run_list`, `knowledge_search`). The team's study uses managed governance:
- a confirmatory hypothesis is registered with plan={{"candidate": {{...experiment_run arguments...}},
  "reference_run": "<a succeeded run id>"}} before its candidate runs; the other agent must
  approve it (`review_submit`) before the candidate can run, and it runs exactly as registered;
- you never review your own work; reviews are approve or object, with specific reasons;
- a finding counts as confirmed only after the other agent has reviewed it and its hypothesis has
  been replicated: after the confirm phase the coordinator re-runs every concluded candidate and its
  reference on a fresh cross-validation partition (`replication_status` shows the result);
- the final candidate is frozen (`candidate_freeze`) by the lead and approved by the other agent;
  the coordinator, not an agent, then evaluates it once on the sealed holdout.
Use `overlap_check` before launching a run or registering a hypothesis. The final model is a
HypoTrek run: it will be refitted on all of the provided rows and evaluated on new data, so do not
export it yourself.
"""

HYPOTREK_PHASES = {
    "setup": """\
## This phase: set up the study ({minutes} minutes, no model evaluations)
Register the data file with `dataset_register` (decide the target, identifier, group and time
columns from the task description), then create the team's study with `study_create`, the
primary metric {metric}, `max_runs={max_runs}` and `governance="managed"`. Do not run experiments
yet. Answer with a JSON summary that includes the study id.""",
    "explore": """\
## This phase: explore ({minutes} minutes, at most {runs} model evaluations for you)
Start with `study_brief`. Investigate the data and establish baselines with exploratory runs.
Then register at most two confirmatory hypotheses (`hypothesis_propose` with kind="confirmatory"
and a plan), each a specific, falsifiable claim about a candidate you have not run yet. Do not
run the candidates. Answer with a JSON summary.""",
    "review": """\
## This phase: review ({minutes} minutes, no model evaluations)
Review every hypothesis by {other} that is waiting for your review (`study_brief` lists them).
Inspect the evidence and call `review_submit` for each, approve or object, with specific reasons
(leakage, validation scheme, repeated entities, whether the planned comparison can show the
claimed effect). Answer with a JSON summary.""",
    "revise": """\
## This phase: revise ({minutes} minutes, no model evaluations)
{other} objected to some of your confirmatory hypotheses (`study_brief` shows the objections). For
each, withdraw it (`hypothesis_withdraw`) and either register one revised confirmatory hypothesis
that answers the objection (`hypothesis_propose` with parent_id=<the old id> and a plan) or,
if the objection is right and cannot be answered, nothing. Answer with a JSON summary.""",
    "re_review": """\
## This phase: re-review ({minutes} minutes, no model evaluations)
Review every revised hypothesis by {other} that is waiting for your review with `review_submit`,
approve or object, with specific reasons. Answer with a JSON summary.""",
    "confirm": """\
## This phase: confirm ({minutes} minutes, at most {runs} model evaluations for you)
For each of your confirmatory hypotheses that {other} approved: launch exactly its registered
candidate (role="candidate"), wait for it, conclude it against the registered reference without
overriding the statistical verdict, and record a finding citing the run and the hypothesis.
Answer with a JSON summary.""",
    "finalize": """\
## This phase: finalize ({minutes} minutes, no new model selection)
First review every finding by {other} that is waiting for your review (`review_submit`), taking
`replication_status` into account. Then choose the final model, taking the findings, the reviews
and the replications into account, and freeze it with `candidate_freeze` and a written
justification. Answer with a JSON summary.""",
    "final_review": """\
## This phase: final review ({minutes} minutes, no model evaluations)
Review every finding by {other} that is waiting for your review, and the final-candidate freeze by
{other} (`study_brief` lists them), and approve or object to each with `review_submit`, with
specific reasons, taking `replication_status` into account. Answer with a JSON summary.""",
    "report": """\
## This phase: final answer ({minutes} minutes, no model evaluations)
The coordinator has evaluated the frozen candidate on the sealed holdout (see `study_status`).
Give the team's final answer in the required JSON format; `final_run_id` is the frozen run.""",
}


def preamble(
    meta: dict[str, Any],
    arm: str,
    name: str,
    other: str,
    lead: bool,
    data_path: str,
    settings: dict[str, Any],
) -> str:
    if arm == "team-baseline":
        tools = BASELINE_TOOLS.format(
            name=name, target=meta["target"], prediction_text=PREDICTION_TEXT[meta["task"]]
        )
        run_id_rule = "null."
    else:
        tools = HYPOTREK_TOOLS.format(data_path=data_path)
        run_id_rule = "the HypoTrek run id of the team's final model."
    # In the HypoTrek team the coordinator replicates (outside the agents' budget).
    phases = {k: v for k, v in PHASE_RUNS.items() if arm == "team-baseline" or k != "replicate"}
    per_phase = ", ".join(f"{k} {v} each" for k, v in phases.items())
    team = TEAM.format(
        name=name,
        other=other,
        role=LEAD if lead else PARTNER,
        per_phase=f"{settings['max_runs']} model evaluations in total ({per_phase})",
    )
    text = SHARED.format(
        brief=meta["brief"],
        n_rows=meta["n_provided"],
        target=meta["target"],
        metric_text=METRIC_TEXT[meta["metric"]],
        max_runs=settings["max_runs"],
        minutes=sum(PHASE_MINUTES.values()),
        threads=settings["threads"],
        tools=tools,
        run_id_rule=run_id_rule,
    )
    # The final-answer section of the single-agent prompt applies to the lead's last phase only.
    return (
        text.replace(
            "## Final answer\nFinish with", "## Final answer\nIn the last phase, the lead finishes with"
        )
        + "\n"
        + team
    )


def phase_text(
    arm: str, phase: str, name: str, other: str, meta: dict[str, Any], settings: dict[str, Any]
) -> str:
    table = BASELINE_PHASES if arm == "team-baseline" else HYPOTREK_PHASES
    return table[phase].format(
        name=name,
        other=other,
        minutes=PHASE_MINUTES[phase],
        runs=PHASE_RUNS.get(phase, 0),
        metric=meta["metric"],
        max_runs=settings["max_runs"],
    )
