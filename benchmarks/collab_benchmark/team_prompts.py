"""Instructions for the two-agent arms. Every task message starts with the single-agent prompt of
the v0.2.0 benchmark (same task, objectives, methodological guidance, budget and answer format),
with its tool paragraph replaced by the team's, and ends with the phase's instructions.

Both team arms follow the same adaptive structure (PROTOCOL.md, "Team protocol"): the lead
investigates alone; the critic gives an independent assessment and reviews the lead's planned
claims; a revision round happens only after an objection; the claims are tested and replicated;
the lead finalizes; the critic reviews the final model; one more round only after an objection;
the lead answers. What differs is who does the mechanical steps. In arm B the agents do
everything by hand (the lead runs its confirmations, the critic replicates them); in arm D
HypoTrek's coordinator runs the registered confirmations and the replication checks in software
and gives the critic a software risk dossier.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent_benchmark"))

from prompts import METRIC_TEXT, PREDICTION_TEXT, SHARED

# Benchmark phase names (the HypoTrek coordinator calls review/finalize/freeze_review/... by its
# own names; run_team maps them).
PHASES = [
    "investigate",
    "critique",
    "revise",
    "re_review",
    "finalize",
    "final_review",
    "refinalize",
    "refreeze_review",
    "report",
]
LEAD_PHASES = {"investigate", "revise", "finalize", "refinalize", "report"}
# The team's 30 model evaluations, by role (as for one agent in arms A and C).
ROLE_RUNS = {"lead_investigate": 20, "critic_checks": 4, "confirmations": 3, "replications": 3}
PHASE_RUNS = {
    "investigate": ROLE_RUNS["lead_investigate"],
    "critique": ROLE_RUNS["critic_checks"],
    "finalize": ROLE_RUNS["confirmations"],
    "final_review": ROLE_RUNS["replications"],
}
PHASE_MINUTES = {
    "investigate": 25,
    "critique": 10,
    "revise": 6,
    "re_review": 5,
    "finalize": 12,
    "final_review": 10,
    "refinalize": 6,
    "refreeze_review": 5,
    "report": 6,
}

TEAM = """\
## Team
You are `{name}`, one of two agents working on this task as a team; the other agent is `{other}`.
{role} A software coordinator gives each of you one task at a time; you cannot message each other
directly, and the other agent is brought in only when its work is needed. The budget above is for
the whole team: {per_role}.
"""

LEAD = (
    "You are the lead: the primary researcher. You investigate, decide what to claim, and deliver "
    "the final model and the final answer."
)
CRITIC = (
    "You are the critic: an independent methodologist. You do not redo the lead's investigation; you "
    "look for what could make the team's conclusions wrong, and say so with specific, checkable "
    "reasons. Approving is the right answer when the work is sound."
)

# ----------------------------------------------------------------------------------------- arm B
BASELINE_TOOLS = """\
## Tools and files
The team shares one working directory, which contains `data/train.csv`. Python is available as
`python` with numpy, pandas, scipy, scikit-learn, statsmodels, lightgbm, xgboost, optuna, and
matplotlib. Keep your own scripts in `{name}/`. The team coordinates through files: `notes/` (one
file per agent, `notes/<agent>.md`) and `reviews/`. Read the other agent's notes and scripts; do
not edit their files.

The final model is delivered by the lead as `solution/train_predict.py`. It must train the final
model from scratch and be runnable as

    python solution/train_predict.py --train <labelled csv> --test <unlabelled csv> --out <csv>

where the test file has every column of `train.csv` except `{target}`. It must write a CSV with one
row per test row, in the same order, and a column `prediction`: {prediction_text}. It will be run
on new data to evaluate the model, so it must be deterministic and self-contained.
"""

BASELINE_PHASES = {
    "investigate": """\
## This task: investigate ({minutes} minutes, at most {runs} model evaluations)
Investigate the data, decide how the model must be validated for its intended use, establish
baselines and explore. Stop exploring when further runs are unlikely to change your conclusions.
Then write `notes/{name}.md`: what you did, the results with their numbers, and at most three
specific, falsifiable claims you propose to confirm, each with the exact experiment that would test
it (configuration, validation, comparison) and the result you expect. Do not run those
confirmation experiments yet. Answer with a JSON summary.""",
    "critique": """\
## This task: critique ({minutes} minutes, at most {runs} model evaluations)
Work in this order.
1. Before reading the lead's notes, look at the data and the task description yourself and write
   `reviews/{name}-assessment.md`: how the data could mislead (leakage, repeated entities, time
   order, selection), which validation the intended use requires, which claims would need the
   strongest evidence. You may run at most {runs} model evaluations to test a specific suspicion.
2. Read `notes/{other}.md` and the scripts in `{other}/`. Write `reviews/{name}-on-{other}.md`: for
   each proposed claim, `APPROVE` or `OBJECT` with specific, checkable reasons (the comparison is
   confounded, the validation does not match the intended use, a leakage risk, the claim goes
   beyond what the test can show). Do not object to matters of taste: an objection costs the team
   a revision round.
3. If the claims miss one that your assessment shows matters, you may add ONE claim of your own,
   with its exact experiment, in a section headed `## Alternative claim` in `notes/{name}.md`.
   Leave the section out if you have none. Use the words APPROVE and OBJECT only as verdicts.
Answer with a JSON summary.""",
    "revise": """\
## This task: revise ({minutes} minutes, no model evaluations)
Read `reviews/{other}-on-{name}.md` and `notes/{other}.md`. For each of your claims that drew an
objection, either drop it or replace it once with a revised claim (and its exact experiment) that
answers the objection, in a section headed `## Revised claims` in `notes/{name}.md` (leave it
out if nothing changed). If {other} proposed an
alternative claim, write `APPROVE` or `OBJECT` for it, with reasons, in `reviews/{name}-on-{other}.md`;
if you approve it, it is tested with yours. Do not run experiments. Answer with a JSON summary.""",
    "re_review": """\
## This task: re-review ({minutes} minutes, no model evaluations)
Add `APPROVE` or `OBJECT` for each revised claim in `notes/{other}.md`, with specific reasons, to
`reviews/{name}-on-{other}.md`. Answer with a JSON summary.""",
    "finalize": """\
## This task: confirm and finalize ({minutes} minutes, at most {runs} model evaluations)
1. Run the confirmation experiments for the approved claims (yours, and the critic's alternative
   claim if you approved it), exactly as proposed, and add the results and conclusions to
   `notes/{name}.md`. Do not change an approved experiment.
2. Choose the final model, taking the notes, the reviews and the confirmations into account, and
   write `solution/train_predict.py` as specified above (you may run it once on the training data
   to check that it works; that does not count as a model evaluation). Write `notes/final.md`: the
   final model, the features used and excluded (with reasons), your estimate of its performance on
   new data and how you obtained it. Do not select among models any more.
Answer with a JSON summary.""",
    "final_review": """\
## This task: replicate and review ({minutes} minutes, at most {runs} model evaluations)
1. Replicate the lead's confirmation experiments (`notes/{other}.md`): re-run each on a new
   cross-validation partition (a different split seed), together with the model it is compared
   with on the same partition, and write in `reviews/{name}-replication.md` whether each conclusion
   held. A deterministic model re-run on the same folds always gives the same scores, so that
   would not test anything.
2. Review `solution/train_predict.py` and `notes/final.md`. Write `reviews/final-review.md`:
   `APPROVE` or `OBJECT`, with specific reasons (bugs, leakage, a conclusion your replication did
   not reproduce, an estimate the evidence does not support, claims beyond the evidence).
Answer with a JSON summary.""",
    "refinalize": """\
## This task: answer the final review ({minutes} minutes, no model selection)
`reviews/final-review.md` objects to the final model or its notes. Fix what the objection shows to
be wrong in `solution/train_predict.py` and `notes/final.md`, or explain under "Response to the
final review" in `notes/final.md` why you keep it. This is the last round. Answer with a JSON
summary.""",
    "refreeze_review": """\
## This task: last review ({minutes} minutes, no model evaluations)
Read the lead's response in `notes/final.md` and any change to `solution/train_predict.py`. Add a
final `APPROVE` or `OBJECT`, with reasons, at the end of `reviews/final-review.md`. Answer with a
JSON summary.""",
    "report": """\
## This task: final answer ({minutes} minutes, no model evaluations)
Read `reviews/final-review.md` and `reviews/{other}-replication.md`. Fix only clear errors they
identify. Then give the team's final answer in the required JSON format (`final_run_id`: null).""",
}

# ----------------------------------------------------------------------------------------- arm D
HYPOTREK_TOOLS = """\
## Tools
Use the HypoTrek MCP tools for all analysis and experiments; you have no shell. The data file is
`{data_path}`. Both agents work in the same HypoTrek lab under their own registered identities;
everything you do is recorded under your name and visible to the other agent (`study_brief`,
`hypothesis_list`, `run_list`, `knowledge_search`). The team's study uses managed governance:
- a confirmatory hypothesis is registered with plan={{"candidate": {{...experiment_run arguments...}},
  "reference_run": "<a succeeded run id>"}}; the other agent must approve it (`review_submit`);
  then the coordinator runs the candidate exactly as registered and concludes it with the
  pre-registered test, in software;
- the coordinator then runs the checks that could contradict each verdict: the candidate and its
  reference on a fresh cross-validation partition, and another training seed when the model
  depends on the seed (`replication_status` shows the results);
- you never review your own work; reviews are approve or object, with specific reasons;
- a finding counts as confirmed only after the other agent has reviewed it and its hypothesis has
  been replicated;
- the final candidate is frozen (`candidate_freeze`) by the lead and approved by the other agent;
  the coordinator, not an agent, then evaluates it once on the sealed holdout.
Use `overlap_check` before launching a run or registering a hypothesis. The final model is a
HypoTrek run: it will be refitted on all of the provided rows and evaluated on new data, so do not
export it yourself.
"""

HYPOTREK_PHASES = {
    "investigate": """\
## This task: investigate ({minutes} minutes, at most {runs} model evaluations)
Register the data file with `dataset_register` (decide the target, identifier, group and time
columns from the task description), then create the team's study with `study_create`, the
primary metric {metric}, `max_runs={max_runs}` and `governance="managed"`. Investigate the data,
decide how the model must be validated for its intended use, establish baselines and explore.
Stop exploring when further runs are unlikely to change your conclusions. Then register at most
three confirmatory hypotheses (`hypothesis_propose` with kind="confirmatory" and a plan), each a
specific, falsifiable claim about a candidate you have not run yet. Do not run the candidates.
Answer with a JSON summary that includes the study id.""",
    "critique": """\
## This task: critique ({minutes} minutes, at most {runs} model evaluations)
Work in this order.
1. Before reading the lead's hypotheses, look at the data (`dataset_profile`), the task description
   and the software dossier below, and record your own assessment with `note_add`
   (kind="concern"): how the data could mislead (leakage, repeated entities, time order,
   selection), which validation the intended use requires, which claims would need the strongest
   evidence. You may launch at most {runs} exploratory runs (role="exploration") to test a specific
   suspicion.
2. Review every hypothesis by {other} waiting for your review (`study_brief` lists them) with
   `review_submit`: approve, or object with specific, checkable reasons (the comparison is
   confounded, the validation does not match the intended use, a leakage risk, the claim goes
   beyond what the test can show). Do not object to matters of taste: an objection costs the team
   a revision round.
3. If the hypotheses miss a claim that your assessment shows matters, you may register ONE
   confirmatory hypothesis of your own, with a plan; {other} reviews it.
Answer with a JSON summary.""",
    "revise": """\
## This task: revise ({minutes} minutes, no model evaluations)
Start with `study_brief`. For each of your confirmatory hypotheses that {other} objected to,
withdraw it (`hypothesis_withdraw`) and either register one revised confirmatory hypothesis that
answers the objection (`hypothesis_propose` with parent_id=<the old id> and a plan) or, if the
objection is right and cannot be answered, nothing. Review any hypothesis by {other} waiting for
your review with `review_submit`. Answer with a JSON summary.""",
    "re_review": """\
## This task: re-review ({minutes} minutes, no model evaluations)
Review every revised hypothesis by {other} waiting for your review with `review_submit`, approve or
object, with specific reasons. Answer with a JSON summary.""",
    "finalize": """\
## This task: finalize ({minutes} minutes, no new model selection)
The coordinator has run the approved confirmatory tests and the replication checks (`study_brief`,
`hypothesis_list`, `replication_status`). Record one finding per concluded hypothesis
(`finding_record`, citing its run and hypothesis) that states what the evidence shows, including
failed replications. Then choose the final model, taking the findings, the reviews and the
replications into account, and freeze it with `candidate_freeze` and a written justification.
Answer with a JSON summary.""",
    "final_review": """\
## This task: final review ({minutes} minutes, no model evaluations)
Review every finding by {other} and the final-candidate freeze (`study_brief` lists them) with
`review_submit`, approve or object, with specific reasons. Use the dossier below and
`replication_status`: object to a finding whose statement goes beyond its evidence or whose
replication failed, and to the freeze if a better-justified candidate exists or the chosen one
depends on a methodological flaw. Answer with a JSON summary.""",
    "refinalize": """\
## This task: answer the objection to the freeze ({minutes} minutes, no new model selection)
{other} objected to your final-candidate freeze (`study_brief` and the reviews show why). Either
freeze a different candidate with `candidate_freeze` and a justification that addresses the
objection, or freeze the same run again with a justification that answers each point. This is the
last round. Answer with a JSON summary.""",
    "refreeze_review": """\
## This task: last review ({minutes} minutes, no model evaluations)
Review the new final-candidate freeze by {other} with `review_submit`, approve or object, with
specific reasons. If you object again, the team has no holdout evaluation. Answer with a JSON
summary.""",
    "report": """\
## This task: final answer ({minutes} minutes, no model evaluations)
Start with `study_status`: if the freeze was approved, the coordinator has evaluated the frozen
candidate on the sealed holdout. Give the team's final answer in the required JSON format;
`final_run_id` is the frozen run.""",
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
        per_role = (
            f"{settings['max_runs']} model evaluations in total: the lead's investigation "
            f"{ROLE_RUNS['lead_investigate']}, the critic's checks {ROLE_RUNS['critic_checks']}, the "
            f"confirmations {ROLE_RUNS['confirmations']}, the critic's replications {ROLE_RUNS['replications']}"
        )
    else:
        tools = HYPOTREK_TOOLS.format(data_path=data_path)
        run_id_rule = "the HypoTrek run id of the team's final model."
        per_role = (
            f"{settings['max_runs']} model evaluations in total: the lead's investigation "
            f"{ROLE_RUNS['lead_investigate']}, the critic's checks {ROLE_RUNS['critic_checks']}, the "
            "confirmatory tests (run by the coordinator) the rest; the coordinator's replication "
            "checks have their own budget"
        )
    team = TEAM.format(name=name, other=other, role=LEAD if lead else CRITIC, per_role=per_role)
    text = SHARED.format(
        brief=meta["brief"],
        n_rows=meta["n_provided"],
        target=meta["target"],
        metric_text=METRIC_TEXT[meta["metric"]],
        max_runs=settings["max_runs"],
        minutes=settings["minutes"],
        threads=settings["threads"],
        tools=tools,
        run_id_rule=run_id_rule,
    )
    text = text.replace(
        f"and about {settings['minutes']} minutes in total",
        "and a time limit for each task (given in the task)",
    )
    # The final-answer section of the single-agent prompt applies to the lead's last task only.
    return (
        text.replace(
            "## Final answer\nFinish with", "## Final answer\nIn the last task, the lead finishes with"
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
