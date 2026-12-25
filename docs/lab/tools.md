# Tool reference

Generated from the server's MCP tool definitions by `scripts/generate_tool_docs.py`.
Every tool returns JSON. Errors an agent can fix are returned as tool errors with a message that
says what to do next.

## Orientation

### `lab_overview`

Start here. Lists datasets, studies (with best run and budget use), and active runs.

Call this at the start of every session to resume previous work: everything a past session
(or another agent) did is in the lab.

### `models_catalog`

List built-in model families, their key parameters, and preprocessing options.

For anything not in the catalog (custom estimators, feature pipelines, or any scikit-learn
compatible model installed in the lab's Python environment), use code mode in experiment_run.

| parameter | type | required | description |
|---|---|---|---|
| `task` | `binary` \| `multiclass` \| `regression` |  | Filter by task |

## Data

### `dataset_register`

Register a dataset: seal a holdout split, freeze CV folds, and scan for leakage.

The holdout is encrypted and only usable through holdout_evaluate. Every experiment on this
dataset is scored on the same frozen folds, which makes run comparisons paired and fair.
Datasets are immutable; register a new name for a different split or cleaning.

| parameter | type | required | description |
|---|---|---|---|
| `name` | string | yes | Unique short name, e.g. 'churn' |
| `source` | string | yes | Absolute path to .csv/.tsv/.parquet, or 'sklearn:<name>' (breast_cancer, iris, wine, diabetes, digits, california_housing), 'openml:<id>', or 'synthetic:<churn\|friedman>' |
| `target` | string |  | Target column (required for files) |
| `task` | `binary` \| `multiclass` \| `regression` |  | Inferred if omitted |
| `holdout_fraction` | number |  | Fraction sealed as confirmatory holdout (default `0.2`) |
| `folds` | int |  | CV folds on the development split (default `5`) |
| `repeats` | int |  | CV repeats (ignored for group/time splits) (default `2`) |
| `group_column` | string |  | Keep rows of one entity together in splits |
| `time_column` | string |  | Split by time: hold out the latest rows |
| `id_columns` | list[string] |  | Identifier columns to exclude |
| `drop_columns` | list[string] |  | Columns to remove entirely |
| `seed` | int |  | (default `42`) |
| `description` | string |  |  |

### `dataset_list`

List registered datasets with task, size, CV protocol, and warning count.

### `dataset_profile`

Profile the development split: column types, missingness, target balance, per-feature
univariate signal, leakage warnings. Pass columns=[...] to see how the target varies across
a column's values, which is how you find non-linear effects and interactions worth testing.

| parameter | type | required | description |
|---|---|---|---|
| `dataset` | string | yes | Dataset id or name |
| `columns` | list[string] |  | Up to 10 columns for a detailed target breakdown (binned rates or means) |

## Studies

### `study_create`

Open a study: a research question on one dataset with a pre-declared primary metric and a
compute budget (defaults: 200 runs, 7200 s compute, 900 s per run, 2 holdout evaluations).

| parameter | type | required | description |
|---|---|---|---|
| `title` | string | yes |  |
| `objective` | string | yes | The research question in plain language |
| `dataset` | string | yes | Dataset id or name |
| `metric` | string |  | Primary metric, fixed for the study. Default: roc_auc (binary), log_loss (multiclass), rmse (regression). Others: accuracy, balanced_accuracy, f1_macro, brier, mae, r2 |
| `max_runs` | int |  |  |
| `max_compute_seconds` | int |  |  |
| `run_timeout_seconds` | int |  |  |
| `max_holdout_evaluations` | int |  |  |
| `max_replication_runs` | int |  | Separate limit for replication runs, so they do not use max_runs. Default: none for open studies, 20 for managed ones |
| `governance` | `open` \| `managed` |  | open (default): single-agent rules. managed: registered agent identities, independent review of confirmatory hypotheses, findings and the final-candidate freeze, and replication before a finding counts as confirmed |

### `study_status`

Full state of a study: budget, leaderboard, hypotheses and verdicts, findings, recent notes,
holdout use, and hints about what is missing (e.g. no baseline yet).

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |

## Hypotheses

### `hypothesis_propose`

Pre-register a hypothesis BEFORE running the experiments that test it. The prediction is
stored with a timestamp; conclusions drawn from runs launched earlier are flagged as post-hoc.
Warns about similar hypotheses tested before, including refuted ones.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `statement` | string | yes | Specific, falsifiable claim, e.g. 'Adding an interaction between contract type and support calls improves ROC AUC' |
| `rationale` | string | yes | Evidence or reasoning that motivates it |
| `expect` | `improvement` \| `degradation` \| `no_improvement` |  | Predicted direction of the candidate vs its reference run (default `improvement`) |
| `min_effect` | number |  | Smallest effect that matters, in metric units (default `0.0`) |
| `metric` | string |  | Defaults to the study's primary metric |
| `parent_id` | string |  | Hypothesis this one refines |
| `kind` | `exploratory` \| `confirmatory` |  | confirmatory: binds the exact candidate and reference now (plan is required); only that candidate can test it, and in managed studies only after independent approval (default `exploratory`) |
| `plan` | object |  | For confirmatory hypotheses: {'candidate': {experiment_run arguments such as model, params, preprocessing, features, seed}, 'reference_run': '<succeeded run id>'} |
| `idempotency_key` | string |  | Optional client-chosen key; a retried call with the same key returns the original result |

### `hypothesis_list`

List a study's hypotheses with predictions, linked runs, and verdicts.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `status` | `proposed` \| `testing` \| `supported` \| `refuted` \| `inconclusive` \| `withdrawn` |  |  |

### `hypothesis_conclude`

Conclude a hypothesis from evidence. HypoTrek runs a corrected paired t-test over the
identical CV folds of both runs and derives the verdict from the confidence interval versus
the pre-registered min_effect. A concluded hypothesis is final; refine it with a new one.

| parameter | type | required | description |
|---|---|---|---|
| `hypothesis_id` | string | yes |  |
| `candidate_run` | string | yes | Run that embodies the hypothesis |
| `reference_run` | string | yes | Run it is compared against (e.g. best baseline) |
| `reasoning` | string | yes | Your interpretation of the evidence |
| `verdict` | `supported` \| `refuted` \| `inconclusive` |  | Omit to accept the statistical verdict |
| `override_reason` | string |  | Required if verdict differs from statistics |

### `hypothesis_withdraw`

Close an open hypothesis without a verdict, for example when its experiment could not be
run. Refused once a run under the hypothesis has succeeded (conclude it instead). Withdrawals
are recorded and shown in the report.

| parameter | type | required | description |
|---|---|---|---|
| `hypothesis_id` | string | yes |  |
| `reason` | string | yes | Why it is withdrawn, e.g. the experiment cannot run |

## Experiments

### `experiment_run`

Launch an experiment asynchronously and return its run_id immediately.

The model is fitted on every frozen training fold inside an isolated subprocess that never
sees validation labels; HypoTrek computes all metrics itself. Identical specs are detected
and the existing run is returned instead of spending budget. Poll with run_status.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `name` | string | yes | Short descriptive name |
| `model` | string |  | Catalog model name (see models_catalog) |
| `params` | object |  | Estimator parameters |
| `preprocessing` | object |  | Catalog models only: numeric_impute, scale, categorical, missing_indicators, polynomial_degree, min_category_frequency |
| `code` | string |  | Code mode: Python source defining build_model(params, schema) -> estimator |
| `code_path` | string |  | Code mode: absolute path to such a file |
| `include_features` | list[string] |  | Use only these columns |
| `exclude_features` | list[string] |  | Drop these columns |
| `derived_features` | object |  | New numeric columns from row-wise expressions over numeric columns, e.g. {'charge_per_month': 'total_charges / (tenure_months + 1)'}. Functions: log, log1p, exp, sqrt, abs |
| `hypothesis_id` | string |  | Hypothesis this run tests |
| `role` | `baseline` \| `candidate` \| `ablation` \| `exploration` |  | (default `exploration`) |
| `seed` | int |  | (default `0`) |
| `compute_importance` | bool |  | Permutation importance on split 0 (default `True`) |
| `allow_duplicate` | bool |  | (default `False`) |
| `timeout_seconds` | int |  | Per-run timeout (capped by budget) |
| `idempotency_key` | string |  | Optional client-chosen key; a retried call with the same key returns the original result |

### `run_status`

Status, metrics (mean ± std over folds), per-fold scores, permutation importance, and errors
for a run. Use wait_seconds to wait for completion instead of polling rapidly.

| parameter | type | required | description |
|---|---|---|---|
| `run_id` | string | yes | A run id (run_...) or holdout evaluation id (he_...) |
| `wait_seconds` | number |  | Block up to this long (max 55) for completion (default `0`) |

### `run_list`

List runs of a study, newest first, with their primary metric.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `status` | `queued` \| `running` \| `succeeded` \| `failed` \| `timeout` \| `cancelled` |  |  |
| `hypothesis_id` | string |  |  |
| `limit` | int |  | (default `50`) |

### `run_cancel`

Stop a queued or running experiment.

| parameter | type | required | description |
|---|---|---|---|
| `run_id` | string | yes |  |

### `run_reproduce`

Re-execute a run's exact spec. With the same seed run_status on the replica reports whether
the fold scores were reproduced exactly; with another seed it is a robustness replication; with
resample_seed it is evaluated on new folds. A replication by another agent than the original's
counts as independent.

| parameter | type | required | description |
|---|---|---|---|
| `run_id` | string | yes |  |
| `seed` | int |  | Omit for an exact rerun; give another seed to test robustness to the seed |
| `idempotency_key` | string |  | Optional client-chosen key; a retried call with the same key returns the original result |
| `resample_seed` | int |  | Evaluate on a fresh cross-validation partition drawn with this seed. A deterministic model re-run on the same folds always reproduces its scores; re-run the reference with the same resample_seed to compare them |

## Analysis

### `runs_compare`

Paired comparison of two runs over identical folds (Nadeau-Bengio corrected t-test):
mean improvement, 95% CI, p-value, folds won. Use this rather than eyeballing means.

| parameter | type | required | description |
|---|---|---|---|
| `candidate_run` | string | yes |  |
| `reference_run` | string | yes |  |
| `metric` | string |  | Defaults to the study's primary metric |

### `run_diagnose`

Investigate where and why a model fails, using its out-of-fold predictions on the
development split. Use the results to form the next hypothesis.

| parameter | type | required | description |
|---|---|---|---|
| `run_id` | string | yes |  |
| `analysis` | `errors` \| `slices` \| `calibration` \| `importance` \| `uncertainty` \| `folds` |  | errors: confusion/largest errors; slices: metric by feature bins; calibration: reliability and ECE; importance: permutation importance; uncertainty: confidence vs accuracy and instability across CV repeats; folds: per-fold variance (default `errors`) |
| `columns` | list[string] |  | Columns for slice analysis |

## Confirmation

### `study_audit`

Check whether a study's conclusions are proportional to its evidence before reporting:
supported hypotheses that lose significance after Holm correction, overridden or post-hoc
verdicts, findings more confident than their evidence, use of leaky columns, repeated or
exposed holdout use, unaddressed repeated-entity structure, and flagged experiment code.
Also estimates how optimistic the best CV score is after picking it among many runs
(bootstrap bias-corrected CV). Takes a few seconds on large studies.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |

### `holdout_evaluate`

Confirmatory evaluation on the sealed holdout. Refits the run's exact spec on the whole
development split and scores it on the holdout. Strictly budgeted (default 2), and the
budget is shared by every study on the same data: use it once at the end, not to choose
between models.

| parameter | type | required | description |
|---|---|---|---|
| `run_id` | string | yes |  |
| `justification` | string | yes | Why this run is the final candidate (pre-registers the choice) |
| `idempotency_key` | string |  | Optional client-chosen key; a retried call with the same key returns the original result |

## Final models

### `model_export`

Turn a run into a deployable model: fit its exact spec once on all registered rows
(development split, plus the holdout unless include_holdout=false) and save it in the lab.
Fitting is asynchronous; poll with run_status(model_id). Then use model_predict.

| parameter | type | required | description |
|---|---|---|---|
| `run_id` | string | yes | The run whose exact spec becomes the final model |
| `include_holdout` | bool |  | Also train on the holdout rows (usual after confirmation) (default `True`) |

### `model_predict`

Predict new rows with an exported model. The input needs the model's feature columns
(extra columns are ignored, the target is not needed). The output has the identifier columns
found in the input, `prediction`, and `proba_<class>` columns for classification.

| parameter | type | required | description |
|---|---|---|---|
| `model_id` | string | yes |  |
| `input_path` | string | yes | Absolute path to a CSV or Parquet file of new rows |
| `output_path` | string |  | Absolute path for a CSV of predictions; omit for a preview |

### `model_list`

List exported models with the run each one comes from.

## Memory

### `finding_record`

Record a finding backed by evidence (succeeded runs and/or concluded hypotheses). Findings
persist across sessions and agents and are searchable with knowledge_search. In managed
studies a finding stays provisional until another agent reviews it (and, if required, its
hypotheses are independently replicated).

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `statement` | string | yes | A conclusion worth remembering in future sessions |
| `evidence_runs` | list[string] |  |  |
| `evidence_hypotheses` | list[string] |  |  |
| `confidence` | `low` \| `medium` \| `high` |  | (default `medium`) |
| `tags` | list[string] |  |  |
| `idempotency_key` | string |  | Optional client-chosen key; a retried call with the same key returns the original result |

### `note_add`

Add to the study's research journal: observations, ideas to try, open questions,
decisions and their reasons. Leave todos so the next session can pick up where you stopped.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `text` | string | yes |  |
| `kind` | `observation` \| `idea` \| `question` \| `decision` \| `todo` |  | (default `observation`) |

### `knowledge_search`

Search everything the lab has learned: hypotheses (with verdicts), findings, notes, and runs
(including failed approaches) across all studies. Check before proposing something new.

| parameter | type | required | description |
|---|---|---|---|
| `query` | string | yes |  |
| `study_id` | string |  | Limit to one study; default searches all |
| `limit` | int |  | (default `10`) |

## Collaboration

### `study_brief`

A compact summary of a study for an agent joining or resuming it: best runs, open and
concluded hypotheses, findings and their review state, the final candidate, the task board,
and what is waiting for you (reviews you can give, tasks assigned to you).

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `since` | string |  | ISO time; only changes after it |

### `overlap_check`

Check whether an experiment or hypothesis repeats work already in the study (by any agent).
Reports an identical experiment, similar runs and similar hypotheses. Overlap is a signal to
consider, not a refusal; an exact duplicate run is deduplicated anyway.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `statement` | string |  | A hypothesis you are about to register |
| `experiment` | object |  | experiment_run arguments you are about to launch |

### `review_submit`

Review another agent's confirmatory hypothesis, finding, final-candidate freeze or run.
Approving a confirmatory hypothesis lets its candidate run; approving a freeze lets the
coordinator evaluate it on the holdout. You cannot review your own work.

| parameter | type | required | description |
|---|---|---|---|
| `target_type` | `hypothesis` \| `finding` \| `freeze` \| `run` | yes |  |
| `target_id` | string | yes |  |
| `decision` | `approve` \| `object` | yes |  |
| `comments` | string | yes | Specific reasons; what you checked |
| `concerns` | list[string] |  | Methodological problems, one per item |

### `candidate_freeze`

Freeze the study's final candidate before any holdout evaluation (needs the coordinate
capability). A frozen candidate is not replaced; in managed studies another agent must
approve the freeze before the holdout can be used.

| parameter | type | required | description |
|---|---|---|---|
| `run_id` | string | yes |  |
| `justification` | string | yes | Why this run is the final candidate |

### `replication_status`

Whether a concluded hypothesis held up when other agents re-ran its candidate: each
replication attempt with its verdict, and whether any independent one agrees.

| parameter | type | required | description |
|---|---|---|---|
| `hypothesis_id` | string | yes |  |

### `task_list`

The study's task board: research tasks the coordinator delegated, to whom, and their state.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |
| `status` | `open` \| `assigned` \| `working` \| `completed` \| `failed` \| `cancelled` |  |  |

### `agents_list`

The registered agent identities and their capabilities, and who you are.

## Training runs outside the lab

### `training_preflight`

Call this before any training run that takes more than a few minutes. It says which causes
of failure could not be told apart afterwards, and the exact lines to add to the script, so
that a poor result does not have to be repeated to be understood. Works on PyTorch scripts
outside the lab: add `from hypotrek.recorder import Recorder`, `rec = Recorder(folder,
goal=...)`, `rec.watch(model, optimizer)`, `rec.log(step, train_loss=...)`, `rec.finish()`.

| parameter | type | required | description |
|---|---|---|---|
| `run_path` | string |  | Folder of a short trial run made with hypotrek.recorder |
| `recorded` | list[string] |  | Instead of a trial run: the signals the script records. An empty list returns all |

### `training_explain`

Call this after a training run, before proposing the next one. Returns the most likely
cause with its evidence, what is still possible, what could not be checked, and the cheapest
next test. Saves the same as verdict.md in the run's folder. Report "open" and "unknown" as
they are: do not name a cause that the evidence does not support.

| parameter | type | required | description |
|---|---|---|---|
| `run_path` | string | yes | Folder of a finished run made with hypotrek.recorder |

### `training_compare`

Find the recorded signals that separate weak runs from good ones, and since when. Use it
when seeds or settings that should behave alike do not. The result is a list of leads to
test, with the number that would separate by luck.

| parameter | type | required | description |
|---|---|---|---|
| `weak` | list[string] | yes | Folders of the runs that did poorly |
| `good` | list[string] | yes | Folders of comparable runs that did well |

## Reporting and integrity

### `study_report`

Generate a Markdown report from the ledger (every number comes from signed records) and
save it in the lab's reports folder.

| parameter | type | required | description |
|---|---|---|---|
| `study_id` | string | yes |  |

### `ledger_verify`

Verify the signed, hash-chained ledger, all result signatures, and dataset/split hashes.

## Prompt and resource

- Prompt `research_session(objective, data)`: the full research protocol with your objective.
- Resource `hypotrek://protocol`: the research protocol as Markdown.
