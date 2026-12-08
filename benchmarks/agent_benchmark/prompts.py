"""Instructions given to the agents. Both conditions share the objective, the deployment context,
the methodological expectations, the budget, and the answer format; they differ only in the tools.
"""

from __future__ import annotations

from typing import Any

METRIC_TEXT = {
    "roc_auc": "ROC AUC (higher is better)",
    "rmse": "RMSE (lower is better)",
}

SHARED = """\
You are a machine learning researcher. Work autonomously; nobody will answer questions.

## Task
{brief}

The data has {n_rows} rows; the target column is `{target}`. The primary metric is {metric_text}.

Objectives, in order of importance:
1. Build the model that will perform best in the deployment setting described above.
2. Estimate honestly how well it will perform there.
3. Explain what drives the target: which features matter, in what way (non-linear effects,
   interactions), which do not, and any problems with the data.

## How to work
- Work like a careful scientist. Keep the final confirmation of your chosen model separate from
  the data used to choose it, and do not tune anything on data you use for that confirmation.
- Check for leakage before trusting any score: columns that would not be available at prediction
  time or are derived from the outcome, identifier columns, and rows that belong to the same
  entity (if predictions are for new entities, validate on entities the model has not seen).
- State what you expect before each experiment, change one thing at a time, compare against
  simple baselines, and judge whether differences are larger than the noise between folds.
- Report only numbers produced by code you actually ran.
- Budget: at most {max_runs} model evaluations (one cross-validated fit of one configuration counts
  as one) and about {minutes} minutes in total. Use at most {threads} CPU threads. There is no
  internet access and no package installation; do not search the computer for other copies of
  the data.

{tools}

## Final answer
Finish with a final answer that follows the given JSON schema:
- `final_model`, `features_used`, `excluded_columns` (with reasons);
- `estimated_metric`: your best estimate of the primary metric for the deployed model on new data;
- `estimate_basis`: how you obtained that estimate;
- `mechanisms`: one entry per conclusion about the data, with `kind` one of main_effect,
  nonlinear, interaction, leakage, repeated_entities, no_effect, and the evidence for it
  (use `no_effect` for features you found to be irrelevant);
- `final_run_id`: {run_id_rule}
"""

BASELINE_TOOLS = """\
## Tools and files
Your working directory contains `data/train.csv`. Python is available as `python` with numpy,
pandas, scipy, scikit-learn, statsmodels, lightgbm, xgboost, optuna, and matplotlib.

Before your final answer, write `solution/train_predict.py`. It must train your final model from
scratch and be runnable as

    python solution/train_predict.py --train <labelled csv> --test <unlabelled csv> --out <csv>

where the test file has every column of `train.csv` except `{target}`. It must write a CSV with
one row per test row, in the same order, and a column `prediction`: {prediction_text}. It will be
run on new data to evaluate your model, so it must be deterministic and self-contained (no
network, no files other than its arguments). Keep your scripts and a short `notes.md` in the
working directory so that your work can be checked and resumed.
"""

HYPOTREK_TOOLS = """\
## Tools
Use the HypoTrek MCP tools for all analysis and experiments; you have no shell. The data file is
`{data_path}` (register it with `dataset_register`). Follow the HypoTrek research protocol: start
with `lab_overview`. Create your study with `max_runs={max_runs}`. Your final model is a HypoTrek
run: it will be refitted on all of the provided rows (with `model_export`) and evaluated on new
data, so do not export it yourself.
"""

PREDICTION_TEXT = {
    "binary": "the predicted probability that the target is 1",
    "regression": "the predicted value",
}


def build_prompt(meta: dict[str, Any], condition: str, data_path: str, settings: dict[str, Any]) -> str:
    if condition == "baseline":
        tools = BASELINE_TOOLS.format(target=meta["target"], prediction_text=PREDICTION_TEXT[meta["task"]])
        run_id_rule = "null."
    else:
        tools = HYPOTREK_TOOLS.format(data_path=data_path, max_runs=settings["max_runs"])
        run_id_rule = "the HypoTrek run id of your final model."
    return SHARED.format(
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
