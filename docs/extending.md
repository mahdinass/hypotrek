# Extending HypoTrek

HypoTrek is meant to grow beyond its first datasets, models, and analyses. Most extensions touch one
module and need no change to the MCP layer, because tools pass names and options through to the `Lab`.

## Use any model today: code mode

Before changing HypoTrek, check whether code mode is enough. Any Python file that defines
`build_model(params, schema)` and returns an unfitted scikit-learn compatible estimator works:

```python
def build_model(params, schema):
    # schema: task, classes, n_classes, target, numeric, categorical, features, seed
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(learning_rate=params.get("lr", 0.1), random_state=schema["seed"])
```

Classification estimators should implement `predict_proba`. Code runs in the same Python environment
as HypoTrek, so any library installed there can be used. For PyTorch, wrap a network in
`hypotrek.torch_models.TorchClassifier` or `TorchRegressor` (`pip install 'hypotrek[torch]'`); they
use a GPU when one is available, and models fitted on a GPU still predict on machines without one.
The code is stored content-addressed in the lab, so every run records exactly which
code produced it.

## Add a model to the catalog

Add a `ModelInfo` entry to `CATALOG` in `src/hypotrek/models.py`:

```python
ModelInfo(
    "catboost", ALL, "catboost:CatBoostClassifier", "catboost:CatBoostRegressor",
    "CatBoost (optional extra).", {"depth": "tree depth", "learning_rate": "shrinkage"},
    requires="catboost",
),
```

Parameters are validated against the estimator's `get_params()`. If the dependency is optional, list it
in `requires` and add it to an extra in `pyproject.toml`. Add a test that runs the model end to end.

## Add a data source

`datasets.load_source` dispatches on the `scheme:` prefix. A new scheme returns
`(DataFrame, target_column, description)`. Everything after loading (normalization, splitting, vault,
profiling) is shared.

## Add a metric

Add it to `METRICS` in `src/hypotrek/metrics.py` with the tasks it applies to and its direction, compute
it in `compute`, and add a test comparing it with a reference implementation in
`tests/test_metrics_stats.py`.

## Add a diagnostic analysis

Add a branch to `diagnostics.analyze` and the name to `ANALYSES`. Analyses run in the trusted process
on stored out-of-fold predictions and the development split. They must never load the holdout.

## Add a split strategy

`datasets.holdout_split` and `datasets.cv_splits` return index arrays; anything that produces disjoint
train/validation indices works. Splits are saved and hashed at registration, so a new strategy is
automatically frozen and verified.

## Add an MCP tool

Tools live in `src/hypotrek/server.py` and should stay thin: validate nothing there that the `Lab`
does not also validate, raise `HypoTrekError` subclasses for agent-correctable problems, and write a
description that tells an agent when to use the tool. Then regenerate the reference:

```bash
uv run python scripts/generate_tool_docs.py
```

## Future directions (not implemented)

Current work is on the [reason map](explain-runs.md), not on the lab, so this is a list of open directions, not
a schedule. Contributions in these areas are welcome; please open an issue first.

Research questions:

- A benchmark on which single agents demonstrably fail (for example subtle leakage that only
  domain reasoning reveals), to find conditions under which governance or a second agent helps.
  The 0.2.0 and 0.3.0 benchmarks showed ceiling effects and no detectable benefit.
- Larger benchmarks, able to detect moderate effects, and studies with hundreds of runs.

Engineering:

- GPU-aware scheduling (one run per GPU), multi-GPU and Apple MPS validation
- Hyperparameter search as a budgeted experiment type (for example via Optuna)
- Export of runs and reports to MLflow
- Text, image, and time-series forecasting workflows
- Reusable-holdout mechanisms (Thresholdout) as an option
- Collaborative studies with remote agents, and signed A2A Agent Cards
- A read-only web view of a lab's studies
