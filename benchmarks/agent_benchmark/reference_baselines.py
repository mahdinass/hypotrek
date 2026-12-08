"""Non-agent reference points on the same instances and the same external test sets.

* ``hgb_default``: histogram gradient boosting with default settings on every column except the
  identifier columns: what an automated pipeline does without any thought about the data.
* ``optuna_hgb``: the same model tuned by Optuna (TPE, 30 trials) on 5-fold CV. Typical AutoML.
* ``optuna_hgb_careful``: Optuna again, but with the post-outcome column removed and group-aware CV
  where rows repeat entities: what tuning achieves once the data problems are known. It uses
  knowledge an agent has to discover, so it is an upper reference, not a fair competitor.

    python reference_baselines.py            (all instances)
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from common import SEEDS, TASK_IDS, bench_root, build_instance, instance_dir, load_meta

N_TRIALS = 30


def _frame(df: pd.DataFrame, cols: list[str], cats: dict[str, list[str]]) -> pd.DataFrame:
    out = df[cols].copy()
    for c, levels in cats.items():
        out[c] = pd.Categorical(out[c].astype(str), categories=levels)
    return out


def run_reference(task_id: str, seed: int, variant: str) -> dict:
    import optuna
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import mean_squared_error, roc_auc_score
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    meta = load_meta(task_id, seed)
    inst = instance_dir(task_id, seed)
    train = pd.read_csv(inst / "public" / "train.csv")
    test = pd.read_csv(inst / "secret" / "test.csv")
    target = meta["target"]
    drop = set(meta["id_columns"]) | {target}
    groups = None
    if variant == "optuna_hgb_careful":
        if meta["leak_column"]:
            drop.add(meta["leak_column"])
        if task_id == "patient_response":
            groups = train["patient_id"].to_numpy()
            drop.add("patient_id")
    cols = [c for c in train.columns if c not in drop]
    cats = {
        c: sorted(train[c].astype(str).unique())
        for c in cols
        if not pd.api.types.is_numeric_dtype(train[c]) and train[c].nunique() <= 250
    }
    # Very high-cardinality strings (e.g. patient ids without care) become integer codes.
    codes = [c for c in cols if not pd.api.types.is_numeric_dtype(train[c]) and c not in cats]
    X, Xt = _frame(train, cols, cats), _frame(test, cols, cats)
    for c in codes:
        levels = {v: i for i, v in enumerate(sorted(train[c].astype(str).unique()))}
        X[c] = train[c].astype(str).map(levels).astype(float)
        Xt[c] = test[c].astype(str).map(levels).astype(float)
    y, yt = train[target], test[target]
    binary = meta["task"] == "binary"
    Model = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
    scoring = "roc_auc" if binary else "neg_root_mean_squared_error"
    if groups is not None:
        cv = GroupKFold(5)
    else:
        cv = (
            StratifiedKFold(5, shuffle=True, random_state=0)
            if binary
            else KFold(5, shuffle=True, random_state=0)
        )

    def make(params: dict) -> object:
        return Model(categorical_features="from_dtype", random_state=0, **params)

    t0 = time.perf_counter()
    if variant == "hgb_default":
        params: dict = {}
        cv_score = float(cross_val_score(make(params), X, y, cv=cv, scoring=scoring, groups=groups).mean())
    else:

        def objective(trial: optuna.Trial) -> float:
            p = {
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 64, log=True),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 200, log=True),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10, log=True),
                "max_iter": trial.suggest_int("max_iter", 50, 500, log=True),
            }
            return float(cross_val_score(make(p), X, y, cv=cv, scoring=scoring, groups=groups).mean())

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=N_TRIALS)
        params, cv_score = study.best_params, float(study.best_value)
    model = make(params).fit(X, y)
    if binary:
        ext = float(roc_auc_score(yt, model.predict_proba(Xt)[:, 1]))
    else:
        ext = float(np.sqrt(mean_squared_error(yt, model.predict(Xt))))
        cv_score = -cv_score
    oracle_pred = np.load(inst / "secret" / "oracle.npy")
    oracle = (
        float(roc_auc_score(yt, oracle_pred))
        if binary
        else float(np.sqrt(mean_squared_error(yt, oracle_pred)))
    )
    return {
        "task_id": task_id,
        "seed": seed,
        "variant": variant,
        "metric": meta["metric"],
        "cv_estimate": cv_score,
        "external_score": ext,
        "oracle_score": oracle,
        "regret": (oracle - ext) if binary else (ext - oracle),
        "estimate_optimism": (cv_score - ext) if binary else (ext - cv_score),
        "params": params,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    out = []
    for task_id in TASK_IDS:
        for seed in SEEDS:
            if not (instance_dir(task_id, seed) / "secret" / "meta.json").exists():
                build_instance(task_id, seed)
            for variant in ("hgb_default", "optuna_hgb", "optuna_hgb_careful"):
                r = run_reference(task_id, seed, variant)
                print(
                    json.dumps(
                        {k: r[k] for k in ("task_id", "seed", "variant", "cv_estimate", "external_score")}
                    )
                )
                out.append(r)
    path = bench_root() / "reference_baselines.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
