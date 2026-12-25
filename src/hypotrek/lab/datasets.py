"""Dataset registration, sealed holdout splits, frozen CV folds, and data profiling.

Registering a dataset is the one moment HypoTrek sees all of the data. It:

1. loads the source (file, scikit-learn bundled set, OpenML, or synthetic);
2. splits off a *sealed holdout* (stratified, grouped, or time-ordered) that is
   encrypted at rest and only reachable through ``holdout_evaluate``;
3. freezes cross-validation folds over the development split, so every
   experiment in every study on this dataset is scored on identical folds and
   comparisons between runs are paired and fair;
4. scans for leakage risks (identifier columns, suspiciously predictive single
   features, rows duplicated across the split).

Everything an agent can inspect afterwards comes from the development split.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hypotrek.errors import HypoTrekError
from hypotrek.lab import synthetic

SKLEARN_BUNDLED = {
    "breast_cancer": "load_breast_cancer",
    "iris": "load_iris",
    "wine": "load_wine",
    "diabetes": "load_diabetes",
    "digits": "load_digits",
}
SKLEARN_DOWNLOAD = {"california_housing": "fetch_california_housing"}

TASKS = ("binary", "multiclass", "regression")
LEAK_NAME_HINTS = ("target", "label", "outcome", "result", "leak", "future", "post_", "_after", "accepted")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_source(source: str, target: str | None) -> tuple[pd.DataFrame, str, str]:
    """Return ``(frame, target_column, description)`` for a dataset source string.

    Supported sources:
    * a path to a ``.csv``, ``.tsv``, or ``.parquet`` file;
    * ``sklearn:<name>`` for bundled scikit-learn datasets (no download);
    * ``openml:<id-or-name>`` (downloads from openml.org);
    * ``synthetic:<name>`` for built-in generators with known ground truth.
    """
    if ":" in source and not Path(source).exists() and len(source.split(":", 1)[0]) > 1:
        scheme, name = source.split(":", 1)
        scheme = scheme.lower()
        if scheme == "synthetic":
            if name not in synthetic.GENERATORS:
                raise HypoTrekError(
                    f"Unknown synthetic dataset '{name}'. Options: {sorted(synthetic.GENERATORS)}"
                )
            df, default_target, desc = synthetic.GENERATORS[name]()
            return df, target or default_target, desc
        if scheme == "sklearn":
            import sklearn.datasets as skd

            loader_name = SKLEARN_BUNDLED.get(name) or SKLEARN_DOWNLOAD.get(name)
            if loader_name is None:
                raise HypoTrekError(
                    f"Unknown sklearn dataset '{name}'. Options: {sorted({**SKLEARN_BUNDLED, **SKLEARN_DOWNLOAD})}"
                )
            bunch = getattr(skd, loader_name)(as_frame=True)
            df = bunch.frame.copy()
            default_target = bunch.target.name if hasattr(bunch.target, "name") else "target"
            if "target_names" in bunch and default_target in df and name != "diabetes":
                names = list(bunch.target_names)
                if len(names) == df[default_target].nunique():
                    df[default_target] = df[default_target].map(dict(enumerate(names)))
            desc = (bunch.get("DESCR") or "").strip().splitlines()[0:1]
            return df, target or default_target, (desc[0] if desc else f"scikit-learn {name}")
        if scheme == "openml":
            from sklearn.datasets import fetch_openml

            kwargs: dict[str, Any] = {"as_frame": True, "parser": "auto"}
            if name.isdigit():
                kwargs["data_id"] = int(name)
            else:
                kwargs["name"] = name
                kwargs["version"] = 1
            bunch = fetch_openml(**kwargs)
            df = bunch.frame.copy()
            default_target = bunch.target.name if getattr(bunch, "target", None) is not None else None
            if target is None and default_target is None:
                raise HypoTrekError("OpenML dataset has no default target; pass target=")
            return df, target or default_target, f"OpenML dataset {name}"
        raise HypoTrekError(
            f"Unknown source scheme '{scheme}'. Use a file path, sklearn:, openml:, or synthetic:"
        )

    path = Path(source).expanduser()
    if not path.exists():
        raise HypoTrekError(f"Data file not found: {path}. Pass an absolute path.")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in (".tsv", ".tab"):
        df = pd.read_csv(path, sep="\t")
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    else:
        raise HypoTrekError(f"Unsupported file type '{suffix}'. Use .csv, .tsv, or .parquet.")
    if target is None:
        raise HypoTrekError("target= is required for file sources")
    return df, target, f"Loaded from {path.name}"


def infer_task(y: pd.Series) -> str:
    y = y.dropna()
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "binary" if y.nunique() == 2 else "multiclass"
    if pd.api.types.is_integer_dtype(y) and y.nunique() <= 20:
        return "binary" if y.nunique() == 2 else "multiclass"
    if pd.api.types.is_float_dtype(y) and y.nunique() <= 2:
        return "binary"
    return "regression"


def is_classification(task: str) -> bool:
    return task in ("binary", "multiclass")


# ---------------------------------------------------------------------------
# Feature typing
# ---------------------------------------------------------------------------
def column_kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "categorical"


def feature_columns(df: pd.DataFrame, target: str, excluded: list[str]) -> list[str]:
    skip = {target, *excluded}
    return [c for c in df.columns if c not in skip and column_kind(df[c]) != "datetime"]


def guess_id_columns(df: pd.DataFrame, target: str) -> list[str]:
    ids = []
    n = len(df)
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        nunique = s.nunique(dropna=True)
        name = c.lower()
        looks_named = name == "id" or name.endswith("_id") or (name.endswith("id") and len(name) <= 6)
        if nunique >= 0.98 * n and (column_kind(s) == "categorical" or pd.api.types.is_integer_dtype(s)):
            if column_kind(s) == "categorical" or looks_named or s.is_monotonic_increasing:
                ids.append(c)
        elif looks_named and nunique >= 0.5 * n:
            ids.append(c)
    return ids


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def holdout_split(
    df: pd.DataFrame,
    target: str,
    task: str,
    fraction: float,
    seed: int,
    group_column: str | None,
    time_column: str | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    idx = np.arange(len(df))
    if not 0.05 <= fraction <= 0.5:
        raise HypoTrekError("holdout_fraction must be between 0.05 and 0.5")
    if time_column:
        order = np.argsort(
            pd.to_datetime(df[time_column]).values
            if column_kind(df[time_column]) != "numeric"
            else df[time_column].values,
            kind="stable",
        )
        cut = int(round(len(df) * (1 - fraction)))
        return np.sort(order[:cut]), np.sort(order[cut:]), "time-ordered (latest rows held out)"
    if group_column:
        gss = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        dev, hold = next(gss.split(idx, groups=df[group_column].values))
        return np.sort(dev), np.sort(hold), f"grouped by '{group_column}'"
    stratify = df[target].values if is_classification(task) else None
    dev, hold = train_test_split(idx, test_size=fraction, random_state=seed, stratify=stratify)
    return np.sort(dev), np.sort(hold), "stratified" if stratify is not None else "random"


def cv_splits(
    dev: pd.DataFrame,
    target: str,
    task: str,
    folds: int,
    repeats: int,
    seed: int,
    group_column: str | None,
    time_column: str | None,
    shuffle_groups: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[int], str]:
    """Return frozen (train, val) index pairs, the repeat id of each, and a description.

    ``shuffle_groups`` assigns groups to folds at random (seeded) instead of by size; resampled
    replications use it, because the default group assignment has no randomness to resample.
    """
    from sklearn.model_selection import GroupKFold, RepeatedKFold, RepeatedStratifiedKFold, TimeSeriesSplit

    idx = np.arange(len(dev))
    if time_column:
        order = np.argsort(
            pd.to_datetime(dev[time_column]).values
            if column_kind(dev[time_column]) != "numeric"
            else dev[time_column].values,
            kind="stable",
        )
        tss = TimeSeriesSplit(n_splits=folds)
        pairs = [(order[tr], order[va]) for tr, va in tss.split(order)]
        return pairs, [0] * len(pairs), f"time-series split, {folds} expanding windows"
    if group_column:
        gkf = (
            GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            if shuffle_groups
            else GroupKFold(folds)
        )
        pairs = list(gkf.split(idx, groups=dev[group_column].values))
        return pairs, [0] * len(pairs), f"group k-fold, {folds} folds by '{group_column}'"
    if is_classification(task):
        min_class = int(dev[target].value_counts().min())
        if min_class < folds:
            raise HypoTrekError(
                f"Smallest class has {min_class} rows in the development split; use folds <= {min_class}."
            )
        splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
        pairs = list(splitter.split(idx, dev[target].values))
        desc = f"repeated stratified k-fold, {folds} folds x {repeats} repeats"
    else:
        splitter = RepeatedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
        pairs = list(splitter.split(idx))
        desc = f"repeated k-fold, {folds} folds x {repeats} repeats"
    return pairs, [i // folds for i in range(len(pairs))], desc


def save_splits(path: Path, pairs: list[tuple[np.ndarray, np.ndarray]], repeat_ids: list[int]) -> None:
    arrays: dict[str, np.ndarray] = {"repeat_ids": np.asarray(repeat_ids, dtype=np.int64)}
    for i, (tr, va) in enumerate(pairs):
        arrays[f"train_{i}"] = np.asarray(tr, dtype=np.int64)
        arrays[f"val_{i}"] = np.asarray(va, dtype=np.int64)
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def load_splits(path: Path) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[int]]:
    with np.load(path, allow_pickle=False) as z:
        repeat_ids = z["repeat_ids"].tolist()
        pairs = [(z[f"train_{i}"], z[f"val_{i}"]) for i in range(len(repeat_ids))]
    return pairs, repeat_ids


def frame_to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def parquet_bytes_to_frame(data: bytes) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(data))


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Make column names strings and object columns parquet-safe."""
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise HypoTrekError("Duplicate column names in dataset")
    for c in df.columns:
        if df[c].dtype == object or (
            pd.api.types.is_string_dtype(df[c]) and not pd.api.types.is_numeric_dtype(df[c])
        ):
            non_null = df[c].dropna()
            if len(non_null) and not all(isinstance(v, str) for v in non_null.iloc[:1000]):
                df[c] = df[c].map(lambda v: v if pd.isna(v) else str(v))
        elif isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object).map(lambda v: v if pd.isna(v) else str(v))
    return df.reset_index(drop=True)


def row_hashes(df: pd.DataFrame) -> np.ndarray:
    """64-bit content hash of every row (all columns, index ignored)."""
    return pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)


def entity_columns(
    df: pd.DataFrame, target: str, exclude: list[str] | None = None, max_columns: int = 3
) -> list[dict[str, Any]]:
    """Columns that look like entity keys of repeated measurements.

    A column qualifies when its values repeat (several rows per value, but many distinct values) and
    at least two other columns are constant within almost every group. Rows that share an entity are
    not independent: a random split puts the same entity in training and validation, which inflates
    scores for models that can recognise the entity. Such data should be split by group.
    """
    n = len(df)
    skip = {target, *(exclude or [])}
    found: list[dict[str, Any]] = []
    if n < 50:
        return found
    sample = df if n <= 20000 else df.sample(20000, random_state=0)
    others = [c for c in sample.columns if c not in skip]
    for c in others:
        s = sample[c]
        if column_kind(s) not in ("categorical", "numeric") or s.isna().mean() > 0.05:
            continue
        if column_kind(s) == "numeric" and not pd.api.types.is_integer_dtype(s):
            continue
        k = s.nunique(dropna=True)
        if not (10 <= k <= 0.5 * len(sample)):
            continue
        sizes = s.value_counts()
        if (sizes >= 2).mean() < 0.8:
            continue
        constant = []
        for o in others:
            if o == c:
                continue
            within = sample.groupby(s, observed=True)[o].nunique(dropna=False)
            # A column that is constant overall says nothing about entities.
            if sample[o].nunique(dropna=False) > 1 and (within <= 1).mean() >= 0.95:
                constant.append(o)
        if len(constant) >= 2:
            found.append(
                {
                    "column": c,
                    "n_entities": int(k),
                    "rows_per_entity": round(float(sizes.mean()), 2),
                    "entity_level_columns": constant[:10],
                }
            )
    found.sort(key=lambda d: -len(d["entity_level_columns"]))
    return found[:max_columns]


def cross_split_duplicates(dev: pd.DataFrame, hold: pd.DataFrame, cols: list[str]) -> int:
    if not cols:
        return 0
    hd = set(pd.util.hash_pandas_object(dev[cols], index=False).tolist())
    hh = pd.util.hash_pandas_object(hold[cols], index=False)
    return int(sum(h in hd for h in hh.tolist()))


def duplicate_feature_rows(df: pd.DataFrame, cols: list[str], digits: int = 4) -> dict[str, int]:
    """Rows whose features repeat another row exactly, or after rounding numbers to ``digits``
    significant digits. Random CV splits put such twins on both sides of a fold, so the model is
    partly scored on rows it has already seen."""
    if not cols or len(df) < 2:
        return {"exact": 0, "near": 0}
    exact = int(pd.util.hash_pandas_object(df[cols], index=False).duplicated(keep=False).sum())
    rounded = df[cols].copy()
    for c in cols:
        if pd.api.types.is_numeric_dtype(rounded[c]) and not pd.api.types.is_bool_dtype(rounded[c]):
            v = rounded[c].astype(float)
            mag = np.floor(np.log10(np.abs(v.where(v != 0)))).fillna(0)
            scale = 10.0 ** (digits - 1 - mag)
            rounded[c] = np.round(v * scale) / scale
    near = int(pd.util.hash_pandas_object(rounded, index=False).duplicated(keep=False).sum())
    return {"exact": exact, "near": near}


def time_like_columns(df: pd.DataFrame, exclude: list[str]) -> list[str]:
    """Columns that hold dates or times (as datetimes or as parseable text)."""
    out = []
    for c in df.columns:
        if c in exclude:
            continue
        s = df[c]
        if column_kind(s) == "datetime":
            out.append(c)
        elif not pd.api.types.is_numeric_dtype(s) and s.notna().any():
            sample = s.dropna().astype(str).head(200)
            if sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9:
                out.append(c)
    return out


# ---------------------------------------------------------------------------
# Profiling and leakage scanning (development split only)
# ---------------------------------------------------------------------------
def _encode_single(s: pd.Series) -> np.ndarray:
    if column_kind(s) in ("numeric", "boolean"):
        v = s.astype(float)
        return v.fillna(v.median() if v.notna().any() else 0.0).to_numpy().reshape(-1, 1)
    codes = s.astype("category").cat.codes.to_numpy().astype(float)
    return codes.reshape(-1, 1)


def univariate_signal(
    df: pd.DataFrame, target: str, task: str, features: list[str], seed: int = 0, max_rows: int = 3000
) -> dict[str, float]:
    """Cross-validated score of a shallow tree that sees one feature at a time.

    Score is ROC AUC (binary), balanced accuracy (multiclass), or R^2 (regression).
    """
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    sample = df if len(df) <= max_rows else df.sample(max_rows, random_state=seed)
    y = sample[target]
    scores: dict[str, float] = {}
    if is_classification(task):
        model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=seed)
        scoring = "roc_auc" if task == "binary" else "balanced_accuracy"
        cv = 3 if y.value_counts().min() >= 3 else 2
    else:
        model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=seed)
        scoring, cv = "r2", 3
    for c in features[:200]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = cross_val_score(model, _encode_single(sample[c]), y, cv=cv, scoring=scoring)
            scores[c] = float(np.nanmean(s))
        except Exception:  # pragma: no cover - exotic columns
            continue
    return scores


def leakage_warnings(
    df: pd.DataFrame, target: str, task: str, features: list[str], signal: dict[str, float]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if task == "binary" or task == "multiclass":
        strong, suspicious = 0.97, 0.90
    else:
        strong, suspicious = 0.95, 0.85
    ranked = sorted(signal.items(), key=lambda kv: kv[1], reverse=True)
    for c, s in ranked:
        if s >= suspicious:
            out.append(
                {
                    "type": "possible_target_leakage",
                    "column": c,
                    "severity": "high" if s >= strong else "medium",
                    "detail": f"This single feature alone scores {s:.3f}. Confirm it is known at prediction "
                    "time and is not derived from the target.",
                }
            )
    for c in features:
        lname = c.lower()
        if any(h in lname for h in LEAK_NAME_HINTS) and not any(w["column"] == c for w in out):
            out.append(
                {
                    "type": "suspicious_name",
                    "column": c,
                    "severity": "low",
                    "detail": "Column name suggests it may be recorded after the outcome. Check its timing.",
                }
            )
    return out


def profile_frame(
    df: pd.DataFrame, target: str, task: str, id_columns: list[str], signal: dict[str, float] | None = None
) -> dict[str, Any]:
    n = len(df)
    feats = feature_columns(df, target, id_columns)
    signal = signal if signal is not None else univariate_signal(df, target, task, feats)
    cols: list[dict[str, Any]] = []
    notes: list[str] = []
    for c in df.columns:
        s = df[c]
        kind = column_kind(s)
        entry: dict[str, Any] = {
            "name": c,
            "kind": kind,
            "missing_frac": round(float(s.isna().mean()), 4),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if c == target:
            entry["role"] = "target"
        elif c in id_columns:
            entry["role"] = "identifier (excluded from features)"
        elif kind == "datetime":
            entry["role"] = "datetime (excluded; derive numeric features in code mode)"
        else:
            entry["role"] = "feature"
        if (kind == "numeric" and c != target) or (kind == "numeric" and task == "regression"):
            d = s.describe()
            entry["stats"] = {
                k: round(float(d[k]), 4) for k in ("mean", "std", "min", "50%", "max") if k in d
            }
        elif kind in ("categorical", "boolean"):
            top = s.astype(str).value_counts().head(6)
            entry["top_values"] = {str(k): int(v) for k, v in top.items()}
        if c in signal:
            entry["univariate_signal"] = round(signal[c], 4)
        cols.append(entry)
        if entry["role"] == "feature":
            if entry["n_unique"] <= 1:
                notes.append(f"'{c}' is constant.")
            if entry["missing_frac"] > 0.3:
                notes.append(f"'{c}' is {entry['missing_frac']:.0%} missing.")
            if kind == "categorical" and entry["n_unique"] > 50:
                notes.append(f"'{c}' is a high-cardinality categorical ({entry['n_unique']} levels).")
    y = df[target]
    target_info: dict[str, Any] = {"task": task}
    if is_classification(task):
        vc = y.value_counts()
        target_info["class_counts"] = {str(k): int(v) for k, v in vc.items()}
        ratio = vc.max() / max(vc.min(), 1)
        if ratio > 3:
            notes.append(
                f"Class imbalance: majority/minority ratio {ratio:.1f}. Prefer roc_auc or balanced metrics."
            )
    else:
        d = y.describe()
        target_info["stats"] = {k: round(float(d[k]), 4) for k in ("mean", "std", "min", "50%", "max")}
    top_signal = sorted(signal.items(), key=lambda kv: kv[1], reverse=True)[:8]
    return {
        "n_rows": n,
        "n_features": len(feats),
        "target": target_info,
        "columns": cols,
        "strongest_univariate_features": [{"column": c, "score": round(s, 4)} for c, s in top_signal],
        "univariate_score_meaning": (
            "ROC AUC" if task == "binary" else "balanced accuracy" if task == "multiclass" else "R^2"
        )
        + " of a depth-4 tree using only that feature (3-fold CV on the development split)",
        "notes": notes,
        "leakage_warnings": leakage_warnings(df, target, task, feats, signal),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def column_analysis(df: pd.DataFrame, column: str, target: str, task: str, bins: int = 8) -> dict[str, Any]:
    """How the target behaves across values of one column (development split only)."""
    if column not in df.columns:
        raise HypoTrekError(f"Unknown column '{column}'")
    s = df[column]
    y = df[target]
    kind = column_kind(s)
    if kind == "numeric" and s.nunique() > bins:
        try:
            groups = pd.qcut(s, q=bins, duplicates="drop").astype(str)
        except ValueError:
            groups = pd.cut(s, bins=bins).astype(str)
    else:
        groups = s.astype(str)
    groups = groups.where(s.notna(), "<missing>")
    rows = []
    if is_classification(task):
        classes = sorted(y.astype(str).unique())
        positive = classes[-1] if task == "binary" else None
    for g, part in y.groupby(groups, sort=False, observed=True):
        entry: dict[str, Any] = {"value": g, "count": len(part)}
        if task == "binary":
            entry[f"rate_{positive}"] = round(float((part.astype(str) == positive).mean()), 4)
        elif task == "multiclass":
            dist = part.astype(str).value_counts(normalize=True)
            entry["class_dist"] = {k: round(float(v), 3) for k, v in dist.head(5).items()}
        else:
            entry["target_mean"] = round(float(part.mean()), 4)
            entry["target_std"] = round(float(part.std()), 4) if len(part) > 1 else None
        rows.append(entry)
    if kind == "numeric" and s.nunique() > bins:
        rows.sort(key=lambda r: (r["value"] == "<missing>", _interval_left(r["value"])))
    else:
        rows.sort(key=lambda r: -r["count"])
        rows = rows[:25]
    return {"column": column, "kind": kind, "groups": rows}


def _interval_left(label: str) -> float:
    try:
        return float(label.strip("([").split(",")[0])
    except ValueError:
        return float("inf")
