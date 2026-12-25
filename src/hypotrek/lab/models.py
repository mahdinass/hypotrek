"""Model catalog and declarative pipeline construction.

An experiment's model is either *declarative* (a catalog name plus parameters
plus preprocessing options) or *code* (a Python module that defines
``build_model(params, schema)``). Either way the result is a scikit-learn
compatible estimator that the sandbox fits separately on each training fold,
so every preprocessing step is learned only from training rows and cannot leak
validation information.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass, field
from typing import Any

from hypotrek.errors import HypoTrekError


@dataclass(frozen=True)
class ModelInfo:
    name: str
    tasks: tuple[str, ...]
    classifier: str | None
    regressor: str | None
    description: str
    key_params: dict[str, str] = field(default_factory=dict)
    requires: str | None = None
    scale_sensitive: bool = False


CLS = ("binary", "multiclass")
ALL = ("binary", "multiclass", "regression")

CATALOG: dict[str, ModelInfo] = {
    m.name: m
    for m in [
        ModelInfo(
            "dummy",
            ALL,
            "sklearn.dummy:DummyClassifier",
            "sklearn.dummy:DummyRegressor",
            "Predicts the prior or mean. The mandatory floor every study should beat.",
            {"strategy": "prior | most_frequent | stratified (cls); mean | median (reg)"},
        ),
        ModelInfo(
            "linear",
            ALL,
            "sklearn.linear_model:LogisticRegression",
            "sklearn.linear_model:Ridge",
            "Logistic regression (classification) or ridge regression. Strong, interpretable baseline.",
            {
                "C": "inverse regularization (cls)",
                "alpha": "L2 strength (reg)",
                "max_iter": "iterations",
                "class_weight": "None | balanced (cls)",
            },
            scale_sensitive=True,
        ),
        ModelInfo(
            "knn",
            ALL,
            "sklearn.neighbors:KNeighborsClassifier",
            "sklearn.neighbors:KNeighborsRegressor",
            "k-nearest neighbours.",
            {"n_neighbors": "k", "weights": "uniform | distance"},
            scale_sensitive=True,
        ),
        ModelInfo(
            "svm",
            ALL,
            "sklearn.svm:SVC",
            "sklearn.svm:SVR",
            "Kernel support vector machine. Slow above ~20k rows.",
            {"C": "regularization", "kernel": "rbf | linear | poly", "gamma": "scale | auto | float"},
            scale_sensitive=True,
        ),
        ModelInfo(
            "decision_tree",
            ALL,
            "sklearn.tree:DecisionTreeClassifier",
            "sklearn.tree:DecisionTreeRegressor",
            "Single decision tree.",
            {"max_depth": "depth", "min_samples_leaf": "leaf size"},
        ),
        ModelInfo(
            "random_forest",
            ALL,
            "sklearn.ensemble:RandomForestClassifier",
            "sklearn.ensemble:RandomForestRegressor",
            "Random forest.",
            {
                "n_estimators": "trees",
                "max_depth": "depth",
                "max_features": "sqrt | log2 | float",
                "min_samples_leaf": "leaf size",
                "class_weight": "None | balanced (cls)",
            },
        ),
        ModelInfo(
            "extra_trees",
            ALL,
            "sklearn.ensemble:ExtraTreesClassifier",
            "sklearn.ensemble:ExtraTreesRegressor",
            "Extremely randomized trees.",
            {"n_estimators": "trees", "max_features": "features per split"},
        ),
        ModelInfo(
            "hist_gradient_boosting",
            ALL,
            "sklearn.ensemble:HistGradientBoostingClassifier",
            "sklearn.ensemble:HistGradientBoostingRegressor",
            "Histogram gradient boosting (LightGBM-style, built into scikit-learn). Handles missing values.",
            {
                "learning_rate": "shrinkage",
                "max_iter": "boosting rounds",
                "max_leaf_nodes": "tree size",
                "l2_regularization": "L2",
                "max_depth": "depth",
                "early_stopping": "auto | True | False",
            },
        ),
        ModelInfo(
            "gradient_boosting",
            ALL,
            "sklearn.ensemble:GradientBoostingClassifier",
            "sklearn.ensemble:GradientBoostingRegressor",
            "Classic gradient boosting.",
            {
                "n_estimators": "rounds",
                "learning_rate": "shrinkage",
                "max_depth": "depth",
                "subsample": "row sample",
            },
        ),
        ModelInfo(
            "mlp",
            ALL,
            "sklearn.neural_network:MLPClassifier",
            "sklearn.neural_network:MLPRegressor",
            "Multi-layer perceptron.",
            {
                "hidden_layer_sizes": "e.g. [64, 32]",
                "alpha": "L2",
                "learning_rate_init": "step size",
                "max_iter": "epochs",
                "early_stopping": "bool",
            },
            scale_sensitive=True,
        ),
        ModelInfo(
            "naive_bayes",
            CLS,
            "sklearn.naive_bayes:GaussianNB",
            None,
            "Gaussian naive Bayes.",
            {"var_smoothing": "variance smoothing"},
        ),
        ModelInfo(
            "xgboost",
            ALL,
            "xgboost:XGBClassifier",
            "xgboost:XGBRegressor",
            "XGBoost (optional extra).",
            {
                "n_estimators": "rounds",
                "learning_rate": "eta",
                "max_depth": "depth",
                "subsample": "rows",
                "colsample_bytree": "columns",
            },
            requires="xgboost",
        ),
        ModelInfo(
            "lightgbm",
            ALL,
            "lightgbm:LGBMClassifier",
            "lightgbm:LGBMRegressor",
            "LightGBM (optional extra).",
            {
                "n_estimators": "rounds",
                "learning_rate": "shrinkage",
                "num_leaves": "leaves",
                "min_child_samples": "leaf size",
            },
            requires="lightgbm",
        ),
        ModelInfo(
            "torch_mlp",
            ALL,
            "hypotrek.lab.torch_models:TorchMLPClassifier",
            "hypotrek.lab.torch_models:TorchMLPRegressor",
            "PyTorch feed-forward network (optional extra). Uses a GPU when one is visible. Early stopping "
            "uses a split of each training fold. For custom architectures use code mode with "
            "hypotrek.lab.torch_models.TorchClassifier / TorchRegressor.",
            {
                "hidden_sizes": "e.g. [128, 64]",
                "dropout": "dropout rate",
                "learning_rate": "AdamW step size",
                "weight_decay": "AdamW weight decay",
                "batch_size": "rows per step",
                "max_epochs": "epoch limit",
                "patience": "early-stopping patience (epochs)",
                "device": "auto | cpu | cuda | mps",
            },
            requires="torch",
            scale_sensitive=True,
        ),
    ]
}

PREPROCESSING_DEFAULTS: dict[str, Any] = {
    "numeric_impute": "median",  # median | mean | zero
    "scale": "auto",  # auto | standard | robust | minmax | none
    "categorical": "onehot",  # onehot | ordinal
    "missing_indicators": False,
    "polynomial_degree": 1,  # 1 or 2 (interaction terms on numeric features)
    "min_category_frequency": None,  # rare-category grouping for one-hot
}


_EXTRA = {"xgboost": "boosting", "lightgbm": "boosting", "torch": "torch"}


def available(info: ModelInfo) -> bool:
    return info.requires is None or importlib.util.find_spec(info.requires) is not None


def catalog_view(task: str | None = None) -> list[dict[str, Any]]:
    out = []
    for info in CATALOG.values():
        if task and task not in info.tasks:
            continue
        out.append(
            {
                "name": info.name,
                "tasks": list(info.tasks),
                "description": info.description,
                "key_params": info.key_params,
                "available": available(info),
                **(
                    {"install": f"pip install 'hypotrek[{_EXTRA.get(info.requires, info.requires)}]'"}
                    if not available(info)
                    else {}
                ),
            }
        )
    return out


def _import(path: str) -> Any:
    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr)


def estimator_class(model: str, task: str) -> Any:
    info = CATALOG.get(model)
    if info is None:
        raise HypoTrekError(f"Unknown model '{model}'. Call models_catalog for options, or use code mode.")
    if task not in info.tasks:
        raise HypoTrekError(f"Model '{model}' does not support task '{task}'.")
    if not available(info):
        raise HypoTrekError(f"Model '{model}' needs the optional package '{info.requires}'.")
    path = info.classifier if task in CLS else info.regressor
    assert path is not None
    return _import(path)


def validate_declarative(
    model: str, params: dict[str, Any], task: str, preprocessing: dict[str, Any]
) -> None:
    cls = estimator_class(model, task)
    valid = set(cls().get_params().keys())
    bad = sorted(set(params) - valid)
    if bad:
        raise HypoTrekError(f"Invalid params for '{model}': {bad}. Valid: {sorted(valid)}")
    unknown = sorted(set(preprocessing) - set(PREPROCESSING_DEFAULTS))
    if unknown:
        raise HypoTrekError(
            f"Unknown preprocessing options {unknown}. Valid: {sorted(PREPROCESSING_DEFAULTS)}"
        )
    p = {**PREPROCESSING_DEFAULTS, **preprocessing}
    if p["scale"] not in ("auto", "standard", "robust", "minmax", "none"):
        raise HypoTrekError("preprocessing.scale must be auto, standard, robust, minmax, or none")
    if p["categorical"] not in ("onehot", "ordinal"):
        raise HypoTrekError("preprocessing.categorical must be onehot or ordinal")
    if p["numeric_impute"] not in ("median", "mean", "zero"):
        raise HypoTrekError("preprocessing.numeric_impute must be median, mean, or zero")
    if p["polynomial_degree"] not in (1, 2):
        raise HypoTrekError("preprocessing.polynomial_degree must be 1 or 2")


def build_declarative(
    model: str,
    params: dict[str, Any],
    task: str,
    preprocessing: dict[str, Any],
    numeric: list[str],
    categorical: list[str],
    seed: int,
) -> Any:
    """Build an unfitted Pipeline(preprocess -> estimator)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import (
        MinMaxScaler,
        OneHotEncoder,
        OrdinalEncoder,
        PolynomialFeatures,
        RobustScaler,
        StandardScaler,
    )

    info = CATALOG[model]
    cls = estimator_class(model, task)
    p = {**PREPROCESSING_DEFAULTS, **preprocessing}
    params = dict(params)
    if "random_state" in cls().get_params() and "random_state" not in params:
        params["random_state"] = seed
    if model == "linear" and task in CLS:
        params.setdefault("max_iter", 2000)
    if model == "svm" and task in CLS:
        params.setdefault("probability", True)
    if model == "mlp" and "hidden_layer_sizes" in params and isinstance(params["hidden_layer_sizes"], list):
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    if model in ("xgboost", "lightgbm"):
        params.setdefault("n_jobs", 1)
        if model == "lightgbm":
            params.setdefault("verbose", -1)
    estimator = cls(**params)

    scale = p["scale"]
    if scale == "auto":
        scale = "standard" if info.scale_sensitive else "none"
    impute = {"median": "median", "mean": "mean", "zero": "constant"}[p["numeric_impute"]]
    num_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy=impute, fill_value=0, add_indicator=bool(p["missing_indicators"])))
    ]
    if p["polynomial_degree"] == 2:
        num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    scaler = {"standard": StandardScaler(), "robust": RobustScaler(), "minmax": MinMaxScaler()}.get(scale)
    if scaler is not None:
        num_steps.append(("scale", scaler))

    if p["categorical"] == "onehot":
        enc = OneHotEncoder(
            handle_unknown="infrequent_if_exist" if p["min_category_frequency"] else "ignore",
            min_frequency=p["min_category_frequency"],
            sparse_output=False,
        )
    else:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")), ("encode", enc)]

    transformers = []
    if numeric:
        transformers.append(("num", Pipeline(num_steps), numeric))
    if categorical:
        transformers.append(("cat", Pipeline(cat_steps), categorical))
    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("preprocess", pre), ("model", estimator)])


def load_code_module(path: str) -> Any:
    spec = importlib.util.spec_from_file_location("hypotrek_user_model", path)
    if spec is None or spec.loader is None:
        raise HypoTrekError(f"Cannot import model code from {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered so that fitted models of classes defined in this code can be pickled and loaded.
    sys.modules["hypotrek_user_model"] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "build_model"):
        raise HypoTrekError("Model code must define build_model(params: dict, schema: dict) -> estimator")
    return module


class RefitOnLoad:
    """Stand-in for a fitted model that cannot be pickled (for example, code that uses a function
    defined inside ``build_model``). It keeps the training rows instead; the sandbox rebuilds the
    model from the same specification and seed and fits it again before predicting. Fits are
    deterministic for a fixed seed, so the predictions match those of the original fit."""

    def __init__(self, X: Any, y: Any, reason: str) -> None:
        self.X, self.y, self.reason = X, y, reason
