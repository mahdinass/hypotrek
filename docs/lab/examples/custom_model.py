"""Code-mode model for HypoTrek: logistic regression with a churn interaction feature.

HypoTrek imports this file inside its sandbox and calls ``build_model(params, schema)``
once per training fold. Everything returned is fitted on training rows only, so the
feature engineering below cannot leak validation information.

``schema`` contains: task, classes, n_classes, target, numeric, categorical, features, seed.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    m2m = (X["contract"] == "month-to-month").astype(float)
    X["calls_x_month_to_month"] = X["support_calls"] * m2m
    return X


def build_model(params: dict, schema: dict):
    numeric = [*schema["numeric"], "calls_x_month_to_month"]
    categorical = schema["categorical"]
    preprocess = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", preprocess),
            ("model", LogisticRegression(C=params.get("C", 1.0), max_iter=2000)),
        ]
    )


if __name__ == "__main__":
    print(
        "This file is not run directly. Pass its source to the experiment_run tool as `code`, "
        "as docs/lab/examples/scripted_study.py does; HypoTrek then calls build_model() in its sandbox."
    )
