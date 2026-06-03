from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NON_FEATURE_COLUMNS = {
    "domain_id",
    "sample_idx",
    "anchor_event_idx",
    "timestamp",
    "next_idle_duration_ms",
}


@dataclass
class ModelBundle:
    name: str
    estimator: object
    preprocessor: ColumnTransformer | None
    feature_names: list[str]
    metadata: dict


class MajorityBaselineEstimator:
    def __init__(self, proba: float, majority: int) -> None:
        self.proba = proba
        self.majority = majority

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        proba = np.full((len(x), 2), fill_value=0.0)
        proba[:, 1] = self.proba
        proba[:, 0] = 1.0 - self.proba
        return proba

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.majority)


def label_column(gamma: int) -> str:
    return f"y_g{gamma}"


def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = []
    for column in frame.columns:
        if column in NON_FEATURE_COLUMNS:
            continue
        if column.startswith("y_g"):
            continue
        columns.append(column)
    return columns


def prepare_feature_matrices(
    train_df: pd.DataFrame,
    eval_frames: Iterable[pd.DataFrame],
    feature_columns: list[str] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], ColumnTransformer, list[str]]:
    feature_columns = feature_columns or get_feature_columns(train_df)
    numeric_columns = [col for col in feature_columns if col != "band_family"]
    categorical_columns = [col for col in feature_columns if col == "band_family"]

    transformers = []
    if numeric_columns:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_columns,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    x_train = preprocessor.fit_transform(train_df[feature_columns])
    transformed_evals = [preprocessor.transform(frame[feature_columns]) for frame in eval_frames]

    feature_names = []
    if numeric_columns:
        feature_names.extend(numeric_columns)
    if categorical_columns:
        encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        feature_names.extend(list(encoder.get_feature_names_out(categorical_columns)))
    return x_train, transformed_evals, preprocessor, feature_names


def build_majority_baseline(train_df: pd.DataFrame, gamma: int) -> ModelBundle:
    y_train = train_df[label_column(gamma)].astype(int)
    positive_rate = float(y_train.mean()) if len(y_train) else 0.0
    majority_class = int(positive_rate >= 0.5)

    return ModelBundle(
        name="majority_prior",
        estimator=MajorityBaselineEstimator(positive_rate, majority_class),
        preprocessor=None,
        feature_names=[],
        metadata={"positive_rate": positive_rate, "majority_class": majority_class},
    )


def fit_logreg(
    train_df: pd.DataFrame,
    gamma: int,
    feature_columns: list[str] | None = None,
) -> ModelBundle:
    feature_columns = feature_columns or get_feature_columns(train_df)
    x_train, _, preprocessor, feature_names = prepare_feature_matrices(train_df, [], feature_columns)
    y_train = train_df[label_column(gamma)].astype(int).to_numpy()
    estimator = LogisticRegression(max_iter=1000, class_weight="balanced")
    estimator.fit(x_train, y_train)
    return ModelBundle(
        name="logreg",
        estimator=estimator,
        preprocessor=preprocessor,
        feature_names=feature_names,
        metadata={},
    )


def fit_random_forest(
    train_df: pd.DataFrame,
    gamma: int,
    random_seed: int,
    feature_columns: list[str] | None = None,
) -> ModelBundle:
    feature_columns = feature_columns or get_feature_columns(train_df)
    x_train, _, preprocessor, feature_names = prepare_feature_matrices(train_df, [], feature_columns)
    y_train = train_df[label_column(gamma)].astype(int).to_numpy()
    estimator = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=random_seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    estimator.fit(x_train, y_train)
    return ModelBundle(
        name="random_forest",
        estimator=estimator,
        preprocessor=preprocessor,
        feature_names=feature_names,
        metadata={},
    )


def transform_with_bundle(bundle: ModelBundle, frames: Iterable[pd.DataFrame], feature_columns: list[str]) -> list[np.ndarray]:
    if bundle.preprocessor is None:
        return [np.zeros((len(frame), 1)) for frame in frames]
    return [bundle.preprocessor.transform(frame[feature_columns]) for frame in frames]
