from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.train.baselines import ModelBundle, get_feature_columns, label_column, prepare_feature_matrices

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


def fit_xgb_grid(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    gamma: int,
    xgb_grid: dict,
    random_seed: int,
    model_name: str,
) -> ModelBundle:
    if XGBClassifier is None:
        raise ImportError("xgboost is required. Install dependencies from requirements.txt.")

    feature_columns = get_feature_columns(train_df)
    x_train, [x_val], preprocessor, feature_names = prepare_feature_matrices(train_df, [val_df], feature_columns)
    y_train = train_df[label_column(gamma)].astype(int).to_numpy()
    y_val = val_df[label_column(gamma)].astype(int).to_numpy()

    best_model = None
    best_params = None
    best_score = float("-inf")

    grid_product = product(
        xgb_grid.get("max_depth", [3]),
        xgb_grid.get("learning_rate", [0.1]),
        xgb_grid.get("n_estimators", [100]),
        xgb_grid.get("subsample", [0.8]),
        xgb_grid.get("colsample_bytree", [0.8]),
        xgb_grid.get("min_child_weight", [1]),
    )

    for max_depth, learning_rate, n_estimators, subsample, colsample_bytree, min_child_weight in grid_product:
        candidate = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            max_depth=max_depth,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            tree_method="hist",
            random_state=random_seed,
            n_jobs=-1,
        )
        candidate.fit(x_train, y_train)
        val_proba = candidate.predict_proba(x_val)[:, 1]
        score = safe_average_precision(y_val, val_proba)
        if score > best_score:
            best_score = score
            best_model = candidate
            best_params = {
                "max_depth": max_depth,
                "learning_rate": learning_rate,
                "n_estimators": n_estimators,
                "subsample": subsample,
                "colsample_bytree": colsample_bytree,
                "min_child_weight": min_child_weight,
                "val_pr_auc": score,
            }

    if best_model is None:
        raise RuntimeError("XGBoost grid search failed to produce a model")

    importances = getattr(best_model, "feature_importances_", np.array([]))
    metadata = {"best_params": best_params}
    if len(importances) == len(feature_names):
        metadata["feature_importances"] = dict(
            sorted(
                zip(feature_names, importances.tolist()),
                key=lambda item: item[1],
                reverse=True,
            )
        )

    return ModelBundle(
        name=model_name,
        estimator=best_model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        metadata=metadata,
    )


def safe_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    if len(np.unique(y_true)) < 2:
        return float(y_true.mean()) if len(y_true) else 0.0
    return float(average_precision_score(y_true, y_score))
