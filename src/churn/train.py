"""Training pipeline with MLflow experiment tracking and champion/challenger promotion.

Steps:
  1. generate (or load) data and validate it
  2. train several candidate models, each in its own MLflow run
  3. register the best candidate as a new model version
  4. promote it to the `champion` alias only if it beats the current champion
     on the holdout set by `min_improvement` (AUC) and clears the absolute floor
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, generate, validate

logger = logging.getLogger("churn.train")

MODEL_NAME = os.getenv("MODEL_NAME", "churn-classifier")
CHAMPION = "champion"
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "churn-prediction")

# MLflow serialises sklearn models with skops, which refuses tree internals unless they
# are explicitly trusted. We only trust the two types our own candidate models produce.
SKOPS_TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])


def candidate_models(seed: int) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, C=0.5),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=20, n_jobs=-1, random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=True, random_state=seed,
        ),
    }


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5) -> dict[str, float]:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "brier": brier_score_loss(y, proba),
    }


def tune_threshold(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    """Pick the probability cut-off that maximises F1. Churn is the minority class, so the
    default 0.5 cut-off under-flags at-risk customers."""
    proba = model.predict_proba(X)[:, 1]
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    scores = [f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid]
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best])


@dataclass
class TrainResult:
    best_model: str
    threshold: float
    run_id: str
    version: str
    metrics: dict[str, float]
    promoted: bool
    reason: str


def _champion_auc(client: MlflowClient, X: pd.DataFrame, y: pd.Series) -> float | None:
    """Score the current champion on *today's* holdout so the comparison is apples to apples."""
    try:
        client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    except mlflow.exceptions.MlflowException:
        return None
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    return float(roc_auc_score(y, champion.predict_proba(X)[:, 1]))


def run(n_rows: int = 20_000, seed: int = 42, min_improvement: float = 0.002,
        min_auc: float = 0.70, data: pd.DataFrame | None = None) -> TrainResult:
    df = data if data is not None else generate(n_rows, seed)
    report = validate(df)
    if not report.passed:
        raise ValueError(f"data validation failed: {report.errors}")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    results: dict[str, tuple[str, str, dict[str, float], Pipeline]] = {}

    for name, estimator in candidate_models(seed).items():
        pipeline = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        with mlflow.start_run(run_name=name) as active:
            pipeline.fit(X_train, y_train)
            metrics = evaluate(pipeline, X_test, y_test)
            mlflow.log_params({"model_type": name, "n_rows": len(df), "seed": seed,
                               **{f"model__{k}": v for k, v in estimator.get_params().items()
                                  if isinstance(v, (int, float, str, bool)) or v is None}})
            mlflow.log_metrics(metrics)
            mlflow.log_dict({"positive_rate": float(y.mean()), "rows": len(df)}, "data_profile.json")
            signature = infer_signature(X_test.head(50), pipeline.predict_proba(X_test.head(50)))
            model_info = mlflow.sklearn.log_model(pipeline, name="model", signature=signature,
                                     input_example=X_test.head(3),
                                     skops_trusted_types=SKOPS_TRUSTED_TYPES)
            results[name] = (active.info.run_id, model_info.model_uri, metrics, pipeline)
            logger.info("%s: %s", name, {k: round(v, 4) for k, v in metrics.items()})

    best_name = max(results, key=lambda k: results[k][2]["roc_auc"])
    run_id, model_uri, best_metrics, best_pipeline = results[best_name]
    threshold, best_f1 = tune_threshold(best_pipeline, X_test, y_test)
    best_metrics = {**best_metrics, "f1_at_tuned_threshold": best_f1}

    version = str(mlflow.register_model(model_uri, MODEL_NAME).version)
    client.set_model_version_tag(MODEL_NAME, version, "model_type", best_name)
    client.set_model_version_tag(MODEL_NAME, version, "roc_auc", f"{best_metrics['roc_auc']:.4f}")
    client.set_model_version_tag(MODEL_NAME, version, "decision_threshold", f"{threshold:.2f}")

    champion_auc = _champion_auc(client, X_test, y_test)
    if best_metrics["roc_auc"] < min_auc:
        promoted, reason = False, f"AUC {best_metrics['roc_auc']:.4f} below floor {min_auc}"
    elif champion_auc is None:
        promoted, reason = True, "no existing champion"
    elif best_metrics["roc_auc"] >= champion_auc + min_improvement:
        promoted, reason = True, (f"challenger AUC {best_metrics['roc_auc']:.4f} beats champion "
                                  f"{champion_auc:.4f} by >= {min_improvement}")
    else:
        promoted, reason = False, (f"challenger AUC {best_metrics['roc_auc']:.4f} does not beat champion "
                                   f"{champion_auc:.4f} by {min_improvement}")

    if promoted:
        client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    client.set_model_version_tag(MODEL_NAME, version, "promotion_decision", reason)
    logger.info("registered %s v%s (%s); promoted=%s: %s", MODEL_NAME, version, best_name, promoted, reason)

    return TrainResult(best_name, threshold, run_id, str(version), best_metrics, promoted, reason)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train churn models and manage the champion alias")
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-improvement", type=float, default=0.002)
    args = parser.parse_args()
    np.random.seed(args.seed)
    result = run(args.rows, args.seed, args.min_improvement)
    print(json.dumps({**result.__dict__, "metrics": {k: round(v, 4) for k, v in result.metrics.items()}},
                     indent=2))


if __name__ == "__main__":
    main()
