"""Failure-probability models: logistic baseline, random forest, HistGB.

Failures are rare (~a few percent of test runs), so PR-AUC (average
precision) is the headline metric alongside ROC-AUC; accuracy would be
meaningless. Model selection uses the temporal validation split only --
never the held-out future commits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES


def build_models(seed: int = 42) -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120, max_depth=14, min_samples_leaf=5,
            n_jobs=-1, random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            min_samples_leaf=40, random_state=seed,
        ),
    }


def _metrics(y_true: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
    }


def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame,
                       seed: int = 42) -> dict:
    """Train all models on past commits; evaluate on future commits.

    A temporal validation slice (last 20% of train commits) picks the
    winner by PR-AUC; the winner is refit on all of train before the
    held-out evaluation.
    """
    commits = np.sort(train["commit_id"].unique())
    cut = int(len(commits) * 0.8)
    val_ids = set(commits[cut:])
    fit = train[~train["commit_id"].isin(val_ids)]
    val = train[train["commit_id"].isin(val_ids)]

    results: dict = {"models": {}}
    best_name, best_pr = None, -1.0
    for name, model in build_models(seed).items():
        model.fit(fit[FEATURES], fit["failed"])
        val_p = model.predict_proba(val[FEATURES])[:, 1]
        val_m = _metrics(val["failed"].to_numpy(), val_p)
        results["models"][name] = {"validation": val_m}
        if val_m["pr_auc"] > best_pr:
            best_name, best_pr = name, val_m["pr_auc"]

    # Refit every model on the full training period and report held-out
    # metrics for comparison; the winner was already chosen on validation
    # above, so the held-out numbers are reporting, not selection.
    predictions = {}
    fitted = {}
    for name, model in build_models(seed).items():
        model.fit(train[FEATURES], train["failed"])
        p = model.predict_proba(test[FEATURES])[:, 1]
        predictions[name] = p
        fitted[name] = model
        results["models"][name]["held_out"] = _metrics(test["failed"].to_numpy(), p)
    results["selected_model"] = best_name
    results["test_predictions"] = predictions[best_name]
    results["all_test_predictions"] = predictions
    results["model"] = fitted[best_name]
    return results


def feature_importance(model, test: pd.DataFrame, seed: int = 42,
                       max_rows: int = 30_000) -> list[dict]:
    sample = test.sample(n=min(max_rows, len(test)), random_state=seed)
    result = permutation_importance(
        model, sample[FEATURES], sample["failed"],
        scoring="average_precision", n_repeats=3, random_state=seed, n_jobs=-1,
    )
    order = np.argsort(-result.importances_mean)
    return [
        {"feature": FEATURES[i],
         "pr_auc_drop": round(float(result.importances_mean[i]), 4)}
        for i in order
    ]
