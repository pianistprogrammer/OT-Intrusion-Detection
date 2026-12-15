"""
Baseline ML models: Logistic Regression, SVM, Random Forest, XGBoost.
Each model trained with 5-fold stratified cross-validation.
"""
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from config import SEED, N_FOLDS
from utils import cross_validate_model


# ── Model factories ───────────────────────────────────────────────────────────

SVM_NAME = "SVM (RBF)"
N_JOBS = max(1, int(os.environ.get("THREADS", "1")))


def _make_lr(regularization=1.0, max_iter=1000):
    return LogisticRegression(
        C=regularization,
        max_iter=max_iter,
        random_state=SEED,
        n_jobs=N_JOBS,
    )


def _make_svm(regularization=1.0, gamma="scale"):
    return SVC(
        C=regularization,
        kernel="rbf",
        gamma=gamma,
        probability=True,
        random_state=SEED,
    )


def _make_rf(
    n_estimators=100,
    min_samples_leaf=1,
    max_features="sqrt",
    max_depth=None,
):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        max_depth=max_depth,
        random_state=SEED,
        n_jobs=N_JOBS,
        class_weight="balanced",
    )


def _make_xgb(
    n_classes=2,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    min_child_weight=1,
    subsample=1.0,
    colsample_bytree=1.0,
):
    objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
    return XGBClassifier(
        objective=objective,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        use_label_encoder=False,
        eval_metric="logloss" if n_classes == 2 else "mlogloss",
        random_state=SEED,
        n_jobs=N_JOBS,
        verbosity=0,
    )


def get_baseline_factories(n_classes=2, include_svm=True, model_params=None):
    """Return fresh-estimator factories for controlled experiments."""
    parameters = model_params or {}
    factories = {
        "Logistic Regression": lambda: _make_lr(**parameters.get("logistic", {})),
        SVM_NAME: lambda: _make_svm(**parameters.get("svm", {})),
        "Random Forest": lambda: _make_rf(**parameters.get("random_forest", {})),
    }
    if not include_svm:
        factories.pop(SVM_NAME, None)
    factories["XGBoost"] = lambda: _make_xgb(
        n_classes, **parameters.get("xgboost", {})
    )
    return factories


def run_baseline_cv(X, y, n_classes=2, include_svm=True):
    """
    Returns cv_results: {model_name: cv_df}
    Also fits final models on full training data and returns them.
    """
    factories = get_baseline_factories(n_classes, include_svm)

    print("\n── Cross-Validation (ML baselines) ──")
    cv_results = {}
    for name, make_fn in factories.items():
        cv_results[name] = cross_validate_model(make_fn, X, y,
                                                 n_splits=N_FOLDS, model_name=name)
    return cv_results


def fit_final_baselines(X_train, y_train, n_classes=2, include_svm=True):
    """Fit on full training set for final evaluation (confusion matrix, SHAP, etc.)."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(X_train)

    factories = get_baseline_factories(n_classes, include_svm)

    fitted = {}
    for name, make_fn in factories.items():
        clf = make_fn()
        clf.fit(train_features_scaled, y_train)
        fitted[name] = clf
    return fitted, scaler
