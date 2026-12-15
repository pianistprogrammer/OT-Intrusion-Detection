"""
smoke_test.py — End-to-end pipeline test using synthetic data.

Validates that all modules work correctly without real datasets.
Run: uv run python smoke_test.py

This is NOT for paper results — use run_all.py with real data.
"""
import numpy as np
import warnings
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

from config import SEED, RESULTS_DIR
from utils import to_binary_attack_labels

np.random.seed(SEED)

print("=" * 60)
print("SMOKE TEST — synthetic data")
print("=" * 60)


# ── Synthetic dataset helper ───────────────────────────────────────────────

def make_synthetic(n_samples=2000, n_features=41, n_classes=5):
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    # Inject signal: class-specific offsets in first few features
    y = rng.integers(0, n_classes, size=n_samples)
    for c in range(n_classes):
        mask = y == c
        X[mask, :3] += c * 0.8
    class_names = [f"class_{i}" for i in range(n_classes)]
    feat_names = [f"feature_{i}" for i in range(n_features)]
    split = int(0.8 * n_samples)
    return (X[:split], X[split:], y[:split], y[split:], feat_names, class_names)


X_train, X_test, y_train, y_test, feat_names, class_names = make_synthetic()
n_classes = len(class_names)
print(f"\nSynthetic data: train={X_train.shape}, test={X_test.shape}, classes={n_classes}")

# ── 1. Baseline CV ─────────────────────────────────────────────────────────
from train_baselines import run_baseline_cv, fit_final_baselines
print("\n[1] Baseline CV ...")
cv_results = run_baseline_cv(X_train, y_train, n_classes=n_classes, include_svm=False)
print("  CV results collected for:", list(cv_results.keys()))

# ── 2. CNN-attention classifier ────────────────────────────────────────────
from train_deep import run_cnn_attention
print("\n[2] CNN-attention training (5 epochs for speed) ...")
_, cah_pred, _, _ = run_cnn_attention(
    X_train,
    y_train,
    X_test,
    class_names,
    "SmokeTest",
    epochs=5,
    verbose=0,
)
print("  CNN-attention predictions shape:", cah_pred.shape)

# ── 3. Autoencoder ─────────────────────────────────────────────────────────
from train_deep import run_autoencoder
y_bin_train = to_binary_attack_labels(y_train, ["normal", *class_names[1:]])
y_bin_test = to_binary_attack_labels(y_test, ["normal", *class_names[1:]])
print("\n[3] Autoencoder (5 epochs) ...")
_, _, ae_threshold, ae_pred = run_autoencoder(
    X_train,
    y_bin_train,
    X_test,
    y_bin_test,
    "SmokeTest",
    epochs=5,
    verbose=0,
)
print(f"  Threshold: {ae_threshold:.6f}, pred shape: {ae_pred.shape}")

# ── 4. Final ML models ──────────────────────────────────────────────────────
print("\n[4] Fit final ML models ...")
fitted_ml, scaler = fit_final_baselines(X_train, y_train,
                                         n_classes=n_classes, include_svm=False)
test_features_scaled = scaler.transform(X_test)

# ── 5. Evaluate ─────────────────────────────────────────────────────────────
from evaluate import evaluate_all
print("\n[5] Evaluating + plotting confusion matrices ...")
evaluate_all(fitted_ml, test_features_scaled, y_test, class_names,
             "SmokeTest", task="multiclass")

# ── 6. SHAP (tree) ──────────────────────────────────────────────────────────
from evaluate import shap_tree_explainer
print("\n[6] SHAP (XGBoost) ...")
shap_tree_explainer(fitted_ml["XGBoost"], test_features_scaled,
                    feat_names, "XGBoost", "SmokeTest", n_samples=200)

# ── 7. Stats ────────────────────────────────────────────────────────────────
from stats import run_statistical_tests
print("\n[7] Statistical tests ...")
cv_f1 = {name: df["f1"].tolist() for name, df in cv_results.items()}
if len(cv_f1) >= 2:
    run_statistical_tests(cv_f1)
else:
    print("  Skipped (need ≥2 models)")

print(f"\n✓ Smoke test passed. Outputs saved to: {RESULTS_DIR}")
