"""Re-run CNN-attention SHAP analysis for KDD99 and CIC-IDS2017."""

import os
import warnings

import numpy as np

from evaluate import shap_deep_explainer
from preprocess import load_cicids, load_kdd99
from train_deep import run_cnn_attention

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
np.random.seed(42)

for tag, load_fn in [
    ("KDD99-multiclass", lambda: load_kdd99(binary=False)),
    ("CICIDS-2017", load_cicids),
]:
    print(f"\n{'=' * 50}\n{tag}\n{'=' * 50}")
    try:
        train_features, test_features, train_labels, _, feature_names, class_names = (
            load_fn()
        )
    except FileNotFoundError as error:
        print(f"  Skipped: {error}")
        continue

    deep_model, _, _, _ = run_cnn_attention(
        train_features,
        train_labels,
        test_features,
        class_names,
        tag,
    )
    shap_deep_explainer(
        deep_model,
        train_features,
        test_features,
        feature_names,
        tag,
    )

print("\nDone.")