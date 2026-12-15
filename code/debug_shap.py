"""
debug_shap.py — diagnose SHAP value shapes for the CNN-attention classifier.
"""
import os, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
import numpy as np
import shap
import tensorflow as tf

from preprocess import load_kdd99

X_train, X_test, y_train, y_test, feat_names, class_names = load_kdd99(binary=False)
from train_deep import run_cnn_attention
model, _, _, _ = run_cnn_attention(
    X_train, y_train, X_test, class_names, "debug"
)

n_feat = X_train.shape[1]
rng = np.random.default_rng(42)
bg  = X_train[rng.choice(len(X_train), 50, replace=False)].reshape(-1, n_feat, 1).astype(np.float32)
te  = X_test[rng.choice(len(X_test),  100, replace=False)].reshape(-1, n_feat, 1).astype(np.float32)

tf.experimental.numpy.experimental_enable_numpy_behavior()
explainer = shap.GradientExplainer(model, bg)
sv = explainer.shap_values(te)

print("type(sv):", type(sv))
if isinstance(sv, list):
    print("len(sv):", len(sv))
    for i, s in enumerate(sv):
        print(f"  sv[{i}].shape:", np.array(s).shape)
else:
    print("sv.shape:", np.array(sv).shape)
print("te.shape:", te.shape)
print("n_feat:", n_feat)
