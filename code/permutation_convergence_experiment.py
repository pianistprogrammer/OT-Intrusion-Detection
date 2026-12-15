"""Reviewer-requested permutation + convergence diagnostic (CIC-IDS 2017).

Replicates the matched-protocol deep fit exactly (per-fold scaler, stratified
10% inner early-stopping split seeded by model_seed, balanced class weights
from the inner training subset, tuned hyperparameters, unshuffled tf.data
batches, EarlyStopping/ReduceLROnPlateau callbacks) but retains the Keras
history, epochs run, and per-class validation metrics that the campaign code
discarded. CNN--attention is additionally trained on permuted feature orders
(same folds, same per-fit seeds); permutations are generated with
default_rng(20261215) and stored alongside the results.

Usage (single environment, e.g. .venv-metal):
  python code/permutation_convergence_experiment.py \
      --models cnn_attention cnn lstm mlp --folds 1 2 3 4 5
Completed runs (run.json present) are skipped on rerun.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
os.environ.setdefault("OMP_NUM_THREADS", "6")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from config import set_global_seed
from models import build_cnn_attention, predict_cnn_attention, train_deep_classifier
from preprocess import load_cicids

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "reviewer2_work" / "perm_conv"
TUNED = BASE / "results/experiments/pilots/publication_v1/cicids/tuning"


def tuned_params(model_key: str) -> dict:
    cfg = json.loads((TUNED / model_key / "seed_42/results/best_model_config.json").read_text())
    return cfg["model_params"][model_key]


def fit_and_capture(variant, x_train, y_train, x_val, y_val, model_seed, params):
    from sklearn.metrics import f1_score
    tf.keras.backend.clear_session()
    set_global_seed(model_seed)
    itr_x, iva_x, itr_y, iva_y = train_test_split(
        x_train, y_train, test_size=0.1, random_state=model_seed, stratify=y_train
    )
    classes = np.unique(itr_y)
    weights = compute_class_weight("balanced", classes=classes, y=itr_y)
    class_weights = dict(zip(classes.tolist(), weights.tolist()))
    model = build_cnn_attention(x_train.shape[1], len(classes), variant=variant,
                                seed=model_seed, **params)
    started = time.perf_counter()
    history = train_deep_classifier(
        model, itr_x, itr_y, class_weight=class_weights, epochs=50, batch_size=256,
        patience=7, verbose=0, validation_data=(iva_x, iva_y),
        progress_label=f"model={variant} seed={model_seed}",
    )
    train_seconds = time.perf_counter() - started
    hist = history.history
    epochs_run = len(hist["loss"])
    best_epoch = int(np.argmin(hist["val_loss"])) + 1
    pred, proba = predict_cnn_attention(model, x_val)
    labels = list(range(len(classes)))
    report = classification_report(y_val, pred, labels=labels, output_dict=True, zero_division=0)
    per_class = []
    for i, c in enumerate(classes):
        r = report[str(int(c))]
        per_class.append({"class_index": int(c), "precision": r["precision"],
                          "recall": r["recall"], "f1": r["f1-score"], "support": r["support"]})
    return {
        "history": hist, "epochs_run": epochs_run, "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "f1_macro": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "accuracy": float(np.mean(pred == y_val)),
        "per_class": per_class,
        "final_val_loss": float(hist["val_loss"][-1]),
        "best_val_loss": float(np.min(hist["val_loss"])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cnn_attention", "cnn", "lstm", "mlp"])
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--perms", nargs="*", type=int, default=[1, 2, 3],
                    help="random permutation ids for cnn_attention (original always included)")
    ap.add_argument("--split-seed", type=int, default=42)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    x_all, _, y_all, _, feature_names, class_names = load_cicids(scale=False)
    n_features = x_all.shape[1]
    rng = np.random.default_rng(20261215)
    orders = {"original": np.arange(n_features)}
    for p in args.perms:
        orders[f"perm{p}"] = rng.permutation(n_features)
    (OUT / "permutations.json").write_text(json.dumps(
        {k: v.tolist() for k, v in orders.items()}, indent=1))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.split_seed)
    folds = list(skf.split(x_all, y_all))

    jobs = []
    for model in args.models:
        job_orders = orders if model == "cnn_attention" else {"original": orders["original"]}
        for order_name in job_orders:
            for fold in args.folds:
                jobs.append((model, order_name, fold))

    for model, order_name, fold in jobs:
        run_dir = OUT / f"{model}_{order_name}_fold{fold}"
        if (run_dir / "run.json").exists():
            print(f"skip {model} {order_name} fold{fold}", flush=True)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        train_idx, val_idx = folds[fold - 1]
        order = orders[order_name]
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_all[train_idx][:, order]).astype(np.float32)
        x_va = scaler.transform(x_all[val_idx][:, order]).astype(np.float32)
        model_seed = args.split_seed + 100 * fold
        params = tuned_params(model)
        print(f"START {model} {order_name} fold{fold} seed={model_seed} params={params}", flush=True)
        t0 = time.time()
        res = fit_and_capture(model, x_tr, y_all[train_idx], x_va, y_all[val_idx],
                              model_seed, params)
        hist_df = pd.DataFrame({k: v[:res["epochs_run"]] for k, v in res["history"].items()
                                if k in ("loss", "val_loss", "accuracy", "val_accuracy", "lr")})
        hist_df.to_csv(run_dir / "history.csv", index_label="epoch")
        pd.DataFrame(res["per_class"]).assign(
            class_name=lambda d: d["class_index"].map(lambda i: class_names[int(i)])
        ).to_csv(run_dir / "per_class.csv", index=False)
        run = {"model": model, "order": order_name, "fold": fold,
               "split_seed": args.split_seed, "model_seed": model_seed,
               "params": params, "epochs_run": res["epochs_run"],
               "best_epoch": res["best_epoch"], "train_seconds": res["train_seconds"],
               "wall_seconds": time.time() - t0, "f1_macro": res["f1_macro"],
               "accuracy": res["accuracy"], "final_val_loss": res["final_val_loss"],
               "best_val_loss": res["best_val_loss"],
               "permutation": order.tolist() if order_name != "original" else None}
        (run_dir / "run.json").write_text(json.dumps(run, indent=1))
        print(f"DONE {model} {order_name} fold{fold}: epochs={res['epochs_run']} "
              f"best={res['best_epoch']} f1={res['f1_macro']:.4f} "
              f"train_s={res['train_seconds']:.0f}", flush=True)


if __name__ == "__main__":
    from models import DEEP_VARIANTS  # noqa: F401  (validate imports early)
    main()
