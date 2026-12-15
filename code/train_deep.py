"""Training helpers for deep classifiers and anomaly detectors."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from models import (
    build_cnn_attention, train_deep_classifier, predict_cnn_attention,
    build_autoencoder, train_autoencoder,
    get_anomaly_scores, compute_ae_threshold,
)
from utils import plot_training_history
from config import BATCH_SIZE, EPOCHS, PATIENCE, SEED, FIGURES_DIR


def run_cnn_attention(
    X_train,
    y_train,
    X_test,
    class_names,
    dataset_tag,
    *,
    variant="cnn_attention",
    seed=SEED,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    patience=PATIENCE,
    plot_history=True,
    verbose=1,
    validation_data=None,
):
    """Train and evaluate one configurable deep-classifier variant."""
    n_classes = len(class_names)
    n_features = X_train.shape[1]

    # Class weights for imbalanced datasets
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes.tolist(), weights.tolist()))

    # Binary uses a single output neuron
    model_n_classes = 1 if n_classes == 2 else n_classes
    model = build_cnn_attention(
        n_features, model_n_classes, variant=variant, seed=seed
    )
    display_name = variant.replace("_", " ").title()
    print(f"\n── {display_name} ({dataset_tag}) ── {model.count_params():,} params")
    model.summary(print_fn=lambda x: None)  # suppress verbose keras output

    history = train_deep_classifier(
        model,
        X_train,
        y_train,
        class_weight=class_weight_dict,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        verbose=verbose,
        validation_data=validation_data,
    )
    if plot_history:
        plot_training_history(
            history,
            f"{display_name} {dataset_tag}",
            save_name=f"{variant}_{dataset_tag}_history.png",
        )

    y_pred, y_proba = predict_cnn_attention(model, X_test)
    return model, y_pred, y_proba, history


def run_autoencoder(
    X_train,
    y_train_binary,
    X_test,
    y_test_binary,
    dataset_tag,
    percentile=95.0,
    *,
    calibration_size=0.2,
    seed=SEED,
    epochs=30,
    batch_size=BATCH_SIZE,
    patience=5,
    verbose=1,
):
    """
    Train autoencoder on normal traffic.
    Returns: ae_model, anomaly_scores_test, threshold, ae_binary_pred
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"\n── Autoencoder ({dataset_tag}) ──")
    normal_features = X_train[y_train_binary == 0]
    if len(normal_features) < 2:
        raise ValueError("Autoencoder evaluation requires at least two normal training samples")
    normal_train, normal_calibration = train_test_split(
        normal_features,
        test_size=calibration_size,
        random_state=seed,
        shuffle=True,
    )
    ae_model, _ = train_autoencoder(
        normal_train,
        validation_normal=normal_calibration,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        verbose=verbose,
    )

    scores_test = get_anomaly_scores(ae_model, X_test)
    threshold = compute_ae_threshold(
        ae_model,
        normal_calibration,
        percentile=percentile,
    )
    ae_binary_pred = (scores_test > threshold).astype(int)

    # Visualise reconstruction error distributions
    _, ax = plt.subplots(figsize=(9, 5))
    normal_scores = scores_test[y_test_binary == 0]
    attack_scores = scores_test[y_test_binary == 1]

    # Clip x-axis to 99th percentile to avoid outliers collapsing the view
    x_max = np.percentile(np.concatenate([normal_scores, attack_scores]), 99)
    normal_clipped = normal_scores[normal_scores <= x_max]
    attack_clipped = attack_scores[attack_scores <= x_max]

    ax.hist(normal_clipped, bins=60, alpha=0.65, label="Normal", density=True, color="steelblue")
    ax.hist(attack_clipped, bins=60, alpha=0.65, label="Attack", density=True, color="tomato")
    ax.axvline(threshold, color="black", linestyle="--", lw=2,
               label=f"Threshold ({percentile}th %-ile normal)")
    ax.set_xlim(left=0, right=x_max)
    ax.set_yscale("log")
    ax.set_xlabel("Reconstruction MSE")
    ax.set_ylabel("Density")
    ax.set_title(f"Autoencoder Anomaly Score — {dataset_tag}", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    path_png = FIGURES_DIR / f"ae_{dataset_tag}_score_dist.png"
    path_pdf = FIGURES_DIR / f"ae_{dataset_tag}_score_dist.pdf"
    plt.savefig(path_png, dpi=300, bbox_inches="tight")
    plt.savefig(path_pdf, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path_png}")
    print(f"  Threshold: {threshold:.6f}")

    return ae_model, scores_test, threshold, ae_binary_pred
