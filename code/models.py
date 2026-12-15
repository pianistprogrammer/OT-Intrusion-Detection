"""Deep classifiers and normal-only autoencoder models."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Conv1D, MaxPooling1D,
    BatchNormalization, MultiHeadAttention, GlobalAveragePooling1D,
    LayerNormalization, Add, Flatten, LSTM, Layer,
)
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from config import (
    SEED, BATCH_SIZE, EPOCHS, PATIENCE, LEARNING_RATE, set_global_seed,
)
from progress import progress

tf.random.set_seed(SEED)


class FeaturePositionEmbedding(Layer):
    """Learn one embedding for each fixed tabular feature position."""

    def build(self, input_shape):
        self.position_embeddings = self.add_weight(
            name="embeddings",
            shape=(1, int(input_shape[1]), int(input_shape[2])),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        return inputs + self.position_embeddings


# ── Deep classifiers ──────────────────────────────────────────────────────────

DEEP_VARIANTS = (
    "mlp",
    "cnn",
    "lstm",
    "cnn_lstm",
    "attention",
    "transformer",
    "cnn_attention",
)


def build_cnn_attention(
    input_dim: int,
    n_classes: int,
    n_heads: int = 4,
    variant: str = "cnn_attention",
    seed: int = SEED,
    learning_rate: float = LEARNING_RATE,
    dense_units: tuple[int, int] = (128, 64),
    classifier_dropout: float = 0.4,
    recurrent_units: int = 64,
):
    """
    Build one of four matched ablation variants.

    All variants use the same dense classification head. The convolutional and
    attention stages are enabled independently so their contributions can be
    measured on identical data splits.
    """
    if variant not in DEEP_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {DEEP_VARIANTS}")

    set_global_seed(seed)
    inputs = Input(shape=(input_dim, 1), name="feature_input")

    if variant == "mlp":
        x = Flatten(name="input_flatten")(inputs)
    elif variant in {"lstm", "cnn_lstm"}:
        x = inputs
        if variant == "cnn_lstm":
            x = Conv1D(64, 3, activation="relu", padding="same", name="conv1")(x)
            x = BatchNormalization(name="bn1")(x)
            x = MaxPooling1D(pool_size=2, name="pool1")(x)
            x = Dropout(0.3, name="drop1")(x)
        x = LSTM(recurrent_units, name="lstm")(x)
    elif variant == "transformer":
        x = Dense(128, activation=None, name="feature_projection")(inputs)
        x = FeaturePositionEmbedding(name="position_embedding")(x)
        attention_output = MultiHeadAttention(
            num_heads=n_heads,
            key_dim=32,
            dropout=0.1,
            name="mha",
        )(x, x)
        x = LayerNormalization(name="attention_norm")(
            Add(name="attention_residual")([x, attention_output])
        )
        feed_forward = Dense(256, activation="relu", name="ffn_expand")(x)
        feed_forward = Dropout(0.1, name="ffn_dropout")(feed_forward)
        feed_forward = Dense(128, name="ffn_project")(feed_forward)
        x = LayerNormalization(name="ffn_norm")(
            Add(name="ffn_residual")([x, feed_forward])
        )
        x = GlobalAveragePooling1D(name="gap")(x)
    else:
        x = inputs
        if variant in {"cnn", "cnn_attention"}:
            x = Conv1D(64, 3, activation="relu", padding="same", name="conv1")(x)
            x = BatchNormalization(name="bn1")(x)
            x = Conv1D(128, 3, activation="relu", padding="same", name="conv2")(x)
            x = BatchNormalization(name="bn2")(x)
            x = MaxPooling1D(pool_size=2, name="pool1")(x)
            x = Dropout(0.3, name="drop1")(x)
        else:
            x = Dense(128, activation="relu", name="feature_projection")(x)

        if variant in {"attention", "cnn_attention"}:
            attention_output = MultiHeadAttention(
                num_heads=n_heads, key_dim=32, name="mha"
            )(x, x)
            x = Add(name="residual")([x, attention_output])
            x = LayerNormalization(name="layer_norm")(x)

        x = GlobalAveragePooling1D(name="gap")(x)

    x = Dense(dense_units[0], activation="relu", name="fc1")(x)
    x = Dropout(classifier_dropout, name="drop2")(x)
    x = Dense(dense_units[1], activation="relu", name="fc2")(x)

    activation = "sigmoid" if n_classes == 1 else "softmax"
    outputs = Dense(n_classes, activation=activation, name="output")(x)

    model = Model(inputs, outputs, name=variant)
    loss = "binary_crossentropy" if n_classes == 1 else "sparse_categorical_crossentropy"
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


class EpochProgress(Callback):
    """Emit flushed progress after each Keras epoch."""

    def __init__(self, label: str, total_epochs: int):
        super().__init__()
        self.label = label
        self.total_epochs = total_epochs

    def on_train_begin(self, logs=None):
        progress(f"deep training begin | {self.label} | total_epochs={self.total_epochs}")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        parts = [
            f"deep epoch {epoch + 1}/{self.total_epochs}",
            self.label,
        ]
        for key in ("loss", "val_loss", "accuracy", "val_accuracy"):
            value = logs.get(key)
            if value is not None:
                parts.append(f"{key}={float(value):.4f}")
        progress(" | ".join(parts))


def get_training_callbacks(
    patience: int = PATIENCE,
    progress_label: str | None = None,
    total_epochs: int = EPOCHS,
):
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=patience,
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=3, min_lr=1e-6, verbose=0),
    ]
    if progress_label is not None:
        callbacks.append(EpochProgress(progress_label, total_epochs))
    return callbacks


def train_deep_classifier(
    model,
    X_train,
    y_train,
    class_weight=None,
    *,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    patience: int = PATIENCE,
    verbose: int = 1,
    validation_data=None,
    progress_label: str | None = None,
):
    fit_validation = None
    if validation_data is not None:
        validation_features, validation_labels = validation_data
        fit_validation = (
            validation_features.reshape(
                validation_features.shape[0], validation_features.shape[1], 1
            ),
            validation_labels,
        )

    import tensorflow as tf

    x_reshaped = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

    if fit_validation is None:
        n_val = int(len(x_reshaped) * 0.1)
        x_reshaped, x_val = x_reshaped[n_val:], x_reshaped[:n_val]
        y_train, y_val = y_train[n_val:], y_train[:n_val]
        fit_validation = (x_val, y_val)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_reshaped, y_train))
        .batch(batch_size)
        .prefetch(1)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices(fit_validation)
        .batch(batch_size)
        .prefetch(1)
    )

    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        class_weight=class_weight,
        callbacks=get_training_callbacks(patience, progress_label, epochs),
        verbose=verbose,
    )
    return history


def predict_cnn_attention(model, X):
    proba = model.predict(X.reshape(X.shape[0], X.shape[1], 1), verbose=0)
    if proba.shape[1] == 1:
        y_pred = (proba.squeeze() > 0.5).astype(int)
        proba_full = np.column_stack([1 - proba.squeeze(), proba.squeeze()])
    else:
        y_pred = np.argmax(proba, axis=1)
        proba_full = proba
    return y_pred, proba_full


# ── Autoencoder ───────────────────────────────────────────────────────────────

def build_autoencoder(input_dim: int, encoding_dim: int = 32):
    """
    Dense autoencoder trained exclusively on normal traffic.
    Reconstruction MSE serves as an anomaly score:
      high MSE → sample looks unlike normal traffic → likely an attack.
    """
    enc_input = Input(shape=(input_dim,), name="ae_input")
    x = Dense(128, activation="relu", name="enc1")(enc_input)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Dense(64, activation="relu", name="enc2")(x)
    encoded = Dense(encoding_dim, activation="relu", name="bottleneck")(x)

    x = Dense(64, activation="relu", name="dec1")(encoded)
    x = Dense(128, activation="relu", name="dec2")(x)
    decoded = Dense(input_dim, activation="linear", name="ae_output")(x)

    autoencoder = Model(enc_input, decoded, name="Autoencoder")
    encoder_model = Model(enc_input, encoded, name="Encoder")
    autoencoder.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss="mse")
    return autoencoder, encoder_model


def train_autoencoder(
    train_features: np.ndarray,
    train_labels_binary: np.ndarray | None = None,
    *,
    validation_normal: np.ndarray | None = None,
    epochs: int = 30,
    batch_size: int = BATCH_SIZE,
    patience: int = 5,
    verbose: int = 1,
    progress_label: str | None = None,
):
    """Train on normal traffic, with an optional disjoint normal validation set."""
    if train_labels_binary is None:
        normal_train = train_features
    else:
        normal_train = train_features[train_labels_binary == 0]

    ae, enc = build_autoencoder(train_features.shape[1])
    fit_validation = None
    validation_split = 0.1
    if validation_normal is not None:
        fit_validation = (validation_normal, validation_normal)
        validation_split = 0.0

    ae.fit(
        normal_train, normal_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        validation_data=fit_validation,
        callbacks=[
            EarlyStopping(patience=patience, restore_best_weights=True, verbose=0),
            *([EpochProgress(progress_label, epochs)] if progress_label is not None else []),
        ],
        verbose=verbose,
    )
    return ae, enc


def get_anomaly_scores(ae_model, features: np.ndarray) -> np.ndarray:
    """Per-sample MSE reconstruction error."""
    reconstructed = ae_model.predict(features, verbose=0)
    return np.mean(np.square(features - reconstructed), axis=1)


def compute_ae_threshold(
    ae_model,
    calibration_features: np.ndarray,
    calibration_labels_binary: np.ndarray | None = None,
    percentile: float = 95.0,
) -> float:
    """Calibrate a threshold from normal samples not used to fit the model."""
    if calibration_labels_binary is None:
        normal_calibration = calibration_features
    else:
        normal_calibration = calibration_features[calibration_labels_binary == 0]
    scores = get_anomaly_scores(ae_model, normal_calibration)
    return float(np.percentile(scores, percentile))
