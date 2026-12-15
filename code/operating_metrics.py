"""Operating-point and resource metrics shared by experiment protocols."""

from __future__ import annotations

import pickle
import resource
import sys

import numpy as np


def recall_at_fixed_fpr(
    labels_binary: np.ndarray,
    scores: np.ndarray,
    targets: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> dict[str, float]:
    """Return the highest empirical recall attainable without exceeding each FPR."""
    labels = np.asarray(labels_binary)
    score_values = np.asarray(scores, dtype=float)
    if len(np.unique(labels)) != 2:
        return {metric_name(target): np.nan for target in targets}

    normal_scores = score_values[labels == 0]
    attack_scores = score_values[labels == 1]
    thresholds = np.concatenate(([np.inf], np.unique(score_values)[::-1]))
    false_positive_rates = np.array(
        [np.mean(normal_scores >= threshold) for threshold in thresholds]
    )
    true_positive_rates = np.array(
        [np.mean(attack_scores >= threshold) for threshold in thresholds]
    )
    metrics = {}
    for target in targets:
        eligible = true_positive_rates[false_positive_rates <= target]
        metrics[metric_name(target)] = float(eligible.max()) if len(eligible) else 0.0
    return metrics


def metric_name(target: float) -> str:
    """Create a stable CSV column name for a false-positive-rate target."""
    percentage = target * 100
    text = f"{percentage:g}".replace(".", "p")
    return f"recall_at_{text}pct_fpr"


def model_size_bytes(model) -> int:
    """Estimate persisted model size consistently across Keras and sklearn models."""
    if hasattr(model, "get_weights"):
        return int(sum(np.asarray(weight).nbytes for weight in model.get_weights()))
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def trainable_parameter_count(model) -> float:
    """Return a meaningful trainable parameter count when the model exposes one."""
    if hasattr(model, "count_params"):
        return float(model.count_params())
    if hasattr(model, "coef_"):
        count = np.asarray(model.coef_).size
        if hasattr(model, "intercept_"):
            count += np.asarray(model.intercept_).size
        return float(count)
    return np.nan


def process_peak_rss_mb() -> float:
    """Return peak resident memory for the current experiment process."""
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return peak / (1024 * 1024)
    return peak / 1024


def model_flops(model) -> float:
    """Estimate single-sample forward-pass FLOPs for TensorFlow models."""
    if not hasattr(model, "inputs") or not model.inputs:
        return np.nan
    try:
        import tensorflow as tf
        from tensorflow.python.framework.convert_to_constants import (
            convert_variables_to_constants_v2_as_graph,
        )

        input_spec = tf.TensorSpec(
            [1, *model.input_shape[1:]],
            dtype=model.inputs[0].dtype,
        )
        concrete = tf.function(lambda features: model(features, training=False))
        concrete = concrete.get_concrete_function(input_spec)
        _, graph_def = convert_variables_to_constants_v2_as_graph(concrete)
        with tf.Graph().as_default() as graph:
            tf.graph_util.import_graph_def(graph_def, name="")
            options = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            options["output"] = "none"
            profile = tf.compat.v1.profiler.profile(graph, options=options)
        return float(profile.total_float_ops) if profile is not None else np.nan
    except (AttributeError, TypeError, ValueError):
        return np.nan


def resource_metrics(model, inference_seconds: float, sample_count: int) -> dict[str, float]:
    """Summarize model size, throughput, parameter count, and process peak RSS."""
    throughput = sample_count / inference_seconds if inference_seconds > 0 else np.inf
    return {
        "parameters": trainable_parameter_count(model),
        "flops_per_sample": model_flops(model),
        "model_size_bytes": float(model_size_bytes(model)),
        "throughput_samples_per_second": float(throughput),
        "process_peak_rss_mb": process_peak_rss_mb(),
    }
