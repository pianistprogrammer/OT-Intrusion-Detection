#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

trap 'printf "\nChunk failed at line %s. Rerun this script to resume.\n" "$LINENO" >&2' ERR

CURRENT_CHUNK_PID=""
ACTIVE_CHUNK_PIDS=()
ACTIVE_CHUNK_LABELS=()

descendant_pids() {
    local parent="$1"
    local child
    while IFS= read -r child; do
        [[ -n "$child" ]] || continue
        printf '%s\n' "$child"
        descendant_pids "$child"
    done < <(pgrep -P "$parent" 2>/dev/null || true)
}

stop_process_tree() {
    local root_pid="$1"
    local descendants

    if [[ -z "$root_pid" ]]; then
        return
    fi

    descendants="$(descendant_pids "$root_pid" | sort -ru || true)"
    kill -TERM "$root_pid" $descendants 2>/dev/null || true
    sleep 2

    descendants="$(descendant_pids "$root_pid" | sort -ru || true)"
    kill -KILL "$root_pid" $descendants 2>/dev/null || true
}

handle_interrupt() {
    trap - INT TERM ERR
    printf '\nInterrupt received. Stopping active chunk...\n' >&2
    stop_process_tree "$CURRENT_CHUNK_PID"
    local pid
    for pid in "${ACTIVE_CHUNK_PIDS[@]-}"; do
        stop_process_tree "$pid"
    done
    printf 'Stopped. Rerun this script to resume from the next incomplete chunk.\n' >&2
    exit 130
}

trap handle_interrupt INT TERM

usage() {
    cat <<'EOF'
Usage: ./run_pilot_experiments.sh [nslkdd|kdd99|cicids|unsw_nb15|all]

Runs sequential, resumable experiment chunks for:
  1. Matched cross-validation
  2. Calibrated anomaly detection
  3. Leave-one-attack-family-out evaluation
    4. Validation-tuned classifier/autoencoder fusion

Completed chunks contain a .complete marker and are skipped on rerun.
Interrupted chunks restart individually; completed work is preserved.

Environment overrides:
  PYTHON_BIN=/path/to/python3
    IDS_DATA_DIR=/Volumes/AI/Datasets/Samuel-Paper
    MAX_SAMPLES=2000      # 0 uses each full training dataset
  FOLDS=2
    EPOCHS=15
    BATCH_SIZE=256
    PATIENCE=5
    TUNE_CANDIDATES=4
  SEEDS="42"
  THREADS=2
  NICE_LEVEL=10
MAX_CHUNKS=1            # 0 runs every remaining chunk sequentially
ALLOW_CICIDS=1          # required for cicids or all
  RUN_NAME=pilot_nslkdd
  OUTPUT_ROOT=/path/to/results
    MATCHED_MODELS="logistic random_forest xgboost mlp cnn lstm cnn_lstm attention transformer cnn_attention"
    ANOMALY_MODELS="isolation_forest one_class_svm autoencoder"
    OPEN_SET_MODELS="xgboost cnn_attention"
    FUSION_MODELS="xgboost cnn_attention"
    EXPLAIN_MODELS="xgboost cnn_attention"
  DRY_RUN=1

No chunks run concurrently. Deep models are isolated to one process per chunk.
EOF
}

DATASET_SELECTION="${1:-nslkdd}"
case "$DATASET_SELECTION" in
    nslkdd|kdd99|cicids|unsw_nb15)
        DATASETS=("$DATASET_SELECTION")
        ;;
    all)
        DATASETS=(nslkdd cicids unsw_nb15)
        ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

DEFAULT_PYTHON="$ROOT_DIR/.venv-metal/bin/python"
PYTHON="${PYTHON_BIN:-$DEFAULT_PYTHON}"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="$(command -v python3)"
fi
export IDS_DATA_DIR="${IDS_DATA_DIR:-/Volumes/AI/Datasets/Samuel-Paper}"
MAX_SAMPLES="${MAX_SAMPLES:-2000}"
FOLDS="${FOLDS:-2}"
EPOCHS="${EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-256}"
PATIENCE="${PATIENCE:-5}"
TUNE_CANDIDATES="${TUNE_CANDIDATES:-4}"
THREADS="${THREADS:-2}"
NICE_LEVEL="${NICE_LEVEL:-10}"
MAX_CHUNKS="${MAX_CHUNKS:-1}"
PARALLEL_CHUNKS="${PARALLEL_CHUNKS:-1}"
DRY_RUN="${DRY_RUN:-0}"
CHUNKS_RUN=0
read -r -a SEED_VALUES <<< "${SEEDS:-42}"
read -r -a MATCHED_MODEL_VALUES <<< \
    "${MATCHED_MODELS:-logistic random_forest xgboost mlp cnn lstm cnn_lstm attention transformer cnn_attention}"
read -r -a ANOMALY_MODEL_VALUES <<< \
    "${ANOMALY_MODELS:-isolation_forest one_class_svm autoencoder}"
read -r -a OPEN_SET_MODEL_VALUES <<< \
    "${OPEN_SET_MODELS:-xgboost cnn_attention}"
read -r -a FUSION_MODEL_VALUES <<< \
    "${FUSION_MODELS:-xgboost cnn_attention}"
read -r -a EXPLAIN_MODEL_VALUES <<< \
    "${EXPLAIN_MODELS:-xgboost cnn_attention}"

if [[ ! "$MAX_SAMPLES" =~ ^[0-9]+$ ]]; then
    printf 'MAX_SAMPLES must be a non-negative integer.\n' >&2
    exit 2
fi
if [[ ! "$PARALLEL_CHUNKS" =~ ^[0-9]+$ ]] || (( PARALLEL_CHUNKS < 1 )); then
    printf 'PARALLEL_CHUNKS must be a positive integer.\n' >&2
    exit 2
fi
if (( PARALLEL_CHUNKS > 1 && MAX_CHUNKS > 0 )); then
    printf 'PARALLEL_CHUNKS > 1 requires MAX_CHUNKS=0.\n' >&2
    printf 'Example: PARALLEL_CHUNKS=2 MAX_CHUNKS=0 ./run_pilot_experiments.sh nslkdd\n' >&2
    exit 2
fi
SAMPLE_ARGS=(--max-samples "$MAX_SAMPLES")

if [[ "$DATASET_SELECTION" == "cicids" || "$DATASET_SELECTION" == "all" ]]; then
    if [[ "${ALLOW_CICIDS:-0}" != "1" ]]; then
        cat >&2 <<'EOF'
CIC-IDS2017 loading concatenates all source CSV files before sampling and may
require substantial memory. Run NSL-KDD and KDD99 first. To opt in deliberately,
set ALLOW_CICIDS=1.
EOF
        exit 2
    fi
fi

if [[ ! -d "$IDS_DATA_DIR" ]]; then
    printf 'External dataset directory is unavailable: %s\n' "$IDS_DATA_DIR" >&2
    printf 'Mount the external volume before running experiments.\n' >&2
    exit 1
fi

if ! "$PYTHON" -c 'import numpy, pandas, sklearn, xgboost' >/dev/null 2>&1; then
    printf 'Pilot dependencies are unavailable in %s.\n' "$PYTHON" >&2
    printf 'Set PYTHON_BIN to a working Python 3.10+ interpreter.\n' >&2
    exit 1
fi

RUN_NAME="${RUN_NAME:-pilot_${DATASET_SELECTION}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/results/experiments/pilots/$RUN_NAME}"
mkdir -p "$OUTPUT_ROOT"

export TF_CPP_MIN_LOG_LEVEL=3
export PYTHONUNBUFFERED=1
export LOKY_MAX_CPU_COUNT="$THREADS"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"

run_chunk() {
    local chunk_dir="$1"
    shift
    local marker="$chunk_dir/.complete"
    local log_file="$chunk_dir/run.log"
    local command_file="$chunk_dir/command.txt"

    if [[ -f "$marker" ]]; then
        printf '  [skip] %s\n' "${chunk_dir#"$OUTPUT_ROOT"/}"
        return
    fi

    mkdir -p "$chunk_dir"
    printf '%q ' "$@" > "$command_file"
    printf '\n' >> "$command_file"

    if [[ "$DRY_RUN" == "1" ]]; then
        printf '  [dry-run] %s\n' "${chunk_dir#"$OUTPUT_ROOT"/}"
        return
    fi

    local relative_chunk started_epoch finished_epoch elapsed_seconds status
    relative_chunk="${chunk_dir#"$OUTPUT_ROOT"/}"
    started_epoch="$(date +%s)"
    printf '  [run] %s | started %s\n' "$relative_chunk" "$(date '+%Y-%m-%d %H:%M:%S')"
    nice -n "$NICE_LEVEL" "$@" 2>&1 &
    CURRENT_CHUNK_PID=$!
    set +e
    wait "$CURRENT_CHUNK_PID"
    status=$?
    set -e
    CURRENT_CHUNK_PID=""

    if (( status != 0 )); then
        printf '  [fail] %s | exit code %s\n' "$relative_chunk" "$status" >&2
        return "$status"
    fi

    finished_epoch="$(date +%s)"
    elapsed_seconds=$((finished_epoch - started_epoch))
    printf '  [done] %s | elapsed %ss\n' "$relative_chunk" "$elapsed_seconds"
    date -u '+%Y-%m-%dT%H:%M:%SZ' > "$marker"
    CHUNKS_RUN=$((CHUNKS_RUN + 1))

    if (( MAX_CHUNKS > 0 && CHUNKS_RUN >= MAX_CHUNKS )); then
        printf '\nReached MAX_CHUNKS=%s. Rerun the same command to continue.\n' \
            "$MAX_CHUNKS"
        printf 'Results: %s\n' "$OUTPUT_ROOT"
        exit 0
    fi
}

wait_for_oldest_chunk() {
    local pid label status index

    if (( ${#ACTIVE_CHUNK_PIDS[@]} == 0 )); then
        return
    fi

    pid="${ACTIVE_CHUNK_PIDS[0]}"
    label="${ACTIVE_CHUNK_LABELS[0]}"
    set +e
    wait "$pid"
    status=$?
    set -e

    ACTIVE_CHUNK_PIDS=("${ACTIVE_CHUNK_PIDS[@]:1}")
    ACTIVE_CHUNK_LABELS=("${ACTIVE_CHUNK_LABELS[@]:1}")

    if (( status != 0 )); then
        printf 'Parallel chunk failed: %s | exit code %s\n' "$label" "$status" >&2
        for index in "${!ACTIVE_CHUNK_PIDS[@]}"; do
            printf 'Stopping queued chunk: %s\n' "${ACTIVE_CHUNK_LABELS[$index]}" >&2
            stop_process_tree "${ACTIVE_CHUNK_PIDS[$index]}"
        done
        exit "$status"
    fi
}

wait_for_chunk_slot() {
    while (( ${#ACTIVE_CHUNK_PIDS[@]} >= PARALLEL_CHUNKS )); do
        wait_for_oldest_chunk
    done
}

wait_for_chunks() {
    while (( ${#ACTIVE_CHUNK_PIDS[@]} > 0 )); do
        wait_for_oldest_chunk
    done
}

queue_chunk() {
    local chunk_dir="$1"
    local label

    if (( PARALLEL_CHUNKS <= 1 )); then
        run_chunk "$@"
        return
    fi

    wait_for_chunk_slot
    label="${chunk_dir#"$OUTPUT_ROOT"/}"
    run_chunk "$@" &
    ACTIVE_CHUNK_PIDS+=("$!")
    ACTIVE_CHUNK_LABELS+=("$label")
}

is_tensorflow_model() {
    case "$1" in
        mlp|cnn|lstm|cnn_lstm|attention|transformer|cnn_attention|autoencoder)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

queue_model_chunk() {
    local model="$1"
    shift

    if (( PARALLEL_CHUNKS > 1 )) && is_tensorflow_model "$model"; then
        wait_for_chunks
        run_chunk "$@"
        wait_for_chunks
        return
    fi

    queue_chunk "$@"
}

open_set_families() {
    case "$1" in
        nslkdd|kdd99)
            printf '%s\n' DoS Probe R2L U2R
            ;;
        cicids)
            printf '%s\n' \
                "Denial of Service" \
                "Web Attacks" \
                "Credential Attacks" \
                Reconnaissance \
                Botnet \
                "Rare Intrusions"
            ;;
        unsw_nb15)
            printf '%s\n' \
                Reconnaissance \
                Exploitation \
                "Denial of Service" \
                Fuzzing \
                Generic
            ;;
    esac
}

printf 'Python: %s\n' "$PYTHON"
printf 'Datasets: %s\n' "${DATASETS[*]}"
printf 'Dataset root: %s\n' "$IDS_DATA_DIR"
printf 'Output: %s\n' "$OUTPUT_ROOT"
printf 'Samples: %s | folds: %s | seeds: %s\n' \
    "$MAX_SAMPLES" "$FOLDS" "${SEED_VALUES[*]}"
printf 'Deep budget: %s epochs | batch: %s | patience: %s\n' \
    "$EPOCHS" "$BATCH_SIZE" "$PATIENCE"
printf 'Resource limit: %s threads | nice level: %s\n\n' \
    "$THREADS" "$NICE_LEVEL"
printf 'Parallel chunks: %s\n' "$PARALLEL_CHUNKS"
printf 'New chunks allowed this invocation: %s (0 means all remaining)\n\n' \
    "$MAX_CHUNKS"

printf '[check] Running fast integrity tests...\n'
"$PYTHON" -m unittest discover -s tests -v

for dataset in "${DATASETS[@]}"; do
    task="multiclass"
    if [[ "$dataset" == "nslkdd" ]]; then
        task="binary"
    fi
    tuning_seed="${SEED_VALUES[0]}"

    printf '\n[%s] Matched evaluation chunks\n' "$dataset"
    for model in "${MATCHED_MODEL_VALUES[@]}"; do
        tuning_chunk="$OUTPUT_ROOT/$dataset/tuning/$model/seed_$tuning_seed"
        queue_model_chunk "$model" "$tuning_chunk" \
            "$PYTHON" code/run_experiments.py tune \
            --dataset "$dataset" \
            --task "$task" \
            --model "$model" \
            --candidate-limit "$TUNE_CANDIDATES" \
            --seeds "$tuning_seed" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --patience "$PATIENCE" \
            "${SAMPLE_ARGS[@]}" \
            --output-dir "$tuning_chunk/results"
    done
    wait_for_chunks

    for seed in "${SEED_VALUES[@]}"; do
        for model in "${MATCHED_MODEL_VALUES[@]}"; do
            tuning_chunk="$OUTPUT_ROOT/$dataset/tuning/$model/seed_$tuning_seed"
            chunk="$OUTPUT_ROOT/$dataset/matched/$model/seed_$seed"
            queue_model_chunk "$model" "$chunk" \
                "$PYTHON" code/run_experiments.py matched \
                --dataset "$dataset" \
                --task "$task" \
                --models "$model" \
                --folds "$FOLDS" \
                --repeats 1 \
                --seeds "$seed" \
                --epochs "$EPOCHS" \
                --batch-size "$BATCH_SIZE" \
                --patience "$PATIENCE" \
                --model-config "$tuning_chunk/results/best_model_config.json" \
                "${SAMPLE_ARGS[@]}" \
                --output-dir "$chunk/results"
        done
    done
    wait_for_chunks

    aggregate_chunk="$OUTPUT_ROOT/$dataset/aggregate/matched"
    run_chunk "$aggregate_chunk" \
        "$PYTHON" code/aggregate_matched.py \
        --input-root "$OUTPUT_ROOT/$dataset/matched" \
        --output-dir "$aggregate_chunk/results"

    printf '\n[%s] Calibrated anomaly chunks\n' "$dataset"
    for seed in "${SEED_VALUES[@]}"; do
        for model in "${ANOMALY_MODEL_VALUES[@]}"; do
            chunk="$OUTPUT_ROOT/$dataset/anomaly/$model/seed_$seed"
            queue_model_chunk "$model" "$chunk" \
                "$PYTHON" code/run_experiments.py anomaly \
                --dataset "$dataset" \
                --models "$model" \
                --repeats 1 \
                --seeds "$seed" \
                --epochs "$EPOCHS" \
                --batch-size "$BATCH_SIZE" \
                --patience "$PATIENCE" \
                "${SAMPLE_ARGS[@]}" \
                --output-dir "$chunk/results"
        done
    done
    wait_for_chunks

    printf '\n[%s] Leave-one-family-out chunks\n' "$dataset"
    for model in "${OPEN_SET_MODEL_VALUES[@]}"; do
        tuning_chunk="$OUTPUT_ROOT/$dataset/tuning/$model/seed_$tuning_seed"
        queue_model_chunk "$model" "$tuning_chunk" \
            "$PYTHON" code/run_experiments.py tune \
            --dataset "$dataset" \
            --task "$task" \
            --model "$model" \
            --candidate-limit "$TUNE_CANDIDATES" \
            --seeds "$tuning_seed" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --patience "$PATIENCE" \
            "${SAMPLE_ARGS[@]}" \
            --output-dir "$tuning_chunk/results"
    done
    wait_for_chunks

    while IFS= read -r family; do
        family_slug="$(printf '%s' "$family" | tr '[:upper:] ' '[:lower:]_' | tr -cd 'a-z0-9_')"
        for seed in "${SEED_VALUES[@]}"; do
            for model in "${OPEN_SET_MODEL_VALUES[@]}"; do
                tuning_chunk="$OUTPUT_ROOT/$dataset/tuning/$model/seed_$tuning_seed"
                chunk="$OUTPUT_ROOT/$dataset/open_set/$family_slug/$model/seed_$seed"
                model_config="$tuning_chunk/results/best_model_config.json"
                queue_model_chunk "$model" "$chunk" \
                    "$PYTHON" code/run_experiments.py open-set \
                    --dataset "$dataset" \
                    --models "$model" \
                    --families "$family" \
                    --repeats 1 \
                    --seeds "$seed" \
                    --epochs "$EPOCHS" \
                    --batch-size "$BATCH_SIZE" \
                    --patience "$PATIENCE" \
                    --model-config "$model_config" \
                    "${SAMPLE_ARGS[@]}" \
                    --output-dir "$chunk/results"
            done
        done
    done < <(open_set_families "$dataset")
    wait_for_chunks

    printf '\n[%s] Dataset-specific SHAP stability chunks\n' "$dataset"
    for model in "${EXPLAIN_MODEL_VALUES[@]}"; do
        tuning_chunk="$OUTPUT_ROOT/$dataset/tuning/$model/seed_$tuning_seed"
        queue_model_chunk "$model" "$tuning_chunk" \
            "$PYTHON" code/run_experiments.py tune \
            --dataset "$dataset" \
            --task "$task" \
            --model "$model" \
            --candidate-limit "$TUNE_CANDIDATES" \
            --seeds "$tuning_seed" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --patience "$PATIENCE" \
            "${SAMPLE_ARGS[@]}" \
            --output-dir "$tuning_chunk/results"
    done
    wait_for_chunks

    for model in "${EXPLAIN_MODEL_VALUES[@]}"; do
        tuning_chunk="$OUTPUT_ROOT/$dataset/tuning/$model/seed_$tuning_seed"
        chunk="$OUTPUT_ROOT/$dataset/explainability/$model"
        queue_model_chunk "$model" "$chunk" \
            "$PYTHON" code/run_experiments.py explain \
            --dataset "$dataset" \
            --task "$task" \
            --model "$model" \
            --seeds "${SEED_VALUES[@]}" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --patience "$PATIENCE" \
            --model-config "$tuning_chunk/results/best_model_config.json" \
            "${SAMPLE_ARGS[@]}" \
            --output-dir "$chunk/results"
    done
    wait_for_chunks

    printf '\n[%s] Classifier/autoencoder fusion chunks\n' "$dataset"
    for model in "${FUSION_MODEL_VALUES[@]}"; do
        tuning_chunk="$OUTPUT_ROOT/$dataset/tuning/$model/seed_$tuning_seed"
        queue_model_chunk "$model" "$tuning_chunk" \
            "$PYTHON" code/run_experiments.py tune \
            --dataset "$dataset" \
            --task "$task" \
            --model "$model" \
            --candidate-limit "$TUNE_CANDIDATES" \
            --seeds "$tuning_seed" \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --patience "$PATIENCE" \
            "${SAMPLE_ARGS[@]}" \
            --output-dir "$tuning_chunk/results"
    done
    wait_for_chunks

    while IFS= read -r family; do
        family_slug="$(printf '%s' "$family" | tr '[:upper:] ' '[:lower:]_' | tr -cd 'a-z0-9_')"
        for seed in "${SEED_VALUES[@]}"; do
            for model in "${FUSION_MODEL_VALUES[@]}"; do
                tuning_chunk="$OUTPUT_ROOT/$dataset/tuning/$model/seed_$tuning_seed"
                chunk="$OUTPUT_ROOT/$dataset/fusion/$family_slug/$model/seed_$seed"
                model_config="$tuning_chunk/results/best_model_config.json"
                queue_model_chunk "$model" "$chunk" \
                    "$PYTHON" code/run_experiments.py fusion \
                    --dataset "$dataset" \
                    --models "$model" \
                    --families "$family" \
                    --repeats 1 \
                    --seeds "$seed" \
                    --epochs "$EPOCHS" \
                    --batch-size "$BATCH_SIZE" \
                    --patience "$PATIENCE" \
                    --model-config "$model_config" \
                    "${SAMPLE_ARGS[@]}" \
                    --output-dir "$chunk/results"
            done
        done
    done < <(open_set_families "$dataset")
    wait_for_chunks
done

printf '\nPilot suite completed successfully.\nResults: %s\n' "$OUTPUT_ROOT"
