#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON_BIN:-python3}"
RESULT_ROOT="${RESULT_ROOT:-results/experiments/pilots/publication_v1}"
export IDS_DATA_DIR="${IDS_DATA_DIR:-/Volumes/AI/Datasets/Samuel-Paper}"
export PYTHONUNBUFFERED=1
export THREADS="${THREADS:-3}"
export LOKY_MAX_CPU_COUNT="$THREADS"
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"

SEEDS=(42 123 456 789 999)
MODELS=(xgboost cnn_attention)
FAMILIES=(
    "Denial of Service"
    "Web Attacks"
    "Credential Attacks"
    "Reconnaissance"
    "Botnet"
    "Rare Intrusions"
)

family_slug() {
    case "$1" in
        "Denial of Service") printf 'denial_of_service' ;;
        "Web Attacks") printf 'web_attacks' ;;
        "Credential Attacks") printf 'credential_attacks' ;;
        "Reconnaissance") printf 'reconnaissance' ;;
        "Botnet") printf 'botnet' ;;
        "Rare Intrusions") printf 'rare_intrusions' ;;
        *) printf '%s' "$1" | tr '[:upper:] ' '[:lower:]_' | tr -cd 'a-z0-9_' ;;
    esac
}

run_chunk() {
    local chunk_dir="$1"
    shift
    local marker="$chunk_dir/.complete"
    local log_file="$chunk_dir/run.log"
    local command_file="$chunk_dir/command.txt"

    if [[ -f "$marker" ]]; then
        printf '[skip] %s\n' "$chunk_dir"
        return
    fi

    mkdir -p "$chunk_dir"
    printf '%q ' "$@" > "$command_file"
    printf '\n' >> "$command_file"
    printf '[run] %s\n' "$chunk_dir"
    "$@" > >(tee "$log_file") 2>&1
    date -u '+%Y-%m-%dT%H:%M:%SZ' > "$marker"
    printf '[done] %s\n' "$chunk_dir"
}

for family in "${FAMILIES[@]}"; do
    slug="$(family_slug "$family")"
    for seed in "${SEEDS[@]}"; do
        for model in "${MODELS[@]}"; do
            chunk="$RESULT_ROOT/cicids/open_set/$slug/$model/seed_$seed"
            config="$RESULT_ROOT/cicids/tuning/$model/seed_42/results/best_model_config.json"
            run_chunk "$chunk" \
                "$PYTHON" code/run_experiments.py open-set \
                --dataset cicids \
                --models "$model" \
                --families "$family" \
                --repeats 1 \
                --seeds "$seed" \
                --epochs "${EPOCHS:-50}" \
                --batch-size "${BATCH_SIZE:-256}" \
                --patience "${PATIENCE:-7}" \
                --model-config "$config" \
                --max-samples 0 \
                --output-dir "$chunk/results"
        done
    done
done

printf '\nCICIDS open-set remaining chunks complete.\n'
