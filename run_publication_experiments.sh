#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON="$ROOT_DIR/.venv-metal/bin/python"
PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_PYTHON}"

if [[ ! -x "$PYTHON_BIN" ]]; then
	PYTHON_BIN="$(command -v python3)"
fi

export PYTHON_BIN

export ALLOW_CICIDS="${ALLOW_CICIDS:-1}"
export IDS_DATA_DIR="${IDS_DATA_DIR:-/Volumes/AI/Datasets/Samuel-Paper}"
export MAX_SAMPLES="${MAX_SAMPLES:-0}"
export FOLDS="${FOLDS:-5}"
export EPOCHS="${EPOCHS:-50}"
export BATCH_SIZE="${BATCH_SIZE:-256}"
export PATIENCE="${PATIENCE:-7}"
export SEEDS="${SEEDS:-42 123 456 789 999}"
export THREADS="${THREADS:-2}"
export NICE_LEVEL="${NICE_LEVEL:-10}"
export MAX_CHUNKS="${MAX_CHUNKS:-0}"
export RUN_NAME="${RUN_NAME:-publication_v1}"
export PARALLEL_DATASETS="${PARALLEL_DATASETS:-1}"

RESULT_ROOT="$ROOT_DIR/results/experiments/pilots/$RUN_NAME"
"$PYTHON_BIN" "$ROOT_DIR/code/backfill_parquet.py" --root "$RESULT_ROOT"

if [[ ! "$PARALLEL_DATASETS" =~ ^[0-9]+$ ]] || (( PARALLEL_DATASETS < 1 )); then
	printf 'PARALLEL_DATASETS must be a positive integer.\n' >&2
	exit 2
fi

if (( PARALLEL_DATASETS == 1 )); then
	exec "$ROOT_DIR/run_pilot_experiments.sh" all
fi

if (( PARALLEL_DATASETS > 3 )); then
	printf 'PARALLEL_DATASETS must be between 1 and 3.\n' >&2
	exit 2
fi

if [[ "${PARALLEL_CHUNKS:-1}" != "1" ]]; then
	printf 'PARALLEL_DATASETS > 1 requires PARALLEL_CHUNKS=1 to avoid CPU oversubscription.\n' >&2
	exit 2
fi

PIDS=()
DATASETS_IN_PROGRESS=()
STATUS_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ids-publication.XXXXXX")"
trap 'rm -rf "$STATUS_DIR"' EXIT

start_dataset() {
	local dataset="$1"
	(
		local exit_code=0
		"$ROOT_DIR/run_pilot_experiments.sh" "$dataset" || exit_code=$?
		printf '%s\n' "$exit_code" > "$STATUS_DIR/$dataset.status"
		exit "$exit_code"
	) &
	PIDS+=("$!")
	DATASETS_IN_PROGRESS+=("$dataset")
}

wait_for_available_slot() {
	local index pid dataset exit_code
	while true; do
		for index in "${!PIDS[@]}"; do
			pid="${PIDS[$index]}"
			dataset="${DATASETS_IN_PROGRESS[$index]}"
			if [[ -f "$STATUS_DIR/$dataset.status" ]]; then
				if wait "$pid"; then
					exit_code=0
				else
					exit_code=$?
				fi
				unset 'PIDS[index]' 'DATASETS_IN_PROGRESS[index]'
				PIDS=("${PIDS[@]}")
				DATASETS_IN_PROGRESS=("${DATASETS_IN_PROGRESS[@]}")
				return "$exit_code"
			fi
		done
		sleep 1
	done
}

for dataset in nslkdd cicids unsw_nb15; do
	if (( ${#PIDS[@]} >= PARALLEL_DATASETS )); then
		wait_for_available_slot
	fi
	start_dataset "$dataset"
done

while (( ${#PIDS[@]} > 0 )); do
	wait_for_available_slot
done
