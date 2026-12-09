#!/usr/bin/env bash
# The full fine-tuning grid of the paper: 13 models x 2 sources x 2 prompts = 52 runs.
# Phase 1 uses each source's own prompt, phase 2 the default prompt.
# Set DRY_RUN=1 to print the grid without training.
set -uo pipefail
cd "$(dirname "$0")/.."

MODELS=(
    gemma4/e2b gemma4/e4b gemma4/12B gemma4/26B gemma4/31B
    qwen3.5/0.8B qwen3.5/2B qwen3.5/4B qwen3.5/9B qwen3.5/27B qwen3.5/35B
    llama3.2/1B llama3.2/3B
)
DATASETS=(facebook asr)

LOG_DIR=logs/train_all/$(date +%Y%m%d-%H%M%S)
mkdir -p "${LOG_DIR}"
SUMMARY=${LOG_DIR}/summary.txt

run() {
    local model=$1 dataset=$2 prompt=$3
    local log=${LOG_DIR}/${model//\//-}_${dataset}_${prompt}.log
    local start
    start=$(date +%s)

    echo "[$(date '+%F %T')] START  ${model} | data=${dataset} | prompt=${prompt}" | tee -a "${SUMMARY}"
    [[ -n ${DRY_RUN:-} ]] && return

    MODEL_CONFIG=${model} DATASET=${dataset} PROMPT=${prompt} ./scripts/train.sh > "${log}" 2>&1
    local status=$?
    local mins=$(( ($(date +%s) - start) / 60 ))
    if [[ ${status} -eq 0 ]]; then
        echo "[$(date '+%F %T')] OK     ${model} | data=${dataset} | prompt=${prompt} (${mins} min)" | tee -a "${SUMMARY}"
    else
        echo "[$(date '+%F %T')] FAILED ${model} | data=${dataset} | prompt=${prompt} (exit ${status}, see ${log})" | tee -a "${SUMMARY}"
    fi
}

for prompt_mode in source default; do
    for model in "${MODELS[@]}"; do
        for dataset in "${DATASETS[@]}"; do
            prompt=${dataset}
            [[ ${prompt_mode} == default ]] && prompt=default
            run "${model}" "${dataset}" "${prompt}"
        done
    done
done

echo "Done. Summary: ${SUMMARY}"
echo "Failed runs: $(grep -c FAILED "${SUMMARY}")"
