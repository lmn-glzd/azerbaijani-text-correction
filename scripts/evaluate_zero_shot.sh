#!/usr/bin/env bash
# Zero-shot evaluation of every base checkpoint on both test sets (26 runs).
# Settings match the paper runs: tensor parallel 2, 8 concurrent requests,
# max model length 2048 (model.seq_length_for_slot), zero-shot prompts from
# src/evaluator/configs/config.yaml. Results go to runs/zeroshot/runs/<dataset>-test-<model>/.
#
#   ./scripts/evaluate_zero_shot.sh                 # all models, both sources
#   DATASETS="facebook" MODELS="qwen3.5/9B" ./scripts/evaluate_zero_shot.sh
set -uo pipefail
cd "$(dirname "$0")/.."

# vLLM compiles FlashInfer kernels at start-up; point it at the CUDA toolkit of the conda env.
if [[ -n ${CONDA_PREFIX:-} ]]; then
    export CUDA_HOME=${CUDA_HOME:-${CONDA_PREFIX}}
    export FLASHINFER_EXTRA_LDFLAGS=${FLASHINFER_EXTRA_LDFLAGS:-"-L${CONDA_PREFIX}/lib -L${CONDA_PREFIX}/targets/x86_64-linux/lib/stubs"}
fi

TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-2}
CONCURRENT_CALLS=${CONCURRENT_CALLS:-8}
COOLDOWN=${COOLDOWN:-60}   # seconds between models, lets the GPUs release memory
DATASETS=${DATASETS:-"facebook asr"}

MODEL_DIR=src/evaluator/configs/model
MODELS=${MODELS:-$(find "${MODEL_DIR}" -name "*.yaml" | sed "s|^${MODEL_DIR}/||; s|\.yaml$||" | sort -V)}

FAILED=()
for DATASET in ${DATASETS}; do
    for MODEL in ${MODELS}; do
        NAME=$(sed -n 's/^name: *//p' "${MODEL_DIR}/${MODEL}.yaml")
        echo "[$(date '+%F %T')] zero-shot ${MODEL} on ${DATASET}/test"
        python -m evaluator                                    \
                  model=${MODEL}                               \
                  dataset=${DATASET}/test                      \
                  concurrent_calls=${CONCURRENT_CALLS}         \
                  tensor_parallel_size=${TENSOR_PARALLEL_SIZE} \
                  experiment_dir=runs/zeroshot/runs/${DATASET}-test-${NAME} \
            || FAILED+=("${MODEL}/${DATASET}")
        sleep "${COOLDOWN}"
    done
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "Failed: ${FAILED[*]}"
    exit 1
fi
echo "All zero-shot runs finished."
