#!/usr/bin/env bash
# Evaluation of the fine-tuned models on both test sets (up to 52 runs).
# Each model is loaded from its Hugging Face repository
#   ${HF_NAMESPACE}/<Model>-<SOURCE>[-PDEFAULT]-E2-BF16
# and prompted with the system prompt it was trained with and the training user template.
# Settings match the paper runs: max model length 1024, 4 concurrent requests,
# tensor parallel 2 for the five largest models and 1 otherwise.
# Models that fit on one GPU run two at a time (GPU 0 port 8081, GPU 1 port 8082);
# a run whose summary.json already exists is skipped, so the script can be resumed.
#
#   ./scripts/evaluate_finetuned.sh
#   HF_NAMESPACE=your-hf-username ./scripts/evaluate_finetuned.sh
#   ONLY='^gemma4/26B\|.*\|default$' ./scripts/evaluate_finetuned.sh   # only runs matching a regex
# (job lines look like gemma4/26B|Gemma4-26B|2|asr|default)
#   DATA_DIR=/path/to/pairs ./scripts/evaluate_finetuned.sh  # test sets outside data/pairs
set -uo pipefail
cd "$(dirname "$0")/.."

# vLLM compiles FlashInfer kernels at start-up; point it at the CUDA toolkit of the conda env.
if [[ -n ${CONDA_PREFIX:-} ]]; then
    export CUDA_HOME=${CUDA_HOME:-${CONDA_PREFIX}}
    export FLASHINFER_EXTRA_LDFLAGS=${FLASHINFER_EXTRA_LDFLAGS:-"-L${CONDA_PREFIX}/lib -L${CONDA_PREFIX}/targets/x86_64-linux/lib/stubs"}
fi

HF_NAMESPACE=${HF_NAMESPACE:-taharmasmaliyev07}
CONCURRENT=${CONCURRENT:-4}
OUT=runs/finetuned/results
LOG_DIR=logs/evaluate_finetuned
mkdir -p "${OUT}" "${LOG_DIR}"
SUMMARY=${LOG_DIR}/summary.txt

# config | model name in the repository | tensor parallel size
MODELS=(
  "gemma4/e2b|Gemma4-E2B|1"
  "gemma4/e4b|Gemma4-E4B|1"
  "gemma4/12B|Gemma4-12B|2"
  "gemma4/26B|Gemma4-26B|2"
  "gemma4/31B|Gemma4-31B|2"
  "llama3.2/1B|Llama3.2-1B|1"
  "llama3.2/3B|Llama3.2-3B|1"
  "qwen3.5/0.8B|Qwen3.5-0.8B|1"
  "qwen3.5/2B|Qwen3.5-2B|1"
  "qwen3.5/4B|Qwen3.5-4B|1"
  "qwen3.5/9B|Qwen3.5-9B|1"
  "qwen3.5/27B|Qwen3.5-27B|2"
  "qwen3.5/35B|Qwen3.5-35B|2"
)

# Fine-tuned user template (Appendix A of the paper).
USER_JSON='"Mətn:\n{input}\n\nDüzəldilmiş mətn:"'

jobs_list() {  # one line per run: CONFIG|REPO_MODEL|TP|DATASET|PROMPT
  local entry MODEL REPO_MODEL TP DATASET PROMPT
  for entry in "${MODELS[@]}"; do
    IFS='|' read -r MODEL REPO_MODEL TP <<< "${entry}"
    for DATASET in facebook asr; do
      for PROMPT in "${DATASET}" default; do
        echo "${MODEL}|${REPO_MODEL}|${TP}|${DATASET}|${PROMPT}"
      done
    done
  done
}

run_one() {  # job devices port
  local MODEL REPO_MODEL TP DATASET PROMPT
  IFS='|' read -r MODEL REPO_MODEL TP DATASET PROMPT <<< "$1"
  local DEVICES=$2 PORT=$3

  local SUFFIX=""
  [[ ${PROMPT} == default ]] && SUFFIX=-PDEFAULT
  local REPO=${HF_NAMESPACE}/${REPO_MODEL}-${DATASET^^}${SUFFIX}-E2-BF16
  local RUN_NAME=eval-${REPO_MODEL}-${DATASET}-${PROMPT}
  local LOG=${LOG_DIR}/${RUN_NAME}.log

  if [[ -f ${OUT}/${RUN_NAME}/summary.json ]]; then
    echo "[$(date '+%F %T')] SKIP   ${REPO} (already evaluated)" >> "${SUMMARY}"
    return 0
  fi

  # The system prompt the model was fine-tuned with.
  local PROMPT_JSON
  PROMPT_JSON=$(python -c \
    'import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["system_prompt"], ensure_ascii=False))' \
    "src/sft/configs/prompt/${PROMPT}.yaml") || { echo "cannot read prompt ${PROMPT}" | tee -a "${SUMMARY}"; return 1; }

  echo "[$(date '+%F %T')] START  ${REPO} | TP=${TP} | GPU=${DEVICES}" >> "${SUMMARY}"
  if CUDA_VISIBLE_DEVICES=${DEVICES} python -m evaluator \
       "model=${MODEL}" \
       "dataset=${DATASET}/test" \
       ${DATA_DIR:+"dataset.path=${DATA_DIR}/${DATASET}/test.jsonl"} \
       "model.path=${REPO}" \
       model.limit=-1 \
       model.seq_length_for_slot=1024 \
       "tensor_parallel_size=${TP}" \
       "concurrent_calls=${CONCURRENT}" \
       "connection.port=${PORT}" \
       "system_prompt=${PROMPT_JSON}" \
       "user_prompt=${USER_JSON}" \
       "experiment_name=${RUN_NAME}" \
       "experiment_dir=${OUT}/${RUN_NAME}" \
       > "${LOG}" 2>&1; then
    echo "[$(date '+%F %T')] OK     ${REPO}" >> "${SUMMARY}"
  else
    echo "[$(date '+%F %T')] FAILED ${REPO} (see ${LOG})" >> "${SUMMARY}"
  fi
}

mapfile -t SINGLE < <(jobs_list | grep -E "${ONLY:-.}" | awk -F'|' '$3==1')
mapfile -t DOUBLE < <(jobs_list | grep -E "${ONLY:-.}" | awk -F'|' '$3==2')

# Two workers share the single-GPU jobs: even ones on GPU 0, odd ones on GPU 1.
worker() {  # gpu port parity
  local i
  for i in "${!SINGLE[@]}"; do
    (( i % 2 == $3 )) && run_one "${SINGLE[$i]}" "$1" "$2"
  done
}
worker 0 8081 0 &
worker 1 8082 1 &
wait

for job in "${DOUBLE[@]}"; do
  run_one "${job}" 0,1 8081
done

echo "[$(date '+%F %T')] FINISHED" >> "${SUMMARY}"
echo "Summary: ${SUMMARY}"
