#!/usr/bin/env bash
# One LoRA fine-tuning run.
#
#   MODEL_CONFIG=qwen3.5/9B DATASET=facebook PROMPT=facebook ./scripts/train.sh
#
# MODEL_CONFIG  a file under src/sft/configs/model (without .yaml)
# DATASET       facebook | asr
# PROMPT        facebook | asr | default  (defaults to the dataset's own prompt)
# Extra Hydra overrides can be appended as arguments, e.g. hub_push=true.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_CONFIG=${MODEL_CONFIG:-qwen3.5/9B}
DATASET=${DATASET:-facebook}
PROMPT=${PROMPT:-${DATASET}}
LORA_CONFIG=${LORA_CONFIG:-m-modal}
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-1024}
NUM_EPOCHS=${NUM_EPOCHS:-2}

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNSLOTH_COMPILE_DISABLE=1

MODEL_YAML=src/sft/configs/model/${MODEL_CONFIG}.yaml
[[ -f ${MODEL_YAML} ]] || { echo "no model config ${MODEL_YAML}" >&2; exit 1; }

FAMILY=${MODEL_CONFIG%%/*}
VERSION=${MODEL_CONFIG##*/}
DTYPE=$(sed -n 's/^dtype: *"\{0,1\}\([a-z0-9]*\)"\{0,1\}/\1/p' "${MODEL_YAML}")
case ${DTYPE} in
    bfloat16) DTYPE_TAG=BF16 ;;
    float16)  DTYPE_TAG=FP16 ;;
    *)        DTYPE_TAG=${DTYPE^^} ;;
esac

# Expose only the cards the model config asks for (model.num_gpus, default 1).
NUM_GPUS=$(sed -n 's/^num_gpus: *\([0-9]*\).*/\1/p' "${MODEL_YAML}")
NUM_GPUS=${NUM_GPUS:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NUM_GPUS - 1)))}

# Run names follow the published repositories, e.g. Qwen3.5-9B-FACEBOOK-E2-BF16;
# a prompt other than the dataset's own is tagged, e.g. -PDEFAULT.
PROMPT_TAG=""
if [[ ${PROMPT} != "${DATASET}" ]]; then
    PROMPT_TAG=-P${PROMPT^^}
fi
EXPERIMENT_NAME=${FAMILY^}-${VERSION^^}-${DATASET^^}${PROMPT_TAG}-E${NUM_EPOCHS}-${DTYPE_TAG}

echo "[train] ${EXPERIMENT_NAME} on GPU(s) ${CUDA_VISIBLE_DEVICES}"

python -m sft.train                              \
          model=${MODEL_CONFIG}                  \
          data=${DATASET}                        \
          prompt=${PROMPT}                       \
          lora=${LORA_CONFIG}                    \
          model.max_seq_length=${MAX_SEQ_LENGTH} \
          training.num_epochs=${NUM_EPOCHS}      \
          experiment_name=${EXPERIMENT_NAME}     \
          "$@"
