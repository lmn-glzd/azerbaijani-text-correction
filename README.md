# Azerbaijani Text Correction with Pretrained Language Models

Code for the paper *A Comparative Study of Pretrained Language Models for Azerbaijani Text
Correction Across Multiple Text Sources* (under review at IEEE Access).

The study evaluates 13 instruction-tuned models (Qwen3.5 0.8B–35B, Llama-3.2 1B/3B,
Gemma4 E2B–31B) on Facebook comments and YouTube ASR transcripts: 26 zero-shot runs and
52 LoRA fine-tuned conditions (13 models × 2 sources × 2 prompts). This repository
contains the fine-tuning pipeline, the vLLM-based evaluator, and the scripts that produce
the tables, figures, and statistical tests in the paper.

## Repository layout

```
src/
  sft/            LoRA fine-tuning with Unsloth + TRL (Hydra configs in sft/configs)
  evaluator/      vLLM server management, prompting, CER/WER scoring (configs in evaluator/configs)
  vllm_client/    token counting through the vLLM /tokenize endpoint
scripts/          train.sh, train_all.sh, evaluate_zero_shot.sh, evaluate_finetuned.sh
analysis/         metrics, paired bootstrap, error analysis, figures (paper tables and figures)
results/          aggregate results used in the paper (CSV)
requirements/     pinned training environment of the paper runs
envs/             conda environments for training and evaluation
data/             expected data format (the corpora are not included)
tests/            unit tests for metrics and configs
```

## Installation

Training and evaluation use separate environments because Unsloth and vLLM pin different
library versions. Both need Linux and NVIDIA GPUs (the paper runs used two NVIDIA A100 GPUs).

```bash
# fine-tuning
conda env create -f envs/train.yml && conda activate aztc-train
pip install -r requirements/train-lock.txt
pip install -e ".[train]"

# evaluation
conda env create -f envs/eval.yml && conda activate aztc-eval
pip install -e ".[eval]"
```

Gated models (Llama-3.2) require a Hugging Face token: `huggingface-cli login`.
To log training to Weights & Biases, pass `wandb.enabled=true`.

## Data

The corpora were provided by MegaSec AI LLC and are not public. Put your own data in
`data/pairs/<source>/{train,validation,test}.jsonl` with the fields `input` and
`ground_truth`; see [data/README.md](data/README.md).

## Models

Base checkpoints are the instruction-tuned Hugging Face releases (Table XV of the paper):

| Config | Base checkpoint | Fine-tuned repositories |
|---|---|---|
| `qwen3.5/0.8B` … `qwen3.5/27B` | `Qwen/Qwen3.5-{0.8B,2B,4B,9B,27B}` | `Qwen3.5-<size>-<SOURCE>[-PDEFAULT]-E2-BF16` |
| `qwen3.5/35B` | `Qwen/Qwen3.5-35B-A3B` | `Qwen3.5-35B-<SOURCE>-E2-BF16` |
| `llama3.2/1B`, `llama3.2/3B` | `meta-llama/Llama-3.2-{1B,3B}-Instruct` | `Llama3.2-<size>-<SOURCE>[-PDEFAULT]-E2-BF16` |
| `gemma4/e2b` … `gemma4/31B` | `google/gemma-4-{E2B,E4B,12B,31B}-it` | `Gemma4-<size>-<SOURCE>[-PDEFAULT]-E2-BF16` |
| `gemma4/26B` | `google/gemma-4-26B-A4B-it` | `Gemma4-26B-<SOURCE>-E2-BF16` |

Fine-tuned models are published under the Hugging Face account `taharmasmaliyev07`;
`<SOURCE>` is `FACEBOOK` or `ASR`, and `-PDEFAULT` marks the default-prompt adapter.
The main-branch commit of each base checkpoint at the time of the experiments is listed in
[results/checkpoint_revisions.csv](results/checkpoint_revisions.csv). A local copy can be
used instead of the Hub ID with `model.name=/path/to/model` (training) or
`model.path=/path/to/model` (evaluation).

## Fine-tuning

```bash
# one run: Qwen3.5-9B on Facebook comments with the source-specific prompt
MODEL_CONFIG=qwen3.5/9B DATASET=facebook PROMPT=facebook ./scripts/train.sh

# the same model with the default prompt
MODEL_CONFIG=qwen3.5/9B DATASET=facebook PROMPT=default ./scripts/train.sh

# the full grid of the paper (52 runs)
./scripts/train_all.sh
```

Settings of the paper runs (defaults in the configs and scripts): LoRA rank 16, alpha 32,
dropout 0.2 on the language attention and MLP modules (`lora/m-modal.yaml`); 2 epochs;
learning rate 2e-4 with cosine schedule and 10% warm-up; effective batch size 128
(16 × 8 gradient accumulation); maximum sequence length 1,024; bf16 weights (no 4-/8-bit
loading); 8-bit AdamW; seed 42. The checkpoint with the lowest validation loss is kept
(evaluated every 10% of training). Loss is computed on the assistant tokens only.

To publish the adapters and merged models to your own Hugging Face account, run with
`HF_NAMESPACE=<user> ./scripts/train.sh hub_push=true`.

## Evaluation

The evaluator starts a vLLM server for the model, sends every test example through the
chat template, and writes `results.jsonl` (one prediction per example) and
`summary.json` (corpus-level scores) under `runs/`.

```bash
# zero-shot, all 13 base checkpoints on both test sets
./scripts/evaluate_zero_shot.sh

# fine-tuned models from the Hugging Face Hub, both prompts and sources
./scripts/evaluate_finetuned.sh

# a single run
python -m evaluator model=qwen3.5/9B dataset=facebook/test tensor_parallel_size=1
```

vLLM compiles FlashInfer kernels when the server starts. With the conda environment
above, the scripts point the compiler at the environment's CUDA toolkit; for single runs
set the same variables first:

```bash
export CUDA_HOME=$CONDA_PREFIX
export FLASHINFER_EXTRA_LDFLAGS="-L$CONDA_PREFIX/lib -L$CONDA_PREFIX/targets/x86_64-linux/lib/stubs"
```

Sampling (all runs): temperature 0.7, top-k 40, top-p 1.0, repetition penalty 1.1,
thinking disabled. Zero-shot runs used vLLM 0.24.0 and a maximum model length of 2,048;
fine-tuned runs used vLLM 0.28.0 and 1,024. Because sampling is stochastic, a rerun gives
close but not identical scores.

The prompts are in `src/evaluator/configs/config.yaml` (zero-shot) and
`src/sft/configs/prompt/` (fine-tuning); English translations are given in Appendix A of
the paper.

## Paper tables and figures

The analysis scripts read the run outputs under `runs/finetuned` and `runs/zeroshot` and
write to `results/`. The PowerShell scripts need PowerShell 7 (`pwsh`, available on Linux,
macOS, and Windows).

| Script | Output | Paper |
|---|---|---|
| `analysis/analyze_archive.ps1` | `results/archive_metrics_paper_views.csv`: CER, WER, exact match, improved/worsened examples, preservation of unchanged inputs, over-long outputs | Tables VII–XII, Figs. 2–3 |
| `analysis/make_results.ps1` | LaTeX result tables from the CSV above | Tables VII–XII |
| `analysis/bootstrap_statistics.ps1` | `results/paired_bootstrap_holm.csv`: paired bootstrap (10,000 resamples, seed 42) of the CER difference to the unchanged input, Holm-adjusted p-values | Fig. 4 |
| `analysis/make_statistical_tables.ps1` | LaTeX tables of the bootstrap results | supplementary |
| `analysis/error_analysis.py` | word-level error categories and preservation of already-correct inputs | Table XIII |
| `analysis/make_figures.py` | CER figures and the bootstrap figure | Figs. 2–4 |
| `analysis/make_checkpoint_manifest.ps1` | run-level checkpoint identifiers from the vLLM logs | Table XIV |

```bash
pwsh analysis/analyze_archive.ps1
pwsh analysis/bootstrap_statistics.ps1
python analysis/error_analysis.py runs
python analysis/make_figures.py --paper --boot results/paired_bootstrap_holm.csv
```

Scores are computed on the raw text for Facebook comments and, for ASR transcripts, after
NFC normalization, lowercasing, replacing characters other than letters, digits, and
underscores with spaces, and collapsing whitespace. Lowercasing follows .NET
`ToLowerInvariant`, which leaves the Turkish dotted capital `İ` unchanged; the Python
error analysis reproduces this.

`results/checkpoint_revisions.csv` also contains the base-checkpoint columns of Table XV,
which were added to the generated manifest by hand.

## Tests

```bash
python -m unittest discover -s tests
```

## Citation

The paper is under review; citation details will be added after publication.
