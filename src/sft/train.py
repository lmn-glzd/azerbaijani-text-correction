import hydra
from omegaconf import DictConfig, OmegaConf
from dotenv import load_dotenv

from unsloth import FastModel
from transformers import PreTrainedTokenizerFast, PreTrainedModel

from trl import SFTConfig, SFTTrainer
from .loss import perplexity_loss

from .utils import (
    num_proc_for, push_adapter_to_hub, push_to_hub_merged, tokenize,
    prepare_split, load_split
)
from datasets import Dataset

import torch
import logging
import os

from typing import Tuple

load_dotenv()
logger = logging.getLogger(__name__)

# The tokenizer's own rust threads are shut down the moment `datasets` forks a
# worker, and it warns once per fork on the way. The parallelism that pays here is
# one process per shard, not threads inside a single-example encode call.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DTYPE_MAP = {
    "float16" : torch.float16,
    "bfloat16": torch.bfloat16
}


def load_model_and_tokenizer(cfg: DictConfig):
    # Models too large for one card are split layer-wise across every visible GPU.
    # The launcher (scripts/train/trainer.sh) exposes `model.num_gpus` cards via CUDA_VISIBLE_DEVICES.
    placement = {}
    if cfg.model.get('num_gpus', 1) > 1:
        placement['device_map'] = "unsloth_balanced"

    model, tokenizer = FastModel.from_pretrained(
        model_name = cfg.model.name,
        max_seq_length = cfg.model.max_seq_length,
        dtype = DTYPE_MAP[cfg.model.dtype],
        load_in_4bit = cfg.model.load_in_4bit,
        load_in_8bit = cfg.model.load_in_8bit,
        attn_implementation = cfg.model.attn_implementation,
        **placement
    )

    
    # Apply LoRA
    model = FastModel.get_peft_model(
        model,
        r = cfg.lora.r,
        lora_alpha = cfg.lora.lora_alpha,
        lora_dropout = cfg.lora.lora_dropout,
        target_parameters = (
            list(cfg.lora.target_parameters)
            if cfg.lora.get('target_parameters', None) is not None
            else None
        ),
        finetune_vision_layers = cfg.lora.finetune_vision_layers,
        finetune_language_layers = cfg.lora.finetune_language_layers,
        finetune_attention_modules = cfg.lora.finetune_attention_modules,
        finetune_mlp_modules = cfg.lora.finetune_mlp_modules,
        use_gradient_checkpointing = cfg.model.use_gradient_checkpointing
    )
    
    # Handle weight tying if needed
    if cfg.lora.tie_weights:
        model.base_model.model.tie_weights()

    return model, tokenizer


def load_local_dataset(cfg: DictConfig, tokenizer: PreTrainedTokenizerFast) -> Tuple[Dataset, Dataset]:
    # Read train & validation datasets from local directory
    paths  = {"train": cfg.data.train_path, "validation": cfg.data.eval_path}
    splits = {name: load_split(path) for name, path in paths.items()}

    ds_train = prepare_split(splits["train"], cfg)
    ds_val   = prepare_split(splits["validation"], cfg)

    dst_train = ds_train.map(
        lambda example: tokenize(example, tokenizer, cfg),
        remove_columns=ds_train.column_names,
        num_proc=num_proc_for(cfg, len(ds_train)),
    )

    dst_val = ds_val.map(
        lambda example: tokenize(example, tokenizer, cfg),
        remove_columns=ds_val.column_names,
        num_proc=num_proc_for(cfg, len(ds_val)),
        load_from_cache_file=False
    )

    return dst_train, dst_val


def build_trainer(
    model: PreTrainedModel, 
    tokenizer: PreTrainedTokenizerFast,
    dst_train: Dataset, 
    dst_val: Dataset, 
    cfg: DictConfig
) -> SFTTrainer:
    # Define training argument
    args = SFTConfig(
        output_dir = os.path.join(cfg.get('checkpoint_dir', 'checkpoints'), cfg.experiment_name),
        save_strategy = cfg.training.save_strategy,
        save_steps = cfg.training.save_steps,

        num_train_epochs = cfg.training.num_epochs,
        max_steps = cfg.training.get('max_steps', -1),
        per_device_train_batch_size = cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps = cfg.training.gradient_accumulation_steps,

        per_device_eval_batch_size = cfg.training.get(
            'per_device_eval_batch_size', cfg.training.per_device_train_batch_size
        ),

        max_length = cfg.model.max_seq_length,

        warmup_ratio = cfg.training.warmup_ratio,
        learning_rate = cfg.training.learning_rate,
        lr_scheduler_type = cfg.training.lr_scheduler_type,
        max_grad_norm = cfg.training.max_grad_norm,

        fp16 = cfg.training.fp16,
        bf16 = cfg.training.bf16,

        logging_steps = cfg.training.logging_steps,
        eval_strategy = "steps",
        eval_steps = cfg.training.eval_steps,

        load_best_model_at_end = cfg.training.load_best_model_at_end,
        metric_for_best_model = cfg.training.metric_for_best_model,
        greater_is_better = cfg.training.greater_is_better,

        optim = cfg.training.optim,
        weight_decay = cfg.training.weight_decay,
        seed = cfg.seed,

        dataset_num_proc = cfg.training.dataset_num_proc,
        packing=cfg.training.packing,

        report_to = "wandb" if cfg.wandb.enabled else "none",
        run_name = cfg.experiment_name
    )
    
    # Select the loss: standard CE (default) or the perplexity objective
    loss_name = cfg.training.get('loss', 'ce')
    compute_loss_func = perplexity_loss if loss_name == 'perplexity' else None

    # Define trainer wrapper
    trainer = SFTTrainer(
        model = model,
        train_dataset = dst_train,
        eval_dataset = dst_val,
        args = args,
        compute_loss_func=compute_loss_func
    )

    return trainer

@hydra.main(
    config_path="configs", 
    config_name="config", 
    version_base=None
)
def main(cfg: DictConfig):
    container = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    cfg = OmegaConf.create(container)

    # W & B Initialize
    if cfg.wandb.enabled:
        import wandb

        wandb.init(
            project = cfg.wandb.project,
            name = cfg.experiment_name,
            config = container
        )
    
    # Load model & tokenizer based on given config
    model, tokenizer = load_model_and_tokenizer(cfg)

    # Load datasets from local directory
    dst_train, dst_val = load_local_dataset(cfg, tokenizer)

    # Define Trainer wrapper & start training
    trainer = build_trainer(model, tokenizer, dst_train, dst_val, cfg)
    resume_from_checkpoint = os.environ.get('RESUME_FROM_CHECKPOINT')
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # Push to the huggingface hub: adapter first, then merged model
    if cfg.hub_push:
        push_adapter_to_hub(trainer, tokenizer, cfg)
        push_to_hub_merged(trainer, tokenizer, cfg)

    # Shut Down W & A after training if enabled
    if cfg.wandb.enabled:
        wandb.finish()

if __name__ == '__main__':
    # Start the main process
    main()
