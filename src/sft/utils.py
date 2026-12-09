from typing import Dict, List, Optional
from omegaconf import DictConfig

from transformers import PreTrainedTokenizerFast
from trl import SFTTrainer

from datasets import load_dataset, Dataset


ROWS_PER_PROC = 3_000
TEXT_SLOT = "{text}"


def num_proc_for(cfg: DictConfig, n_rows: int) -> Optional[int]:
    workers = min(
        int(cfg.training.get('dataset_num_proc', 1) or 1),
        n_rows // ROWS_PER_PROC,
    )

    return workers if workers > 1 else None


def render_user(text: str, cfg: DictConfig) -> str:
    system_prompt = cfg.prompt.get('system_prompt', None)
    
    if system_prompt and TEXT_SLOT in system_prompt:
        raise ValueError(
            "prompt.system_prompt contains the {text} slot, and nothing fills it "
            "there: the system message is identical for every example, so the "
            "model would train on the literal placeholder and never see the "
            "sentence it is meant to correct. Move the slot (and the lines around "
            "it) into prompt.user_template."
        )

    user_template = cfg.prompt.get('user_template', None)
    if not user_template:
        return text

    return user_template.replace(TEXT_SLOT, text)


def tokenize(
    example:   Dict[str, str],
    tokenizer: PreTrainedTokenizerFast,
    cfg:       DictConfig
) -> Dict[str, List[int]]:
    # Get Instruction & Solution pairs
    instruction = example[cfg.data.user_field]
    solution    = example[cfg.data.assistant_field]

    # Optional system prompt
    system_prompt = cfg.prompt.get('system_prompt', None)

    # The example's input, wrapped in `prompt.user_template` when the prompt
    # defines one -- this is what fills the template's {text} slot.
    user_text = render_user(instruction, cfg)

    # Build the shared message prefix (system + user)
    base_messages = []
    if system_prompt:
        base_messages.append({'role': 'system', 'content': [{"type": "text", "text": system_prompt}]})
    base_messages.append({'role': 'user', 'content': [{"type": "text", "text": user_text}]})

    # Define prompt message
    prompt_message = list(base_messages)

    # Tokenize only prompt message
    prompt_ids = tokenizer.apply_chat_template(
        prompt_message,
        tokenize = True,
        add_generation_prompt = True,
        truncation = True,
        max_length = cfg.model.max_seq_length
    )
    if prompt_ids and isinstance(prompt_ids[0], (list, tuple)):
        prompt_ids = prompt_ids[0]

    # Get length of tokenized prompt message
    prompt_length = len(prompt_ids)

    # Define full conversation
    full_message = base_messages + [
        {'role': 'assistant', 'content': [{"type": "text", "text": solution}]}
    ]

    # Tokenize full conversation
    input_ids = tokenizer.apply_chat_template(
        full_message,
        tokenize = True,
        add_generation_prompt = False,
        truncation = True,
        max_length = cfg.model.max_seq_length
    )
    if input_ids and isinstance(input_ids[0], (list, tuple)):
        input_ids = input_ids[0]

    # Set `ignore_index` to prompt tokens to ignore during loss calculation
    labels = [-100] * prompt_length + input_ids[prompt_length:]

    # Return dictionary with corresponding fields
    out = {
        'input_ids': input_ids,
        'attention_mask': [1] * len(input_ids),
        'labels': labels
    }

    return out


def load_split(path: str) -> Dataset:
    fmt = "csv" if path.lower().endswith(".csv") else "json"
    return load_dataset(fmt, data_files={'data': path})['data']


def prepare_split(ds: Dataset, cfg: DictConfig) -> Dataset:
    num_proc = num_proc_for(cfg, len(ds))

    # Optionally keep only the pairs that were actually edited
    if cfg.data.get('only_changed', False) and 'changed' in ds.column_names:
        ds = ds.filter(lambda ex: bool(ex['changed']), num_proc=num_proc)

    return ds


def push_adapter_to_hub(
    trainer: SFTTrainer,
    tokenizer: PreTrainedTokenizerFast,
    cfg: DictConfig,
):
    model = trainer.model
    model.push_to_hub_merged(
        cfg.hub_repo,
        tokenizer,
        save_method="lora",
        revision="adapter"
    )


def push_to_hub_merged(
    trainer: SFTTrainer,
    tokenizer: PreTrainedTokenizerFast,
    cfg: DictConfig,
):
    model = trainer.model
    # Unsloth handles dequant + merge correctly for both 4bit and 16bit loads
    model.push_to_hub_merged(
        cfg.hub_repo,
        tokenizer,
        save_method="merged_16bit"
    )
