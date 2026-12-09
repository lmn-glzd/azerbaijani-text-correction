import asyncio
import json
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any, TextIO

from openai import AsyncOpenAI

from evaluator.metrics import BLEU, CER, WER, EditStats, RougeL, RougeN
from vllm_client.tokenizer import Tokenizer

from .prompt import build_messages

rouge1 = RougeN(n=1)
rouge2 = RougeN(n=2)
rougeL = RougeL()
bleu   = BLEU()
wer    = WER()
cer    = CER()


@dataclass(frozen=True, slots=True)
class Sampling:
    temperature:    float = 0.7
    top_k:          int   = 40
    top_p:          float = 1.0
    repeat_penalty: float = 1.0


def _edit_scores(name: str, metric: WER | CER, stats: EditStats) -> dict[str, float | int]:
    # Raw counts are prefixed "w_"/"c_" so the corpus-level score can be
    # recomputed from pooled stats.
    prefix = name[0]
    return {
        name:                    metric.compute(stats),
        f"{name}_precision":     metric.precision(stats),
        f"{name}_recall":        metric.recall(stats),
        f"{name}_f0_5":          metric.fbeta(stats, beta=0.5),
        f"{prefix}_substitutions": stats.substitutions,
        f"{prefix}_deletions":     stats.deletions,
        f"{prefix}_insertions":    stats.insertions,
        f"{prefix}_ref_len":       stats.ref_len,
    }


def _score(content: str, reference: str) -> dict[str, Any]:
    bleu_stats = bleu.stats(content, reference)

    return {
        # rouge is corpus-averaged as macro (mean of per-sample scores)
        "rouge1": rouge1.score(content, reference),
        "rouge2": rouge2.score(content, reference),
        "rougeL": rougeL.score(content, reference),

        # bleu is corpus-averaged as micro; raw n-gram counts are kept
        # so the corpus-level score can be recomputed from pooled stats
        "bleu_clipped":  list(bleu_stats.clipped),
        "bleu_total":    list(bleu_stats.total),
        "bleu_pred_len": bleu_stats.pred_len,
        "bleu_ref_len":  bleu_stats.ref_len,

        # wer/cer are corpus-averaged as both macro (this per-sample
        # score) and micro (via the raw edit counts)
        **_edit_scores("wer", wer, wer.stats(content, reference)),
        **_edit_scores("cer", cer, cer.stats(content, reference)),
    }


async def evaluate_single(
    client: AsyncOpenAI,
    model_name: str,
    system_prompt: str | None,
    user_prompt: str | None,
    user_field: str,
    assistant_field: str,
    tokenizer: Tokenizer,
    semaphore: asyncio.Semaphore,
    idx: int,
    sample: dict[str, Any],
    sampling: Sampling,
    jsonl_file: TextIO | None = None,
    executor: Executor | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    messages = build_messages(sample[user_field], system_prompt, user_prompt)

    usage = await asyncio.to_thread(tokenizer.count_chat, messages, model_name, chat_template_kwargs)
    max_completion_tokens = max(usage["max_model_len"] - usage["count"], 1)

    async with semaphore:
        response = await client.chat.completions.create(
            messages=messages,
            model=model_name,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            max_completion_tokens=max_completion_tokens,
            extra_body={
                "repetition_penalty": sampling.repeat_penalty,
                "top_k": sampling.top_k,
                "chat_template_kwargs": chat_template_kwargs,
            },
        )

    # A null content (e.g. the model emitted only a tool call) scores as empty.
    content = response.choices[0].message.content or ""
    reference = sample[assistant_field]

    loop = asyncio.get_running_loop()
    metrics = await loop.run_in_executor(executor, _score, content, reference)

    record = {
        "id": idx,
        "author_text": sample[user_field],
        "editor_text": reference,
        "raw_response": content,
        "metrics": metrics,
    }

    # Writes need no lock: they never await, so no other task can interleave.
    if jsonl_file is not None:
        jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        jsonl_file.flush()

    return idx, record
