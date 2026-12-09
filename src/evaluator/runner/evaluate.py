import asyncio
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datasets import load_dataset
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

from evaluator.metrics import BLEU, CER, WER
from evaluator.metrics.base_stats import BleuStats, EditStats
from vllm_client.tokenizer import Tokenizer

from .run import Sampling, evaluate_single

bleu = BLEU()
wer  = WER()
cer  = CER()

# Per-sample scores that are averaged as macro (mean over samples).
MACRO_KEYS = (
    "rouge1", "rouge2", "rougeL",
    "wer", "wer_precision", "wer_recall", "wer_f0_5",
    "cer", "cer_precision", "cer_recall", "cer_f0_5",
)


def _zero_edits() -> EditStats:
    return EditStats(0, 0, 0, 0)


@dataclass
class GECStats:
    bleu_stats: BleuStats = field(default_factory=BleuStats.zero)
    wer_stats:  EditStats = field(default_factory=_zero_edits)
    cer_stats:  EditStats = field(default_factory=_zero_edits)
    sums: dict[str, float] = field(default_factory=lambda: dict.fromkeys(MACRO_KEYS, 0.0))

    @staticmethod
    def _edits(m: dict[str, Any], prefix: str) -> EditStats:
        return EditStats(
            substitutions = m[f"{prefix}_substitutions"],
            deletions     = m[f"{prefix}_deletions"],
            insertions    = m[f"{prefix}_insertions"],
            ref_len       = m[f"{prefix}_ref_len"],
        )

    def update(self, m: dict[str, Any]) -> None:
        self.bleu_stats += BleuStats(
            clipped  = tuple(m["bleu_clipped"]),
            total    = tuple(m["bleu_total"]),
            pred_len = m["bleu_pred_len"],
            ref_len  = m["bleu_ref_len"],
        )
        self.wer_stats += self._edits(m, "w")
        self.cer_stats += self._edits(m, "c")

        for key in MACRO_KEYS:
            self.sums[key] += m[key]

    def micro_summary(self) -> dict[str, float]:
        return {
            "bleu": bleu.compute(self.bleu_stats),

            "wer":           wer.compute(self.wer_stats),
            "wer_precision": wer.precision(self.wer_stats),
            "wer_recall":    wer.recall(self.wer_stats),
            "wer_f0_5":      wer.fbeta(self.wer_stats, beta=0.5),

            "cer":           cer.compute(self.cer_stats),
            "cer_precision": cer.precision(self.cer_stats),
            "cer_recall":    cer.recall(self.cer_stats),
            "cer_f0_5":      cer.fbeta(self.cer_stats, beta=0.5),
        }

    def macro_summary(self, total: int) -> dict[str, float]:
        return {key: value / total for key, value in self.sums.items()}


async def evaluate_dataset(
    client: AsyncOpenAI,
    model_name: str,
    system_prompt: str | None,
    user_prompt: str | None,
    user_field: str,
    assistant_field: str,
    tokenizer: Tokenizer,
    filepath: str,
    sampling: Sampling = Sampling(),
    limit: int | None = None,
    output_dir: str | None = None,
    concurrency: int = 10,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fmt = "csv" if Path(filepath).suffix.lower() == ".csv" else "json"
    dataset = load_dataset(fmt, data_files={"test": filepath})["test"]

    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    total = len(dataset)
    if total == 0:
        raise ValueError(f"No examples to evaluate in {filepath}")

    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(concurrency)
    stats = GECStats()

    with ExitStack() as stack:
        jsonl_file = None
        if out_path is not None:
            jsonl_file = stack.enter_context(
                open(out_path / "results.jsonl", "w", encoding="utf-8")
            )
        executor = stack.enter_context(ProcessPoolExecutor())

        tasks = [
            evaluate_single(
                client=client,
                model_name=model_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                user_field=user_field,
                assistant_field=assistant_field,
                tokenizer=tokenizer,
                semaphore=semaphore,
                idx=i,
                sample=sample,
                sampling=sampling,
                jsonl_file=jsonl_file,
                executor=executor,
                chat_template_kwargs=chat_template_kwargs,
            )
            for i, sample in enumerate(dataset)
        ]

        with tqdm(total=total, desc="Dataset") as pbar:
            for coro in asyncio.as_completed(tasks):
                _, record = await coro
                stats.update(record["metrics"])
                pbar.update(1)

    summary = {
        "micro": stats.micro_summary(),
        "macro": stats.macro_summary(total),
        "total": total,
    }

    if out_path is not None:
        with open(out_path / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
