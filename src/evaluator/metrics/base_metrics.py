from __future__ import annotations

import operator
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from functools import reduce
from typing import Generic, Literal, TypeVar, Union

from .base_stats import PRFStats

References = Union[str, Sequence[str]]
Average = Literal["micro", "macro"]
Tokenizer = Callable[[str], list[str]]

# Per-sample statistics; must support `+` so they can be pooled for micro averaging.
StatsT = TypeVar("StatsT")


class Metric(ABC, Generic[StatsT]):
    higher_is_better: bool = True
    default_average: Average = "micro"
    name: str = "metric"

    def __init__(self, tokenizer: Tokenizer | None = None):
        self.tokenize = tokenizer or str.split

    @abstractmethod
    def stats(self, prediction: str, references: References) -> StatsT:
        ...

    @abstractmethod
    def compute(self, stats: StatsT) -> float:
        ...

    def score(self, prediction: str, references: References) -> float:
        return self.compute(self.stats(prediction, references))

    def corpus_score(
        self,
        predictions: Sequence[str],
        references: Sequence[References],
        average: Average | None = None,
    ) -> float:
        average = average or self.default_average
        all_stats = [self.stats(p, r) for p, r in zip(predictions, references)]

        if not all_stats:
            return 0.0

        if average == "micro":
            return self.compute(reduce(operator.add, all_stats))

        if average == "macro":
            return sum(self.compute(s) for s in all_stats) / len(all_stats)

        raise ValueError(f"average must be 'micro' or 'macro', got {average!r}")

    @staticmethod
    def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
        return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

    @staticmethod
    def _precision(stats: PRFStats) -> float:
        return stats.match / stats.pred_total if stats.pred_total else 0.0

    @staticmethod
    def _recall(stats: PRFStats) -> float:
        return stats.match / stats.ref_total if stats.ref_total else 0.0

    @classmethod
    def _fmeasure(cls, stats: PRFStats, beta: float = 1.0) -> float:
        p, r = cls._precision(stats), cls._recall(stats)

        if p + r == 0:
            return 0.0
        b2 = beta ** 2

        return (1 + b2) * p * r / (r + b2 * p)
