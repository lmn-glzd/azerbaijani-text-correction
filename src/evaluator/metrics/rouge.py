from abc import abstractmethod
from collections.abc import Sequence

from .base_metrics import Metric, References, Tokenizer
from .base_stats import PRFStats
from .utils import _as_list


class _RougeBase(Metric[PRFStats]):
    higher_is_better = True
    default_average = "macro"

    def __init__(self, beta: float = 1.0, tokenizer: Tokenizer | None = None):
        super().__init__(tokenizer)
        self.beta = beta

    @abstractmethod
    def _match_totals(self, pred: list[str], ref: list[str]) -> tuple[int, int, int]:
        ...

    def stats(self, prediction: str, references: References) -> PRFStats:
        pred = self.tokenize(prediction)
        candidates = (PRFStats(*self._match_totals(pred, self.tokenize(ref)))
                      for ref in _as_list(references))

        # The best-matching reference wins; max keeps the first one on ties.
        return max(candidates, key=lambda st: self._fmeasure(st, self.beta))

    def compute(self, stats: PRFStats) -> float:
        return self._fmeasure(stats, self.beta)


class RougeN(_RougeBase):
    def __init__(self, n: int = 1, beta: float = 1.0, tokenizer: Tokenizer | None = None):
        super().__init__(beta, tokenizer)
        self.n = n
        self.name = f"rouge{n}"

    def _match_totals(self, pred: list[str], ref: list[str]) -> tuple[int, int, int]:
        pn, rn = self._ngrams(pred, self.n), self._ngrams(ref, self.n)
        return sum((pn & rn).values()), sum(pn.values()), sum(rn.values())


class RougeL(_RougeBase):
    name = "rougeL"

    @staticmethod
    def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
        # Two rolling rows instead of the full table: only the previous row is read.
        prev = [0] * (len(b) + 1)
        for x in a:
            cur = [0] * (len(b) + 1)
            for j, y in enumerate(b, start=1):
                cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
            prev = cur
        return prev[-1]

    def _match_totals(self, pred: list[str], ref: list[str]) -> tuple[int, int, int]:
        return self._lcs(pred, ref), len(pred), len(ref)
