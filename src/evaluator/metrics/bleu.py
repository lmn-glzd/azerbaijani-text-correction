import math
from collections import Counter

from .base_metrics import Metric, References, Tokenizer
from .base_stats import BleuStats
from .utils import _as_list


class BLEU(Metric[BleuStats]):
    higher_is_better = True
    default_average = "micro"
    name = "bleu"

    def __init__(self, max_n: int = 4, smooth: bool = False, tokenizer: Tokenizer | None = None):
        super().__init__(tokenizer)
        self.max_n = max_n
        self.smooth = smooth

    @staticmethod
    def _closest(pred_len: int, ref_lens: list[int]) -> int:
        return min(ref_lens, key=lambda rl: (abs(rl - pred_len), rl))

    def stats(self, prediction: str, references: References) -> BleuStats:
        pred = self.tokenize(prediction)
        ref_lists = [self.tokenize(r) for r in _as_list(references)]
        clipped, total = [0] * self.max_n, [0] * self.max_n

        for n in range(1, self.max_n + 1):
            pn = self._ngrams(pred, n)

            # Each n-gram counts at most as often as in the reference that has it most.
            max_ref: Counter[tuple[str, ...]] = Counter()
            for r in ref_lists:
                max_ref |= self._ngrams(r, n)

            clipped[n - 1] = sum((pn & max_ref).values())
            total[n - 1] = sum(pn.values())

        return BleuStats(
            clipped  = tuple(clipped),
            total    = tuple(total),
            pred_len = len(pred),
            ref_len  = self._closest(len(pred), [len(r) for r in ref_lists]),
        )

    def compute(self, stats: BleuStats) -> float:
        precisions = []
        for num, den in zip(stats.clipped, stats.total):
            if self.smooth:
                num, den = num + 1, den + 1
            precisions.append(num / den if den else 0.0)

        if min(precisions) > 0:
            geo = math.exp(sum(math.log(p) for p in precisions) / self.max_n)
        else:
            geo = 0.0

        c, r = stats.pred_len, stats.ref_len
        bp = 1.0 if c > r else (math.exp(1 - r / c) if c else 0.0)

        return bp * geo
