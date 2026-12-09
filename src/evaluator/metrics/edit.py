from collections.abc import Sequence

from .base_metrics import Metric, References, Tokenizer
from .base_stats import EditStats
from .utils import _as_list


class _EditRateBase(Metric[EditStats]):
    higher_is_better = False
    default_average = "micro"

    @staticmethod
    def _align(ref: Sequence[str], hyp: Sequence[str]) -> EditStats:
        m, n = len(ref), len(hyp)

        # dp[i][j]: edit distance between ref[:i] and hyp[:j]
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if ref[i - 1] == hyp[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1])

        # Walk back from the corner to split the distance into edit kinds.
        s = d = ins = 0
        i, j = m, n
        while i > 0 or j > 0:
            if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
                i, j = i - 1, j - 1
            elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
                s += 1
                i, j = i - 1, j - 1
            elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                d += 1
                i -= 1
            else:
                ins += 1
                j -= 1

        return EditStats(s, d, ins, m)

    def stats(self, prediction: str, references: References) -> EditStats:
        pred = self.tokenize(prediction)
        candidates = (self._align(self.tokenize(ref), pred) for ref in _as_list(references))

        # The closest reference wins; min keeps the first one on ties.
        return min(candidates, key=lambda st: st.rate)

    def compute(self, stats: EditStats) -> float:
        return stats.rate

    def precision(self, stats: EditStats) -> float:
        return self._precision(stats.to_prf())

    def recall(self, stats: EditStats) -> float:
        return self._recall(stats.to_prf())

    def fbeta(self, stats: EditStats, beta: float = 1.0) -> float:
        return self._fmeasure(stats.to_prf(), beta)


class WER(_EditRateBase):
    name = "wer"


class CER(_EditRateBase):
    name = "cer"

    def __init__(self, tokenizer: Tokenizer | None = None):
        super().__init__(tokenizer or list)
