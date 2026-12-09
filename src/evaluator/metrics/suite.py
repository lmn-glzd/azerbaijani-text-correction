from collections.abc import Sequence

from .base_metrics import Metric, References


class MetricSuite:
    def __init__(self, metrics: Sequence[Metric]):
        self.metrics = list(metrics)

    def evaluate(
        self,
        predictions: Sequence[str],
        references: Sequence[References],
    ) -> dict[str, float]:
        return {m.name: m.corpus_score(predictions, references) for m in self.metrics}
