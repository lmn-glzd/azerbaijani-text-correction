from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PRFStats:
    match:      int
    pred_total: int
    ref_total:  int

    def __add__(self, o: PRFStats) -> PRFStats:
        return PRFStats(
            match      = self.match + o.match,
            pred_total = self.pred_total + o.pred_total,
            ref_total  = self.ref_total + o.ref_total,
        )


@dataclass(frozen=True, slots=True)
class EditStats:
    substitutions: int
    deletions:     int
    insertions:    int
    ref_len:       int

    @property
    def edits(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def matches(self) -> int:
        return self.ref_len - self.substitutions - self.deletions

    @property
    def hyp_len(self) -> int:
        return self.matches + self.substitutions + self.insertions

    @property
    def rate(self) -> float:
        if self.ref_len == 0:
            return 0.0 if self.edits == 0 else float("inf")
        return self.edits / self.ref_len

    def to_prf(self) -> PRFStats:
        return PRFStats(match=self.matches, pred_total=self.hyp_len, ref_total=self.ref_len)

    def __add__(self, o: EditStats) -> EditStats:
        return EditStats(
            substitutions = self.substitutions + o.substitutions,
            deletions     = self.deletions + o.deletions,
            insertions    = self.insertions + o.insertions,
            ref_len       = self.ref_len + o.ref_len,
        )


@dataclass(frozen=True, slots=True)
class BleuStats:
    clipped:  tuple[int, ...]
    total:    tuple[int, ...]
    pred_len: int
    ref_len:  int

    @classmethod
    def zero(cls, max_n: int = 4) -> BleuStats:
        return cls((0,) * max_n, (0,) * max_n, 0, 0)

    def __add__(self, o: BleuStats) -> BleuStats:
        return BleuStats(
            clipped  = tuple(a + b for a, b in zip(self.clipped, o.clipped, strict=True)),
            total    = tuple(a + b for a, b in zip(self.total, o.total, strict=True)),
            pred_len = self.pred_len + o.pred_len,
            ref_len  = self.ref_len + o.ref_len,
        )
