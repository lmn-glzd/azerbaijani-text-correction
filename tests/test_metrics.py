"""Tests for the edit-distance metrics (CER/WER) used in the evaluation.

Run from the repository root:  python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

# The metrics package has no third-party dependencies, so it is imported from src
# directly; the evaluator's other modules (vLLM, OpenAI client) are not needed here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "evaluator"))

from metrics import CER, WER, EditStats  # noqa: E402


class EditStatsTest(unittest.TestCase):
    def test_rate_and_pooling(self):
        a = EditStats(substitutions=1, deletions=0, insertions=1, ref_len=4)
        b = EditStats(substitutions=0, deletions=2, insertions=0, ref_len=6)
        self.assertEqual(a.rate, 0.5)
        pooled = a + b
        self.assertEqual(pooled, EditStats(1, 2, 1, 10))
        self.assertAlmostEqual(pooled.rate, 0.4)

    def test_empty_reference(self):
        self.assertEqual(EditStats(0, 0, 0, 0).rate, 0.0)
        self.assertEqual(EditStats(0, 0, 2, 0).rate, float("inf"))


class WERTest(unittest.TestCase):
    def setUp(self):
        self.wer = WER()

    def test_identical(self):
        self.assertEqual(self.wer.score("bu gün hava yaxşıdır", "bu gün hava yaxşıdır"), 0.0)

    def test_edit_kinds(self):
        # reference: 4 words; one substitution, one deletion
        st = self.wer.stats("bu gun yaxşıdır", "bu gün hava yaxşıdır")
        self.assertEqual((st.substitutions, st.deletions, st.insertions, st.ref_len), (1, 1, 0, 4))
        self.assertAlmostEqual(self.wer.compute(st), 0.5)

    def test_insertion(self):
        st = self.wer.stats("bu gün çox hava", "bu gün hava")
        self.assertEqual((st.substitutions, st.deletions, st.insertions), (0, 0, 1))

    def test_micro_vs_macro(self):
        preds = ["a b", "x y z w"]
        refs = ["a c", "x y z w"]
        self.assertAlmostEqual(self.wer.corpus_score(preds, refs, "micro"), 1 / 6)
        self.assertAlmostEqual(self.wer.corpus_score(preds, refs, "macro"), 0.25)

    def test_closest_reference_wins(self):
        self.assertEqual(self.wer.score("a b c", ["x y z", "a b c"]), 0.0)


class CERTest(unittest.TestCase):
    def setUp(self):
        self.cer = CER()

    def test_azerbaijani_letters(self):
        # "cox" -> "çox": one character substitution out of three
        st = self.cer.stats("cox", "çox")
        self.assertEqual((st.substitutions, st.deletions, st.insertions, st.ref_len), (1, 0, 0, 3))

    def test_whitespace_counts_as_character(self):
        self.assertAlmostEqual(self.cer.score("ab", "a b"), 1 / 3)


if __name__ == "__main__":
    unittest.main()
