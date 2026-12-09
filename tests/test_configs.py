"""Consistency checks for the Hydra configs (no third-party dependencies).

Run from the repository root:  python -m unittest discover -s tests
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFT_MODELS = ROOT / "src" / "sft" / "configs" / "model"
EVAL_MODELS = ROOT / "src" / "evaluator" / "configs" / "model"


def field(path: Path, key: str) -> str:
    m = re.search(rf'^{key}:\s*"?([^"\n]+?)"?\s*$', path.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else ""


class ModelConfigTest(unittest.TestCase):
    def test_same_models_for_training_and_evaluation(self):
        sft = sorted(p.relative_to(SFT_MODELS) for p in SFT_MODELS.rglob("*.yaml"))
        ev = sorted(p.relative_to(EVAL_MODELS) for p in EVAL_MODELS.rglob("*.yaml"))
        self.assertEqual(sft, ev)
        self.assertEqual(len(sft), 13)

    def test_same_base_checkpoint(self):
        for p in SFT_MODELS.rglob("*.yaml"):
            q = EVAL_MODELS / p.relative_to(SFT_MODELS)
            self.assertEqual(field(p, "name"), field(q, "path"), p)

    def test_no_machine_specific_paths(self):
        for p in (ROOT / "src").rglob("*.yaml"):
            text = p.read_text(encoding="utf-8")
            self.assertNotIn("/home/", text, p)
            self.assertNotIn("/workspace/", text, p)

    def test_base_checkpoints_are_instruction_tuned(self):
        for p in EVAL_MODELS.rglob("*.yaml"):
            hf_id = field(p, "path")
            org = hf_id.split("/")[0]
            if org == "google":
                self.assertTrue(hf_id.endswith("-it"), hf_id)
            elif org == "meta-llama":
                self.assertTrue(hf_id.endswith("-Instruct"), hf_id)
            else:
                self.assertEqual(org, "Qwen", hf_id)
                self.assertNotIn("-Base", hf_id)


if __name__ == "__main__":
    unittest.main()
