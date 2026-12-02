"""Log parser fixtures only; these are not model training or accuracy evidence."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("compare_training", Path(__file__).resolve().parents[1] / "scripts/compare_training.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TrainingLogTests(unittest.TestCase):
    def test_json_and_text_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.jsonl", Path(directory) / "b.log"
            a.write_text('{"step":1,"loss":2.0,"iteration_ms":10}\n{"step":2,"loss":1.0}\n')
            b.write_text('noise\nstep=1 loss=2.02\nstep=2 loss=1.01\n')
            baseline = module.read_log(a)
            candidate = module.read_log(b, r"step=(?P<step>\d+) loss=(?P<loss>[\d.]+)")
            summary, rows = module.compare(baseline, candidate, limit=.02)
            self.assertEqual(summary["acceptance"], "pass")
            self.assertAlmostEqual(summary["loss_difference_relative"]["max"], .01)
            self.assertEqual([row["step"] for row in rows], [1, 2])
            failed, _ = module.compare(baseline, candidate, limit=.001)
            self.assertEqual(failed["acceptance"], "fail")

    def test_reject_mixed_or_missing_steps_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.jsonl"
            path.write_text('{"step":1,"loss":2}\n{"step":1,"loss":3}\n')
            with self.assertRaises(ValueError):
                module.read_log(path)
        with self.assertRaises(ValueError):
            module.compare({1: {"loss": 1.0}}, {2: {"loss": 1.0}})
        result, _ = module.compare({1: {"loss": 0.0}}, {1: {"loss": float("nan")}}, limit=.01)
        self.assertEqual(result["acceptance"], "fail")
        self.assertEqual(result["nonfinite_steps"], [1])


if __name__ == "__main__":
    unittest.main()
