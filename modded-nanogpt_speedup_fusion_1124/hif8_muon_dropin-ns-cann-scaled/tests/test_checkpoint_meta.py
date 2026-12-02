"""Torch meta-device dtype checks: no tensor values and no CPU/NPU arithmetic."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch not installed; this is a metadata-only test")
class CheckpointMetadataTests(unittest.TestCase):
    def make_optimizer(self, gamma=2.5):
        from hif8_muon_dropin.checkpoint import OptimizerStateMixin
        from hif8_muon_dropin.runtime import MuonRuntime
        class Optimizer(OptimizerStateMixin, torch.optim.Optimizer):
            def __init__(self, p):
                super().__init__([p], {})
                self._hif8_runtime = MuonRuntime({"momentum": {"backend": "native_hif8", "gamma": gamma}})
        p = torch.nn.Parameter(torch.empty((2, 128), dtype=torch.bfloat16, device="meta"))
        return Optimizer(p), p

    def test_scale_survives_bf16_parameter_load(self):
        from hif8_muon_dropin.runtime import META_KEY
        from hif8_muon_dropin.config import codec_config
        optimizer, p = self.make_optimizer()
        optimizer.state[p] = {
            "muon_buffer_q": torch.empty((2, 128), dtype=torch.uint8, device="meta"),
            "muon_buffer_scale": torch.empty((2,), dtype=torch.float32, device="meta"),
            META_KEY: {"format_version": 1, "shape": [2, 128], "compute_dtype": "torch.float32",
                       "codec": codec_config(optimizer._hif8_runtime.config)},
        }
        checkpoint = optimizer.state_dict()
        restored, target = self.make_optimizer()
        restored.load_state_dict(checkpoint)
        self.assertEqual(restored.state[target]["muon_buffer_q"].dtype, torch.uint8)
        self.assertEqual(restored.state[target]["muon_buffer_scale"].dtype, torch.float32)
        wrong_codec, _ = self.make_optimizer(gamma=1.0)
        with self.assertRaises(ValueError):
            wrong_codec.load_state_dict(checkpoint)


if __name__ == "__main__":
    unittest.main()
