"""Fast CPU-only unit tests. NPU native HiFloat8 must be tested on Ascend separately."""
import pathlib
import sys
import tempfile
import unittest
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'records' / 'track_3_optimization'))
from model import GPT, initialize_like_track3
from muon_npu import MuonNPU, newton_schulz
from data_npu import TokenShards


class BasicTest(unittest.TestCase):
    def test_model_forward_backward(self):
        torch.manual_seed(17)
        model = GPT(vocab_size=1024, num_layers=2, model_dim=128, head_dim=64)
        initialize_like_track3(model)
        x = torch.randint(0, 1024, (2, 32), dtype=torch.int32)
        y = torch.randint(0, 1024, (2, 32), dtype=torch.int64)
        loss = model(x, y)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_muon_step_state_fp32(self):
        p = torch.nn.Parameter(torch.randn(8, 12))
        p.grad = torch.ones_like(p) * 0.1
        o = MuonNPU([p], state_mode='fp32', warmup_steps=0)
        o.step(1)
        self.assertEqual(o.persistent_bytes(), p.numel() * 4)
        self.assertEqual(o.state[p]['momentum'].dtype, torch.float32)
        self.assertTrue(torch.isfinite(p).all().item())

    def test_fineweb_bin_reader(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / 'fineweb_train_000001.bin'
            head = np.zeros(256, dtype='<i4')
            head[:3] = [20240520, 1, 1025]
            with path.open('wb') as f:
                head.tofile(f)
                np.arange(1025, dtype='<u2').tofile(f)
            loader = TokenShards(str(path), global_tokens=512, rank=0, world_size=1,
                                 seq_len=64, device='cpu', synthetic=False)
            x, y = loader.next_batch()
            self.assertEqual(x.shape, (8, 64))
            self.assertEqual(x[0,0].item(), 0)
            self.assertEqual(y[0,0].item(), 1)


if __name__ == '__main__':
    unittest.main()
