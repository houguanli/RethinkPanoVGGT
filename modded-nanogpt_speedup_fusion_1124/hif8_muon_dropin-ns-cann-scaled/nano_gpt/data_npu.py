"""Offline FineWeb10B GPT-2 uint16 shard reader (Track 3 256-int32 header format).

Consumes the EXACT pretokenized data shards used by the benchmark, if provided.
The deterministic synthetic source is ONLY a hardware smoke test, NOT a valid benchmark.
"""
from pathlib import Path
import glob
import numpy as np
import torch

MAGIC = 20240520
HEADER_BYTES = 1024


class TokenShards:
    def __init__(self, glob_pattern: str, *, global_tokens: int, rank: int, world_size: int,
                 seq_len: int, device, synthetic=False, vocab_size=50304, seed=1337,
                 one_pass=False):
        if global_tokens % (world_size * seq_len) != 0:
            raise ValueError("global_tokens must be divisible by world_size*seq_len")
        self.global_tokens = int(global_tokens)
        self.local_tokens = int(global_tokens // world_size)
        self.rank = int(rank)
        self.ws = int(world_size)
        self.seq_len = int(seq_len)
        self.device = device
        self.synthetic = bool(synthetic)
        self.vocab_size = int(vocab_size)
        self.one_pass = bool(one_pass)
        self.seed = int(seed)
        self.files = sorted(glob.glob(glob_pattern)) if not synthetic else []
        if not synthetic and not self.files:
            raise FileNotFoundError(f"No FineWeb shards found: {glob_pattern}. Transfer shards separately; see nano_gpt/README.md")
        self.file_index = 0
        self.pos = 0
        self.cached = None
        self._open_current()

    def _open_current(self):
        if self.synthetic:
            return
        if self.file_index >= len(self.files):
            if self.one_pass:
                raise StopIteration("Insufficient shards for requested training tokens")
            self.file_index = 0
        path = Path(self.files[self.file_index])
        hdr = np.fromfile(str(path), dtype="<i4", count=256)
        if hdr.size != 256 or hdr[0] != MAGIC or hdr[1] != 1:
            raise ValueError(f"Unexpected FineWeb format: {path}")
        n = int(hdr[2])
        actual = (path.stat().st_size - HEADER_BYTES) // 2
        if n != actual:
            raise ValueError(f"FineWeb shard token count/header mismatch {path}: {n} vs {actual}")
        self.cached = np.memmap(str(path), dtype="<u2", mode="r", offset=HEADER_BYTES, shape=(n,))

    def state_dict(self):
        return dict(file_index=self.file_index, pos=self.pos)

    def load_state_dict(self, st):
        self.file_index = int(st["file_index"])
        self.pos = int(st["pos"])
        self._open_current()

    def next_batch(self):
        if self.synthetic:
            # Per-rank deterministic stream, checkpoint-resumable, no torch RNG consumption.
            rng = np.random.default_rng(self.seed + self.pos * 31 + self.rank)
            ids = rng.integers(0, self.vocab_size, size=self.local_tokens + 1, dtype=np.int64)
            self.pos += 1
        else:
            if self.pos + self.global_tokens + 1 >= len(self.cached):
                self.file_index += 1
                self.pos = 0
                self._open_current()
            start = self.pos + self.rank * self.local_tokens
            ids = np.asarray(self.cached[start:start + self.local_tokens + 1], dtype=np.int64)
            self.pos += self.global_tokens
        # Explicit .copy() avoids aliasing mmap read-only region / numpy's writeability warnings.
        tokens = torch.from_numpy(np.array(ids, copy=True))
        x = tokens[:-1].to(device=self.device, dtype=torch.int32)
        y = tokens[1:].to(device=self.device, dtype=torch.int64)
        return x.view(-1, self.seq_len), y.view(-1, self.seq_len)
