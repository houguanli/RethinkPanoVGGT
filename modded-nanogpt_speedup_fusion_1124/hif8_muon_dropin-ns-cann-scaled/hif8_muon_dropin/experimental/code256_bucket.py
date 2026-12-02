"""Opt-in bucket update for the exact group128 Code256 producer."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from hif8_muon_dropin.experimental.code256_native_quant import Code256NativeQuantProducer
from hif8_muon_dropin.experimental.code256_producer import TARGET_MAX


def _disjoint_states(updates):
    intervals = sorted(
        (x.data_ptr(), x.data_ptr() + x.numel() * x.element_size())
        for q, scale, _, _ in updates for x in (q, scale)
    )
    return all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))


def load_native_launcher(build_dir, producer):
    """Load an explicitly built bucket bridge for the same kernel and target ABI."""
    if isinstance(producer, Code256NativeQuantProducer):
        raise ValueError("use update_many_ on the official-quant producer directly")
    directory = Path(build_dir).resolve()
    record = json.loads((directory / "code256_producer_build.json").read_text())
    kernel = "code256_producer_kernels.py"
    if record["identity"] != producer.record["identity"] or (
        record["sources"][kernel] != producer.record["sources"][kernel]
    ):
        raise RuntimeError("Code256 bucket producer source or ABI differs")
    lib = directory / record["library"]
    if hashlib.sha256(lib.read_bytes()).hexdigest() != record["library_sha256"]:
        raise RuntimeError("Code256 bucket library hash differs")
    name = lib.name.split(".")[0]
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, lib)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    elif Path(module.__file__).resolve() != lib:
        raise RuntimeError("only one Code256 bucket bridge may share a process")
    return module.code256_bucket_queued


def update_many_(producer, updates, *, native_launch=None):
    """Update ordered (q, FP32 scale, FP32 gradient, beta) entries and return BF16 NS inputs.

    Batch preparation uses the same Torch FP32 pow as Code256Producer. A scale
    slice starts on a 32-byte boundary. Shared or unaligned states follow the
    original per-tensor order and root calculation.
    """
    if isinstance(producer, Code256NativeQuantProducer):
        if native_launch is not None:
            raise ValueError("the legacy bucket bridge cannot encode an official-quant batch")
        return producer.update_many_(updates)

    import torch

    updates = tuple(updates)
    if any(not (producer.supports(q, s, g) and producer._valid_beta(b))
           for q, s, g, b in updates):
        raise ValueError("expected supported, device-local group128 momentum inputs")
    if any(g.numel() > 2**31 - 1 for _, _, g, _ in updates):
        raise ValueError("Code256 producer element count must fit in int32")

    lengths = [s.numel() for _, s, _, _ in updates]
    if len(updates) < 2 or any(size % 8 for size in lengths) or not _disjoint_states(updates):
        return [producer.update_(q, s, g, beta=b) for q, s, g, b in updates]

    with torch.no_grad(), torch.npu.device(producer.device):
        codes, scales, grads, betas = zip(*updates)
        packed = torch.cat([s.view(-1) for s in scales]).pow(1.0 / 3.0)
        outputs = [torch.empty_like(g, dtype=torch.bfloat16) for g in grads]
        if native_launch is not None:
            native_launch(codes, scales, grads, packed, producer.table, outputs, betas)
            return outputs
        stream = torch.npu.current_stream(producer.device)
        packed.record_stream(stream)
        producer.table.record_stream(stream)
        for (q, s, g, beta), root, ns in zip(updates, packed.split(lengths), outputs):
            for tensor in (q, s, g, ns):
                tensor.record_stream(stream)
            qv = q.view(1, -1)
            producer.launch(qv, root.view(1, -1), g.view(1, -1), producer.table,
                            qv, s.view(1, -1), ns.view(1, -1), g.numel(), q.shape[0],
                            float(beta), TARGET_MAX)
    return outputs
