"""Use the 1118 root table and official HiF8 quantization for Muon momentum."""

import torch

from hif8_muon_dropin.experimental.code256_native_quant import (
    Code256NativeQuantProducer,
    encode_native_momentum,
)
from hif8_muon_dropin.experimental.code256_producer import GROUP, TARGET_MAX


def create_producer(build_dir, existing_code256_table, gradient, *, group_size=GROUP, m=TARGET_MAX):
    if group_size != GROUP or m != TARGET_MAX:
        raise ValueError("the 1118 Muon producer requires group128 and m=224")
    return Code256NativeQuantProducer(
        build_dir, device=gradient.device, table=existing_code256_table,
    )


@torch.no_grad()
def prepare_momentum(producer, state, gradient, *, beta=.95):
    """Update group128 state and return the BF16 input for AllToAll and NS."""
    meta = {"codec": "gamma3_code256_1118", "gamma": 3.,
            "group_size": GROUP, "m": TARGET_MAX, "shape": tuple(gradient.shape)}
    if not state:
        q, scales = encode_native_momentum(torch.zeros_like(gradient, dtype=torch.float32))
        state.update(q=q, scales=scales, meta=meta)
    if state.get("meta") != meta:
        raise ValueError("explicitly migrate existing momentum with its original decoder")
    return producer.update_(state["q"], state["scales"], gradient, beta=beta)
