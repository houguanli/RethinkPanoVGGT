"""Explicit attention backend selection; production defaults to original SDPA."""

from contextlib import nullcontext


def attention_context(backend):
    if backend == "auto":
        return nullcontext()
    if backend != "math":
        raise ValueError("attention backend must be auto or math")
    import torch
    from unittest.mock import patch

    # Some TorchNPU versions ignore sdpa_kernel(MATH). Call the ATen math
    # primitive explicitly. This is opt-in and does not edit model.py.
    def math_attention(query, key, value, attn_mask=None, dropout_p=0.,
                       is_causal=False, *, scale=None, enable_gqa=False):
        return torch.ops.aten._scaled_dot_product_attention_math(
            query, key, value, attn_mask, dropout_p, is_causal,
            scale=scale, enable_gqa=enable_gqa)[0]

    return patch("torch.nn.functional.scaled_dot_product_attention", math_attention)
