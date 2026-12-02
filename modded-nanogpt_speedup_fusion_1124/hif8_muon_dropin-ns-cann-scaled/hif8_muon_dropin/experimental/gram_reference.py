"""NPU numerical reference for moving normalization past the first Gram.

This is NOT a companding replacement or a fused kernel. It keeps the supplied
CANN scale-add NS loop and changes only its first Gram construction. Real
arithmetic is equivalent; BF16 rounding is deliberately exposed for checking.
FP32 input copies and partial Gram buffers make this unsuitable for speed or
memory-saving claims.
"""

import torch


@torch.no_grad()
def first_gram_reordered_ns(value, steps, scaled_add_matmul, *, chunk_columns=None, check=None):
    from hif8_muon_dropin.ns import COEFFICIENTS

    if value.device.type != "npu" or value.dtype != torch.bfloat16 or value.dim() < 2:
        raise ValueError("the reference requires a BF16 NPU matrix or batch of matrices")
    if torch.npu.matmul.allow_hf32:
        raise ValueError("FP32 Gram reference requires allow_hf32=False")
    if steps < 1 or steps > len(COEFFICIENTS):
        raise ValueError("the first-Gram reference requires 1..5 NS rounds")
    if chunk_columns is not None and (type(chunk_columns) is not int or chunk_columns <= 0):
        raise ValueError("chunk_columns must be None or a positive integer")
    if scaled_add_matmul is None:
        raise ValueError("use the actual validated CANN scale-add callable")

    transposed = value.size(-2) > value.size(-1)
    oriented = value.mT if transposed else value
    if check:
        check("ns.entry", oriented)
    # Keep the original BF16 norm, epsilon addition, and normalized X. Only
    # A at round zero changes; no norm/epsilon precision change is hidden here.
    denominator = torch.norm(oriented, dim=[-2, -1], keepdim=True) + 1e-7
    normalized = oriented / denominator
    if check:
        check("ns.normalized", normalized)
    shape = normalized.shape
    x = normalized.reshape(-1, shape[-2], shape[-1]).contiguous()
    u = oriented.reshape(-1, shape[-2], shape[-1])
    columns = u.size(-1)
    chunk_columns = columns if chunk_columns is None else chunk_columns
    gram_sum = None
    for start in range(0, columns, chunk_columns):
        # Numerical feasibility only. A future AIC/AIV implementation would
        # consume BF16 tiles and accumulate FP32 without materializing this copy.
        part = u[..., start:start + chunk_columns].float().contiguous()
        partial = part @ part.mT
        if gram_sum is None:
            gram_sum = partial
        else:
            gram_sum.add_(partial)
    d = denominator.reshape(-1, 1, 1).float()
    first_gram = (gram_sum / (d * d)).to(value.dtype)

    for index, (a, b, c) in enumerate(COEFFICIENTS[:steps]):
        gram = first_gram if index == 0 else x @ x.mT
        if check:
            check("ns.{}.gram".format(index), gram)
        gram = gram.contiguous()
        polynomial = scaled_add_matmul(gram, gram, gram, alpha=c, beta=b)
        if check:
            check("ns.{}.polynomial".format(index), polynomial)
        x = scaled_add_matmul(polynomial, x, x, alpha=1.0, beta=a)
        if check:
            check("ns.{}.output".format(index), x)
    x = x.reshape(shape)
    return x.mT if transposed else x
