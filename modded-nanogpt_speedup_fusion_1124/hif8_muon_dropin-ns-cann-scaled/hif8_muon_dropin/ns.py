"""Existing native matmul-add operators for 2D and batched BF16 NS."""

COEFFICIENTS = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
                (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
                (2.8366, -3.0525, 1.2012))


def reference_newton_schulz(g, steps, *, check=None):
    import torch
    x = g.mT if g.size(-2) > g.size(-1) else g
    if check:
        check("ns.entry", x)
    x = x / (torch.norm(x, dim=[-2, -1], keepdim=True) + 1e-7)
    if check:
        check("ns.normalized", x)
    for index, (a, b, c) in enumerate(COEFFICIENTS[:steps]):
        gram = x @ x.mT
        if check:
            check("ns.{}.gram".format(index), gram)
        polynomial = b * gram + c * gram @ gram
        if check:
            check("ns.{}.polynomial".format(index), polynomial)
        x = a * x + polynomial @ x
        if check:
            check("ns.{}.output".format(index), x)
    return x.mT if g.size(-2) > g.size(-1) else x


def fused_newton_schulz(g, steps, *, check=None):
    import torch
    import torch_npu
    x = g.mT if g.size(-2) > g.size(-1) else g
    if check:
        check("ns.entry", x)
    x = x / (torch.norm(x, dim=[-2, -1], keepdim=True) + 1e-7)
    if check:
        check("ns.normalized", x)
    # CANN 9.1 FusedMatMul rejects a batch axis > 1. Use the existing
    # aclnnBaddbmm-backed operator for those batches, without a Python loop.
    # Keep scalar products before the matmul, as in the supplied reference.
    batched = x.ndim == 3 and x.shape[0] > 1
    singleton = x.ndim == 3 and x.shape[0] == 1
    if singleton:
        x = x.squeeze(0)
    for index, (a, b, c) in enumerate(COEFFICIENTS[:steps]):
        gram = x @ x.mT
        if check:
            check("ns.{}.gram".format(index), gram)
        if batched:
            polynomial = torch.baddbmm(b * gram, c * gram, gram)
            if check:
                check("ns.{}.polynomial".format(index), polynomial)
            x = torch.baddbmm(a * x, polynomial, x)
        else:
            polynomial = torch_npu.npu_fused_matmul(c * gram, gram, x3=b * gram, fused_op_type="add")
            if check:
                check("ns.{}.polynomial".format(index), polynomial)
            x = torch_npu.npu_fused_matmul(polynomial, x, x3=a * x, fused_op_type="add")
        if check:
            check("ns.{}.output".format(index), x)
    if singleton:
        x = x.unsqueeze(0)
    return x.mT if g.size(-2) > g.size(-1) else x
