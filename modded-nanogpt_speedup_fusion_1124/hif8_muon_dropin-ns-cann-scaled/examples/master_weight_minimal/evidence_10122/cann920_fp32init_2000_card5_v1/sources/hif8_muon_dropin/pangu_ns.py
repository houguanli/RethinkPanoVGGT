"""NS supplied by the user, with optional read-only diagnostic callbacks."""

from typing import Callable, Optional

import torch


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int,
    scaled_add_matmul: Optional[Callable[..., torch.Tensor]] = None,
    *,
    check=None,
    before_matmul=None,
) -> torch.Tensor:
    X = G
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    if check:
        check("ns.entry", X)
    X = X / (torch.norm(X, dim=[-2, -1], keepdim=True) + 1e-7)
    if check:
        check("ns.normalized", X)

    coeffs = [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ]
    fused_shape = X.shape
    if scaled_add_matmul is not None:
        X = X.reshape(-1, X.size(-2), X.size(-1)).contiguous()
    if before_matmul is not None:
        before_matmul()
    for index, (a, b, c) in enumerate(coeffs[:steps]):
        A = X @ X.mT
        if check:
            check("ns.{}.gram".format(index), A)
        if scaled_add_matmul is not None:
            A = A.contiguous()
            B = scaled_add_matmul(A, A, A, alpha=c, beta=b)
            if check:
                check("ns.{}.polynomial".format(index), B)
            X = scaled_add_matmul(B, X, X, alpha=1.0, beta=a)
        else:
            B = b * A + c * A @ A
            if check:
                check("ns.{}.polynomial".format(index), B)
            X = a * X + B @ X
        if check:
            check("ns.{}.output".format(index), X)

    if scaled_add_matmul is not None:
        X = X.reshape(fused_shape)
    if transposed:
        X = X.mT
    return X
