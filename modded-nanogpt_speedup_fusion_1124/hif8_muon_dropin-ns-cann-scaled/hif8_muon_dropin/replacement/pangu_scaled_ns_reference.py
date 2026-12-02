"""Independent reference: NS function supplied by the user on 2026-11-04."""

from typing import Callable, Optional

import torch


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int,
    scaled_add_matmul: Optional[Callable[..., torch.Tensor]] = None,
) -> torch.Tensor:
    """
    Matrix orthogonalization using Newton-Schulz iteration (matrix zeroth power).
    Derived from optimized iterative coefficients for numerical stability and convergence.

    Args:
        G: Input matrix/tensor to orthogonalize
        steps: Number of Newton-Schulz iteration steps to run
        scaled_add_matmul: Optional validated PanGu scale-add matmul callable

    Returns:
        Orthogonalized tensor with the same shape as input
    """
    X = G
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT

    X = X / (torch.norm(X, dim=[-2, -1], keepdim=True) + 1e-7)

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
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        if scaled_add_matmul is not None:
            A = A.contiguous()
            B = scaled_add_matmul(
                A,
                A,
                A,
                alpha=c,
                beta=b,
            )
            X = scaled_add_matmul(
                B,
                X,
                X,
                alpha=1.0,
                beta=a,
            )
        else:
            B = b * A + c * A @ A
            X = a * X + B @ X

    if scaled_add_matmul is not None:
        X = X.reshape(fused_shape)
    if transposed:
        X = X.mT
    return X
