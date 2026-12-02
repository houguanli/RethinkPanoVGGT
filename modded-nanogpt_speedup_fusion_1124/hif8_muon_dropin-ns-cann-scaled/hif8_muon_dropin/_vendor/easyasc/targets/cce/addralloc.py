"""Emission-time on-chip address allocation for the CCE target (plan D4).

AscendC allocates local-tensor space at run time through ``TPipe::InitBuffer``
(a bump allocator that never frees). The CCE target has no TPipe, so the same
bump happens here, at emission time, and the resulting literal address is
baked into the generated ``Tensor<T> name((__ubuf__ T*)0x...)`` declaration.
Allocation order is the instruction order, i.e. exactly the order in which the
AscendC build would have called InitBuffer -- which keeps the two backends'
layouts comparable during A/B.

Alignment mirrors the granularities tensorutils.h relies on: 32 B for UB/L1,
one full fractal for the L0 banks (512 B for L0A/L0B, 1 KB for L0C). The cube
batch re-checks these against TPipe's actual rules before enabling the cube
positions.
"""

from __future__ import annotations

from typing import Dict

from ...utils.positions import Position
from ..base import ResourceLimits


class CceAddressError(RuntimeError):
    """A tensor does not fit, or its position is not yet supported."""


# Keyed by PositionType.name -- the position objects themselves are not
# hashable by design.
_ALIGN = {
    "UB": 32,
    "L1": 32,
    "L0A": 512,
    "L0B": 512,
    "L0C": 1024,
    "BT": 32,
}

_CAP_FIELD = {
    "UB": "ub",
    "L1": "l1",
    "L0A": "l0a",
    "L0B": "l0b",
    "L0C": "l0c",
    "BT": "bt",
}


class CceAddressAllocator:
    """One bump cursor per on-chip position; never frees (TPipe semantics)."""

    def __init__(self, limits: ResourceLimits):
        self._limits = limits
        self._cursor: Dict[str, int] = {}

    def alignment(self, position) -> int:
        """The bump alignment for a position (also used by the run-time
        cursor emission for dynamic-shape positions, plan D4)."""
        pos_name = getattr(position, "name", str(position))
        if pos_name not in _ALIGN:
            raise CceAddressError(f"cce target: unsupported position {pos_name}")
        return _ALIGN[pos_name]

    def allocate(self, position, nbytes: int, name: str) -> int:
        pos_name = getattr(position, "name", str(position))
        if pos_name not in _ALIGN:
            raise CceAddressError(
                f"cce target cannot place tensor {name!r}: unsupported position {pos_name}")
        if nbytes < 0:
            raise CceAddressError(f"cce target: negative size for tensor {name!r}: {nbytes}")
        align = _ALIGN[pos_name]
        base = self._cursor.get(pos_name, 0)
        base = (base + align - 1) // align * align
        end = base + nbytes
        cap = getattr(self._limits, _CAP_FIELD[pos_name])
        if end > cap:
            raise CceAddressError(
                f"cce target: {pos_name} overflow allocating {name!r}: "
                f"{end} bytes needed, {cap} available")
        self._cursor[pos_name] = end
        return base
