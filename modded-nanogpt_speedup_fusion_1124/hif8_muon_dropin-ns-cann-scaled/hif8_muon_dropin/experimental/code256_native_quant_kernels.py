"""Fuse the 1118 momentum update up to the BF16 input of native HiF8 quantization."""

from ..kernels._api import *
from .code256_producer_kernels import _decode_update

GROUP = 128
TILE_ROWS = 32


def _store_cube(momentum, cubed, offset, mask, bfmask, narrow):
    squared = Reg(DT.float)
    result = Reg(DT.bfloat16)
    mul(squared, momentum, momentum, mask)
    mul(squared, squared, momentum, mask)
    cast(result, squared, narrow, bfmask)
    reg_to_ub_downsample(cubed[offset], result)


@vf()
def code256_update_cube_vf(qold: Tensor, roots: Tensor, grad: Tensor, lookup: Tensor,
                          cubed: Tensor, ns: Tensor, rows: Var, beta: Var):
    mask, bfmask = MaskReg(DT.float), MaskReg(DT.bfloat16)
    imask = MaskReg(DT.uint32)
    byte_mask = Reg(DT.uint32)
    root = Reg(DT.float)
    code = Reg(DT.hif8)
    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="code256_native_bf16")
    dup(byte_mask, 255, imask)
    for row in range(rows):
        first = Var(row * GROUP)
        second = Var(first + 64)
        ub_to_reg_single(root, roots[row])
        left = _decode_update(code, qold, grad, lookup, ns, root, first, beta,
                              mask, byte_mask, imask, narrow, bfmask)
        _store_cube(left, cubed, first, mask, bfmask, narrow)
        right = _decode_update(code, qold, grad, lookup, ns, root, second, beta,
                               mask, byte_mask, imask, narrow, bfmask)
        _store_cube(right, cubed, second, mask, bfmask, narrow)


@kernel(mode="vec")
def code256_momentum_g128_prequant(qold: GMTensor, roots: GMTensor, gradient: GMTensor,
                                  table: GMTensor, cubed: GMTensor, ns: GMTensor,
                                  total: Var, rows: Var, beta: Var):
    qb = DBuff(DT.uint8, [1, TILE_ROWS * GROUP], Position.UB)
    rb = DBuff(DT.float, [1, TILE_ROWS], Position.UB)
    gb = DBuff(DT.float, [1, TILE_ROWS * GROUP], Position.UB)
    cb = DBuff(DT.bfloat16, [1, TILE_ROWS * GROUP], Position.UB)
    nb = DBuff(DT.bfloat16, [1, TILE_ROWS * GROUP], Position.UB)
    lookup = Tensor(DT.float, [1, 256], Position.UB)

    work_rows = Var(TILE_ROWS)
    if rows < TILE_ROWS * GetVecNum():
        work_rows <<= CeilDiv(CeilDiv(rows, GetVecNum()), 8) * 8
    tiles = CeilDiv(rows, work_rows)
    per_core = CeilDiv(tiles, GetVecNum())
    begin = Var(GetVecIdx() * per_core)
    end = Min(begin + per_core, tiles)
    with auto_sync():
        lookup <<= table
        for tile in range(begin, end):
            row = Var(tile * work_rows)
            valid = Min(work_rows, rows - row)
            start = Var(row * GROUP)
            count = Min(total - start, valid * GROUP)
            q, r, g, c, n = qb[tile], rb[tile], gb[tile], cb[tile], nb[tile]
            q[0:1, 0:count] <<= qold[0:1, start:start + count]
            r[0:1, 0:valid] <<= roots[0:1, row:row + valid]
            g[0:1, 0:count] <<= gradient[0:1, start:start + count]
            code256_update_cube_vf(q.reinterpret(DT.hif8), r, g, lookup, c, n, valid, beta)
            cubed[0:1, start:start + count] <<= c[0:1, 0:count]
            ns[0:1, start:start + count] <<= n[0:1, 0:count]
    return cubed, ns
