"""Group-128 Code256 producer using the same FP32 cube-root table and scales."""

from ..kernels._api import *

GROUP = 128
TILE_ROWS = 32


def _decode_update(q, qbuf, gbuf, table, ns, root, offset, beta, mask,
                   byte_mask, imask, narrow, bfmask):
    index = Reg(DT.uint32)
    momentum, g = Reg(DT.float), Reg(DT.float)
    bf16 = Reg(DT.bfloat16)
    ub_to_reg_unpack4(q, qbuf[offset])
    vand(index, q.reinterpret(DT.uint32), byte_mask, imask)
    ub_to_reg_gather(momentum, table, index, mask)
    mul(momentum, momentum, root, mask)
    ub_to_reg_normal(g, gbuf[offset])
    muls(momentum, momentum, beta, mask)
    add(momentum, momentum, g, mask)
    axpy(g, momentum, beta, mask)
    cast(bf16, g, narrow, bfmask)
    reg_to_ub_downsample(ns[offset], bf16)
    return momentum


def _encode(momentum, qbuf, offset, divisor, mask, bfmask, qmask, narrow, widen, quant, division):
    work, scale_domain = Reg(DT.float), Reg(DT.float)
    bf16, code = Reg(DT.bfloat16), Reg(DT.hif8)
    mul(work, momentum, momentum, mask)
    mul(scale_domain, work, momentum, mask)
    cast(bf16, scale_domain, narrow, bfmask)
    cast(scale_domain, bf16, widen, mask)
    div(scale_domain, scale_domain, divisor, mask, config=division)
    cast(code, scale_domain, quant, qmask)
    reg_to_ub_pack4(qbuf[offset], code, qmask)


@vf()
def code256_momentum_g128_vf(qold: Tensor, roots: Tensor, gradient: Tensor, table: Tensor,
                            qnew: Tensor, scale: Tensor, ns: Tensor, rows: Var,
                            beta: Var, inverse_max: Var):
    mask, bfmask, qmask = MaskReg(DT.float), MaskReg(DT.bfloat16), MaskReg(DT.hif8)
    scalar = MaskReg(DT.float, MaskType.LOWEST1)
    imask = MaskReg(DT.uint32)
    nonzero = MaskReg(DT.float)
    byte_mask = Reg(DT.uint32)
    root, maximum, work, peak, divisor, s, one = (
        Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float),
        Reg(DT.float), Reg(DT.float), Reg(DT.float))
    bf16, code = Reg(DT.bfloat16), Reg(DT.hif8)
    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="code256_producer_bf16")
    widen = CastConfig(round_mode=RoundMode.NONE, name="code256_producer_fp32")
    quant = CastConfig(round_mode=RoundMode.AWAY_FROM_ZERO, saturate=True, name="code256_producer_hif8")
    division = DivConfig(algo=DivAlgo.INTRINSIC, name="code256_producer_native_div")
    dup(byte_mask, 255, imask)
    dup(one, 1., mask)
    for row in range(rows):
        first = Var(row * GROUP)
        second = Var(first + 64)
        ub_to_reg_single(root, roots[row])
        left = _decode_update(code, qold, gradient, table, ns, root, first, beta,
                              mask, byte_mask, imask, narrow, bfmask)
        right = _decode_update(code, qold, gradient, table, ns, root, second, beta,
                               mask, byte_mask, imask, narrow, bfmask)
        abs(maximum, left, mask)
        abs(work, right, mask)
        vmax(maximum, maximum, work, mask)
        cmax(peak, maximum, mask)
        dup(maximum, peak, mask)
        mul(work, maximum, maximum, mask)
        mul(s, work, maximum, mask)
        cast(bf16, s, narrow, bfmask)
        cast(s, bf16, widen, mask)
        muls(s, s, inverse_max, mask)
        reg_to_ub_single(scale[row], s, scalar)
        compare(nonzero, s, 0., CompareMode.NE, mask)
        select(divisor, s, one, nonzero)
        _encode(left, qnew, first, divisor, mask, bfmask, qmask, narrow, widen, quant, division)
        _encode(right, qnew, second, divisor, mask, bfmask, qmask, narrow, widen, quant, division)


@kernel(mode="vec")
def code256_momentum_g128(qold: GMTensor, roots: GMTensor, gradient: GMTensor, table: GMTensor,
                         qnew: GMTensor, scale: GMTensor, ns: GMTensor,
                         total: Var, rows: Var, beta: Var, target: Var):
    qb = DBuff(DT.uint8, [1, TILE_ROWS * GROUP], Position.UB)
    rb = DBuff(DT.float, [1, TILE_ROWS], Position.UB)
    gb = DBuff(DT.float, [1, TILE_ROWS * GROUP], Position.UB)
    sb = DBuff(DT.float, [1, TILE_ROWS], Position.UB)
    nb = DBuff(DT.bfloat16, [1, TILE_ROWS * GROUP], Position.UB)
    lookup = Tensor(DT.float, [1, 256], Position.UB)
    slot_free = DEvent(Pipe.MTE3, Pipe.MTE2, preset=True)
    work_rows = Var(TILE_ROWS)
    if rows < TILE_ROWS * GetVecNum():
        work_rows <<= CeilDiv(CeilDiv(rows, GetVecNum()), 8) * 8
    tiles = CeilDiv(rows, work_rows)
    per_core = CeilDiv(tiles, GetVecNum())
    begin = Var(GetVecIdx() * per_core)
    end = Min(begin + per_core, tiles)
    inverse_max = Var(1.0 / target)
    with auto_sync():
        lookup <<= table
        for tile in range(begin, end):
            row = Var(tile * work_rows)
            valid = Min(work_rows, rows - row)
            count = Var(valid * GROUP)
            start = Var(row * GROUP)
            q, r, g, s, n = qb[tile], rb[tile], gb[tile], sb[tile], nb[tile]
            slot_free.wait()
            q[0:1, 0:count] <<= qold[0:1, start:start + count]
            r[0:1, 0:valid] <<= roots[0:1, row:row + valid]
            g[0:1, 0:count] <<= gradient[0:1, start:start + count]
            code256_momentum_g128_vf(q.reinterpret(DT.hif8), r, g, lookup,
                                    q.reinterpret(DT.hif8), s, n, valid, beta, inverse_max)
            qnew[0:1, start:start + count] <<= q[0:1, 0:count]
            scale[0:1, row:row + valid] <<= s[0:1, 0:valid]
            ns[0:1, start:start + count] <<= n[0:1, 0:count]
            slot_free.set()
    return qnew, scale, ns
