"""Track-3 EMA/Nesterov producers; HiF8 encoding stays with native dynamic_quant.

Lerp follows the CANN FP32 stable branches and fused multiply-add rounding.
The two weights are separate inputs: FP32(1 - Python mu) is not necessarily
1 - FP32(mu). This is deliberately different from the PanGu momentum rule.
"""

from ..kernels._api import *

TILE = 4096


def _track3_lerps(momentum, gradient, wm, wn, am, an, ema_low, ns_low, mask):
    delta, ns, left, right = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    sub(delta, gradient, momentum, mask)
    select(left, momentum, momentum, mask)
    select(right, gradient, gradient, mask)
    muladddst(left, wm, delta, mask)
    muladddst(right, am, delta, mask)
    select(momentum, left, right, ema_low)
    sub(delta, momentum, gradient, mask)
    select(left, gradient, gradient, mask)
    select(right, momentum, momentum, mask)
    muladddst(left, wn, delta, mask)
    muladddst(right, an, delta, mask)
    select(ns, left, right, ns_low)
    return momentum, ns


@vf()
def nano_hif8_vf(qold: Tensor, roots: Tensor, gradient: Tensor, table: Tensor,
                 cube: Tensor, output: Tensor, rows: Var, width: Var,
                 mu: Var, ema_weight: Var):
    mask, imask = MaskReg(DT.float), MaskReg(DT.uint32)
    bfmask = MaskReg(DT.bfloat16)
    ema_low, ns_low = MaskReg(DT.float), MaskReg(DT.float)
    wm, wn, am, an, one = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    root, momentum, grad, work = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    index, byte = Reg(DT.uint32), Reg(DT.uint32)
    code, bf = Reg(DT.hif8), Reg(DT.bfloat16)
    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="nano_bf16_round")
    dup(wm, ema_weight, mask)
    dup(wn, mu, mask)
    dup(one, 1., mask)
    sub(am, wm, one, mask)
    sub(an, wn, one, mask)
    compare(ema_low, wm, .5, CompareMode.LT, mask)
    compare(ns_low, wn, .5, CompareMode.LT, mask)
    dup(byte, 255, imask)
    for row in range(rows):
        ub_to_reg_single(root, roots[row])
        for part in range(width // 64):
            offset = Var(row * width + part * 64)
            ub_to_reg_unpack4(code, qold[offset])
            vand(index, code.reinterpret(DT.uint32), byte, imask)
            ub_to_reg_gather(momentum, table, index, mask)
            mul(momentum, momentum, root, mask)
            ub_to_reg_normal(grad, gradient[offset])
            momentum, ns = _track3_lerps(momentum, grad, wm, wn, am, an, ema_low, ns_low, mask)
            cast(bf, ns, narrow, bfmask)
            reg_to_ub_downsample(output[offset], bf)
            mul(work, momentum, momentum, mask)
            mul(work, work, momentum, mask)
            cast(bf, work, narrow, bfmask)
            reg_to_ub_downsample(cube[offset], bf)


@kernel(mode="vec")
def nanogpt_hif8_prequant(qold: GMTensor, roots: GMTensor, gradient: GMTensor,
                          table: GMTensor, cube: GMTensor, output: GMTensor,
                          total: Var, rows: Var, width: Var, mu: Var, ema_weight: Var):
    qb = DBuff(DT.uint8, [1, TILE], Position.UB)
    rb = DBuff(DT.float, [1, TILE // 128], Position.UB)
    gb = DBuff(DT.float, [1, TILE], Position.UB)
    cb = DBuff(DT.bfloat16, [1, TILE], Position.UB)
    nb = DBuff(DT.bfloat16, [1, TILE], Position.UB)
    lookup = Tensor(DT.float, [1, 256], Position.UB)
    tile_rows = Var(Var(TILE) // width)
    tiles = CeilDiv(rows, tile_rows)
    per_core = CeilDiv(tiles, GetVecNum())
    begin = Var(GetVecIdx() * per_core)
    end = Min(begin + per_core, tiles)
    with auto_sync():
        lookup <<= table
        for tile in range(begin, end):
            row = Var(tile * tile_rows)
            valid = Min(tile_rows, rows - row)
            start = Var(row * width)
            count = Var(valid * width)
            q, r, g, c, n = qb[tile], rb[tile], gb[tile], cb[tile], nb[tile]
            q[0:1, 0:count] <<= qold[0:1, start:start + count]
            r[0:1, 0:valid] <<= roots[0:1, row:row + valid]
            g[0:1, 0:count] <<= gradient[0:1, start:start + count]
            nano_hif8_vf(q.reinterpret(DT.hif8), r, g, lookup, c, n, valid, width, mu, ema_weight)
            cube[0:1, start:start + count] <<= c[0:1, 0:count]
            output[0:1, start:start + count] <<= n[0:1, 0:count]
    return cube, output


@vf()
def nano_fp32_vf(momentum: Tensor, gradient: Tensor, output: Tensor,
                 count: Var, mu: Var, ema_weight: Var):
    mask, bfmask = MaskReg(DT.float), MaskReg(DT.bfloat16)
    ema_low, ns_low = MaskReg(DT.float), MaskReg(DT.float)
    wm, wn, am, an, one = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    m, g, bf = Reg(DT.float), Reg(DT.float), Reg(DT.bfloat16)
    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="nano_fp32_ns_round")
    dup(wm, ema_weight, mask)
    dup(wn, mu, mask)
    dup(one, 1., mask)
    sub(am, wm, one, mask)
    sub(an, wn, one, mask)
    compare(ema_low, wm, .5, CompareMode.LT, mask)
    compare(ns_low, wn, .5, CompareMode.LT, mask)
    for part in range(count // 64):
        offset = Var(part * 64)
        ub_to_reg_normal(m, momentum[offset])
        ub_to_reg_normal(g, gradient[offset])
        m, ns = _track3_lerps(m, g, wm, wn, am, an, ema_low, ns_low, mask)
        reg_to_ub(momentum[offset], m, mask=mask)
        cast(bf, ns, narrow, bfmask)
        reg_to_ub_downsample(output[offset], bf)


@kernel(mode="vec")
def nanogpt_fp32_update(momentum_old: GMTensor, gradient: GMTensor,
                        momentum_new: GMTensor, output: GMTensor,
                        total: Var, mu: Var, ema_weight: Var):
    mb = DBuff(DT.float, [1, TILE], Position.UB)
    gb = DBuff(DT.float, [1, TILE], Position.UB)
    nb = DBuff(DT.bfloat16, [1, TILE], Position.UB)
    slot_free = DEvent(Pipe.MTE3, Pipe.MTE2, preset=True)
    tiles = CeilDiv(total, TILE)
    per_core = CeilDiv(tiles, GetVecNum())
    begin = Var(GetVecIdx() * per_core)
    end = Min(begin + per_core, tiles)
    with auto_sync():
        for tile in range(begin, end):
            start = Var(tile * TILE)
            count = Min(TILE, total - start)
            m, g, n = mb[tile], gb[tile], nb[tile]
            slot_free.wait()
            m[0:1, 0:count] <<= momentum_old[0:1, start:start + count]
            g[0:1, 0:count] <<= gradient[0:1, start:start + count]
            nano_fp32_vf(m, g, n, count, mu, ema_weight)
            momentum_new[0:1, start:start + count] <<= m[0:1, 0:count]
            output[0:1, start:start + count] <<= n[0:1, 0:count]
            slot_free.set()
    return momentum_new, output
