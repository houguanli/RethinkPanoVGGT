"""Kernel B for compressed master weights; high-precision controls use native ops. Native HiF8 nearest, never HYBRID.

8192-element tiles; q/rho stay compressed in HBM. Statistics use one 32-byte
slot per tile (only lane zero is defined), avoiding adjacent-core partial writes.
"""

from easyasc.a5pr import *

TILE = 8192


@vf()
def master_cast_vf(source: Tensor, target: Tensor):
    mask=MaskReg(DT.float)
    value=Reg(DT.float)
    code=Reg(DT.hif8)
    config=CastConfig(round_mode=RoundMode.AWAY_FROM_ZERO,saturate=False,name="golden_master_nearest")
    value <<= source[0]
    cast(code,value,config,mask)
    reg_to_ub_pack4(target[0],code,mask)


@kernel(mode="vec")
def master_cast_nearest(source: GMTensor, target: GMTensor, total: Var):
    # Golden-vector probe for exactly the cast mode used by Kernel B.
    xb=Tensor(DT.float,[1,64],Position.UB)
    qb=Tensor(DT.uint8,[1,64],Position.UB)
    nt=CeilDiv(total,64)
    per_vec=CeilDiv(nt,GetVecNum())
    begin=Var(GetVecIdx()*per_vec)
    end=Min(begin+per_vec,nt)
    with auto_sync():
        for tile in range(begin,end):
            offset=Var(tile*64)
            xb <<= source[offset:offset+64]
            master_cast_vf(xb,qb.reinterpret(DT.hif8))
            target[offset:offset+64] <<= qb
    return target


def _gaps(qabs, up, down, mask):
    # Exact IEEE exponent extraction on registers, not approximate log2/exp2.
    exponent, bits_mask = Reg(DT.uint32), Reg(DT.uint32)
    umask = MaskReg(DT.uint32)
    dup(bits_mask, 0x7f800000, umask)
    vand(exponent, qabs.reinterpret(DT.uint32), bits_mask, umask)
    power = exponent.reinterpret(DT.float)
    factor, temp = Reg(DT.float), Reg(DT.float)
    condition = MaskReg(DT.float)
    dup(factor, .5, mask)
    for boundary, value in ((256., .25), (16., .125), (.125, .25),
                             (.0078125, .5), (.000030517578125, 1.)):
        dup(temp, value, mask)
        compare(condition, qabs, boundary, CompareMode.LT, mask)
        select(factor, temp, factor, condition)
    mul(up, power, factor, mask)
    muls(temp, up, .5, mask)
    compare(condition, qabs, power, CompareMode.EQ, mask)
    select(down, temp, up, condition)
    # At these transitions the increase in mantissa bits cancels binade doubling.
    for boundary in (2.**-22, 2.**-15, 2.**-7, 2.**-3):
        compare(condition, qabs, boundary, CompareMode.EQ, mask)
        select(down, up, down, condition)
    muls(temp, up, .25, mask)
    for boundary in (16., 256.):
        compare(condition, qabs, boundary, CompareMode.EQ, mask)
        select(down, temp, down, condition)


@vf()
def compressed_commit_vf(qbuf: Tensor, rbuf: Tensor, ubuf: Tensor, scales: Tensor,
                         stat: Tensor, count: Var, decay: Var, alpha: Var):
    mask = MaskReg(DT.float)
    condition, negative, nonzero = MaskReg(DT.float), MaskReg(DT.float), MaskReg(DT.float)
    widen = CastConfig(round_mode=RoundMode.NONE, name="master_decode_fp32")
    encode = CastConfig(round_mode=RoundMode.AWAY_FROM_ZERO, saturate=False, name="master_nearest_hif8")
    integer = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=True, name="rho_nearest_even")
    code, rho16, bf = Reg(DT.hif8), Reg(DT.int16), Reg(DT.bfloat16)
    q, r, u, w = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    up, down, half_width, work = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    old_scale, new_scale = Reg(DT.float), Reg(DT.float)
    maximum, reduced, one, zero = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    ub_to_reg_single(old_scale, scales[0])
    ub_to_reg_single(new_scale, scales[8])
    dup(one, 1., mask)
    dup(zero, 0., mask)
    dup(maximum, 0., mask)
    for part in range(count // 64):
        offset = Var(part * 64)
        ub_to_reg_unpack4(code, qbuf[offset])
        cast(q, code, widen, mask)
        compare(negative, q, 0., CompareMode.LT, mask)
        abs(q, q, mask)
        _gaps(q, up, down, mask)
        ub_to_reg_unpack(rho16, rbuf[offset])
        cast(r, rho16, widen, mask)
        compare(condition, r, 0., CompareMode.GE, mask)
        select(half_width, up, down, condition)
        muls(half_width, half_width, .5, mask)
        muls(r, r, 1./32768, mask)
        mul(work, r, half_width, mask)
        add(w, q, work, mask)
        compare(nonzero, q, 0., CompareMode.NE, mask)
        select(w, w, zero, nonzero)
        neg(work, w, mask)
        select(w, work, w, negative)
        div(w, w, old_scale, mask)
        ub_to_reg_unpack(bf, ubuf[offset])
        cast(u, bf, widen, mask)
        # Preserve FP32 decay rounding, then add(alpha)'s single rounding.
        muls(w, w, decay, mask)
        axpy(w, u, alpha, mask)
        abs(work, w, mask)
        vmax(maximum, maximum, work, mask)
        mul(w, w, new_scale, mask)
        cast(code, w, encode, mask)
        reg_to_ub_pack4(qbuf[offset], code, mask)
        cast(q, code, widen, mask)
        abs(q, q, mask)
        abs(w, w, mask)
        sub(r, w, q, mask)
        _gaps(q, up, down, mask)
        compare(condition, r, 0., CompareMode.GE, mask)
        select(half_width, up, down, condition)
        muls(half_width, half_width, .5, mask)
        compare(nonzero, q, 0., CompareMode.NE, mask)
        select(half_width, half_width, one, nonzero)
        div(r, r, half_width, mask)
        muls(r, r, 32768., mask)
        select(r, r, zero, nonzero)
        vmaxs(r, r, -32768., mask)
        vmins(r, r, 32767., mask)
        cast(rho16, r, integer, mask)
        reg_to_ub_downsample(rbuf[offset], rho16)
    cmax(reduced, maximum, mask)
    reg_to_ub_single(stat[0], reduced, mask)


@kernel(mode="vec")
def master_hif8_commit(old_scale: GMTensor, new_scale: GMTensor, update: GMTensor,
                       q: GMTensor, rho: GMTensor, stats: GMTensor,
                       total: Var, decay: Var, alpha: Var):
    qb = DBuff(DT.uint8, [1, TILE], Position.UB)
    rb = DBuff(DT.int16, [1, TILE], Position.UB)
    ub = DBuff(DT.bfloat16, [1, TILE], Position.UB)
    sb = Tensor(DT.float, [1, 16], Position.UB)
    ab = DBuff(DT.float, [1, 8], Position.UB)
    slot_free = DEvent(Pipe.MTE3, Pipe.MTE2, preset=True)
    nt = CeilDiv(total, TILE)
    per_vec = CeilDiv(nt, GetVecNum())
    begin = Var(GetVecIdx() * per_vec)
    end = Min(begin + per_vec, nt)
    with auto_sync():
        sb[0:1, 0:1] <<= old_scale[0:1]
        sb[0:1, 8:9] <<= new_scale[0:1]
        for tile in range(begin, end):
            offset = Var(tile * TILE)
            count = Min(TILE, total - offset)
            qt, rt, ut, at = qb[tile], rb[tile], ub[tile], ab[tile]
            slot_free.wait()
            qt[0:1, 0:count] <<= q[offset:offset + count]
            rt[0:1, 0:count] <<= rho[offset:offset + count]
            ut[0:1, 0:count] <<= update[offset:offset + count]
            compressed_commit_vf(qt.reinterpret(DT.hif8), rt, ut, sb, at, count, decay, alpha)
            q[offset:offset + count] <<= qt[0:1, 0:count]
            rho[offset:offset + count] <<= rt[0:1, 0:count]
            stats[tile * 8:tile * 8 + 8] <<= at[0:1, 0:8]
            slot_free.set()
    return q, rho, stats


