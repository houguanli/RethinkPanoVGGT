"""EXPERIMENT: only division changes to 1ULP with FTZ disabled; not production."""

from hif8_muon_dropin.kernels._api import *

TILE_ROWS = 120
GROUP = 128


@vf()
def producer_1ulp_vf(qold: Tensor, sold: Tensor, grad: Tensor, qnew: Tensor,
                snew: Tensor, nsout: Tensor, rows: Var, beta: Var, reciprocal: Var):
    mask = MaskReg(DT.float)
    bfmask, qmask = MaskReg(DT.bfloat16), MaskReg(DT.hif8)
    negative, nonzero = MaskReg(DT.float), MaskReg(DT.float)
    decode = CastConfig(round_mode=RoundMode.NONE, name="decode_old_hif8")
    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="native_bf16_round")
    widen = CastConfig(round_mode=RoundMode.NONE, name="widen_bf16")
    encode = CastConfig(round_mode=RoundMode.AWAY_FROM_ZERO, saturate=True, name="encode_new_hif8")
    divide = DivConfig(algo=DivAlgo.PRECISION_1ULP_FTZ_FALSE, name="preserve_small_scale")
    code, bf = Reg(DT.hif8), Reg(DT.bfloat16)
    b0, b1 = Reg(DT.float), Reg(DT.float)
    a0, a1 = Reg(DT.float), Reg(DT.float)
    work, x, g = Reg(DT.float), Reg(DT.float), Reg(DT.float)
    oldscale, maximum, reduced = Reg(DT.float), Reg(DT.float), Reg(DT.float)
    newscale, divisor, one, zero = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    dup(one, 1.0, mask)
    dup(zero, 0.0, mask)
    for arow in range(rows):
        ub_to_reg_single(oldscale, sold[arow])
        ub_to_reg_unpack4(code, qold[arow * GROUP])
        cast(x, code, decode, mask)
        mul(x, x, oldscale, mask)
        cast(bf, x, narrow, bfmask)
        cast(x, bf, widen, mask)
        compare(negative, x, 0.0, CompareMode.LT, mask)
        abs(work, x, mask)
        compare(nonzero, work, 0.0, CompareMode.NE, mask)
        select(work, work, one, nonzero)
        ln(work, work, mask)
        muls(work, work, 0.4, mask)
        exp(x, work, mask)
        select(x, x, zero, nonzero)
        neg(work, x, mask)
        select(x, work, x, negative)
        g <<= grad[arow * GROUP]
        muls(b0, x, beta, mask)
        add(b0, b0, g, mask)
        axpy(g, b0, beta, mask)
        cast(bf, g, narrow, bfmask)
        reg_to_ub_downsample(nsout[arow * GROUP], bf)

        ub_to_reg_unpack4(code, qold[arow * GROUP + 64])
        cast(x, code, decode, mask)
        mul(x, x, oldscale, mask)
        cast(bf, x, narrow, bfmask)
        cast(x, bf, widen, mask)
        compare(negative, x, 0.0, CompareMode.LT, mask)
        abs(work, x, mask)
        compare(nonzero, work, 0.0, CompareMode.NE, mask)
        select(work, work, one, nonzero)
        ln(work, work, mask)
        muls(work, work, 0.4, mask)
        exp(x, work, mask)
        select(x, x, zero, nonzero)
        neg(work, x, mask)
        select(x, work, x, negative)
        g <<= grad[arow * GROUP + 64]
        muls(b1, x, beta, mask)
        add(b1, b1, g, mask)
        axpy(g, b1, beta, mask)
        cast(bf, g, narrow, bfmask)
        reg_to_ub_downsample(nsout[arow * GROUP + 64], bf)

        abs(a0, b0, mask)
        abs(a1, b1, mask)
        vmax(maximum, a0, a1, mask)
        cmax(reduced, maximum, mask)
        dup(maximum, reduced, mask)
        sqrt(work, maximum, mask)
        mul(work, work, maximum, mask)
        mul(newscale, maximum, work, mask)
        cast(bf, newscale, narrow, bfmask)
        cast(newscale, bf, widen, mask)
        muls(newscale, newscale, reciprocal, mask)
        reg_to_ub_single(snew[arow], newscale, mask)
        compare(nonzero, newscale, 0.0, CompareMode.NE, mask)
        select(divisor, newscale, one, nonzero)
        sqrt(work, a0, mask)
        mul(work, work, a0, mask)
        mul(x, b0, work, mask)
        cast(bf, x, narrow, bfmask)
        cast(x, bf, widen, mask)
        div(x, x, divisor, mask, config=divide)
        cast(code, x, encode, qmask)
        reg_to_ub_pack4(qnew[arow * GROUP], code, qmask)
        sqrt(work, a1, mask)
        mul(work, work, a1, mask)
        mul(x, b1, work, mask)
        cast(bf, x, narrow, bfmask)
        cast(x, bf, widen, mask)
        div(x, x, divisor, mask, config=divide)
        cast(code, x, encode, qmask)
        reg_to_ub_pack4(qnew[arow * GROUP + 64], code, qmask)


@kernel(mode="vec")
def momentum_easyasc_1ulp_producer(qold: GMTensor, sold: GMTensor, grad: GMTensor,
                              qnew: GMTensor, snew: GMTensor, ns: GMTensor,
                              rows: Var, beta: Var, target_max: Var):
    # 2*(61440 grad + 15360 oldq + 480 olds + 15360 newq + 480 news
    #    + 30720 BF16 ns) = 247680 bytes. No FP32 momentum GM temporary.
    gb = DBuff(DT.float, [TILE_ROWS, GROUP], Position.UB)
    qob = DBuff(DT.uint8, [TILE_ROWS, GROUP], Position.UB)
    sob = DBuff(DT.float, [1, TILE_ROWS], Position.UB)
    qnb = DBuff(DT.uint8, [TILE_ROWS, GROUP], Position.UB)
    snb = DBuff(DT.float, [1, TILE_ROWS], Position.UB)
    nb = DBuff(DT.bfloat16, [TILE_ROWS, GROUP], Position.UB)
    work_rows = Var(TILE_ROWS)
    if rows < TILE_ROWS * GetVecNum():
        work_rows <<= CeilDiv(CeilDiv(rows, GetVecNum()), 8) * 8
    total_tiles = CeilDiv(rows, work_rows)
    tiles_per_vec = CeilDiv(total_tiles, GetVecNum())
    begin = Var(GetVecIdx() * tiles_per_vec)
    end = Min(begin + tiles_per_vec, total_tiles)
    reciprocal = Var(1.0 / target_max)
    with auto_sync():
        for ntile in range(begin, end):
            row0 = Var(ntile * work_rows)
            valid = Min(work_rows, rows - row0)
            gbuf, qobuf, sobuf = gb[ntile], qob[ntile], sob[ntile]
            qnbuf, snbuf, nbuf = qnb[ntile], snb[ntile], nb[ntile]
            gbuf <<= grad[row0:row0 + valid, 0:GROUP]
            qobuf <<= qold[row0:row0 + valid, 0:GROUP]
            sobuf[0:1, 0:valid] <<= sold[0:1, row0:row0 + valid]
            hiold = qobuf.reinterpret(DT.hif8, name="old_hif8_state")
            hinew = qnbuf.reinterpret(DT.hif8, name="new_hif8_state")
            producer_1ulp_vf(hiold, sobuf, gbuf, hinew, snbuf, nbuf, valid, beta, reciprocal)
            ns[row0:row0 + valid, 0:GROUP] <<= nbuf[0:valid, 0:GROUP]
            qnew[row0:row0 + valid, 0:GROUP] <<= qnbuf[0:valid, 0:GROUP]
            snew[0:1, row0:row0 + valid] <<= snbuf[0:1, 0:valid]
    return qnew, snew, ns
