"""Equally fused FP32 momentum control; NS arithmetic is outside this kernel."""

from ._api import *

TILE_ROWS = 96
GROUP = 128


@vf()
def fp32_producer_vf(momentum: Tensor, grad: Tensor, nsout: Tensor, count: Var, beta: Var):
    mask = MaskReg(DT.float)
    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="ns_bf16_round")
    b, g = Reg(DT.float), Reg(DT.float)
    bf = Reg(DT.bfloat16)
    for part in range(count // 64):
        b <<= momentum[part * 64]
        g <<= grad[part * 64]
        muls(b, b, beta, mask)
        add(b, b, g, mask)
        reg_to_ub(momentum[part * 64], b, mask=mask)
        # Match torch.add(alpha=beta)'s single-rounding Nesterov update.
        axpy(g, b, beta, mask)
        cast(bf, g, narrow, mask)
        reg_to_ub_downsample(nsout[part * 64], bf)


@kernel(mode="vec")
def momentum_easyasc_fp32_producer(bold: GMTensor, grad: GMTensor, bnew: GMTensor,
                                   ns: GMTensor, rows: Var, beta: Var):
    # Reuse the momentum UB after its update: 245760 bytes for two slots.
    bb = DBuff(DT.float, [TILE_ROWS, GROUP], Position.UB)
    gb = DBuff(DT.float, [TILE_ROWS, GROUP], Position.UB)
    nb = DBuff(DT.bfloat16, [TILE_ROWS, GROUP], Position.UB)
    # Momentum is both a DMA input and output. Its slot cannot be overwritten
    # until the previous MTE3 read has drained, even after the VF has finished.
    momentum_slot_free = DEvent(Pipe.MTE3, Pipe.MTE2, preset=True)
    work_rows = Var(TILE_ROWS)
    if rows < TILE_ROWS * GetVecNum():
        work_rows <<= CeilDiv(CeilDiv(rows, GetVecNum()), 8) * 8
    total_tiles = CeilDiv(rows, work_rows)
    tiles_per_vec = CeilDiv(total_tiles, GetVecNum())
    begin = Var(GetVecIdx() * tiles_per_vec)
    end = Min(begin + tiles_per_vec, total_tiles)
    with auto_sync():
        for ntile in range(begin, end):
            row0 = Var(ntile * work_rows)
            valid = Min(work_rows, rows - row0)
            bbuf, gbuf, nbuf = bb[ntile], gb[ntile], nb[ntile]
            momentum_slot_free.wait()
            bbuf <<= bold[row0:row0 + valid, 0:GROUP]
            gbuf <<= grad[row0:row0 + valid, 0:GROUP]
            fp32_producer_vf(bbuf, gbuf, nbuf, valid * GROUP, beta)
            bnew[row0:row0 + valid, 0:GROUP] <<= bbuf[0:valid, 0:GROUP]
            ns[row0:row0 + valid, 0:GROUP] <<= nbuf[0:valid, 0:GROUP]
            momentum_slot_free.set()
    return bnew, ns
