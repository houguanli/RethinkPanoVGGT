"""FP32 master update and tile statistics control, without master compression."""

from ..kernels._api import *

TILE = 8192


@vf()
def fp32_master_update_vf(weights: Tensor, updates: Tensor, statistics: Tensor,
                          count: Var, decay: Var, alpha: Var):
    active, full = MaskReg(DT.float), MaskReg(DT.float)
    weight, update, maximum, absolute, reduced, zero = (
        Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float),
        Reg(DT.float), Reg(DT.float))
    narrow = Reg(DT.bfloat16)
    widening = CastConfig(round_mode=RoundMode.NONE, name="fp32_master_control_widen")
    dup(maximum, 0., full)
    dup(zero, 0., full)
    remaining = Var(count, dtype=DT.uint32)
    for part in range(CeilDiv(count, 64)):
        update_mask(active, remaining)
        ub_to_reg(weight, weights[part * 64], mask=active)
        ub_to_reg_unpack(narrow, updates[part * 64])
        cast(update, narrow, widening, active)
        muls(weight, weight, decay, active)
        axpy(weight, update, alpha, active)
        dup(absolute, 0., full)
        abs(absolute, weight, active)
        vmax(maximum, maximum, absolute, full)
        reg_to_ub(weights[part * 64], weight, mask=active)
    summary_mask = MaskReg(DT.float)
    summary_count = Var(8, dtype=DT.uint32)
    update_mask(summary_mask, summary_count)
    reg_to_ub(statistics[0], zero, mask=summary_mask)
    cmax(reduced, maximum, full)
    scalar_mask = MaskReg(DT.float, MaskType.LOWEST1)
    reg_to_ub_single(statistics[0], reduced, scalar_mask)


@kernel(mode="vec")
def fp32_master_update_stats(weight: GMTensor, update: GMTensor, output: GMTensor, statistics: GMTensor,
                             total: Var, ntiles: Var, decay: Var, alpha: Var):
    weights = DBuff(DT.float, [1, TILE], Position.UB)
    updates = DBuff(DT.bfloat16, [1, TILE], Position.UB)
    summaries = DBuff(DT.float, [1, 8], Position.UB)
    slot_free = DEvent(Pipe.MTE3, Pipe.MTE2, preset=True)
    tiles = Var(ntiles)
    per_core = CeilDiv(tiles, GetVecNum())
    begin = Var(GetVecIdx() * per_core)
    end = Min(begin + per_core, tiles)
    with auto_sync():
        for tile in range(begin, end):
            offset = Var(tile * TILE)
            count = Min(TILE, total - offset)
            local_weight, local_update, local_summary = weights[tile], updates[tile], summaries[tile]
            slot_free.wait()
            local_weight[0:1, 0:count] <<= weight[0:1, offset:offset + count]
            local_update[0:1, 0:count] <<= update[0:1, offset:offset + count]
            fp32_master_update_vf(local_weight, local_update, local_summary, count, decay, alpha)
            output[0:1, offset:offset + count] <<= local_weight[0:1, 0:count]
            statistics[tile:tile + 1, 0:8] <<= local_summary
            slot_free.set()
    return output, statistics
