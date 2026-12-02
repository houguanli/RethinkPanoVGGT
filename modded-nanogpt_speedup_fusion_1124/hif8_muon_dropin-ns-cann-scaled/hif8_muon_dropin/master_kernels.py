"""Master codec arithmetic only. HiF8 ENCODING stays in torch_npu.npu_quantize.

These kernels decode native HiF8 bytes, reconstruct FP32, or generate INT16
compensation. There is deliberately no FP32-to-HiF8 cast/encoder here.
Each tile owns one32B stats slot: lane0=FP32 amax, lane1=invalid flag.
"""

from .kernels._api import *

TILE = 8192


def _gaps(qabs, up, down, mask):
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
    for boundary in (2.**-22, 2.**-15, 2.**-7, 2.**-3):
        compare(condition, qabs, boundary, CompareMode.EQ, mask)
        select(down, up, down, condition)
    muls(temp, up, .25, mask)
    for boundary in (16., 256.):
        compare(condition, qabs, boundary, CompareMode.EQ, mask)
        select(down, temp, down, condition)


def _reciprocal_gap(value):
    # All valid half-gaps (including the q=0 safe value1) are normal powers
    # of two whose reciprocals are normal FP32. No approximation or division.
    umask=MaskReg(DT.uint32)
    reciprocal_bias,reciprocal_bits=Reg(DT.uint32),Reg(DT.uint32)
    dup(reciprocal_bias,0x7f000000,umask)
    sub(reciprocal_bits,reciprocal_bias,value.reinterpret(DT.uint32),umask)
    inverse_power=reciprocal_bits.reinterpret(DT.float)
    return inverse_power


def _restore(qbuf, rbuf, inverse_scale, offset, mask):
    decode = CastConfig(round_mode=RoundMode.NONE, name="master_restore_decode")
    code, ri = Reg(DT.hif8), Reg(DT.int16)
    q, r, w, work = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    up, down, half_width, zero = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    negative, nonzero, positive_rho = MaskReg(DT.float), MaskReg(DT.float), MaskReg(DT.float)
    dup(zero, 0., mask)
    ub_to_reg_unpack4(code, qbuf[offset])
    cast(q, code, decode, mask)
    compare(negative, q, 0., CompareMode.LT, mask)
    abs(q, q, mask)
    _gaps(q, up, down, mask)
    ub_to_reg_unpack(ri, rbuf[offset])
    cast(r, ri, decode, mask)
    compare(positive_rho, r, 0., CompareMode.GE, mask)
    select(half_width, up, down, positive_rho)
    muls(half_width, half_width, .5, mask)
    muls(r, r, 1./32768, mask)
    mul(work, r, half_width, mask)
    add(w, q, work, mask)
    compare(nonzero, q, 0., CompareMode.NE, mask)
    select(w, w, zero, nonzero)
    neg(work, w, mask)
    select(w, work, w, negative)
    mul(w, w, inverse_scale, mask)
    return w


@vf()
def master_merge_vf(qbuf: Tensor, rbuf: Tensor, scale_buf: Tensor, output: Tensor, count: Var):
    mask = MaskReg(DT.float)
    scale,inverse_scale,one=Reg(DT.float),Reg(DT.float),Reg(DT.float)
    division=DivConfig(algo=DivAlgo.PRECISION_0ULP_FTZ_FALSE,name="master_merge_inverse_scale")
    ub_to_reg_single(scale, scale_buf[0])
    dup(one,1.,mask)
    div(inverse_scale,one,scale,mask,config=division)
    remaining = Var(count, dtype=DT.uint32)
    for part in range(CeilDiv(count, 64)):
        update_mask(mask, remaining)
        w = _restore(qbuf, rbuf, inverse_scale, part*64, mask)
        reg_to_ub(output[part*64], w, mask=mask)


@vf()
def master_merge_update_vf(qbuf: Tensor, rbuf: Tensor, scale_buf: Tensor,
                           update_buf: Tensor, output: Tensor, stats: Tensor, count: Var, decay: Var, alpha: Var):
    mask, allmask = MaskReg(DT.float), MaskReg(DT.float)
    scale,u,inverse_scale,one=Reg(DT.float),Reg(DT.float),Reg(DT.float),Reg(DT.float)
    division=DivConfig(algo=DivAlgo.PRECISION_0ULP_FTZ_FALSE,name="master_update_inverse_scale")
    bf = Reg(DT.bfloat16)
    widen = CastConfig(round_mode=RoundMode.NONE, name="master_update_bf16_widen")
    maximum, work, reduced, zero = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    dup(maximum,0.,allmask)
    dup(zero,0.,allmask)
    ub_to_reg_single(scale, scale_buf[0])
    dup(one,1.,allmask)
    div(inverse_scale,one,scale,allmask,config=division)
    remaining = Var(count, dtype=DT.uint32)
    for part in range(CeilDiv(count, 64)):
        update_mask(mask, remaining)
        w = _restore(qbuf, rbuf, inverse_scale, part*64, mask)
        ub_to_reg_unpack(bf, update_buf[part*64])
        cast(u, bf, widen, mask)
        muls(w, w, decay, mask)
        axpy(w, u, alpha, mask)
        dup(work,0.,allmask)
        abs(work,w,mask)
        vmax(maximum,maximum,work,allmask)
        reg_to_ub(output[part*64], w, mask=mask)
    smallmask=MaskReg(DT.float)
    eight=Var(8,dtype=DT.uint32)
    update_mask(smallmask,eight)
    reg_to_ub(stats[0],zero,mask=smallmask)
    cmax(reduced,maximum,allmask)
    scalar_mask=MaskReg(DT.float,MaskType.LOWEST1)
    reg_to_ub_single(stats[0],reduced,scalar_mask)


@vf()
def master_rho_vf(weight: Tensor, qbuf: Tensor, scales: Tensor,
                  rbuf: Tensor, stats: Tensor, count: Var):
    mask, allmask = MaskReg(DT.float), MaskReg(DT.float)
    positive, nonzero, valid = MaskReg(DT.float), MaskReg(DT.float), MaskReg(DT.float)
    code, ri = Reg(DT.hif8), Reg(DT.int16)
    w, scaled, q, r, scale = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    up, down, half_width, work = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    one, zero, maximum, bad, badmax, reduced, bad_reduced = (Reg(DT.float), Reg(DT.float), Reg(DT.float),
                                               Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float))
    decode = CastConfig(round_mode=RoundMode.NONE, name="master_rho_decode")
    integer = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=True, name="master_rho_nearest_even")
    dup(zero, 0., allmask)
    dup(one, 1., allmask)
    dup(maximum, 0., allmask)
    dup(badmax, 0., allmask)
    ub_to_reg_single(scale, scales[0])
    remaining = Var(count, dtype=DT.uint32)
    for part in range(CeilDiv(count,64)):
        offset = Var(part*64)
        update_mask(mask, remaining)
        ub_to_reg(w, weight[offset], mask=mask)
        dup(work,0.,allmask)
        abs(work, w, mask)
        vmax(maximum, maximum, work, allmask)
        mul(scaled, w, scale, mask)
        abs(scaled, scaled, mask)
        # Reject native saturation/NaN outside the original finite S1 domain.
        compare(valid, scaled, 40960., CompareMode.LT, mask)
        select(bad, zero, one, valid)
        muls(bad,bad,1.,mask)
        vmax(badmax, badmax, bad, allmask)
        ub_to_reg_unpack4(code, qbuf[offset])
        cast(q, code, decode, mask)
        abs(q, q, mask)
        sub(r, scaled, q, mask)
        _gaps(q, up, down, mask)
        compare(positive, r, 0., CompareMode.GE, mask)
        select(half_width, up, down, positive)
        muls(half_width, half_width, .5, mask)
        compare(nonzero, q, 0., CompareMode.NE, mask)
        select(half_width, half_width, one, nonzero)
        inverse_gap=_reciprocal_gap(half_width)
        mul(r,r,inverse_gap,mask)
        muls(r, r, 32768., mask)
        select(r, r, zero, nonzero)
        vmaxs(r, r, -32768., mask)
        vmins(r, r, 32767., mask)
        cast(ri, r, integer, mask)
        # Full register store stays within UB; DMA below writes only valid count.
        reg_to_ub_downsample(rbuf[offset], ri)
    smallmask=MaskReg(DT.float)
    eight=Var(8,dtype=DT.uint32)
    update_mask(smallmask,eight)
    reg_to_ub(stats[0],zero,mask=smallmask)
    cmax(reduced, maximum, allmask)
    cmax(bad_reduced, badmax, allmask)
    scalar_mask=MaskReg(DT.float,MaskType.LOWEST1)
    reg_to_ub_single(stats[0], reduced, scalar_mask)
    reg_to_ub_single(stats[1], bad_reduced, scalar_mask)


@kernel(mode="vec")
def master_merge(q: GMTensor, rho: GMTensor, scale: GMTensor, out: GMTensor, total: Var):
    qb = DBuff(DT.uint8, [1,TILE], Position.UB)
    rb = DBuff(DT.int16, [1,TILE], Position.UB)
    wb = DBuff(DT.float, [1,TILE], Position.UB)
    sb = Tensor(DT.float, [1,8], Position.UB)
    nt = CeilDiv(total,TILE)
    per = CeilDiv(nt,GetVecNum())
    begin = Var(GetVecIdx()*per)
    end = Min(begin+per,nt)
    with auto_sync():
        sb[0:1,0:1] <<= scale[0:1,0:1]
        for tile in range(begin,end):
            start = Var(tile*TILE)
            count = Min(TILE,total-start)
            qlocal,rlocal,wlocal = qb[tile],rb[tile],wb[tile]
            qlocal[0:1,0:count] <<= q[0:1,start:start+count]
            rlocal[0:1,0:count] <<= rho[0:1,start:start+count]
            master_merge_vf(qlocal.reinterpret(DT.hif8),rlocal,sb,wlocal,count)
            out[0:1,start:start+count] <<= wlocal[0:1,0:count]
    return out


@kernel(mode="vec")
def master_merge_update(q: GMTensor, rho: GMTensor, scale: GMTensor, update: GMTensor,
                         out: GMTensor, stats: GMTensor, total: Var, ntiles: Var, decay: Var, alpha: Var):
    qb = DBuff(DT.uint8,[1,TILE],Position.UB)
    rb = DBuff(DT.int16,[1,TILE],Position.UB)
    ub = DBuff(DT.bfloat16,[1,TILE],Position.UB)
    wb = DBuff(DT.float,[1,TILE],Position.UB)
    sb = Tensor(DT.float,[1,8],Position.UB)
    tb = DBuff(DT.float,[1,8],Position.UB)
    nt = CeilDiv(total,TILE)
    per = CeilDiv(nt,GetVecNum())
    begin = Var(GetVecIdx()*per)
    end = Min(begin+per,nt)
    with auto_sync():
        sb[0:1,0:1] <<= scale[0:1,0:1]
        for tile in range(begin,end):
            start = Var(tile*TILE)
            count = Min(TILE,total-start)
            qlocal,rlocal,ulocal,wlocal,tlocal = qb[tile],rb[tile],ub[tile],wb[tile],tb[tile]
            qlocal[0:1,0:count] <<= q[0:1,start:start+count]
            rlocal[0:1,0:count] <<= rho[0:1,start:start+count]
            ulocal[0:1,0:count] <<= update[0:1,start:start+count]
            master_merge_update_vf(qlocal.reinterpret(DT.hif8),rlocal,sb,ulocal,wlocal,tlocal,count,decay,alpha)
            out[0:1,start:start+count] <<= wlocal[0:1,0:count]
            stats[tile:tile+1,0:8] <<= tlocal
    return out,stats


@kernel(mode="vec")
def master_rho(weight: GMTensor, q: GMTensor, scale: GMTensor, qout: GMTensor, rho: GMTensor,
                stats: GMTensor, total: Var, ntiles: Var):
    wb = DBuff(DT.float,[1,TILE],Position.UB)
    qb = DBuff(DT.uint8,[1,TILE],Position.UB)
    rb = DBuff(DT.int16,[1,TILE],Position.UB)
    sb = Tensor(DT.float,[1,8],Position.UB)
    tb = DBuff(DT.float,[1,8],Position.UB)
    slot_free = DEvent(Pipe.MTE3,Pipe.MTE2,preset=True)
    nt = Var(ntiles)
    per = CeilDiv(nt,GetVecNum())
    begin = Var(GetVecIdx()*per)
    end = Min(begin+per,nt)
    with auto_sync():
        sb[0:1,0:1] <<= scale[0:1,0:1]
        for tile in range(begin,end):
            start = Var(tile*TILE)
            count = Min(TILE,total-start)
            wlocal,qlocal,rlocal,tlocal = wb[tile],qb[tile],rb[tile],tb[tile]
            slot_free.wait()
            wlocal[0:1,0:count] <<= weight[0:1,start:start+count]
            qlocal[0:1,0:count] <<= q[0:1,start:start+count]
            master_rho_vf(wlocal,qlocal.reinterpret(DT.hif8),sb,rlocal,tlocal,count)
            # Copy the native operator's bytes; this does not encode HiF8.
            qout[0:1,start:start+count] <<= qlocal[0:1,0:count]
            rho[0:1,start:start+count] <<= rlocal[0:1,0:count]
            stats[tile:tile+1,0:8] <<= tlocal
            slot_free.set()
    return qout,rho,stats


@vf()
def master_reduce_partials_vf(partials: Tensor, carry: Tensor, count: Var):
    mask,allmask=MaskReg(DT.float),MaskReg(DT.float)
    maximum,x,reduced=Reg(DT.float),Reg(DT.float),Reg(DT.float)
    ub_to_reg_single(maximum,carry[0])
    remaining=Var(count,dtype=DT.uint32)
    for part in range(CeilDiv(count,64)):
        update_mask(mask,remaining)
        dup(x,0.,allmask)
        ub_to_reg(x,partials[part*64],mask=mask)
        vmax(maximum,maximum,x,allmask)
    cmax(reduced,maximum,allmask)
    scalar_mask=MaskReg(DT.float,MaskType.LOWEST1)
    reg_to_ub_single(carry[0],reduced,scalar_mask)


@vf()
def master_scale_init_vf(carry: Tensor):
    mask=MaskReg(DT.float)
    zero=Reg(DT.float)
    dup(zero,0.,mask)
    scalar_mask=MaskReg(DT.float,MaskType.LOWEST1)
    reg_to_ub_single(carry[0],zero,scalar_mask)


@vf()
def master_scale_finish_vf(carry: Tensor, output: Tensor, target: Var, power_of_two: Var):
    mask,umask=MaskReg(DT.float),MaskReg(DT.uint32)
    nonzero,power_mask=MaskReg(DT.float),MaskReg(DT.float)
    maximum,divisor,one,numerator,ratio,value=Reg(DT.float),Reg(DT.float),Reg(DT.float),Reg(DT.float),Reg(DT.float),Reg(DT.float)
    bits,exponent=Reg(DT.uint32),Reg(DT.uint32)
    division=DivConfig(algo=DivAlgo.PRECISION_0ULP_FTZ_FALSE,name="master_scale_exact_divide")
    ub_to_reg_single(maximum,carry[0])
    dup(one,1.,mask)
    dup(numerator,target,mask)
    compare(nonzero,maximum,0.,CompareMode.GT,mask)
    select(divisor,maximum,one,nonzero)
    div(ratio,numerator,divisor,mask,config=division)
    dup(bits,0x7f800000,umask)
    vand(exponent,ratio.reinterpret(DT.uint32),bits,umask)
    power=exponent.reinterpret(DT.float)
    flag=Reg(DT.float)
    dup(flag,power_of_two,mask)
    compare(power_mask,flag,0.,CompareMode.GT,mask)
    select(value,power,ratio,power_mask)
    select(value,value,one,nonzero)
    scalar_mask=MaskReg(DT.float,MaskType.LOWEST1)
    reg_to_ub_single(output[0],value,scalar_mask)


@kernel(mode="vec",block_dim="1")
def master_next_scale(partials: GMTensor, output: GMTensor, total: Var, target: Var, power_of_two: Var):
    blocks=CeilDiv(total,16384)
    pb=DBuff(DT.float,[1,16384],Position.UB)
    carry=Tensor(DT.float,[1,8],Position.UB)
    result=Tensor(DT.float,[1,8],Position.UB)
    with auto_sync():
        master_scale_init_vf(carry)
        for block in range(blocks):
            start=Var(block*16384)
            count=Min(16384,total-start)
            local=pb[block]
            local[0:1,0:count] <<= partials[0:1,start:start+count]
            master_reduce_partials_vf(local,carry,count)
        master_scale_finish_vf(carry,result,target,power_of_two)
        output[0:1,0:1] <<= result[0:1,0:1]
    return output


@vf()
def master_history_push_vf(carry: Tensor, history: Tensor, cursor: Var):
    mask=MaskReg(DT.float)
    maximum=Reg(DT.float)
    ub_to_reg_single(maximum,carry[0])
    scalar_mask=MaskReg(DT.float,MaskType.LOWEST1)
    reg_to_ub_single(history[cursor*8],maximum,scalar_mask)


@vf()
def master_history_mean_vf(history: Tensor, carry: Tensor, length: Var, count: Var):
    mask,allmask=MaskReg(DT.float),MaskReg(DT.float)
    value,acc,total,divisor,one,inverse_count=Reg(DT.float),Reg(DT.float),Reg(DT.float),Reg(DT.float),Reg(DT.float),Reg(DT.float)
    division=DivConfig(algo=DivAlgo.PRECISION_0ULP_FTZ_FALSE,name="master_history_mean_divide")
    dup(acc,0.,allmask)
    dup(one,1.,allmask)
    dup(divisor,count,allmask)
    div(inverse_count,one,divisor,allmask,config=division)
    remaining=Var(length,dtype=DT.uint32)
    for part in range(CeilDiv(length,64)):
        update_mask(mask,remaining)
        dup(value,0.,allmask)
        ub_to_reg(value,history[part*64],mask=mask)
        # Normalize first: sum(raw amax) could overflow even with a finite mean.
        mul(value,value,inverse_count,mask)
        add(acc,acc,value,allmask)
    cadd(total,acc,allmask)
    scalar_mask=MaskReg(DT.float,MaskType.LOWEST1)
    reg_to_ub_single(carry[0],total,scalar_mask)


@vf()
def master_history_summary_vf(maximum: Tensor, mean: Tensor, output: Tensor):
    scalar_mask=MaskReg(DT.float,MaskType.LOWEST1)
    maximum_value,mean_value=Reg(DT.float),Reg(DT.float)
    ub_to_reg_single(maximum_value,maximum[0])
    ub_to_reg_single(mean_value,mean[0])
    reg_to_ub_single(output[1],maximum_value,scalar_mask)
    reg_to_ub_single(output[2],mean_value,scalar_mask)


@kernel(mode="vec",block_dim="1")
def master_history_scale(partials: GMTensor, history: GMTensor, output: GMTensor,
                         total: Var, history_floats: Var, cursor: Var, count: Var, target: Var, power_of_two: Var):
    # One core: small tile-stat reduction, FIFO insertion, mean and FUTURE scale.
    # Each FIFO sample occupies eight floats; only lane0 is nonzero.
    pb=DBuff(DT.float,[1,16384],Position.UB)
    hb=Tensor(DT.float,[1,1024],Position.UB)
    maximum=Tensor(DT.float,[1,8],Position.UB)
    mean=Tensor(DT.float,[1,8],Position.UB)
    result=Tensor(DT.float,[1,8],Position.UB)
    with auto_sync():
        hb[0:1,0:history_floats] <<= history[0:1,0:history_floats]
        master_scale_init_vf(maximum)
        for block in range(CeilDiv(total,16384)):
            start=Var(block*16384)
            count_partials=Min(16384,total-start)
            local=pb[block]
            local[0:1,0:count_partials] <<= partials[0:1,start:start+count_partials]
            master_reduce_partials_vf(local,maximum,count_partials)
        master_history_push_vf(maximum,hb,cursor)
        master_history_mean_vf(hb,mean,history_floats,count)
        master_scale_finish_vf(mean,result,target,power_of_two)
        master_history_summary_vf(maximum,mean,result)
        history[0:1,0:history_floats] <<= hb[0:1,0:history_floats]
        output[0:1,0:8] <<= result[0:1,0:8]
    return history,output
