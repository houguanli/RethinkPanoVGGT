"""Generate readable gamma=3 producer specializations; no NPU work at import.

The lookup input is the positive half of companding_accel.py's original FP32
table. Native BF16 anti-quant/pre-quant boundaries are retained. Generated code
is saved beside the target-local build and included in its source manifest.
"""


def source(group=128, scale_math="divide"):
    if group not in (128, 512) or scale_math not in ("divide", "reciprocal", "cann"):
        raise ValueError("supported gamma3 specializations: group128/512, divide/reciprocal")
    lanes = group // 64
    tile_rows = 4096 // group
    name = "momentum_gamma3_g{}_{}".format(group, scale_math)
    lines = [
        '"""Generated gamma3 specialization: original LUT, FP32 cube, BF16 QDQ."""',
        "from hif8_muon_dropin.kernels._api import *", "",
        "GROUP = {}".format(group), "TILE_ROWS = {}".format(tile_rows), "",
        "@vf()",
        "def {}_vf(qold: Tensor, sold: Tensor, grad: Tensor, qnew: Tensor,".format(name),
        "                  snew: Tensor, nsout: Tensor, lookup: Tensor, rows: Var,",
        "                  beta: Var, target_max: Var, reciprocal: Var):",
        "    mask, imask = MaskReg(DT.float), MaskReg(DT.int)",
        "    bfmask, qmask = MaskReg(DT.bfloat16), MaskReg(DT.hif8)",
        "    negative, nonzero = MaskReg(DT.float), MaskReg(DT.float)",
        '    decode = CastConfig(round_mode=RoundMode.NONE, name="gamma3_decode")',
        '    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="gamma3_native_bf16")',
        '    widen = CastConfig(round_mode=RoundMode.NONE, name="gamma3_widen")',
        '    encode = CastConfig(round_mode=RoundMode.AWAY_FROM_ZERO, saturate=True, name="gamma3_native_hif8")',
        ('    division = DivConfig(algo=DivAlgo.INTRINSIC, name="gamma3_cann_native_div")'
         if scale_math=="cann" else
         '    division = DivConfig(algo=DivAlgo.PRECISION_0ULP_FTZ_FALSE, name="gamma3_exact_div")'),
        "    code, bf = Reg(DT.hif8), Reg(DT.bfloat16)",
        "    x, work, g = Reg(DT.float), Reg(DT.float), Reg(DT.float)",
        "    maximum, reduced, oldscale = Reg(DT.float), Reg(DT.float), Reg(DT.float)",
        "    newscale, divisor, target = Reg(DT.float), Reg(DT.float), Reg(DT.float)",
        "    one, zero = Reg(DT.float), Reg(DT.float)",
        "    index, shift = Reg(DT.int), Reg(DT.int)",
        "    dup(shift, 16, imask)", "    dup(one, 1.0, mask)",
        "    dup(zero, 0.0, mask)", "    dup(target, target_max, mask)",
    ]
    for chunk in range(lanes):
        lines.append("    b{} = Reg(DT.float)".format(chunk))
    lines += ["    for row in range(rows):", "        ub_to_reg_single(oldscale, sold[row])"]
    for chunk in range(lanes):
        off = "row * GROUP + {}".format(chunk * 64)
        lines += [
            "        ub_to_reg_unpack4(code, qold[{}])".format(off),
            "        cast(x, code, decode, mask)",
            "        mul(x, x, oldscale, mask)",
            "        cast(bf, x, narrow, bfmask)",
            "        cast(x, bf, widen, mask)",
            "        compare(negative, x, 0.0, CompareMode.LT, mask)",
            "        abs(work, x, mask)",
            "        shiftr(index, work.reinterpret(DT.int), shift, imask)",
            "        ub_to_reg_gather(x, lookup, index.reinterpret(DT.uint32), mask)",
            "        neg(work, x, mask)", "        select(x, work, x, negative)",
            "        g <<= grad[{}]".format(off),
            "        muls(b{}, x, beta, mask)".format(chunk),
            "        add(b{0}, b{0}, g, mask)".format(chunk),
            "        axpy(g, b{}, beta, mask)".format(chunk),
            "        cast(bf, g, narrow, bfmask)",
            "        reg_to_ub_downsample(nsout[{}], bf)".format(off),
            "        abs(work, b{}, mask)".format(chunk),
        ]
        if chunk == 0:
            lines[-1] = "        abs(maximum, b0, mask)"
        else:
            lines.append("        vmax(maximum, maximum, work, mask)")
    lines += [
        "        cmax(reduced, maximum, mask)", "        dup(maximum, reduced, mask)",
        "        mul(work, maximum, maximum, mask)",
        "        mul(newscale, work, maximum, mask)",
        "        cast(bf, newscale, narrow, bfmask)",
        "        cast(newscale, bf, widen, mask)",
    ]
    if scale_math == "divide":
        lines.append("        div(newscale, newscale, target, mask, config=division)")
    else:
        lines.append("        muls(newscale, newscale, reciprocal, mask)")
    lines += [
        "        reg_to_ub_single(snew[row], newscale, mask)",
        "        compare(nonzero, newscale, 0.0, CompareMode.NE, mask)",
        "        select(divisor, newscale, one, nonzero)",
    ]
    for chunk in range(lanes):
        off = "row * GROUP + {}".format(chunk * 64)
        lines += [
            "        mul(work, b{0}, b{0}, mask)".format(chunk),
            "        mul(x, work, b{}, mask)".format(chunk),
            "        cast(bf, x, narrow, bfmask)", "        cast(x, bf, widen, mask)",
            "        div(x, x, divisor, mask, config=division)",
            "        cast(code, x, encode, qmask)",
            "        reg_to_ub_pack4(qnew[{}], code, qmask)".format(off),
        ]
    lines += [
        "", "@kernel(mode=\"vec\")",
        "def {}(qold: GMTensor, sold: GMTensor, grad: GMTensor, lookup_gm: GMTensor,".format(name),
        "                   qnew: GMTensor, snew: GMTensor, ns: GMTensor,",
        "                   rows: Var, beta: Var, target_max: Var):",
        "    lookup = Tensor(DT.float, [1, 32768], Position.UB)",
        "    gb = DBuff(DT.float, [TILE_ROWS, GROUP], Position.UB)",
        "    qob = DBuff(DT.uint8, [TILE_ROWS, GROUP], Position.UB)",
        "    sob = DBuff(DT.float, [1, TILE_ROWS], Position.UB)",
        "    qnb = DBuff(DT.uint8, [TILE_ROWS, GROUP], Position.UB)",
        "    snb = DBuff(DT.float, [1, TILE_ROWS], Position.UB)",
        "    nb = DBuff(DT.bfloat16, [TILE_ROWS, GROUP], Position.UB)",
        "    work_rows = Var(TILE_ROWS)",
        "    if rows < TILE_ROWS * GetVecNum():",
        "        work_rows <<= CeilDiv(CeilDiv(rows, GetVecNum()), 8) * 8",
        "    tiles = CeilDiv(rows, work_rows)",
        "    per_core = CeilDiv(tiles, GetVecNum())",
        "    begin = Var(GetVecIdx() * per_core)",
        "    end = Min(begin + per_core, tiles)",
        "    reciprocal = Var(1.0 / target_max)",
        "    with auto_sync():", "        lookup <<= lookup_gm",
        "        for tile in range(begin, end):",
        "            row0 = Var(tile * work_rows)",
        "            valid = Min(work_rows, rows - row0)",
        "            gbuf, qobuf, sobuf = gb[tile], qob[tile], sob[tile]",
        "            qnbuf, snbuf, nbuf = qnb[tile], snb[tile], nb[tile]",
        "            gbuf <<= grad[row0:row0 + valid, 0:GROUP]",
        "            qobuf <<= qold[row0:row0 + valid, 0:GROUP]",
        "            sobuf[0:1, 0:valid] <<= sold[0:1, row0:row0 + valid]",
        "            {}_vf(qobuf.reinterpret(DT.hif8), sobuf, gbuf,".format(name),
        "                qnbuf.reinterpret(DT.hif8), snbuf, nbuf, lookup,",
        "                valid, beta, target_max, reciprocal)",
        "            ns[row0:row0 + valid, 0:GROUP] <<= nbuf[0:valid, 0:GROUP]",
        "            qnew[row0:row0 + valid, 0:GROUP] <<= qnbuf[0:valid, 0:GROUP]",
        "            snew[0:1, row0:row0 + valid] <<= snbuf[0:1, 0:valid]",
        "    return qnew, snew, ns", "",
    ]
    return name, "\n".join(lines)


def prequant_source(group=128):
    """Fuse decode/update/cube, retaining CANN's native dynamic quant kernel.

    This conservative control isolates native quantizer scale/rounding semantics
    from the nonlinear/update fusion. It uses a BF16 scratch, never FP32 state.
    """
    if group not in (128, 512):
        raise ValueError("supported groups are128/512")
    name = "momentum_gamma3_prequant_g{}".format(group)
    tile = 48 if group == 128 else 8
    text = '''"""Generated gamma3 prequant producer; final quantization stays native."""
from hif8_muon_dropin.kernels._api import *

GROUP = {group}
TILE_ROWS = {tile}

@vf()
def {name}_vf(qold: Tensor, sold: Tensor, grad: Tensor, lookup: Tensor,
                  transformed: Tensor, nsout: Tensor, rows: Var, beta: Var):
    mask, imask = MaskReg(DT.float), MaskReg(DT.int)
    bfmask = MaskReg(DT.bfloat16)
    negative = MaskReg(DT.float)
    code, bf = Reg(DT.hif8), Reg(DT.bfloat16)
    x, work, g, momentum = Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float)
    oldscale = Reg(DT.float)
    index, shift = Reg(DT.int), Reg(DT.int)
    dup(shift,16,imask)
    decode = CastConfig(round_mode=RoundMode.NONE)
    narrow = CastConfig(round_mode=RoundMode.TO_EVEN,saturate=False)
    widen = CastConfig(round_mode=RoundMode.NONE)
    for row in range(rows):
        ub_to_reg_single(oldscale,sold[row])
        for part in range(GROUP//64):
            offset = Var(row*GROUP+part*64)
            ub_to_reg_unpack4(code,qold[offset])
            cast(x,code,decode,mask)
            mul(x,x,oldscale,mask)
            cast(bf,x,narrow,bfmask)
            cast(x,bf,widen,mask)
            compare(negative,x,0.,CompareMode.LT,mask)
            abs(work,x,mask)
            shiftr(index,work.reinterpret(DT.int),shift,imask)
            ub_to_reg_gather(x,lookup,index.reinterpret(DT.uint32),mask)
            neg(work,x,mask)
            select(x,work,x,negative)
            g <<= grad[offset]
            muls(momentum,x,beta,mask)
            add(momentum,momentum,g,mask)
            axpy(g,momentum,beta,mask)
            cast(bf,g,narrow,bfmask)
            reg_to_ub_downsample(nsout[offset],bf)
            mul(work,momentum,momentum,mask)
            mul(x,work,momentum,mask)
            cast(bf,x,narrow,bfmask)
            reg_to_ub_downsample(transformed[offset],bf)

@kernel(mode="vec")
def {name}(qold: GMTensor, sold: GMTensor, grad: GMTensor, lookup_gm: GMTensor,
           transformed: GMTensor, ns: GMTensor, rows: Var, beta: Var):
    lookup = Tensor(DT.float,[1,32768],Position.UB)
    qb = DBuff(DT.uint8,[TILE_ROWS,GROUP],Position.UB)
    sb = DBuff(DT.float,[1,TILE_ROWS],Position.UB)
    gb = DBuff(DT.float,[TILE_ROWS,GROUP],Position.UB)
    zb = DBuff(DT.bfloat16,[TILE_ROWS,GROUP],Position.UB)
    nb = DBuff(DT.bfloat16,[TILE_ROWS,GROUP],Position.UB)
    work_rows = Var(TILE_ROWS)
    if rows<TILE_ROWS*GetVecNum():
        work_rows <<= CeilDiv(CeilDiv(rows,GetVecNum()),8)*8
    nt = CeilDiv(rows,work_rows)
    per = CeilDiv(nt,GetVecNum())
    begin = Var(GetVecIdx()*per)
    end = Min(begin+per,nt)
    with auto_sync():
        lookup <<= lookup_gm
        for tile_index in range(begin,end):
            start = Var(tile_index*work_rows)
            valid = Min(work_rows,rows-start)
            q,s,g,z,n = qb[tile_index],sb[tile_index],gb[tile_index],zb[tile_index],nb[tile_index]
            q <<= qold[start:start+valid,0:GROUP]
            s[0:1,0:valid] <<= sold[0:1,start:start+valid]
            g <<= grad[start:start+valid,0:GROUP]
            {name}_vf(q.reinterpret(DT.hif8),s,g,lookup,z,n,valid,beta)
            transformed[start:start+valid,0:GROUP] <<= z[0:valid,0:GROUP]
            ns[start:start+valid,0:GROUP] <<= n[0:valid,0:GROUP]
    return transformed,ns
'''.format(group=group,tile=tile,name=name)
    return name,text
