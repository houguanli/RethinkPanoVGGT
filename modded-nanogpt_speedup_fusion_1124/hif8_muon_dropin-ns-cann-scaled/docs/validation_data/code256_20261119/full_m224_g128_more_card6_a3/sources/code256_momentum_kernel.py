"""Generate full Code256 momentum producers without changing its FP32 decoder.

The old scale's cube root is supplied by TorchNPU pow. Each specialization
fuses everything from the 256-entry lookup through the next q/scale writeback.
"""


def source(group=128):
    if group not in (128, 512):
        raise ValueError("Code256 momentum supports group128 or group512")
    name = "momentum_code256_g{}".format(group)
    lines = [
        '"""Generated Code256 momentum: FP32 code-root decode, update and quantize."""',
        "from hif8_muon_dropin.kernels._api import *", "",
        "GROUP = {}".format(group), "TILE_ROWS = {}".format(8192 // group), "",
        "@vf()",
        "def {}_vf(qold: Tensor, roots: Tensor, grad: Tensor, lookup: Tensor,".format(name),
        "                   qnew: Tensor, snew: Tensor, nsout: Tensor, rows: Var,",
        "                   beta: Var, inverse_max: Var):",
        "    mask, imask = MaskReg(DT.float), MaskReg(DT.uint32)",
        "    bfmask, qmask = MaskReg(DT.bfloat16), MaskReg(DT.hif8)",
        "    scalar_mask = MaskReg(DT.float, MaskType.LOWEST1)",
        "    nonzero = MaskReg(DT.float)",
        '    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="momentum_code256_bf16")',
        '    widen = CastConfig(round_mode=RoundMode.NONE, name="momentum_code256_fp32")',
        '    encode = CastConfig(round_mode=RoundMode.AWAY_FROM_ZERO, saturate=True, name="momentum_code256_hif8")',
        '    division = DivConfig(algo=DivAlgo.INTRINSIC, name="momentum_code256_native_div")',
        "    code, bf = Reg(DT.hif8), Reg(DT.bfloat16)",
        "    x, work, g = Reg(DT.float), Reg(DT.float), Reg(DT.float)",
        "    maximum, reduced, root = Reg(DT.float), Reg(DT.float), Reg(DT.float)",
        "    newscale, divisor, one = Reg(DT.float), Reg(DT.float), Reg(DT.float)",
        "    index, byte = Reg(DT.uint32), Reg(DT.uint32)",
        "    dup(byte, 255, imask)", "    dup(one, 1.0, mask)",
    ]
    for chunk in range(group // 64):
        lines.append("    b{} = Reg(DT.float)".format(chunk))
    lines += ["    for row in range(rows):", "        ub_to_reg_single(root, roots[row])"]
    for chunk in range(group // 64):
        offset = "row * GROUP + {}".format(chunk * 64)
        lines += [
            "        ub_to_reg_unpack4(code, qold[{}])".format(offset),
            "        vand(index, code.reinterpret(DT.uint32), byte, imask)",
            "        ub_to_reg_gather(x, lookup, index, mask)",
            "        mul(x, x, root, mask)",
            "        g <<= grad[{}]".format(offset),
            "        muls(b{}, x, beta, mask)".format(chunk),
            "        add(b{0}, b{0}, g, mask)".format(chunk),
            "        axpy(g, b{}, beta, mask)".format(chunk),
            "        cast(bf, g, narrow, bfmask)",
            "        reg_to_ub_downsample(nsout[{}], bf)".format(offset),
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
        "        muls(newscale, newscale, inverse_max, mask)",
        "        reg_to_ub_single(snew[row], newscale, scalar_mask)",
        "        compare(nonzero, newscale, 0.0, CompareMode.NE, mask)",
        "        select(divisor, newscale, one, nonzero)",
    ]
    for chunk in range(group // 64):
        offset = "row * GROUP + {}".format(chunk * 64)
        lines += [
            "        mul(work, b{0}, b{0}, mask)".format(chunk),
            "        mul(x, work, b{}, mask)".format(chunk),
            "        cast(bf, x, narrow, bfmask)", "        cast(x, bf, widen, mask)",
            "        div(x, x, divisor, mask, config=division)",
            "        cast(code, x, encode, qmask)",
            "        reg_to_ub_pack4(qnew[{}], code, qmask)".format(offset),
        ]
    lines += [
        "", '@kernel(mode="vec")',
        "def {}(qold: GMTensor, roots: GMTensor, grad: GMTensor, lookup_gm: GMTensor,".format(name),
        "                   qnew: GMTensor, snew: GMTensor, ns: GMTensor, rows: Var,",
        "                   beta: Var, target_max: Var):",
        "    lookup = Tensor(DT.float, [1, 256], Position.UB)",
        "    gb = DBuff(DT.float, [TILE_ROWS, GROUP], Position.UB)",
        "    qob = DBuff(DT.uint8, [TILE_ROWS, GROUP], Position.UB)",
        "    rb = DBuff(DT.float, [1, TILE_ROWS], Position.UB)",
        "    qnb = DBuff(DT.uint8, [TILE_ROWS, GROUP], Position.UB)",
        "    snb = DBuff(DT.float, [1, TILE_ROWS], Position.UB)",
        "    nb = DBuff(DT.bfloat16, [TILE_ROWS, GROUP], Position.UB)",
        "    slot_free = DEvent(Pipe.MTE3, Pipe.MTE2, preset=True)",
        "    work_rows = Var(TILE_ROWS)",
        "    if rows < TILE_ROWS * GetVecNum():",
        "        work_rows <<= CeilDiv(CeilDiv(rows, GetVecNum()), 8) * 8",
        "    tiles = CeilDiv(rows, work_rows)",
        "    per_core = CeilDiv(tiles, GetVecNum())",
        "    begin = Var(GetVecIdx() * per_core)",
        "    end = Min(begin + per_core, tiles)",
        "    inverse_max = Var(1.0 / target_max)",
        "    with auto_sync():", "        lookup <<= lookup_gm",
        "        for tile in range(begin, end):",
        "            row0 = Var(tile * work_rows)",
        "            valid = Min(work_rows, rows - row0)",
        "            gbuf, qobuf, rbuf = gb[tile], qob[tile], rb[tile]",
        "            qnbuf, snbuf, nbuf = qnb[tile], snb[tile], nb[tile]",
        "            slot_free.wait()",
        "            gbuf <<= grad[row0:row0 + valid, 0:GROUP]",
        "            qobuf <<= qold[row0:row0 + valid, 0:GROUP]",
        "            rbuf[0:1, 0:valid] <<= roots[0:1, row0:row0 + valid]",
        "            {}_vf(qobuf.reinterpret(DT.hif8), rbuf, gbuf, lookup,".format(name),
        "                qnbuf.reinterpret(DT.hif8), snbuf, nbuf, valid, beta, inverse_max)",
        "            ns[row0:row0 + valid, 0:GROUP] <<= nbuf[0:valid, 0:GROUP]",
        "            qnew[row0:row0 + valid, 0:GROUP] <<= qnbuf[0:valid, 0:GROUP]",
        "            snew[0:1, row0:row0 + valid] <<= snbuf[0:1, 0:valid]",
        "            slot_free.set()",
        "    return qnew, snew, ns", "",
    ]
    return name, "\n".join(lines)
