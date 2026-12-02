"""EasyASC gamma-3 companding with the 256-entry native HiF8 root table."""

from hif8_muon_dropin.kernels._api import *

TILE = 4096


@vf()
def code256_quant_vf(values: Tensor, lookup: Tensor, codes: Tensor, scales: Tensor,
                     decoded: Tensor, rows: Var, width: Var, inverse_max: Var, reconstruct: Var):
    mask = MaskReg(DT.float)
    bf16_mask = MaskReg(DT.bfloat16)
    qmask = MaskReg(DT.hif8)
    scalar_mask = MaskReg(DT.float, MaskType.LOWEST1)
    imask = MaskReg(DT.uint32)
    nonzero = MaskReg(DT.float)
    x, work, maximum, reduced, scale, divisor, root, one = (
        Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float),
        Reg(DT.float), Reg(DT.float), Reg(DT.float), Reg(DT.float))
    q = Reg(DT.hif8)
    bf16 = Reg(DT.bfloat16)
    index, byte = Reg(DT.uint32), Reg(DT.uint32)
    narrow = CastConfig(round_mode=RoundMode.TO_EVEN, saturate=False, name="code256_bf16")
    widen = CastConfig(round_mode=RoundMode.NONE, name="code256_fp32")
    encode = CastConfig(round_mode=RoundMode.AWAY_FROM_ZERO, saturate=True, name="code256_hif8")
    division = DivConfig(algo=DivAlgo.INTRINSIC, name="code256_native_div")
    dup(one, 1., mask)
    dup(byte, 255, imask)
    for row in range(rows):
        dup(maximum, 0., mask)
        for part in range(width // 64):
            offset = Var(row * width + part * 64)
            ub_to_reg_normal(x, values[offset])
            abs(work, x, mask)
            vmax(maximum, maximum, work, mask)
        cmax(reduced, maximum, mask)
        dup(maximum, reduced, mask)
        mul(work, maximum, maximum, mask)
        mul(scale, work, maximum, mask)
        cast(bf16, scale, narrow, bf16_mask)
        cast(scale, bf16, widen, mask)
        muls(scale, scale, inverse_max, mask)
        reg_to_ub_single(scales[row], scale, scalar_mask)
        compare(nonzero, scale, 0., CompareMode.NE, mask)
        select(divisor, scale, one, nonzero)
        if reconstruct != 0:
            ln(root, scale, mask)
            muls(root, root, 1. / 3., mask)
            exp(root, root, mask)
        for part in range(width // 64):
            offset = Var(row * width + part * 64)
            ub_to_reg_normal(x, values[offset])
            mul(work, x, x, mask)
            mul(x, work, x, mask)
            cast(bf16, x, narrow, bf16_mask)
            cast(x, bf16, widen, mask)
            div(x, x, divisor, mask, config=division)
            cast(q, x, encode, qmask)
            reg_to_ub_pack4(codes[offset], q, qmask)
            if reconstruct != 0:
                vand(index, q.reinterpret(DT.uint32), byte, imask)
                ub_to_reg_gather(x, lookup, index, mask)
                mul(x, x, root, mask)
                reg_to_ub(decoded[offset], x, mask=mask)


@kernel(mode="vec")
def gamma3_code256_quant(values: GMTensor, table: GMTensor, codes: GMTensor, scales: GMTensor,
                         decoded: GMTensor, total: Var, rows: Var, width: Var, target: Var, reconstruct: Var):
    vb = DBuff(DT.float, [1, TILE], Position.UB)
    qb = DBuff(DT.uint8, [1, TILE], Position.UB)
    sb = DBuff(DT.float, [1, TILE // 128], Position.UB)
    db = DBuff(DT.float, [1, TILE], Position.UB)
    lookup = Tensor(DT.float, [1, 256], Position.UB)
    slot_free = DEvent(Pipe.MTE3, Pipe.MTE2, preset=True)
    tile_rows = Var(Var(TILE) // width)
    tiles = CeilDiv(rows, tile_rows)
    per_core = CeilDiv(tiles, GetVecNum())
    begin = Var(GetVecIdx() * per_core)
    end = Min(begin + per_core, tiles)
    inverse_max = Var(1.0 / target)
    with auto_sync():
        lookup <<= table
        for tile in range(begin, end):
            row = Var(tile * tile_rows)
            valid = Min(tile_rows, rows - row)
            start = Var(row * width)
            count = Min(total - start, valid * width)
            v, q, s, d = vb[tile], qb[tile], sb[tile], db[tile]
            slot_free.wait()
            v[0:1, 0:count] <<= values[0:1, start:start + count]
            code256_quant_vf(v, lookup, q.reinterpret(DT.hif8), s, d, valid, width, inverse_max, reconstruct)
            codes[0:1, start:start + count] <<= q[0:1, 0:count]
            scales[0:1, row:row + valid] <<= s[0:1, 0:valid]
            if reconstruct != 0:
                decoded[0:1, start:start + count] <<= d[0:1, 0:count]
            slot_free.set()
    return codes, scales, decoded


@vf()
def code256_decode_vf(codes: Tensor, roots: Tensor, lookup: Tensor, output: Tensor,
                      rows: Var, width: Var):
    mask, imask = MaskReg(DT.float), MaskReg(DT.uint32)
    q = Reg(DT.hif8)
    index, byte = Reg(DT.uint32), Reg(DT.uint32)
    root, value = Reg(DT.float), Reg(DT.float)
    dup(byte, 255, imask)
    for row in range(rows):
        ub_to_reg_single(root, roots[row])
        for part in range(width // 64):
            offset = Var(row * width + part * 64)
            ub_to_reg_unpack4(q, codes[offset])
            vand(index, q.reinterpret(DT.uint32), byte, imask)
            ub_to_reg_gather(value, lookup, index, mask)
            mul(value, value, root, mask)
            reg_to_ub(output[offset], value, mask=mask)


@kernel(mode="vec")
def gamma3_code256_decode(codes: GMTensor, roots: GMTensor, table: GMTensor,
                          decoded: GMTensor, total: Var, rows: Var, width: Var):
    qb = DBuff(DT.uint8, [1, TILE], Position.UB)
    rb = DBuff(DT.float, [1, TILE // 128], Position.UB)
    db = DBuff(DT.float, [1, TILE], Position.UB)
    lookup = Tensor(DT.float, [1, 256], Position.UB)
    slot_free = DEvent(Pipe.MTE3, Pipe.MTE2, preset=True)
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
            count = Min(total - start, valid * width)
            q, r, d = qb[tile], rb[tile], db[tile]
            slot_free.wait()
            q[0:1, 0:count] <<= codes[0:1, start:start + count]
            r[0:1, 0:valid] <<= roots[0:1, row:row + valid]
            code256_decode_vf(q.reinterpret(DT.hif8), r, lookup, d, valid, width)
            decoded[0:1, start:start + count] <<= d[0:1, 0:count]
            slot_free.set()
    return decoded
