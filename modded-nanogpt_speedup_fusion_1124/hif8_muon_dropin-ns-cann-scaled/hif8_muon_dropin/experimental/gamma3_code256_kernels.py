"""EasyASC gamma-3 decode with the 256-entry native HiF8 root table."""

from hif8_muon_dropin.kernels._api import *

TILE = 4096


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
