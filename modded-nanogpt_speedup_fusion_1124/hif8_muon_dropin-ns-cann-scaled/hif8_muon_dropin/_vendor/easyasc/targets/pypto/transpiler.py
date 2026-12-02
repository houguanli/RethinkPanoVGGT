"""EasyASC instruction stream -> PyPTO Pro source.

v5. Everything is table-driven; adding an opcode means adding a row, not writing
a branch.

What is new over v4 (the first operator that reduces rather than maps):
  * a register keeps EasyASC's name instead of being renamed per write, because
    PyPTO Pro's VF is not SSA and renaming silently dropped every loop-carried
    accumulator
  * ``cadd``/``cmax``/``cmin`` and their datablock forms -> ``vf.reduce_*``
  * ``vf_barrier`` -> ``vf.mem_bar``, over the twelve pairs both sides accept
  * ``update_mask`` -> ``vf.update_mask`` with the counter rebuilt from the loop
    variable, since ``plt``'s post-update cannot cross an iteration here
  * mask logic (``mask_or`` and friends) through the mask/register round trip,
    PyPTO Pro having no predicate ops
  * ``MaskReg(init_mode=)`` reaches ``create_mask(pattern=)`` instead of being
    forced to ALL

What was new in v3 (which only ever had to satisfy CANN Bench ``Exp``):
  * ``dup``-initialised registers become *constants*, not tiles, so a VF that
    stages ``1.0`` / ``0.0`` in a register still lowers to Membase tile ops
  * fused EasyASC ops (``expsub``, ``abssub``) expand into tile-op sequences
  * non-commutative ops with the constant on the left (``C - x``, ``C / x``)
    are rewritten into what PyPTO Pro can express (``neg``/``axpy``, ``recip``)
  * operands are coerced to the step's result dtype with an explicit ``pl.cast``
    instead of relying on the chain happening to be uniform
  * every temporary register gets its own tile group, so two live temps of the
    same dtype no longer alias
  * UB accounting, so the caller can shrink the tile and re-trace when the
    tile groups do not fit in the 248 KB the 950 gives a vector core

What was new in v3:
  * several MaskRegs per VF (the narrow-dtype VFs carry a b16 mask *and* a b32 mask)
  * ``micro_cast`` -> ``vf.astype`` (RegLayout / RoundMode names already line up)
  * ``micro_ub2regcont`` / ``micro_reg2ubcont`` DIST modes -> ``LoadDist`` / ``StoreDist``
  * common-subexpression elimination on the rebuilt scalar expressions
  * one entry point that returns the source for a whole kernel family
"""

from __future__ import annotations

import inspect
import re
import struct

# Keyed on ``Datatype.name`` -- the string the front end puts on a tensor -- so
# every key here is reachable and every reachable name is here.
#
# ``int`` is 32-bit. It was mapped to DT_INT64, which is both wrong on its face
# (``DT_BYTES`` said 4 in the same file) and fatal downstream: every scalar
# kernel parameter came out 64-bit, and bisheng refuses 64-bit integer division
# -- "error in backend: Div of bitwidth greater than 32 not supported". The
# 64-bit type is a separate front-end dtype, ``DT.int64``, named ``int64_t``.
DT_MAP = {
    "half": "pl.DT_FP16", "bfloat16_t": "pl.DT_BF16", "float": "pl.DT_FP32",
    "int": "pl.DT_INT32", "int64_t": "pl.DT_INT64", "int16_t": "pl.DT_INT16",
    "int8_t": "pl.DT_INT8", "int4": "pl.DT_INT4",
    "uint8_t": "pl.DT_UINT8", "uint16_t": "pl.DT_UINT16",
    "uint32_t": "pl.DT_UINT32", "uint64_t": "pl.DT_UINT64",
    "float8_e4m3_t": "pl.DT_FP8E4M3FN", "float8_e5m2_t": "pl.DT_FP8E5M2",
    "hifloat8_t": "pl.DT_HF8",
}
DT_BYTES = {
    "half": 2, "bfloat16_t": 2, "float": 4, "int": 4, "int64_t": 8,
    "int16_t": 2, "int8_t": 1, "uint8_t": 1, "uint16_t": 2, "uint32_t": 4,
    "uint64_t": 8, "float8_e4m3_t": 1, "float8_e5m2_t": 1, "hifloat8_t": 1,
}
# The unsigned type of each width. ``vf.gather`` needs it: PyPTO Pro's CCE
# backend derives the *index* cast from the destination register, and the build
# on the evaluation runner (CANN 9.1.0) derives it as the destination's own C
# type -- so a signed-int32 destination asks ``vgather2`` for a ``vector_s32``
# index while the ISA declares only ``__VF_VGATHER2(int32_t, s32, u32, s32,
# v64)``. Float and unsigned destinations are fine on both builds; a gather
# moves bits, so the signed ones are gathered unsigned and re-typed after.
UNSIGNED_OF = {"int": "uint32_t", "int64_t": "uint64_t",
               "int16_t": "uint16_t", "int8_t": "uint8_t"}

# 950PR/950DT give a vector core 253952 B of UB
# (pypto framework/src/platform/parser/simulation_platform/platform_config/950PR_957x.ini).
UB_CAPACITY = 253952

# EasyASC dist mode string -> PyPTO Pro enum. ``None`` == PyPTO Pro's default.
#
# The keys are the strings ``easyasc/stub_functions/micro/datamove.py`` actually
# writes into the instruction, which is the only spelling that can ever arrive
# here. An earlier version of this table was keyed on plausible-looking names
# (``DIST_BRCB_B16``, ``DIST_UPSAMPLE_B8``) that the front end never emits, so
# every entry but ``DIST_NORM`` was dead and the real modes fell through as gaps.
#
# Widths line up member for member on the load side. On the store side PyPTO Pro
# carries fewer members, but both sides derive the width from the same element
# dtype -- EasyASC picks its suffix from ``dtype_size``, and PyPTO Pro documents
# INTLV as "自动按dtype选择B8/B16/B32" -- so collapsing them is width-preserving
# rather than a guess.
LOAD_DIST = {
    "DIST_NORM": None,
    "DIST_DS_B8": "pl.LoadDist.DS_B8", "DIST_DS_B16": "pl.LoadDist.DS_B16",
    "DIST_US_B8": "pl.LoadDist.US_B8", "DIST_US_B16": "pl.LoadDist.US_B16",
    "DIST_BRC_B8": "pl.LoadDist.BRC_B8", "DIST_BRC_B16": "pl.LoadDist.BRC_B16",
    "DIST_BRC_B32": "pl.LoadDist.BRC_B32",
    "DIST_E2B_B16": "pl.LoadDist.E2B_B16", "DIST_E2B_B32": "pl.LoadDist.E2B_B32",
    "DIST_UNPACK_B8": "pl.LoadDist.UNPK_B8",
    "DIST_UNPACK_B16": "pl.LoadDist.UNPK_B16",
    "DIST_UNPACK_B32": "pl.LoadDist.UNPK_B32",
    "DIST_UNPACK4_B8": "pl.LoadDist.UNPK4",
    # dual-destination load (micro_ub2reginterleave)
    "DIST_DINTLV_B8": "pl.LoadDist.DINTLV_B8",
    "DIST_DINTLV_B16": "pl.LoadDist.DINTLV_B16",
    "DIST_DINTLV_B32": "pl.LoadDist.DINTLV_B32",
}
STORE_DIST = {
    # NORM_B16 is the one width PyPTO Pro spells out; the rest take the default.
    "DIST_NORM": None, "DIST_NORM_B8": None, "DIST_NORM_B32": None,
    "DIST_NORM_B16": "pl.StoreDist.NORM_B16",
    # PACK_Bxx names the *destination* width (pack halves the element count);
    # PyPTO Pro has one PACK and takes the width from the tile dtype.
    "DIST_PACK_B16": "pl.StoreDist.PACK", "DIST_PACK_B32": "pl.StoreDist.PACK",
    "DIST_PACK_B64": "pl.StoreDist.PACK",
    "DIST_PACK4_B32": "pl.StoreDist.PACK4",
    "DIST_FIRST_ELEMENT_B8": "pl.StoreDist.FIRST_ELEMENT",
    "DIST_FIRST_ELEMENT_B16": "pl.StoreDist.FIRST_ELEMENT",
    "DIST_FIRST_ELEMENT_B32": "pl.StoreDist.FIRST_ELEMENT",
    # dual-source store (micro_reg2ubinterleave). B32 has an explicit member, so
    # use it rather than leaning on auto-selection -- and it is what PyPTO Pro's
    # own store_align example pairs with a DINTLV_B32 load. B8/B16 have no
    # explicit form; INTLV picks the width from the dtype, which is the same
    # dtype EasyASC derived its own suffix from.
    "DIST_INTLV_B8": "pl.StoreDist.INTLV", "DIST_INTLV_B16": "pl.StoreDist.INTLV",
    "DIST_INTLV_B32": "pl.StoreDist.INTLV_B32",
}

# One L0A/L0B bank. A fragment is one move's worth of operand and has to
# fit here; past it the very first move overruns the bank (device 507015).
L0_BANK_BYTES = 64 * 1024

# The container width each DIST_PACK_Bn packs *from*. EasyASC derives the
# suffix from the destination dtype (reg_to_ub_downsample on fp16 ->
# DIST_PACK_B32); PyPTO Pro instead derives PK_B16/B32/B64 from the register's
# own dtype, so the two agree only when the register is already that wide.
# Measured: an fp16-typed register stored with PACK packs at PK_B16 and
# returns garbage, while re-typing it to uint32 first gives back all 64 values
# exactly (tmp/pypto_pro/kernels/b19).
PACK_CONTAINER_BYTES = {"DIST_PACK_B16": 2, "DIST_PACK_B32": 4, "DIST_PACK_B64": 8}

# EasyASC CompareMode -> the vf predicate that produces the mask.
MICRO_COMPARE_OPS = {"LT": "lt", "GT": "gt", "GE": "ge", "LE": "le",
                     "EQ": "eq", "NE": "ne"}

# Ops whose absence has been looked into, with what was found. A bare
# "kernel:<op>" gap reads as "nobody has got to it yet" and sends the next
# reader searching the PyPTO Pro surface for a mapping that is not there.
# Opcodes that will not be emitted, ever, with the evidence for saying "ever".
# These raise rather than record a gap: dropping any of them leaves a kernel
# that compiles and computes the wrong thing, and genpkg writes files even when
# gaps are reported.
UNSUPPORTED = {
    "call_simt": (
        "PyPTO Pro has no SIMT execution model -- no thread id, no lane mask, "
        "no VF_CALL. Several SIMT bodies in the corpus are gathers, which "
        "pl.gather and vf.gather/vf.scatter cover directly, but reaching them "
        "means rewriting the kernel, not translating it. Usually the VF rewrite "
        "WINS: mhc_sinkhorn's general route came out 16-25x faster and "
        "engram_gate_fusion's short-history decode faster too, because @simt "
        "runs its threads as sequential 64-lane waves at ~1 op/lane/8 cycles. "
        "The one exception measured so far is a scatter-add into UB. "
        "Simt::AtomicAdd has a __ubuf__ overload on dav_3510 (int32/uint32/"
        "float) and there is no VF equivalent -- a vector unit cannot "
        "accumulate several lanes into one address. UnsortedSegmentSum's "
        "histogram is 25.6x and 12.4x faster as a UB atomic than the bridge's "
        "scalar stand-in on the same two cases, i.e. the bridge pays 12-25x "
        "where that is the right algorithm. That is not a bridge defect and "
        "there is nothing to patch; it is the one place so far where a SIMT "
        "route is the point rather than a fallback."
    ),
    "gm_to_ub_nd_dma": (
        "The hardware has this -- AscendC arch35 NdDmaLoopInfo/NdDmaConfig, "
        "used by CANN's own built-in ops (tile_with_axis, slice_last_dim). "
        "PyPTO Pro does not wrap it: no NdDma anywhere in its tree. Its copy "
        "surface reaches further than plain offsets -- pl.load/store take a "
        "per-axis absolute offset, order= maps tile dims onto tensor axes, "
        "and pl.set_stride overrides a GM tensor's [row_stride, col_stride] "
        "with runtime values. order= is an axis RELABEL on a GM->UB copy, "
        "not a data transpose: tload_common.hpp asserts 'Src and dst layout "
        "must be same!' and would need a column-major destination tile the "
        "Python surface cannot declare (board-measured on engram_gate_fusion, "
        "whose ports do the transpose with a vf.gather down a staged column "
        "instead). GM->L1 is the exception -- nd2nz IS a layout conversion, so "
        "a reversed order there transposes for real. What is missing is the rest of the "
        "descriptor: the destination pitch is the tile's DECLARED width, a "
        "compile-time constant, so there is no per-axis destination stride; GM "
        "stride control covers two axes where this op takes up to five; and "
        "there is no per-axis left/right pad and no fill value (pl.fillpad pads "
        "a tile from another tile on chip, it is not a DMA fill). A nest of "
        "pl.load bursts is legal but degenerates for the only caller in the "
        "corpus: maximum broadcasts along the INNERMOST axis, so each burst "
        "would move one element -- its port replaced the expansion with a "
        "vf.gather from a compact window instead. Unsupported by the target, "
        "not by the silicon -- revisit if PyPTO Pro grows a strided "
        "multi-dimensional copy."
    ),
}

# ``pl.mrgsort2`` takes a scratch tile EasyASC's ``mergesort_2seq`` does not
# have. Board-measured 2026-08-15: 64 fp32 words merged two 4096-pair runs
# correctly, and so did passing the destination itself, so the scratch is only
# live when ``dst`` aliases a source. 512 words is eight times the measured
# floor and costs 2 KB.
MRGSORT_TMP_WORDS = 512

# One A5 mask register spills as a full 32-byte NORM image, and the value
# copy that carries it reads a whole 64-lane register, so the bridge's
# scratch is a register wide in the destination's own dtype.
MASK_SPILL_BYTES = 32
# Eight 32-byte slots at b32, four at b16, two at b8 -- one per mask spill
# in a @vf body, assigned in ``transpile_micro``.  A body that needs more
# than that raises a gap rather than sharing a slot, because sharing is the
# defect the slots exist to avoid.  Kept at 64 so a body that spills once
# generates exactly what it did before this scheme.
MASK_SPILL_LANES = 64

# A register-to-register gather has no spelling the evaluation runner's PyPTO
# Pro build accepts (see ``micro_gather``), so the bridge routes it through UB.
# The slot it goes through holds one whole vector register.
REG_SPILL_BYTES = 256

# Which tensor arguments of a sort instruction have to reach PyPTO Pro at their
# own declared element type.
_SORT_TILE_ARGS = {"sort32": ("dst", "src", "idx"),
                   "mergesort4": ("dst", "src"),
                   "mergesort_2seq": ("dst", "src1", "src2")}

NO_COUNTERPART = {}

# How many UB bytes one UB->L1 publish may stage in fractal-Z form. The publish
# is ``pl.move`` into an NZ tile plus ``pl.insert`` of that tile, and the tile is
# scratch the AscendC original never allocated -- its ``UB2L1_ND2NZ`` does the
# transform inside the DMA. A whole [rows, cols] staging tile is 64 KB on the
# latent family and the kernels that need it are already within 7 KB of the UB
# ceiling, so the publish is cut into column chunks instead: NZ column offsets
# are whole fractals, so a chunk boundary on a datablock multiple is exact, and
# each chunk is still one DMA over several fractals rather than the
# 32-byte-burst-per-row shape AscendC's helper emits. genpkg halves this when a
# kernel still does not fit.
NZ_STAGE_BYTES = 16384


# Two views of one cell that differ only in signedness, at one integer width.
# Those -- and only those -- let an instruction run on the cell as declared
# instead of round-tripping through a temp, because two's-complement add, sub,
# mul, bit logic, left shift and move produce the same bits under either label.
# Equal width alone is not enough, which is what an earlier pass assumed:
# depthwise_conv_2d lends an fp32 register to a uint32 broadcast at the same
# width, and a float-labelled add of an integer bit pattern is not an add.
SIGN_ONLY_PAIRS = {frozenset(("pl.DT_INT8", "pl.DT_UINT8")),
                   frozenset(("pl.DT_INT16", "pl.DT_UINT16")),
                   frozenset(("pl.DT_INT32", "pl.DT_UINT32")),
                   frozenset(("pl.DT_INT64", "pl.DT_UINT64"))}

# The instructions that read no sign bit, so a sign-only alias may render its
# operand as the cell. Ordered comparison, min/max, right shift, divide and
# cast all do read it and are absent on purpose.
SIGN_AGNOSTIC = {"micro_vadd", "micro_vsub", "micro_vmul", "micro_vadds",
                 "micro_vmuls", "micro_vand", "micro_vor", "micro_vxor",
                 "micro_vnot", "micro_vcopy", "micro_vdup", "micro_select",
                 "micro_shiftl", "micro_shiftls",
                 "micro_reg2ub", "micro_reg2ubcont"}


# A 64-bit register, and what the bridge does with it.
#
# PyPTO Pro types a ``DT_INT64`` register ``RegTensor<int64_t>``, whose
# ``RegType`` is ``vector_s64`` (32 x 64 bits, one 256-byte register). The CCE
# b64 intrinsic family -- vand/vor/vxor/vnot/vadd/vsub/vmul/vcmp/vmin/vmax/
# vadds/vabs/vneg and the rest -- is declared over ``vector_2xvl_s64``, a
# *different* type: ``vector_s32 val[2]``, two registers holding 64 elements,
# which is AscendC's ``RegTensor<int64_t, RegTraitNumTwo>``. Nothing PyPTO Pro
# can spell produces one, so every b64 arithmetic call it emits fails to
# compile ("no known conversion from RegTensor<int64_t> to vector_2xvl_u64&",
# measured on a 950PR, b35) -- including PyPTO Pro's own ``vf.arange`` b64
# path, which is dead code for the same reason.
#
# The *bits*, though, are ordinary. One 256-byte b64 register is 32 elements
# held little-endian interleaved: int32 lane 2i is the low word of element i
# and lane 2i+1 the high word. That is what PyPTO Pro's own b64 ``vf.unpack``
# builds (``vshrs`` a sign word, then ``vintlv`` through an int32 cast), it is
# what ``vsts`` writes to UB, and it round-trips exactly through
# ``de_interleave``/``interleave`` (measured, b36). So the bridge keeps a b64
# register in an *int32* register and emulates the b64 surface over its two
# word planes, the same way AscendC's headers do one level lower.
#
# A b64 MaskReg is likewise a b32 mask over 64 lanes with both lanes of an
# element set together ("paired"). A predicate bit lives at bit 4k for b32 lane
# k, so the element-indexed mask a compare produces is widened with
# ``pintlv_b32(paired, dump, e, e)`` -- ``vf.interleave`` on a MaskReg. NOT
# with ``punpack``, which doubles *bits* and lands only on the even lanes: that
# is the right widen for a genuinely b64-typed op and silently wrong here
# (measured both ways, b37).
#
# ``B64_EMULATED`` below is the set that gets that treatment; ``B64_MOVE_ONLY``
# needs nothing beyond moving the bits, and anything else is still refused.
B64_MOVE_ONLY = {"micro_ub2regcont", "micro_reg2ubcont",
                 "micro_slice_tensor", "micro_ub_cursor", "micro_reg_reinterpret",
                 "micro_ub2reg_unalign_pre", "micro_ub2reg_unalign",
                 "micro_reg2ub_unalign", "micro_reg2ub_unalign_post",
                 "create_unalignreg",
                 "create_reg", "create_maskreg", "create_reglist",
                 "micro_updatemask"}

# Bit-for-bit identical whether the lanes are read as int32 or int64, so they
# run on the interleaved register unchanged -- the predicate is already the
# paired mask and none of them emits a dtype.
B64_TRANSPARENT = {"micro_vnot", "micro_vcopy", "micro_select",
                   "micro_vand", "micro_vor", "micro_vxor",
                   # Predicate logic is bitwise over the whole 256-bit mask,
                   # so a paired operand stays paired through it.
                   "micro_maskmov", "micro_maskand", "micro_maskor",
                   "micro_maskxor", "micro_masknot"}
# Emulated over the two int32 word planes; see the branches in transpile_micro.
# Every recipe was pinned against a numpy reference on a 950PR before it was
# written here (tmp/pypto_pro/kernels/b36, b40).
B64_EMULATED = {"micro_vdup", "micro_compare", "micro_compares", "micro_vadds",
                "micro_vadd", "micro_vsub", "micro_vneg", "micro_vmul",
                "micro_vmax", "micro_vmin", "micro_shiftls", "micro_shiftrs",
                "micro_vcmax", "micro_vcmin", "micro_cast"}
# The ops the word-plane emulation covers with one shared branch. ``vdup``,
# ``vadds`` and ``compare`` keep their own, older ones.
B64_PLANE_OPS = {"micro_vadd", "micro_vsub", "micro_vneg", "micro_vmul",
                 "micro_vmax", "micro_vmin", "micro_shiftls", "micro_shiftrs",
                 "micro_vcmax", "micro_vcmin", "micro_compares", "micro_cast"}
B64_REFUSED = (
    "PyPTO Pro has no 64-bit vector arithmetic: the CCE b64 intrinsics are "
    "declared over vector_2xvl_s64 (two registers, 64 elements) and PyPTO Pro "
    "only ever produces RegTensor<int64_t>, which binds to none of them "
    "(measured, 950PR). The bridge emulates dup/compare/min/max/adds over "
    "the int32 word planes and passes the bitwise ops through; this one has no plane "
    "form yet -- add it next to the others, or split the register in the "
    "kernel"
)

# The two lowerings reach the rounding hardware by different routes, and only
# one of them is named consistently. Both tables below were measured on a 950PR
# rather than read off the headers -- see tmp/pypto_pro/kernels/b13,b14.
#
# The tile path (``pl.cast``) hands the mode straight through: the backend
# emits ``TCVT(dst, src, RoundMode::CAST_x)`` and ``ConvertCastRoundMode`` is a
# bare ``EnumToString``. Measured on exact ties, every mode does what its name
# says.
#
# The register path (``vf.astype``) translates into vcvt's ROUND_x tokens, and
# **that translation has two names crossed**:
#
#     asked for      emits      actually does
#     CAST_ROUND     ROUND_R    ties to EVEN     <- documented as ties-away
#     CAST_RNA       ROUND_A    ties AWAY
#     CAST_RINT      ROUND_N    nothing: bisheng has no such identifier
#
# So the register path can express both tie rules; it just answers to the
# wrong names. Asking for CAST_ROUND to get ties-even looks like a typo, which
# is why the mapping is spelled out here with the measurement beside it -- and
# why the entries are *not* left as ``None`` to fall through to pypto's
# default, even where that default happens to agree today.
ROUND_MODE = {
    "CAST_NONE": (None, None),            # widening conversions ignore rounding
    "CAST_RINT": ("pl.VFRoundMode.CAST_ROUND", None),   # ROUND_R: ties-even
    "CAST_ROUND": ("pl.VFRoundMode.CAST_RNA", None),    # ROUND_A: ties-away
    "CAST_FLOOR": ("pl.VFRoundMode.CAST_FLOOR", None),
    "CAST_CEIL": ("pl.VFRoundMode.CAST_CEIL", None),
    "CAST_TRUNC": ("pl.VFRoundMode.CAST_TRUNC", None),
}

# EasyASC RoundMode -> pl.RoundMode, for the tile path. CAST_ROUND is
# pl.cast's own default and is still spelled out: the mode a kernel asked for
# should be visible in the generated source, not implied by an omission.
TILE_ROUND_MODE = {
    "CAST_NONE": "pl.RoundMode.CAST_NONE",
    "CAST_RINT": "pl.RoundMode.CAST_RINT",
    "CAST_ROUND": "pl.RoundMode.CAST_ROUND",
    "CAST_FLOOR": "pl.RoundMode.CAST_FLOOR",
    "CAST_CEIL": "pl.RoundMode.CAST_CEIL",
    "CAST_TRUNC": "pl.RoundMode.CAST_TRUNC",
}

# Refused on *both* paths: no lowering produces these numbers, and a cast still
# happens either way, so approximating does not fail -- it silently returns
# different numbers on exactly the inputs the mode exists to resolve.
UNSUPPORTED_ROUND = {
    "CAST_ODD": "neither path performs round-half-to-odd. The vf path admits "
                "it (backend_cce_vf_ops.cpp falls back to ROUND_R, \"ROUND_O "
                "not supported by vcvt\"); the tile path does not -- it accepts "
                "RoundMode::CAST_ODD and was measured returning plain "
                "truncation",
    "CAST_HYBRID": "vcvt rejects ROUND_H at compile time (\"the 4th argument "
                   "of this vcvt can only be ROUND_R, ROUND_A, ROUND_F, "
                   "ROUND_C, ROUND_Z\"), and ir::RoundMode has no hybrid mode "
                   "for the tile path to use",
}

# EasyASC renders immediates as C literals: ``1.0f``, ``(half)0.0f``, ``-3``.
# A scalar operand reaches the transpiler as this text, not as a number, so
# ``Scalars.render`` has to recognise it -- without this every ``muls``/``adds``
# emitted the word ``None``.
_C_LITERAL = re.compile(r"^\s*(?:\(\s*[A-Za-z_][A-Za-z_0-9]*\s*\)\s*)?"
                        r"(-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)[fFuUlL]*\s*$")


# Keeps the per-section bodies apart in the one list that ``cse`` and the dead
# scalar sweep both want to walk end to end. Column zero, so ``cse`` reads it as
# a block boundary and never hoists a definition across a section.
SECTION_MARK = "###SECTION:"


def c_literal(value):
    """Return ``value`` as a Python number, or ``None`` if it is not an immediate."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        m = _C_LITERAL.match(value)
        if m:
            text = m.group(1)
            return float(text) if any(c in text for c in ".eE") else int(text)
    return None


# ``MicroAPI::Div`` under a ``DivSpecificMode``. Only ``INTRINSIC`` is the bare
# hardware ``vdiv`` that ``vf.div`` also is; the 0-ULP modes run CANN's
# ``DivPrecisionImpl`` correction on top of it (transcribed below), and the
# remaining two run a different sequence again.
DIV_0ULP = {"PRECISION_0ULP_FTZ_TRUE", "PRECISION_0ULP_FTZ_FALSE"}
DIV_PLAIN = {"INTRINSIC"}

MICRO_BINOPS = {"micro_vadd": ("add", ("src1", "src2")), "micro_vsub": ("sub", ("src1", "src2")),
                "micro_vmul": ("mul", ("src1", "src2")), "micro_vdiv": ("div", ("src1", "src2")),
                "micro_vmax": ("max", ("src1", "src2")), "micro_vmin": ("min", ("src1", "src2")),
                # Bitwise. PyPTO Pro spells two of them with a trailing
                # underscore, ``and`` and ``not`` being Python keywords.
                "micro_vand": ("and_", ("src1", "src2")),
                "micro_vor": ("or_", ("src1", "src2")),
                "micro_vxor": ("xor", ("src1", "src2")),
                # Per-lane shift: the amount is a register, and it arrives as
                # ``src2`` because the front end routes it through the same
                # _bitwise_op as the logic ops. PyPTO Pro takes scalar and
                # register amounts through one entry point and picks the
                # vshl/vshls form from the argument, so the same name serves
                # MICRO_SCALAR_OPS below.
                "micro_shiftl": ("shift_left", ("src1", "src2")),
                "micro_shiftr": ("shift_right", ("src1", "src2"))}
# Two-source fused ops, with the kwarg names each one records its operands
# under. They are not the same: ``expsub`` writes ``src0``/``src1`` while the
# other three write ``src1``/``src2``, so a single pair of names was right for
# exactly one of the four and raised a KeyError on the rest -- this table never
# ran for anything but ``expsub`` until GroupedMatmul's vector contraction
# reached ``muladddst``.
#
# The destination is also an operand for ``mul_add_dst`` / ``mul_dst_add``.
# That works because ``dest`` returns the register's own stable cell name and
# PyPTO Pro's VF registers are mutable, so the emitted assignment reads and
# writes the same register the way the hardware instruction does.
MICRO_FUSED2 = {"micro_expsub": ("exp_sub", ("src0", "src1")),
                "micro_abssub": ("abs_sub", ("src1", "src2")),
                "micro_muldstadd": ("mul_dst_add", ("src1", "src2")),
                "micro_muladddst": ("mul_add_dst", ("src1", "src2"))}
MICRO_SCALAR_OPS = {"micro_vmuls": "muls", "micro_vadds": "adds",
                    "micro_vmaxs": "maxs", "micro_vmins": "mins",
                    "micro_shiftls": "shift_left", "micro_shiftrs": "shift_right"}
MICRO_UNARY_OPS = {"micro_vexp": "exp", "micro_vln": "ln", "micro_vlog": "log",
                   "micro_vlog2": "log2", "micro_vlog10": "log10", "micro_vsqrt": "sqrt",
                   "micro_vabs": "abs", "micro_vrelu": "relu", "micro_vneg": "neg",
                   "micro_vcopy": "move", "micro_vnot": "not_"}
# Whole-register reductions. Both sides converge on the same CCE intrinsic:
# EasyASC emits ``MicroAPI::ReduceSum`` -> ``vcadd``, PyPTO Pro's
# ``vf.reduce_sum`` -> ``vcadd``; the ``WithDataBlock`` variants are the same
# call with ``datablock=True`` (``vcgadd``/``vcgmax``/``vcgmin``). The result
# lands in lane 0 on both sides, which is what the ``.single_value()`` store
# that follows every one of these reads back.
MICRO_REDUCE_OPS = {"micro_vcadd": ("reduce_sum", False),
                    "micro_vcmax": ("reduce_max", False),
                    "micro_vcmin": ("reduce_min", False),
                    "micro_vcgadd": ("reduce_sum", True),
                    "micro_vcgmax": ("reduce_max", True),
                    "micro_vcgmin": ("reduce_min", True)}

# ``vf_barrier(src, dst)`` -> ``vf.mem_bar(mode=)``. EasyASC allows exactly the
# twelve ``LocalMemBar`` pairs dav_c310 accepts (``easyasc/utils/vfpipe.py``)
# and PyPTO Pro declares exactly twelve ``MemBarMode`` members; they are the
# same twelve, and both lower to CCE ``mem_bar(<MODE>)``.
MEM_BAR_MODE = {
    ("VEC_STORE", "VEC_LOAD"): "VST_VLD", ("VEC_LOAD", "VEC_STORE"): "VLD_VST",
    ("VEC_STORE", "VEC_STORE"): "VST_VST", ("VEC_STORE", "SCALAR_LOAD"): "VST_LD",
    ("VEC_STORE", "SCALAR_STORE"): "VST_ST", ("VEC_LOAD", "SCALAR_STORE"): "VLD_ST",
    ("SCALAR_STORE", "VEC_LOAD"): "ST_VLD", ("SCALAR_STORE", "VEC_STORE"): "ST_VST",
    ("SCALAR_LOAD", "VEC_STORE"): "LD_VST", ("VEC_ALL", "VEC_ALL"): "VV_ALL",
    ("VEC_ALL", "SCALAR_ALL"): "VS_ALL", ("SCALAR_ALL", "VEC_ALL"): "SV_ALL",
}

# ``MaskReg(init_mode=)`` -> ``vf.create_mask(pattern=)``. EasyASC spells the
# pattern with the AscendC enum member name (``MaskType.NONE`` is the *string*
# ``"ALLF"``) and PyPTO Pro's ``MaskPattern`` carries the same members, so the
# name transfers unchanged; both reach CCE as ``PAT_<NAME>``. This used to be
# hard-coded to ALL, which turns an all-lanes-inactive mask into an
# all-lanes-active one -- source that compiles, runs, and is wrong.
MASK_PATTERNS = {"ALL", "ALLF", "VL1", "VL2", "VL3", "VL4", "VL8", "VL16",
                 "VL32", "VL64", "VL128", "M3", "M4", "H", "Q"}

# A VF register is 256 B on a 950, so a mask over ``T`` covers 256/sizeof(T)
# lanes -- the amount ``UpdateMask``/``plt`` consumes per call.
# EasyASC names a buffer by where it sits; PyPTO Pro names it by what the
# hardware calls that stop on the datapath. The two sets are the same eight
# places, so this is a rename and not a model change: ``Mat`` is the L1 matrix
# buffer, ``Left``/``Right`` are the mmad operand fragments (L0A/L0B), ``Acc``
# is the L0C accumulator, ``Bias`` is the bias table.
MEM_SPACE = {"UB": "Vec", "L1": "Mat", "L0A": "Left", "L0B": "Right",
             "L0C": "Acc", "BT": "Bias"}

# EasyASC's rotated buffers, and how many slots each one rotates through.
# ``DBuff``/``TBuff``/``QBuff`` differ only in that count -- the CCE target
# spells the same table out as ``_BUF_LANES`` -- and a PyPTO Pro tile group
# takes it as ``slots``, so all three lower the same way.
BUF_SLOTS = {"create_dbuf": 2, "create_tbuf": 3, "create_qbuf": 4}
BUF_DECL_OPS = tuple(BUF_SLOTS)

# Each stop is its own address space with its own base, so a bump allocator per
# space -- one shared counter would push L1 tiles past the end of L0A.
SPACE_CAP = {"UB": "ub_cap", "L1": "l1_cap", "L0A": "l0a_cap",
             "L0B": "l0b_cap", "L0C": "l0c_cap", "BT": "bt_cap"}

# EasyASC names the fixpipe's L0C->UB dual mode after the axis it splits the
# tile along and records the mode's integer value on the instruction; PyPTO Pro
# spells the same three out on ``move``. Its single mode is named for the
# subblock it lands in, which is the one EasyASC leaves to ``sub_block_id``.
ACC_TO_VEC = {0: ("SINGLE", "SingleModeVec0"),
              1: ("SPLITM", "DualModeSplitM"),
              2: ("SPLITN", "DualModeSplitN")}

# EasyASC's cross-core flags and PyPTO Pro's are the same hardware primitive.
# The name says how far the signal reaches, and that is the sync mode: the plain
# cube/vec pair talks to both vector subblocks of one core (INTRA_BLOCK), the
# ``all*`` pair crosses cores (INTER_BLOCK), and ``intracore_allvec`` is the two
# subblocks of one core talking to each other (INTER_SUBBLOCK).
CROSSCORE = {
    "cube_ready": ("set", "INTRA_BLOCK"),
    "vec_ready": ("set", "INTRA_BLOCK"),
    "wait_cube": ("wait", "INTRA_BLOCK"),
    "wait_vec": ("wait", "INTRA_BLOCK"),
    "allcube_ready": ("set", "INTER_BLOCK"),
    "allvec_ready": ("set", "INTER_BLOCK"),
    "allcube_wait": ("wait", "INTER_BLOCK"),
    "allvec_wait": ("wait", "INTER_BLOCK"),
    "intracore_allvec_ready": ("set", "INTER_SUBBLOCK"),
    "intracore_allvec_wait": ("wait", "INTER_SUBBLOCK"),
}
# An ``INTER_BLOCK`` rendezvous makes the launch grid load-bearing. Every block
# in the grid has to arrive, and blocks past the part's vector-core count are
# never resident, so an over-supplied grid does not merely idle -- it hangs.
# A kernel that only partitions on ``get_block_num()`` tolerates any grid; one
# that also crosses an ``all*`` barrier must cap at the platform's own count
# (``min(MAX_CORES, vec_cores())``). engram_gate_fusion's fused K=4 route is
# the worked example: 64 is right on the a5 box and would hang a 56-AIV runner.

PIPE_MAP = {p: p for p in ("S", "V", "M", "MTE1", "MTE2", "MTE3", "FIX")}

VF_REG_BYTES = 256


_IDENT = re.compile(r"[A-Za-z_]\w*")


def plan_materialised_scalars(instructions, aggressive=False, cross_arm=False,
                              hoist_invariant=False):
    """Scalars that have to be emitted as variables instead of folded away.

    ``Scalars`` rebuilds EasyASC's three-address scalar code into expressions
    and substitutes them at the point of use, which is right for the common
    case: a name assigned once, before every read. It is wrong the moment a
    name is assigned *inside* a loop, because the stream is walked once while
    the loop runs many times. GroupedMatmul carries ``group_start`` across its
    expert loop -- ``group_start <<= group_end`` sits at the end of the body,
    after every use -- so folding gave every expert the initial ``0`` and every
    tile after the first expert was read from the wrong row of ``x``. Valid
    source, no gap, wrong address.

    So a name is materialised when it is written more than once, or written
    anywhere inside a loop. Both over-approximate -- a name written twice in
    straight-line code does not need it -- and over-approximating only costs a
    line of generated source, while under-approximating is silent corruption.
    """
    loops, stack = [], []
    ifs, if_stack = [], []
    arms, arm_stack = [], []
    self_carried = []
    reads, writes = {}, {}
    for index, inst in enumerate(instructions):
        op = inst.opname
        if op in ("start_loop", "start_micro_loop"):
            stack.append(index)
        elif op == "end_loop":
            if stack:
                loops.append((stack.pop(), index))
        elif op == "start_if":
            if_stack.append(index)
            arm_stack.append([index, None])
        elif op == "start_else":
            if arm_stack:
                arm_stack[-1][1] = index
        elif op == "end_if":
            if if_stack:
                ifs.append((if_stack.pop(), index))
            if arm_stack:
                _open, _els = arm_stack.pop()
                if _els is not None:
                    arms.append((_open, _els, index))
        # ``x = x + 1`` as one instruction -- which is what ``+=`` on a float
        # Var lowers to -- reads and writes at the same index, so the
        # read-before-write test below cannot see it. It is a carry all the
        # same, wherever it sits.
        out_name = getattr(inst.kwargs.get("out"), "name", None)
        if out_name is not None and any(
                getattr(v, "name", None) == out_name
                for k, v in inst.kwargs.items() if k not in ("out", "val")):
            self_carried.append((out_name, index))
        target = inst.kwargs.get("out") or (
            inst.kwargs.get("val") if op == "create_var" else None)
        written = getattr(target, "name", None)
        if written is not None:
            writes.setdefault(written, []).append(index)
        for key, value in inst.kwargs.items():
            if key in ("out", "val"):
                continue
            # ``call_micro`` carries its operands as a list; a scalar whose
            # only reads are VF arguments (mla's ``scale``) must still count
            # as read, or the branch that computes it folds away and every
            # VF call gets the trace-time constant.
            for item in (value if isinstance(value, (list, tuple)) else (value,)):
                name = getattr(item, "name", None)
                if name is not None:
                    reads.setdefault(name, []).append(index)
            if getattr(value, "name", None) is None and key == "cond":
                # A condition is an ``Expr`` -- C++ source text, not operands --
                # so the names it reads are invisible to the loop above. Missing
                # them makes a scalar that is *only* read by an ``if`` look
                # unread, and the branch that computes it gets folded away.
                for word in _IDENT.findall(str(value)):
                    reads.setdefault(word, []).append(index)

    # Carried means: somewhere inside one loop a read comes *textually before*
    # a write of the same name, so on the next trip round the back edge that
    # read sees the write. Straight-line reassignment does not qualify -- the
    # stream is walked in order and the table is rebound at each write, so
    # every read already sees the right expression.
    materialised = set()
    for name, sites in writes.items():
        got = reads.get(name, ())
        for start, end in loops:
            inner = [w for w in sites if start < w < end]
            if inner and any(start < r < min(inner) for r in got):
                materialised.add(name)
                break
    # A branch that *overrides* an existing value and is read afterwards is
    # carried too, and for a sharper reason than the loop case: the write may
    # not happen at all, so folding its expression into the reads does not make
    # them stale, it makes the branch unconditional.
    #
    # "Overrides an existing value" is the whole condition, and it has to be:
    # a name whose every write is inside the branch is local to it, and
    # materialising those costs real code. GroupedMatmul computes ``valid_n``
    # inside its ownership guard, and pinning that to a variable is what stops
    # the mmad mapping proving its N-subtile loop runs once -- the matmul
    # disappears and the kernel silently computes nothing.
    for name, sites in writes.items():
        got = reads.get(name, ())
        for start, end in ifs:
            if (any(start < w < end for w in sites)
                    and any(w < start for w in sites)
                    and any(r > end for r in got)):
                materialised.add(name)
                break
    materialised.update(
        name for name, index in self_carried
        if any(start < index < end for start, end in loops)
        or any(start < index < end for start, end in ifs))
    # A ``VarList`` slot read at a *run-time* index expands to one guarded term
    # per slot (``Scalars._varlist_read``), so inlining it multiplies the whole
    # table into every expression that reads the scalar. GroupedMatmulSwigluQuant
    # reads a 64-slot list once per expert and derives eight scalars from it:
    # inlined, its two ``set_validshape`` lines alone were 6 KB each. Naming the
    # read is the same value computed once, and it is the only rule here that is
    # about size rather than about correctness.
    for inst in instructions:
        src = inst.kwargs.get("src")
        out_name = getattr(inst.kwargs.get("out"), "name", None)
        if (inst.opname == "var_assign" and out_name is not None
                and getattr(getattr(src, "parent", None), "length", None)
                and not isinstance(getattr(src, "index", None), int)):
            materialised.add(out_name)
    if cross_arm:
        # A scalar defined *before* an if/else and read in both arms is
        # inlined twice, and PyPTO Pro's own CSE then binds the shared
        # subexpression inside the first arm -- where the second arm cannot
        # see it, and bisheng reports "use of undeclared identifier" on
        # source that is otherwise valid. Naming it once before the branch is
        # what gives both readers one definition. Only names whose every write
        # precedes the branch qualify: an arm-local value is not shared, and
        # pinning one costs the mmad mapping its proof that an N-subtile loop
        # runs once -- which is why a stream with an ``mmad`` in it never asks
        # for this rule.
        for _open, _els, _end in arms:
            then_names = {n for n, rs in reads.items()
                          if any(_open < r < _els for r in rs)}
            else_names = {n for n, rs in reads.items()
                          if any(_els < r < _end for r in rs)}
            for name in then_names & else_names:
                sites = writes.get(name) or ()
                if sites and all(w < _open for w in sites):
                    materialised.add(name)
    # A loop's own induction variable is never materialised, whatever the
    # rules above concluded. PyPTO Pro binds it at the ``pl.range`` itself, and
    # a ``name = 0`` in front of the loop does not initialise that binding --
    # it creates an *earlier* SSA version, and every read in the body resolves
    # to that one. The generated CCE says so plainly: the loop header counts
    # ``moe_fb_meta_row_7_1`` while the body computes ``(0 + moe_fb_row_7_0)``,
    # so every trip round the loop addresses the first tile. MoeFinalizeRouting
    # is where it showed: its generic kernel wrote rows 0..meta_rows-1 and
    # dropped every row past them, silently, on any shape with more rows than
    # one metadata tile -- while the specialized kernels, whose loop bounds are
    # plain hoisted scalars and whose index is not materialised, were exact.
    #
    # It bites only when the loop *starts at a runtime value*. A loop from a
    # literal zero folds the declaration and the index into the same version:
    # CrossEntropyLoss's strided gather is materialised the same way and its
    # CCE reads ``xent_gather_pick_0`` in the body, which is the index. So this
    # rule removes a line there and changes nothing, and the operators already
    # scored with it are not in question.
    materialised.difference_update(
        name for name in (
            getattr(inst.kwargs.get("var"), "name", None)
            for inst in instructions
            if inst.opname in ("start_loop", "start_micro_loop"))
        if name is not None)
    if hoist_invariant:
        # A scalar the kernel computed **once, before any loop or branch** and
        # then reads from inside a loop is a hoisted scalar, and the AscendC
        # target emits it as exactly that -- ``int mrr_split_base =
        # token_count / GetBlockNum();`` sits above the sweep that reads it.
        # Folding re-emits the whole tree at every use, and bisheng does not
        # hoist it back out: ``get_block_num()`` is an intrinsic it will not
        # move, so MoeReRouting's cell sweep paid four integer divisions and
        # six intrinsic calls *per cell*, on every core, for a value that
        # cannot change. Board-measured on 950PR against the AscendC build of
        # the same kernel: 1.51x -> 1.23x on the 512-cell case, 1.33x -> 1.05x
        # on the small one, and the two large copy-bound cases at parity
        # either way.
        #
        # Staleness is impossible here, which is what separates this from the
        # ``aggressive`` rule below: a name written once outside every loop
        # and every branch holds the same value for the whole kernel, so
        # naming it and folding it are the same number.
        #
        # It is still opt-in per binding, for two reasons. A folded expression
        # is what several proofs read -- the mmad N-subtile count, the
        # single-burst pad copy -- and a name in its place hides the constant
        # they need; and a corpus of already-scored packages should not move
        # under a change none of them asked for.
        #
        # The filter is "the definition chain reaches an integer division".
        # That is the expensive scalar the author named, and it keeps the rule
        # away from the shape arithmetic those proofs fold.
        _DIVS = ("var_div", "var_mod", "CeilDiv")
        def_insts = {}
        for inst in instructions:
            _t = inst.kwargs.get("out") or (
                inst.kwargs.get("val") if inst.opname == "create_var" else None)
            _n = getattr(_t, "name", None)
            if _n is not None:
                def_insts.setdefault(_n, []).append(inst)

        def _reaches_div(name, seen=None):
            """Does anything this name is built from divide?

            ``Var(var_div(a, b), name=...)`` lowers to a declaration, the
            division into a temporary, and an assignment, so the walk has to
            look at every instruction that writes the name, not the first.
            """
            seen = set() if seen is None else seen
            if name in seen:
                return False
            seen.add(name)
            for inst in def_insts.get(name, ()):
                if inst.opname in _DIVS:
                    return True
                for key, value in inst.kwargs.items():
                    if key == "out":
                        continue
                    for item in (value if isinstance(value, (list, tuple))
                                 else (value,)):
                        _n = getattr(item, "name", None)
                        if _n is not None and _n != name and _reaches_div(_n, seen):
                            return True
            return False

        for name, sites in writes.items():
            if name in materialised:
                continue
            # Every write outside every loop and every branch, and all of them
            # before the first read a loop makes: the name then holds one value
            # for every iteration that reads it, and naming it changes nothing
            # but the instruction count.
            if any(start < w < end
                   for w in sites
                   for start, end in loops + ifs):
                continue
            looped = [r for r in reads.get(name, ())
                      if any(start < r < end for start, end in loops)]
            if not looped or max(sites) > min(looped):
                continue
            if _reaches_div(name):
                materialised.add(name)
    if aggressive:
        # DISABLED by default (callers pass aggressive=False): materialising
        # loop-inner scalars silently corrupted every axis-softmax case
        # (values frozen at a hoisted position instead of recomputed per
        # iteration; A/B on the same package went 0/3 -> 3/3 with this off)
        # and made bisheng's GVN segfault a near coin flip. It also must
        # never see a cube kernel: pinning GroupedMatmul's guard-local
        # ``valid_n`` stops the mmad mapping proving its N-subtile loop runs
        # once, and the matmul silently disappears.
        for name, sites in writes.items():
            got = reads.get(name, ())
            for start, end in loops:
                if (any(start < w < end for w in sites)
                        and sum(1 for r in got if start < r < end) >= 2):
                    materialised.add(name)
                    break
    return materialised


class Gaps(list):
    """Opcodes with no PyPTO Pro mapping yet; collected, never fatal."""



# --------------------------------------------------------------------------- scalars
def _float_survives_percent_f(value):
    """True when ``%f`` does NOT round-trip ``value`` as an fp32 literal."""
    import struct as _struct
    try:
        printed = _struct.unpack("f", _struct.pack("f", float(f"{value:f}")))[0]
        exact = _struct.unpack("f", _struct.pack("f", float(value)))[0]
    except (ValueError, OverflowError):
        return True
    return printed != exact


# A float immediate PyPTO Pro's parser cannot fold away. Its CCE backend prints
# a scalar float with ``std::to_string`` -- ``%f``, six decimals, no exponent --
# so ``1/24`` reaches bisheng as ``0.041667f`` and anything below 5e-7 as
# ``0.000000f``. Every finite fp32 value is ``m * 2**-k`` with ``m`` an integer
# below 2**24 and ``k <= 149``, and both ``m`` and ``2**k`` print exactly under
# ``%f``; dividing them back is exact in fp32 because the divisor is a power of
# two. The anchor is what makes the division *survive*: the frontend folds a
# binary op whose operands are both constants and reprints the fold with the
# same ``%f``, so one operand has to be a runtime value. ``0.0 *
# pl.get_block_idx()`` is exactly zero on every core and needs nothing from the
# kernel's own signature; bisheng may fold it straight back out, which is the
# intent -- what must not happen is the *frontend* folding it.
_FLOAT_ANCHOR = "0.0 * pl.get_block_idx()"


def float_literal(value):
    """A PyPTO Pro scalar expression that reaches CCE as exactly ``fp32(value)``.

    Returns ``None`` for a value that has no fp32 spelling at all (inf, nan),
    which stays a gap. Anything ``%f`` already round-trips is spelled the plain
    way, so a kernel with no awkward constant regenerates byte for byte.
    """
    import struct as _struct
    if not _float_survives_percent_f(value):
        return repr(value)
    try:
        bits = _struct.unpack("<I", _struct.pack("<f", float(value)))[0]
    except (ValueError, OverflowError):
        return None
    exponent = (bits >> 23) & 0xFF
    if exponent == 0xFF:                       # inf / nan have no literal form
        return None
    frac = bits & 0x7FFFFF
    if exponent == 0:                          # subnormal, and zero
        mant, shift = frac, 149
    else:
        mant, shift = frac | 0x800000, 150 - exponent
    while mant and not mant & 1 and shift > 0:
        mant, shift = mant >> 1, shift - 1
    if shift <= 0:                             # an integral value; %f is exact
        return repr(float(value))
    # 2**shift has to stay an fp32 literal, and the quotient has to stay
    # normal on the way through: shift > 127 divides twice, the first by
    # 2**126, which leaves an intermediate no smaller than 2**-103.
    head = min(shift, 126)
    expr = f"({mant}.0 / ({float(1 << head)!r} + {_FLOAT_ANCHOR}))"
    if shift > head:
        expr = f"({expr} / {float(1 << (shift - head))!r})"
    return f"-{expr}" if bits >> 31 else expr


class Scalars:
    """Rebuild EasyASC's flattened three-address scalar code into expressions."""

    BINOPS = {"var_mul": "{a} * {b}", "var_add": "{a} + {b}", "var_sub": "{a} - {b}",
              "var_div": "{a} // {b}", "var_mod": "{a} % {b}",
              "var_and": "{a} & {b}", "var_or": "{a} | {b}",
              "var_xor": "{a} ^ {b}", "var_shl": "{a} << {b}",
              "var_shr": "{a} >> {b}",
              "Min": "pl.min({a}, {b})", "Max": "pl.max({a}, {b})",
              "CeilDiv": "({a} + {b} - 1) // {b}"}
    # ``pl.get_block_idx()`` is not one number. PyPTO Pro's CCE backend emits
    # ``get_block_idx()`` in a cube section and ``get_block_idx() *
    # get_subblockdim() + get_subblockid()`` in a vector one -- deliberately,
    # to match AscendC's ``GetBlockIdx()``, which has the AIV expansion already
    # applied ([[getvecidx-mix-is-blockidx]]). ``pl.get_block_num()`` has no
    # such split and is the cube count on both sides.
    #
    # So the *cube* index has to divide the expansion back out.
    # ``pl.get_subblock_num()`` is 1 in a cube section and ``get_subblockdim()``
    # in a vector one, which makes one expression right on both sides. It has
    # to be right on both: a mix kernel guards its work with
    # ``owner == cube_idx`` in *both* sections, and if the two disagree the
    # sections take different branches, exchange different numbers of
    # cross-core flags and the kernel hangs -- measured, an AI core timeout on
    # 19 of 20 public grouped_matmul cases.
    # PyPTO Pro has no scalar ``abs``: ``pl.abs`` is a tile op. ``max(x, -x)``
    # is exact for every float and every int but INT_MIN, and is two scalar
    # instructions rather than a call.
    #
    # ``AlignNB`` is a helper AscendC gets from ``tensorutils_cce.h``
    # (``Align32B(x) { return (x + 31) / 32 * 32; }``); PyPTO Pro has no such
    # header, so the rounding is spelled out. ``//`` and C's ``/`` agree here
    # because every alignment EasyASC computes is a non-negative count.
    UNOPS = {"scalar_abs": "pl.max({a}, -({a}))", "var_inv": "~({a})"}
    UNOPS.update({f"Align{n}": f"((({{a}}) + {n - 1}) // {n} * {n})"
                  for n in (8, 16, 32, 64, 128, 256)})
    NILOPS = {"GetVecNum": "pl.get_block_num()", "GetVecIdx": "pl.get_block_idx()",
              "GetCubeNum": "pl.get_block_num()",
              "GetCubeIdx": "(pl.get_block_idx() // pl.get_subblock_num())",
              "GetSubBlockIdx": "pl.get_subblock_idx()"}

    # ``VarList`` slots arrive named ``list[3]``; a runtime index arrives named
    # ``list[<var>]`` and has to be resolved rather than emitted verbatim.
    _INDEXED = re.compile(r"^([A-Za-z_]\w*)\[(.+)\]$")

    def __init__(self, materialised=None, emit=None, gaps=None, wide_anchor=None):
        self.expr = {}
        # Where an unspellable float constant is reported. ``None`` for the
        # callers that only render expressions and have no gap list.
        self.gaps = gaps
        # name -> declared length, for the lists whose slots live in ``expr``
        self.varlists = {}
        # Names that must be real variables in the generated source, and the
        # sink that puts them there. Empty by default, so a VF body or a caller
        # that has not opted in behaves exactly as before.
        self.materialised = set(materialised or ())
        self._emit = emit
        # Names minted by ``_pin_readers``; a counter, so the same stream
        # regenerates the same source byte for byte.
        self._pins = 0
        # materialised name -> the folded entries that mention it. Kept as the
        # expressions are bound: a stream has tens of thousands of scalars and
        # rescanning them all at every assignment is quadratic.
        self._readers = {}
        # The pins themselves, so a second overwrite does not chain
        # ``_pin1 = _pin0``.
        self._pin_names = set()
        # A runtime scalar the caller guarantees is in scope, used only to keep
        # a wide constant from collapsing to an ``int`` (see ``create_var``).
        self._wide_anchor = wide_anchor

    def _bind(self, out, rhs):
        """Record ``out``'s value, emitting an assignment when it is carried."""
        name = self._name(out)
        if name in self.materialised and self._emit is not None:
            self._pin_readers(name)
            self._emit(f"{name} = {rhs}")
            self.expr[name] = name
        else:
            if self._emit is not None and self.materialised:
                for word in set(_IDENT.findall(rhs)) & self.materialised:
                    self._readers.setdefault(word, set()).add(name)
            self.expr[name] = rhs
        return True

    def _pin_readers(self, name):
        """Freeze the folded expressions that still read ``name``.

        A folded scalar is a *string*, and a materialised scalar appears in it
        by name -- so overwriting the scalar rewrites what every expression
        still waiting to be substituted means. Silently, and only for the uses
        that come after the assignment, which is the half that reads the new
        value while the source says the old one.

        NMS's greedy is a compensated ``TwoSum``: ``esum = carry + c`` then
        five expressions off ``esum`` and ``carry``, and ``carry <<= esum``
        written *after* them because that is the order the algorithm needs.
        ``carry`` is loop-carried, so it is a variable; the five are folded, so
        they were substituted after the assignment and every one of them read
        the new carry. ``esum - carry`` is then exactly zero, the error term
        the whole expansion is built from vanishes, and the exact comparison
        degrades to a plain fp32 one -- 4 keeps where the reference has 15, and
        the simulator cannot see any of it because it runs the EasyASC stream,
        not this source.

        Naming each pending reader just before the assignment is what an SSA
        destruction pass does at a phi. A pin nothing reads costs one line that
        the dead-scalar sweep then drops, which is why the names go into
        ``materialised``.
        """
        if self._emit is None:
            return
        for key in sorted(self._readers.pop(name, ())):
            value = self.expr.get(key)
            if (key == name or not isinstance(value, str) or value == key
                    or value in self._pin_names):
                continue
            pin = f"_pin{self._pins}"
            self._pins += 1
            self.materialised.add(pin)
            self._pin_names.add(pin)
            self._emit(f"{pin} = {value}")
            self.expr[key] = pin

    @staticmethod
    def _name(v):
        return getattr(v, "name", None)

    # PyPTO Pro's CCE backend prints a float immediate with ``std::to_string``
    # -- ``%f``, six decimals, no exponent -- so a scalar constant below 5e-7
    # would reach the compiler as ``0.000000f`` and anything longer rounded.
    # ``float_literal`` spells such a value as its exact fp32 mantissa over a
    # power of two, which ``%f`` does print exactly; only inf and nan have no
    # spelling at all, and those stay a gap. A compensated-arithmetic kernel
    # whose epsilon silently became zero is the failure this exists to prevent.
    def float_text(self, value):
        text = float_literal(value)
        if text is not None:
            return text
        if self.gaps is not None:
            self.gaps.append(
                f"kernel:float constant {value!r} has no PyPTO Pro scalar "
                "spelling -- its CCE printer is %f, which has no form for inf "
                "or nan. Pass it as a float kernel parameter instead.")
        return repr(value)

    def render(self, v):
        if isinstance(v, bool):
            return repr(v)
        if isinstance(v, int):
            return int_literal(v)
        if isinstance(v, float):
            return self.float_text(v)
        # EasyASC spells an immediate operand as C source -- ``muls(out, x,
        # -1.0)`` arrives here as the string ``"-1.0f"``. A str has no ``name``,
        # so without this it rendered as the *word* ``None`` and PyPTO Pro
        # rejected the kernel with "Use int, float, or bool constants".
        lit = c_literal(v)
        if lit is not None:
            return (int_literal(lit) if isinstance(lit, int)
                    else self.float_text(lit))
        name = self._name(v)
        if name in self.expr:
            return self.expr[name]
        chain = self._varlist_read(name)
        return chain if chain is not None else name

    def _varlist_read(self, name):
        """Resolve ``list[i]`` for a runtime ``i``, or return None.

        EasyASC's ``VarList`` is an indexable array of scalars. PyPTO Pro has
        no such thing at runtime: ``pl.struct_array`` is a compile-time list and
        ``ssbuf_load`` takes a literal offset, so both need the index known when
        the kernel is parsed. A constant index is already in ``expr`` under its
        exact name and never reaches here.

        For a runtime index the list is short and every slot is a known
        expression, so the read becomes a sum of guarded terms -- exactly one
        comparison is true, the rest contribute zero. Both this and an if-chain
        were checked on the 950 and both give the right answer; this one is an
        *expression*, so it composes wherever a scalar does and needs nothing
        emitted at the point of use.
        """
        m = self._INDEXED.match(name or "")
        if m is None or m.group(1) not in self.varlists:
            return None
        list_name, index = m.group(1), m.group(2)
        index = self.expr.get(index, index)
        slots = []
        for k in range(self.varlists[list_name]):
            slot = self.expr.get(f"{list_name}[{k}]")
            if slot is None:
                return None                 # a hole: let the caller see the name
            slots.append(f"{slot} * ({index} == {k})")
        return "(" + " + ".join(slots) + ")"

    # EasyASC's slice lowering emits a lot of `x - 0` / `x * 1`; folding them keeps
    # the generated scalar code (and the CSE table) from filling up with no-ops.
    IDENTITY = {("var_add", "0"): "a", ("var_sub", "0"): "a", ("var_mul", "1"): "a",
                ("var_div", "1"): "a"}
    IDENTITY_LHS = {("var_add", "0"): "b", ("var_mul", "1"): "b"}

    def handle(self, op, kw):
        if op in self.BINOPS:
            a, b = self.render(kw["a"]), self.render(kw["b"])
            if op == "var_div" and any(
                    getattr(getattr(kw.get(k), "dtype", None), "name", None)
                    == "float" for k in ("a", "b", "out")):
                # ``//`` is right for the integer case (C++ and Python agree on
                # truncation for the non-negative operands EasyASC produces
                # here) and silently wrong for floats, where it floors a real
                # quotient. The gate's mean magnitude is exactly that.
                #
                # ``out`` has to be in the test, not just the operands: a
                # *literal* numerator carries no dtype -- ``1.0 / width``
                # arrives with ``a`` a bare Python float and ``b`` an int Var
                # -- and EasyASC has already promoted the result, so the
                # output Var is the only place the float shows. Without it
                # GroupNorm's ``1.0 / group_width`` floored to zero and every
                # mean and inverse standard deviation came out 0.
                return self._bind(kw["out"], f"({a} / {b})")
            if self.IDENTITY.get((op, b)) == "a":
                return self._bind(kw["out"], a)
            if self.IDENTITY_LHS.get((op, a)) == "b":
                return self._bind(kw["out"], b)
            return self._bind(
                kw["out"], "(" + self.BINOPS[op].format(a=a, b=b) + ")")
        if op in self.UNOPS:
            return self._bind(
                kw["out"], "(" + self.UNOPS[op].format(a=self.render(kw["a"])) + ")")
        if op in self.NILOPS:
            return self._bind(kw["out"], self.NILOPS[op])
        if op == "var_assign":
            return self._bind(kw["out"], self.render(kw["src"]))
        if op == "create_var":
            # ``Var(0, name=...)`` declares a scalar with an initializer. Where
            # the name is only ever declared -- rms_norm's publish walk seeds
            # ``chunk_base`` at 0 and then rebinds it to a *new* Var per chunk
            # -- nothing else ever binds it, and ``render`` fell through to the
            # bare name: PyPTO Pro then rejected the VF with "Check if the
            # variable is defined before using it". Binding the declaration is
            # also what a loop-carried scalar needs, since its pre-loop
            # definition is what the back edge reads on the first iteration.
            # ``Var(other_var)`` emits this and then a ``var_assign``, which
            # rebinds; a declaration with no initializer is left for whoever
            # writes it first.
            init = kw.get("init_value")
            if init is None or kw.get("val") is None:
                return False
            # A Var declared wider (or unsigned) than PyPTO Pro's default int32
            # carries its type through ``pl.const``: that is the only scalar
            # dtype the target accepts, and without it a 64-bit mask starts
            # life as an int32 literal and every shift past lane 31 is lost.
            _wide = WIDE_SCALAR_DT.get(getattr(kw["val"].dtype, "name", None))
            if _wide is not None and isinstance(init, int):
                # ``pl.const(v, DT)`` casts only where the backend needs it to
                # disambiguate, and a *first* operand is not such a place: the
                # CCE it emits for ``pl.const(0, DT_UINT64)`` alone is the bare
                # literal ``0``, so ``auto acc = 0`` declares an **int** and
                # every later ``acc | word`` truncates to 32 bits -- then
                # ``acc & bit`` sign-extends it back and every bit at or above
                # 32 reads as set. NMS's bitmap greedy accumulates exactly such
                # a mask: rows 0-31 of every tile walked correctly and rows
                # 32-63 were all suppressed (board, 2026-08-16).
                #
                # A second *constant* does not pin it -- PyPTO Pro folds
                # constant pairs and the width goes with them (``max(c, c)``,
                # ``c - c`` and ``pl.min`` all come out as a bare ``0``). What
                # survives is a product with a runtime scalar, because the
                # backend casts the *second* operand of every binary op to the
                # declared dtype: ``(v + (0 * (uint64_t)block_idx))`` is a
                # ``uint64_t`` whose value is ``v``, and nothing can fold it.
                _c = f"pl.const({init}, {dt_vf(_wide)})"
                # Only a 64-bit scalar needs the anchor: the default scalar is
                # already 32 bits wide, so an unsigned 32-bit constant that
                # collapses to ``int`` keeps every bit it had.
                if (self._wide_anchor is None
                        or DT_BYTES.get(getattr(kw["val"].dtype, "name", None), 0) != 8):
                    return self._bind(kw["val"], _c)
                return self._bind(
                    kw["val"],
                    f"({_c} + pl.const(0, {dt_vf(_wide)}) * {self._wide_anchor})")
            return self._bind(kw["val"], self.render(init))
        return False


# ----------------------------------------------------------------------- conditions
# An EasyASC ``Expr`` holds C++ source, because that is what the AscendC backend
# needs. The grammar it can hold is closed: ``Var._cmp`` builds
# ``"<operand> <op> <operand>"`` where an operand is a Var *name*, a nested
# Expr, ``true``/``false``, or ``str()`` of a number -- and ``&``/``|``/``~``
# compose those with ``&&``, ``||`` and ``!``. Arithmetic between Vars becomes
# its own instruction and arrives here as a name, never as an infix operator.
#
# So the translation is small and total over that grammar. Anything outside it
# is refused rather than rendered: a condition that comes out subtly wrong is
# still valid Python and still runs, which is the worst failure available here.
# ``/`` and ``%`` are excluded on purpose -- C++ and Python disagree about both
# for negative operands.
_COND_LEGAL = re.compile(r"^[\sA-Za-z_0-9.()<>=!&|+*-]*$")
# Parentheses are legal for grouping, so a call slips past the character check;
# an identifier directly before "(" is the thing to catch.
_COND_CALL = re.compile(r"[A-Za-z_]\w*\s*\(")
_COND_WORDS = {"true": "True", "false": "False"}


_MIN_CAP = re.compile(r"^\(?pl\.min\((-?\d+),")


def _covers_range(stop, step):
    """Is one step guaranteed to reach the end of ``[0, stop)``?

    Only two shapes are recognised, both by construction rather than by
    reasoning about the values: a literal ``stop <= step``, and
    ``pl.min(<literal>, ...) <= step``, which is what EasyASC's tile clamp
    renders as. Anything else answers no, which only costs a loop that could
    have been folded.
    """
    try:
        istep = int(step)
    except (TypeError, ValueError):
        return False
    try:
        return int(stop) <= istep
    except (TypeError, ValueError):
        pass
    m = _MIN_CAP.match(stop.strip())
    return m is not None and int(m.group(1)) <= istep


_INT64_MAX = (1 << 63) - 1


class _RandomEnv(dict):
    """Every unseen identifier stands for one arbitrary positive integer."""

    def __init__(self, rng):
        super().__init__()
        self._rng = rng

    def __missing__(self, key):
        value = self._rng.randrange(3, 1 << 18)
        self[key] = value
        return value


class _PlProbe:
    """``pl`` as an evaluator sees it: min/max are real, the rest are symbols."""

    def __init__(self, env):
        self._env = env
        self.min = min
        self.max = max

    def __getattr__(self, name):
        return lambda *a: self._env[f"pl_{name}"]


def expr_equiv(a, b, trials=6, pin=None):
    """Do two rendered scalar expressions denote the same value?

    A rendered scalar is integer arithmetic over kernel parameters and loop
    variables -- ``+ - * // %`` plus ``pl.min``/``pl.max`` -- so equality can
    be *tested* by evaluating both sides under random assignments. Disagreement
    on one draw is proof of difference; agreement over several independent
    draws is what the caller acts on, and the callers all fall back on a
    slower-but-always-correct form when this says no.

    Comparing the strings instead is not enough: the idiom this exists for
    writes the stride as ``N_src - N`` and the burst as ``N``, so the sum is
    the pitch only after the subtraction cancels.
    """
    import random
    if a == b:
        return True
    for seed in range(trials):
        env = _RandomEnv(random.Random(seed * 7919 + 13))
        # ``pin`` holds names whose value this kernel *fixes* -- a launch
        # parameter a specialised kernel is only ever dispatched with one
        # value of. GQA's D128 bodies spell the head dimension as the Python
        # constant 128 while the binding names the same quantity ``dim``, so
        # ``nkv * 128`` and ``nkv * dim`` are the same pitch here and two
        # different ones under a free draw.
        env.update(pin or {})
        env["pl"] = _PlProbe(env)
        try:
            if eval(a, env) != eval(b, env):   # noqa: S307 - generated text
                return False
        except Exception:
            return False
    return True


def int_literal(v):
    """Render an int the way PyPTO Pro's parser can actually read it back.

    A negative literal reaches the parser as ``UnaryOp(USub, Constant(mag))``
    and the *magnitude* is built into an ``ir.ConstInt`` of dtype ``index``
    before the minus is applied. ``INT64_MIN``'s magnitude is one past
    ``INT64_MAX``, so the plain spelling dies in the pybind constructor with
    "incompatible constructor arguments ... Invoked with: 9223372036854775808,
    index". Spelling it as a subtraction keeps every intermediate in range.
    """
    if v < -_INT64_MAX:
        return f"({v + 1} - 1)"
    return repr(v)


def render_condition(cond, sc, gaps, where="kernel"):
    """Return the condition as a Python expression, or ``None`` if refused."""
    text = getattr(cond, "expr", None)
    if text is None:                        # a bare Var or literal, not an Expr
        return sc.render(cond)
    if not _COND_LEGAL.match(text) or _COND_CALL.search(text):
        gaps.append(f"{where}:condition {text!r} uses syntax outside the "
                    "translatable subset")
        return None

    def name(match):
        word = match.group(0)
        if word in _COND_WORDS:
            return _COND_WORDS[word]
        return sc.expr.get(word, word)

    # Names first: substitution can introduce commas and arithmetic that the
    # legality check above would have rejected.
    text = re.sub(r"[A-Za-z_]\w*", name, text)
    text = text.replace("&&", " and ").replace("||", " or ")
    # ``!`` is negation only when it is not the ``!=`` operator.
    text = re.sub(r"!(?!=)", " not ", text)
    return " ".join(text.split())


# ------------------------------------------------------------------------------- CSE
_ATOM = re.compile(r"^[A-Za-z_][A-Za-z_0-9.]*(\(\))?$|^-?\d+(\.\d+)?$")


def _balanced_subexprs(text):
    """Yield every parenthesised span that is a *value*, not a call argument list.

    A ``(`` directly preceded by an identifier character opens a call, and its
    span is an argument list — naming ``(8192, n - k)`` would produce a tuple.
    """
    stack = []
    for i, ch in enumerate(text):
        if ch == "(":
            is_call = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
            stack.append((i, is_call))
        elif ch == ")" and stack:
            start, is_call = stack.pop()
            if not is_call:
                yield text[start:i + 1]


def _indent_of(line):
    return len(line) - len(line.lstrip())


def check_names_in_scope(lines, prefix, where):
    """Every generated name must be defined before use, in an enclosing block.

    ``cse`` moves definitions around, and a name that lands in a sibling
    block is still valid Python -- the failure
    surfaces two layers down as ``use of undeclared identifier`` out of the CCE
    backend, on the runner. It costs a linear scan to refuse it here instead.
    """
    defs = {}
    for i, line in enumerate(lines):
        m = re.match(rf"^\s*({re.escape(prefix)}\d+) = ", line)
        if m and m.group(1) not in defs:
            defs[m.group(1)] = i
    word = {nm: re.compile(rf"\b{re.escape(nm)}\b") for nm in defs}
    for nm, at in defs.items():
        base = _indent_of(lines[at])
        for j, line in enumerate(lines):
            if j == at or not word[nm].search(line):
                continue
            if j < at or any(_indent_of(lines[k]) < base
                             for k in range(at, j + 1)):
                raise RuntimeError(
                    f"{where}: generated name {nm} is defined at line {at} "
                    f"and used at line {j}, outside its block")
    return lines


def check_loop_vars_in_scope(lines, where):
    """No generated line may name a loop variable from outside that loop.

    ``check_names_in_scope`` asks where a generated *name* may be read;
    this asks the other half -- whether the expression bound to it can be
    spelled where it lands. PyPTO Pro scopes a ``pl.range`` index to its own
    body and renames it per loop, so a line one block out that mentions it
    compiles to ``use of undeclared identifier`` in the CCE backend, on the
    board, with nothing wrong in the Python. GroupedMatmulSwigluQuant reached
    it through pins: a pin is emitted where the scalar it protects is
    overwritten, which was the foot of the *expert* loop, and the expressions
    it froze were built one block in, around the tile index.

    A ``for`` target is excluded on its own header line -- that is where it is
    bound, not read.
    """
    targets = {m.group(1) for m in (_LINE_FOR.match(l) for l in lines) if m}
    if not targets:
        return lines
    live, out = [], None
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        indent = _indent_of(line)
        if line.lstrip().startswith("def "):
            live = []
        while live and indent <= live[-1][1]:
            live.pop()
        m = _LINE_FOR.match(line)
        read = set(_ATOM_NAMES.findall(line)) - ({m.group(1)} if m else set())
        outside = (read & targets) - {v for v, _ in live}
        if outside:
            raise RuntimeError(
                f"{where}: line {i} names {sorted(outside)} outside the loop "
                f"that binds it: {line.strip()[:120]}")
        if m:
            live.append((m.group(1), indent))
    return lines


# Every identifier a subexpression reads, and every identifier a generated line
# binds. The generated source only ever binds through a plain assignment
# (``a = ...``, ``a, b = ...``) or a ``for`` target, so those two shapes are the
# whole vocabulary; ``==`` is excluded so a comparison is not read as a write.
_ATOM_NAMES = re.compile(r"\b[A-Za-z_]\w*\b")
_LINE_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)")
_LINE_FOR = re.compile(r"^\s*for\s+([A-Za-z_]\w*)\s+in\b")


def _assigned_names(line):
    """The identifiers ``line`` binds."""
    m = _LINE_ASSIGN.match(line)
    if m:
        return {n.strip() for n in m.group(1).split(",")}
    m = _LINE_FOR.match(line)
    return {m.group(1)} if m else set()


def cse(lines, prefix="_cse"):
    """Name repeated subexpressions, defining each just before its first use.

    EasyASC's three-address code folds back into deeply nested expressions and the
    same subtree ends up inlined a dozen times. Hoisting makes the kernel readable
    and lets the scalar unit compute each value once per iteration instead of once
    per occurrence.

    The definition is inserted immediately before the first line that uses it, at
    that line's indent, so a subexpression that mentions a loop variable lands
    *inside* the loop. A candidate is skipped unless every use lives in the same
    block as the first one (no dedent in between), which keeps the name in scope.

    Scope is not the whole test, and reading it as the whole test is how this
    silently miscompiled a gather. A name defined at the first use holds the
    value its operands had *there*; every later use has to want that same
    value. unsorted_segment_sum's accumulate loop reads one row before the loop
    and the rest inside it, and both spell the address ``pick * inner +
    column`` -- so the hoist put the *first* row's address in a name and the
    loop re-read row 0 as many times as the segment had contributors. The
    numbers were plausible and nothing in the toolchain said a word. A
    candidate whose operands are reassigned anywhere between its first and last
    use is therefore not one value, and is left inline.
    """
    counts, uses = {}, {}
    for idx, line in enumerate(lines):
        # sorted, not set order: two subexpressions of the same length would
        # otherwise be named in hash order and the module would not regenerate
        # byte for byte.
        for sub in sorted(set(_balanced_subexprs(line))):
            if len(sub) > 12 and not _ATOM.match(sub):
                counts[sub] = counts.get(sub, 0) + line.count(sub)
                uses.setdefault(sub, []).append(idx)

    shared = []
    for sub, n in counts.items():
        if n < 2:
            continue
        first, last = uses[sub][0], uses[sub][-1]
        base = _indent_of(lines[first])
        if any(_indent_of(lines[i]) < base for i in range(first, last + 1)):
            continue                        # a use escapes the defining block
        operands = set(_ATOM_NAMES.findall(sub))
        if any(operands & _assigned_names(lines[i])
               for i in range(first, last + 1)):
            continue                        # the value changes under the name
        shared.append(sub)
    shared.sort(key=lambda sub: (len(sub), sub))   # children first, then stable

    names = {sub: f"{prefix}{i}" for i, sub in enumerate(shared)}
    by_name = {nm: sub for sub, nm in names.items()}

    out, defined = [], []
    for line in lines:
        indent = " " * _indent_of(line)
        pending = [(sub, nm) for sub, nm in names.items()
                   if nm not in defined and sub in line]
        pending.sort(key=lambda p: len(p[0]))
        for sub, nm in pending:
            body = sub
            # Rewrite already-named children longest-first: naming a small child
            # first would rewrite the text a larger one still has to match.
            for other in sorted(defined, key=lambda n: -len(by_name[n])):
                body = body.replace(by_name[other], other)
            out.append(f"{indent}{nm} = {body}")
            defined.append(nm)
        for sub, nm in sorted(names.items(), key=lambda p: -len(p[0])):
            line = line.replace(sub, nm)
        out.append(line)

    # Substituting children into parents can leave a name used nowhere; drop those
    # definitions so the scalar unit does not compute values the kernel never reads.
    defs = {nm: i for i, ln in enumerate(out)
            for nm in [ln.strip().split(" = ")[0]] if nm in names.values()}
    live = {nm for nm, i in defs.items()
            if any(re.search(rf"\b{nm}\b", ln) for j, ln in enumerate(out) if j != i)}
    return [ln for i, ln in enumerate(out)
            if i not in {j for nm, j in defs.items() if nm not in live}]


# ---------------------------------------------------------------------------- micro
class AliasedRegs(dict):
    """Current SSA name per register, with EasyASC's reinterpret aliases folded.

    ``narrow.reinterpret(DT.uint16)`` does not produce a value -- it names a
    second *view* of one physical register, and EasyASC writes through either
    name. swi_glu's block family clamps with ``vmins(index_u16, index_u16,
    cap)`` and the next gather reads the clamped value back through the same
    alias. Two independent entries would drop that write and gather out of
    range, which on a 950 wedges the device rather than returning bad numbers.

    So both names share one cell, and each remembers which type it presents.
    ``current_view`` is the type the stored value actually has; a read through
    the other name re-types it.
    """

    def __init__(self):
        super().__init__()
        self.canonical = {}          # name -> the cell it shares
        self.view = {}               # name -> (pl dtype text, width in bytes)
        self.current_view = {}       # cell -> pl dtype text stored right now
        # Registers keep one Python name for their whole life, so the name can
        # no longer say whether a cell still holds the value an expansion was
        # taken from. A write bumps the cell's version instead, and the cache
        # is keyed on it.
        self.version = {}

    def cell(self, name):
        return self.canonical.get(name, name)

    def link(self, alias, source, alias_view, source_view,
             alias_bytes, source_bytes=None):
        """Fold ``alias`` into ``source``'s cell, remembering each lane width.

        The two widths agree for the common re-type (a uint16 view of an
        int16 register) and differ for a bit-pattern trick (rms_norm views an
        fp32 register as bf16 to build ``value << 16`` with one interleave).
        Recording one width for both predicated the narrow view's reads with
        the wide view's mask.
        """
        if source_bytes is None:
            source_bytes = alias_bytes
        self.canonical[alias] = source
        self.view[alias] = (alias_view, alias_bytes)
        self.view[source] = (source_view, source_bytes)

    def __setitem__(self, name, value):
        cell = self.cell(name)
        super().__setitem__(cell, value)
        self.version[cell] = self.version.get(cell, 0) + 1
        if name in self.view:
            self.current_view[cell] = self.view[name][0]

    def __getitem__(self, name):
        return super().__getitem__(self.cell(name))

    def get(self, name, default=None):
        return super().get(self.cell(name), default)

    def __contains__(self, name):
        return super().__contains__(self.cell(name))


class Names:
    """Stable Python identifiers for EasyASC registers, unique within one VF.

    EasyASC's ``Reg`` is a *named mutable cell*: ``add(acc, acc, x)`` accumulates
    into it, and a loop body that does so carries the value across the back
    edge. The first version of this transpiler renamed every write to a fresh
    ``rN``, on the assumption that PyPTO Pro's VF is strict SSA. It is not --
    ``reg = vf.add(reg, x, preg)`` is rewritten by the parser into
    ``vf.add(reg, reg, x, preg)`` against one declared ``RegTensor``, which is
    exactly the mutable cell (pypto's own ``test_layernorm_tile_group_vf.py``
    accumulates that way). Renaming therefore did not preserve the loop carry:
    every iteration read the pre-loop value and dropped its result, so a
    reduction silently summed nothing. Keeping EasyASC's name is both simpler
    and the only faithful lowering.
    """

    def __init__(self, reserved):
        self.reserved = set(reserved)
        self.map = {}

    def of(self, name):
        if name not in self.map:
            candidate = name if name.isidentifier() else "_r_" + re.sub(r"\W", "_", name)
            while candidate in self.reserved:
                candidate = "_" + candidate
            self.reserved.add(candidate)
            self.map[name] = candidate
        return self.map[name]


def plan_update_masks(mm, gaps):
    """Rewrite each ``update_mask`` counter as a function of the loop variable.

    ``MicroAPI::UpdateMask<T>(cnt)`` takes ``cnt`` by reference and consumes
    ``256/sizeof(T)`` lanes from it per call, so an EasyASC loop reads a
    counter that shrinks every iteration. PyPTO Pro's ``vf.update_mask`` copies
    its argument into a fresh local before ``plt`` post-updates it
    (``EmitVFUpdateMask``), so the decrement never survives to the next
    iteration. Translating the counter literally would hand every iteration the
    full count and mask nothing off -- valid source, no gap, wrong tail.

    The same masks come out of ``base - i * VL``, which is what pypto's own
    kernels write by hand (``pl.min(LANES, n_cols - r * LANES)`` in
    ``test_layernorm_tile_group_vf.py``). This function works out ``i`` for
    each use and refuses the shapes where that reconstruction would not hold:

      * more than one use of a counter per loop body -- the ordinal is still
        well defined, so this is allowed and folded into ``i``;
      * a counter consumed inside a loop that is not reassigned by the
        enclosing loop body, i.e. one that keeps shrinking across outer
        iterations -- there is no single ``i`` for that, so it is refused;
      * a counter with no reachable assignment, which would render as a bare
        name PyPTO Pro has never heard of.

    Returns ``{instruction index: (loop_var or None, ordinal, per_iteration)}``.
    """
    plan, assigned = {}, set()
    # frame: (loop var, uses by counter, names assigned in this body)
    frames = [[None, {}, set()]]
    for idx, inst in enumerate(mm.instructions):
        op = inst.opname
        if op == "start_micro_loop":
            frames.append([inst.kwargs["var"].name, {}, set()])
        elif op == "end_loop":
            if len(frames) == 1:
                continue
            var, uses, body_assigned = frames.pop()
            for counter, sites in uses.items():
                if counter in body_assigned:
                    # The counter is (re)built inside this very body -- the
                    # per-iteration form pypto wants, its expression already a
                    # function of the loop variable. Render it as-is.
                    for site in sites:
                        plan[site] = ("__as_is__", 0, 0)
                    continue
                if counter not in frames[-1][2] and counter not in assigned:
                    gaps.append(
                        f"micro:update_mask counter {counter} is consumed inside "
                        f"loop {var} but never reset around it, so the lanes it "
                        "has already given out cannot be recovered from the "
                        "loop variable")
                    continue
                for ordinal, site in enumerate(sites):
                    plan[site] = (var, ordinal, len(sites))
        elif op in ("var_assign", "create_var"):
            name = getattr(inst.kwargs.get("out") or inst.kwargs.get("val"), "name", None)
            if name is not None:
                frames[-1][2].add(name)
                if len(frames) == 1:
                    assigned.add(name)
        elif op == "micro_updatemask":
            counter = getattr(inst.kwargs.get("cnt"), "name", None)
            if counter is None:
                continue
            if frames[-1][0] is None:              # not inside a loop
                sites = frames[-1][1].setdefault(counter, [])
                plan[idx] = (None, len(sites), 0)
                sites.append(idx)
            else:
                frames[-1][1].setdefault(counter, []).append(idx)
    # A loop that never closed (malformed stream) leaves its uses unplanned;
    # they fall through to the gap below rather than being emitted wrongly.
    return plan


def exact_trip_counters(kern, micros):
    """Which ``(trip, base)`` parameter pairs of a ``@vf`` satisfy ``trip ==
    CeilDiv(base, d)`` at *every* call site, and with what ``d``.

    A masked EasyASC loop is always ``for i in range(groups)`` over a counter
    seeded with ``valid``, where the caller computed ``groups =
    CeilDiv(valid, GROUP)``. Inside the ``@vf`` that relation is invisible --
    both are opaque ``Var`` parameters -- so the counter rebuild has to assume
    the loop may over-run and clamp with ``pl.max(0, ...)``.

    That clamp is not free. It lowers to a scalar ``max()`` inside the
    ``__VEC_SCOPE__``, and on the 950 a scalar select in the innermost VF loop
    costs more than every vector instruction around it: removing it alone took
    AddRmsNormDynamicQuant from 919.7 us to 504.2 us at 8192x8192 fp16, against
    494.8 us for dropping ``update_mask`` altogether. The subtraction, the
    multiply and ``plt`` itself measured free.

    So the relation is recovered where it actually lives -- the call site --
    and the clamp is emitted only where the proof fails. Returns
    ``{micro name: {(trip param, base param): divisor}}``.
    """
    ceil_of, by_name = {}, {}
    for m in micros:
        by_name[m.func.__name__] = list(inspect.signature(m.func).parameters)
    for inst in kern.instructions:
        if inst.opname != "CeilDiv":
            continue
        out = inst.kwargs.get("out")
        a, b = inst.kwargs.get("a"), inst.kwargs.get("b")
        b_val = b if isinstance(b, int) else getattr(b, "value", None)
        # Keyed and matched by object identity, not by name: two ``Var``s may
        # legitimately share a name, and a false match here would license an
        # unclamped counter that really can run negative.
        if out is not None and a is not None and isinstance(b_val, int) and b_val > 0:
            ceil_of[id(out)] = (id(a), b_val)

    # A pair survives only if it holds at every call site of that micro, so a
    # second caller passing a hand-rolled group count cannot silently license
    # the unclamped form for the first.
    proved, seen = {}, {}
    for inst in kern.instructions:
        if inst.opname != "call_micro":
            continue
        params = by_name.get(inst.kwargs.get("name"))
        if not params:
            continue
        bound = dict(zip(params, inst.kwargs.get("args", ())))
        here = {}
        for trip, tv in bound.items():
            src = ceil_of.get(id(tv))
            if src is None:
                continue
            for base, bv in bound.items():
                if id(bv) == src[0]:
                    here[(trip, base)] = src[1]
        name = inst.kwargs["name"]
        if name in seen:
            seen[name] = {k: v for k, v in seen[name].items()
                          if here.get(k) == v}
        else:
            seen[name] = here
    proved.update(seen)
    return proved


def plan_dup_consts(mm):
    """Registers a micro fills once with a compile-time constant.

    PyPTO Pro's ``vf.shift_left`` / ``vf.shift_right`` take the amount either
    as a scalar or as a per-lane register, and its CCE backend spells the
    register form ``vshl(dst, src, *(vector_s32*)&(amount), ...)`` -- the cast
    is unconditional. That is only a legal call when the operands are 32-bit
    lanes: ``vshl(vector_s16&, vector_s16, vector_s16, ...)`` is what the ISA
    declares for b16, and handing it a ``vector_s32`` fails overload
    resolution outright (measured: bisheng lists every vshl/vshr overload as
    "not viable"). AscendC has no such restriction -- ``MicroAPI::ShiftRight``
    takes a same-width register -- so a b16 per-lane shift is a real hole.

    It is a hole with a floor: a shift amount that is *uniform* can take the
    scalar form, which pypto spells ``vshrs(dst, src, (int16_t)k, ...)`` and
    the ISA does declare for b16. This finds those amounts -- a register the
    micro writes exactly once, with ``dup`` of an integer literal -- so the
    lowering can substitute the immediate. Writing once is the whole test: a
    register written twice may hold either value at a given instruction, and a
    ``@vf`` body's back edge makes "the last write above" the wrong answer.

    Returns ``{register name: int literal}``.
    """
    consts, written = {}, {}
    for inst in mm.instructions:
        for key in ("dst", "dst0", "dst1", "out"):
            target = inst.kwargs.get(key)
            name = getattr(target, "name", None)
            if name is not None:
                written[name] = written.get(name, 0) + 1
        if inst.opname == "micro_vdup":
            name = getattr(inst.kwargs.get("dst"), "name", None)
            value = c_literal(inst.kwargs.get("src"))
            if name is not None and isinstance(value, int):
                consts[name] = value
    return {n: v for n, v in consts.items() if written.get(n) == 1}

def transpile_micro(mm, gaps, exact_trips=None, storage_dtype=None,
                    mask_spill=None, reg_spill=None):
    # A VF body carries scalars across a loop just as a kernel body does --
    # ResizeBilinear advances its H coordinate in three int32 accumulators,
    # ``acc += step`` at the end of each row. Folding those symbolically gave
    # every row the *initial* value: every output row interpolated from source
    # row 0, and the operator returned one row broadcast down the image. The
    # planner and the emitting sink are the same ones the kernel level uses;
    # the VF level simply never opted in.
    regs, slices, masks, lines = AliasedRegs(), {}, {}, []
    # EasyASC name -> the PyPTO Pro name of its unaligned shift register.
    unalign_regs = {}
    sc = Scalars(plan_materialised_scalars(mm.instructions, aggressive=False),
                 lambda line: emit(line))
    mask_dt, mask_pattern, zeros, prologue, alias_cache = {}, {}, {}, [], {}
    seeded = set()
    # Every mask spill in this body gets its own slot in the scratch tile.
    # Sharing one address makes the read-backs textually identical
    # (``vf.load_align(_mask_spill, 0)`` twice), and the backend is free to
    # common them up across the intervening predicate store -- which it does:
    # measured on the board 2026-08-17, NMS's eight-row bitmap block had every
    # odd row holding the *even* row's predicate, exactly half the matrix
    # wrong, with the simulator green throughout.  The first site still lands
    # at offset zero, so a body that spills once generates byte for byte what
    # it did before.
    spill_site = [0]
    float_consts, const_masks, int_consts = {}, {}, {}
    half_masks = {}

    indent, ssa = 1, 0
    # PyPTO Pro's ``EmitFullPhiIf`` declares an IfStmt return variable from
    # ``ScalarType::dtype_.ToCTypeString()``, with no idea that some registers
    # are MaskRegs -- a mask merged across a branch comes out declared
    # ``bfloat16_t``. Only ops that *create* a new SSA value are affected
    # (``vf.update_mask`` and friends go through the parser's let path);
    # everything else writes a stable mutable cell. So the branch depth is
    # tracked and those writes are moved into the cell instead.
    branch_depth = 0
    # Loop depth each open branch started at. A write *inside a loop*
    # that the branch encloses is not at a branch merge -- the loop's
    # own phi already owns the cell -- so the merge workarounds below
    # must not fire there.
    branch_loop_depth = []
    # Set per instruction: the cell an in-place sign-only alias write targets,
    # so ``rd`` renders the other operand as the cell rather than as an alias
    # expansion of the other signedness.
    inplace_cell = None
    # An EasyASC ``Reg(DT.int64, reg_num=2)``: 64 int64 elements across two
    # physical registers. PyPTO Pro has no RegTrait, so the pair is carried
    # here by the two int32 registers that hold it.
    wide_pairs = {}
    params = list(inspect.signature(mm.func).parameters)
    names = Names(params)
    um_plan = plan_update_masks(mm, gaps)
    exact_trips = exact_trips or {}
    dup_consts = plan_dup_consts(mm)
    loop_stops, counters = [], []
    # An ``update_mask`` counter is rebuilt from the *ordinal* of the iteration,
    # so a loop that does not start at zero has to say where it started.
    loop_starts, loop_steps = [], []

    def emit(s):
        lines.append("    " * indent + s)

    def fresh():
        nonlocal ssa
        ssa += 1
        return f"_t{ssa}"

    # A write that arrived through a *narrower or wider* view than the cell's
    # own: (temp holding the alias-typed result, alias name, source name,
    # source view, alias lane width). Flushed at the top of the next
    # instruction, which is before any later read and still inside whatever
    # block the write was in.
    pending_view = []

    # Planes the b64 emulation last wove into a register, keyed on the
    # register's name and the cell version that write produced. Cleared
    # wherever ``alias_cache`` is: a temp declared inside a loop body must not
    # be named from outside it.
    join_of = {}

    def flush_views():
        while pending_view:
            temp, alias, source, view, nbytes = pending_view.pop(0)
            # Back into the *cell*, not into a new SSA name. A loop body is
            # emitted once: the read at the top of it names the cell, so a
            # write parked under a fresh name is simply lost on the back
            # edge -- ArgMax's gather transpose advances its index through a
            # uint16 view of an int32 register, and every iteration
            # re-gathered element zero. Silent, and only where the alias is
            # loop-carried; it cost two hidden runs at 74/80 before the
            # failing shapes gave it away.
            regs[source] = retype(temp, view, mask_for_width(nbytes, {}),
                                  as_float=False,
                                  into=names.of(regs.cell(source)))
            # ``temp`` already holds the value in the alias's own view, so the
            # read that follows does not have to expand the cell back out.
            # Without this, a clamp written through a re-typed view costs two
            # logic ops rather than one -- swi_glu re-types its gather index
            # once per 64-lane chunk and paid for both.
            alias_cache[alias] = (regs.version.get(regs.cell(alias)), temp)

    def dest(reg):
        """The Python name a write to ``reg`` targets.

        Writes go to the *cell*, so a reinterpret alias and its source share
        one identifier -- which is what makes ``vmins(index_u16, ...)`` visible
        through the other view, the way AscendC's second reference is.

        That only holds while both views spell the same C++ type. PyPTO Pro
        declares a register once and CCE fixes its type at the first
        assignment, so a cell written once as fp32 and once as bf16 reaches
        the compiler as ``vcvt`` into a ``RegTensor<bfloat16_t>`` -- no such
        overload exists. A write through the other view therefore lands in a
        temp and is re-typed into the cell, which keeps one declared type and
        still makes the write visible through either name.

        Equal lane widths do not make the two views interchangeable, which is
        what this used to assume. depthwise_conv_2d lends its fp32 residual
        register to a uint32 channel broadcast (``resid[0].reinterpret(
        DT.uint32)``) for the length of a prologue; sharing the cell outright
        declared it ``RegTensor<uint32_t>`` at that first ``vdup`` and every
        later fp32 op on it -- vsub, vmov, vmula, vadd -- came back "no
        matching function". Even where a mismatched pair does compile the
        result is not the same instruction: signed and unsigned min at one
        width are different orderings, and a float-labelled add of an integer
        bit pattern is not an add at all.

        The write-back costs one logic op, and it is unconditional: the cell is
        left holding its own view whether or not the source name is ever read
        again. swi_glu clamps its gather index through a uint16 view and never
        touches the int16 name afterwards, so its per-chunk write-back is dead
        -- one vlogic in a 22-instruction loop. Removing it needs to know the
        source is dead, which is a liveness question this pass does not ask;
        what is cheap, and done in ``flush_views``, is to keep the alias's own
        reads on the temp so only the write-back is left.
        """
        name = reg if isinstance(reg, str) else reg.name
        source = regs.canonical.get(name)
        if source is not None and name in regs.view and source in regs.view \
                and regs.cell(name) != inplace_cell:
            alias_view, alias_bytes = regs.view[name]
            source_view, _source_bytes = regs.view[source]
            if alias_view != source_view:
                temp = fresh()
                pending_view.append(
                    (temp, name, source, source_view, alias_bytes))
                return temp
        return names.of(regs.cell(name))

    def rd(reg):
        # An alias is resolved at *use*, not where it was declared. EasyASC
        # spells a re-type as ``narrow.reinterpret(DT.uint16)`` next to the Reg
        # declarations, before anything has been written -- it names a second
        # view of one physical register, so emitting the re-type eagerly would
        # capture an undefined value. Re-typing on each read tracks whatever
        # the source holds at that point; ``cse`` folds the repeats away.
        name = reg if isinstance(reg, str) else reg.name
        # ...except when this instruction *writes* the same cell through a
        # sign-only alias. The write goes to the cell, so the read has to as
        # well or the two operands disagree on their C++ type; the caller has
        # already checked that the instruction reads no sign bit.
        if inplace_cell is not None and regs.cell(name) == inplace_cell \
                and name in regs:
            return regs.get(name)
        if name in regs.view:
            cell = regs.cell(name)
            stored = regs.get(name)
            want, nbytes = regs.view[name]
            if stored is None:
                gaps.append(f"micro:{name} is read before it is written")
                return f"UNDEF_{name}"
            if regs.current_view.get(cell) == want:
                return stored
            # Re-using an expansion is safe exactly while the cell still holds
            # the same SSA value: a write gives it a new name, so comparing
            # names *is* the invalidation test. block_half reads one alias
            # twice per chunk, and without this each read is another vlogic.
            stamp = regs.version.get(cell)
            hit = alias_cache.get(name)
            if hit is not None and hit[0] == stamp:
                return hit[1]
            out = retype(stored, want, mask_for_width(nbytes, {}), as_float=False)
            alias_cache[name] = (stamp, out)
            return out
        if isinstance(reg, str):
            return regs.get(reg, f"UNDEF_{reg}")
        if reg.name not in regs:
            # Reading a register nothing wrote produces source that parses and
            # cannot run. Silence here is the same failure the dist tables had.
            gaps.append(f"micro:{reg.name} is read before it is written")
        return regs.get(reg.name, f"UNDEF_{reg.name}")

    def use_mask(name):
        return masks[name]

    def forget_mask(name):
        """A write invalidates what the mask was declared as.

        A mask overwritten by ``compare``, ``update_mask`` or mask logic is no
        longer the ALL/ALLF it was created with, and the cast lowering must
        not treat it as substitutable.
        """
        mask_pattern.pop(name, None)

    def mask_of(kw):
        m = kw.get("mask")
        if m is not None and getattr(m, "name", None) in masks:
            return use_mask(m.name)
        return use_mask(next(iter(masks))) if masks else "preg"

    # ---- float constants that PyPTO Pro's CCE printer cannot spell ---------
    # ``CCECodegen::VisitExpr_(ConstFloatPtr)`` renders a float immediate with
    # ``std::to_string``, i.e. ``%f`` -- six decimal places, no exponent. Every
    # constant below 5e-7 therefore reaches the compiler as ``0.000000f``, and
    # anything with more than six decimals is silently rounded. ResizeBilinear
    # scales a fixed-point weight by 2^-24 and 2^-30; both became zero, both
    # interpolation weights collapsed to nearest-neighbour, and nothing in the
    # toolchain said a word. (pypto's *other* float printer,
    # ``codegen_utils.cpp::FormatFloat``, uses ``setprecision`` and is correct;
    # the VF path does not go through it.)
    #
    # An integer immediate is printed exactly, so a constant that does not
    # survive the round trip is built from its IEEE bit pattern and re-viewed
    # -- the same zero-XOR re-type used elsewhere, and exact by construction.
    _FBITS = {"pl.DT_FP32": ("pl.DT_INT32", "f"), "pl.DT_FP16": ("pl.DT_INT16", "e"),
              "pl.DT_BF16": ("pl.DT_INT16", None)}

    def _printable(value):
        """Does ``%f`` round-trip this constant through a C float literal?"""
        try:
            return struct.unpack("f", struct.pack("f", float(f"{value:f}")))[0] == \
                struct.unpack("f", struct.pack("f", value))[0]
        except (ValueError, OverflowError):
            return False

    def zeros_for(view):
        """The hoisted all-zero register of one view, declared on first use."""
        if view not in zeros:
            zeros[view] = "_zero_" + view.rsplit("_", 1)[-1].lower()
            prologue.append(f"    {zeros[view]} = vf.full(0, dtype={dt_vf(view)})")
        return zeros[view]

    def int_const_for(view, value):
        """A hoisted register whose every lane holds ``value``.

        The byte-gather lowering needs 0xFF and 1 in operand position, and a
        literal is not accepted there -- ``vf.and_`` takes registers only, and
        an immediate compiles to "C-style cast from rvalue to reference type".
        Loop-invariant, so one per (width, value) in the prologue is enough.
        """
        key = (view, value)
        if key not in int_consts:
            name = f"_k{len(int_consts)}_{view.rsplit('_', 1)[-1].lower()}"
            int_consts[key] = name
            prologue.append(f"    {name} = vf.full({value}, dtype={dt_vf(view)})")
        return int_consts[key]

    def seed_reg(cell, view):
        """Fix a register's type by writing it once, in the prologue.

        PyPTO Pro types a VF register at its first assignment and every later
        write reuses that declaration (registers are mutable, not SSA). Most
        writes carry the type with them -- ``load_align(dtype=)``,
        ``astype(dtype=)``, ``full(dtype=)`` -- but ``vf.gather`` has no
        ``dtype`` and takes the *tile's*, and the CCE backend then derives both
        the pointer cast and the instruction from the register: a b16 tile read
        as 32-bit words comes back as ``vgather2_bc`` over ``int16_t*``, which
        is a different set of bytes, silently.

        A zero write in the prologue declares the register at the type EasyASC
        says it has, which is what the tile alias meant. It costs one vdup
        outside every loop and nothing inside.
        """
        if cell in seeded:
            return
        seeded.add(cell)
        prologue.append(f"    {cell} = vf.full(0, dtype={dt_vf(view)})")

    def const_mask_for(int_view):
        """An all-lanes mask declared in the prologue, one per lane width.

        The constants are hoisted above every mask the body declares, so they
        cannot borrow one of those -- the parser reads the file in order and
        rejects the forward reference.
        """
        if int_view not in const_masks:
            name = f"_cm{len(const_masks)}"
            const_masks[int_view] = name
            prologue.append(f"    {name} = vf.create_mask("
                            f"pattern=pl.MaskPattern.ALL, "
                            f"dtype={dt_vf(int_view)})")
        return const_masks[int_view]

    def half_mask_for(view):
        """A half-lane mask declared in the prologue, one per lane width.

        ``de_interleave(v, v)`` compacts the meaningful lanes into the low half
        of the register and duplicates them above (see ``b64_split``), so a
        store of that result covers half a register's worth of elements.
        """
        if view not in half_masks:
            name = f"_hm{len(half_masks)}"
            half_masks[view] = name
            prologue.append(f"    {name} = vf.create_mask("
                            f"pattern=pl.MaskPattern.H, "
                            f"dtype={dt_vf(view)})")
        return half_masks[view]

    def const_reg(value, view, mask):
        """A register holding ``value`` exactly, hoisted, or ``None``."""
        spec = _FBITS.get(view)
        if spec is None:
            return None
        int_view, packer = spec
        if packer == "f":
            bits = struct.unpack("<i", struct.pack("<f", value))[0]
        elif packer == "e":
            bits = struct.unpack("<h", struct.pack("<e", value))[0]
        else:                                   # bf16: the top half of fp32
            bits = struct.unpack("<i", struct.pack("<f", value))[0] >> 16
            bits = bits - 0x10000 if bits >= 0x8000 else bits
        # ``bits`` is only the dedup key: two literals that land on the same
        # pattern at this width are the same register.
        key = (view, bits)
        if key not in float_consts:
            name = f"_fc{len(float_consts)}"
            float_consts[key] = name
            # Materialise the float directly rather than bitcasting an integer
            # pattern into place. ``vf.xor`` cannot do that cast: its contract
            # is ``src0``, ``src1`` and ``dst`` all one dtype (SIMD-API
            # logical_computation/xor.md), so both the mixed-type operands and
            # the re-typing ``dtype=`` were outside it -- the runtime rejects
            # the pair. ``vf.full`` scalar mode takes DT_FP32 / DT_FP16 /
            # DT_BF16 straight, with ``dtype=`` naming the target and ``preg``
            # optional, which is what ``zeros_for``/``int_const_for`` already
            # rely on.
            #
            # The value survives the trip: this emits Python, and a float
            # interpolates through ``repr`` (shortest round-trip). ``_printable``
            # guards the *C* literal path, where ``%f`` flattens 5.96e-08 to
            # 0.000000f -- that is what sent this through a bit pattern before,
            # and it does not apply here.
            prologue.append(f"    {name} = vf.full({value!r}, "
                            f"dtype={dt_vf(view)})")
        return float_consts[key]

    def retype(src, view, mask, as_float=True, into=None):
        """Re-type a register without moving a bit, and return the name.

        ``into`` writes the result to an existing register rather than a fresh
        one, which is what a write back into a cell needs.

        PyPTO Pro has no bitcast: it reinterprets at the boundaries instead
        (``load_align(dtype=)``, ``make_ptr(dtype=)``). But a bitwise op takes
        a ``dtype=`` that types its *result*, so XOR against a zero of the
        target type is a re-type that the hardware executes as one vlogic and
        that leaves every bit alone. Measured exact in both directions across
        fp32/int32/uint32 and fp16/uint16 (tmp/pypto_pro/kernels/b20).

        The zero is hoisted: it is loop-invariant, and one per width is enough.

        ``as_float`` spells the view with the float dtype of the same width.
        That is right for a *store*: PACK derives its element width from the
        register dtype (same 4/2 bytes) and nothing computes on the value. It
        is wrong for a re-view that is then computed on, because the label
        decides which instruction runs -- ``vadds`` on an fp32-labelled
        register is a floating-point add of an integer bit pattern. (Min and
        max survive the mislabel, because IEEE orders non-negative floats the
        way their bit patterns order; add does not, which is how this
        surfaced.) So the alias-read path asks for the honest view.

        Integer ``DT_*`` in VF-kwarg position used to be the reason for the
        float spelling everywhere -- the runner's older PyPTO build hands some
        of them out as bare ints its parser rejects. That is what the module's
        ``_PL_*`` fixups exist for, and ``dt_vf`` routes through them.
        """
        if as_float:
            view = {"pl.DT_UINT32": "pl.DT_FP32", "pl.DT_INT32": "pl.DT_FP32",
                    "pl.DT_UINT16": "pl.DT_BF16",
                    "pl.DT_INT16": "pl.DT_BF16"}.get(view, view)
        zeros_for(view)
        d = into or fresh()
        emit(f"{d} = vf.xor({src}, {zeros[view]}, {mask}, dtype={dt_vf(view)})")
        return d

    # ---- the 64-bit emulation ---------------------------------------------
    # See B64_EMULATED at module scope for why a b64 register is an int32 one
    # and a b64 mask is a paired b32 one.

    def b64_plain_predicate(kw):
        """Is this instruction's predicate still every lane?"""
        m = kw.get("mask")
        name = getattr(m, "name", None)
        if name is None:
            return True
        return mask_pattern.get(name) == "ALL"

    def b64_split(reg):
        """The low and high int32 word planes of an emulated b64 register.

        ``de_interleave(v, v)`` puts element i's low word in lane i of the
        first result and its high word in lane i of the second, with the upper
        32 lanes a duplicate -- so both planes are indexed by *element*, which
        is what a compare wants.

        A chain of b64 ops would otherwise weave and unweave between every
        pair, so a value this function itself joined hands its planes straight
        back. The entry is keyed on the cell's version, and a plain write bumps
        that -- so a value the emulation did not produce never hits.
        """
        name = reg if isinstance(reg, str) else reg.name
        v = rd(reg)
        hit = join_of.get(v)
        if hit is not None and hit[0] == regs.version.get(regs.cell(name)):
            return hit[1], hit[2]
        lo, hi = fresh(), fresh()
        emit(f"{lo}, {hi} = vf.de_interleave({v}, {v})")
        return lo, hi

    def b64_join(dst, lo, hi):
        """Weave two word planes back into one interleaved b64 register."""
        d = dest(dst)
        dump = fresh()
        emit(f"{d}, {dump} = vf.interleave({lo}, {hi})")
        regs[dst.name] = d
        join_of[d] = (regs.version.get(regs.cell(dst.name)), lo, hi)
        return d

    def b64_pair(element_mask, into=None):
        """Widen an element-indexed predicate into the paired b32 form.

        ``into`` names the mask register it belongs to; without it the paired
        mask is left in a temporary, which is what a write inside a branch
        needs (see the phi note on ``branch_depth``).
        """
        d = names.of(into) if into else fresh()
        dump = fresh()
        emit(f"{d}, {dump} = vf.interleave({element_mask}, {element_mask})")
        if into:
            masks[into] = d
            forget_mask(into)
        return d

    def b64_const(name, value):
        """A hoisted int32 constant the emulation needs in every VF that uses
        it: the 2**31 bias that turns a signed compare into an unsigned one,
        and the one a carry bit is materialised from."""
        if name not in seeded:
            seeded.add(name)
            prologue.append(
                f"    {name} = vf.full({value}, "
                f"{const_mask_for('pl.DT_FP32')}, "
                f"dtype={dt_vf('pl.DT_INT32')})")
        return name

    def hoisted_const(name, value, view):
        """A hoisted register holding one literal, declared once per VF."""
        if name not in seeded:
            seeded.add(name)
            prologue.append(
                f"    {name} = vf.full({value}, "
                f"{const_mask_for('pl.DT_FP32')}, dtype={dt_vf(view)})")
        return name

    def b64_order(src1, src2, mode):
        """The element-indexed predicate for a 64-bit ordering or equality.

        AscendC's b64 vcmp is three 32-bit compares over the word planes
        (``__VF_VCMP_B64`` in the bisheng header: unsigned on the low plane,
        signed on the high one, selected by "high words equal"). The low plane
        is compared unsigned, which a signed compare gives once both sides
        carry a 2**31 bias -- the same trick ArgMax's own int64 reducer uses,
        and one instruction cheaper here than re-typing both planes to uint32.

        Returns the predicate name, or ``None`` if ``mode`` has no form (the
        caller reports the gap, because what it is doing with the answer is
        what names it).
        """
        fn = MICRO_COMPARE_OPS.get(mode)
        strict = {"GE": "gt", "GT": "gt", "LT": "lt", "LE": "lt"}.get(mode)
        if fn is None or (strict is None and mode not in ("EQ", "NE")):
            return None
        m32 = const_mask_for("pl.DT_FP32")
        alo, ahi = b64_split(src1)
        blo, bhi = b64_split(src2)
        e = fresh()
        if mode in ("EQ", "NE"):
            p0, p1 = fresh(), fresh()
            emit(f"{p0} = vf.eq({alo}, {blo}, {m32})")
            emit(f"{p1} = vf.eq({ahi}, {bhi}, {m32})")
            emit(f"{e} = vf.and_({p0}, {p1}, {m32})")
            if mode == "NE":
                ne = fresh()
                emit(f"{ne} = vf.not_({e}, {m32})")
                e = ne
            return e
        sb = b64_const("_b64_sb", -2147483648)
        au, bu = fresh(), fresh()
        emit(f"{au} = vf.xor({alo}, {sb}, {m32})")
        emit(f"{bu} = vf.xor({blo}, {sb}, {m32})")
        if src1.dtype.name.startswith("uint"):
            # An unsigned 64-bit ordering biases the high plane too.
            ah, bh = fresh(), fresh()
            emit(f"{ah} = vf.xor({ahi}, {sb}, {m32})")
            emit(f"{bh} = vf.xor({bhi}, {sb}, {m32})")
            ahi, bhi = ah, bh
        h1, he, l1, t1 = fresh(), fresh(), fresh(), fresh()
        emit(f"{h1} = vf.{strict}({ahi}, {bhi}, {m32})")
        emit(f"{he} = vf.eq({ahi}, {bhi}, {m32})")
        emit(f"{l1} = vf.{fn}({au}, {bu}, {m32})")
        emit(f"{t1} = vf.and_({he}, {l1}, {m32})")
        emit(f"{e} = vf.or_({h1}, {t1}, {m32})")
        return e

    def b64_words(value):
        """Split a 64-bit immediate into two signed 32-bit words."""
        u = value & ((1 << 64) - 1)
        lo, hi = u & 0xFFFFFFFF, u >> 32
        return (lo - (1 << 32) if lo >= (1 << 31) else lo,
                hi - (1 << 32) if hi >= (1 << 31) else hi)

    def b64_i32(value):
        """A hoisted int32 register holding one 32-bit immediate."""
        v = value & 0xFFFFFFFF
        return b64_const("_b64_c%08x" % v, v - (1 << 32) if v >= (1 << 31) else v)

    def b64_f32(value):
        """A hoisted fp32 register holding ``value`` exactly.

        Built from the IEEE bit pattern rather than printed: PyPTO Pro's VF
        float printer is ``%f`` and 2**-32 reaches the compiler as 0.000000f.
        """
        return const_reg(value, "pl.DT_FP32", const_mask_for("pl.DT_FP32"))

    def b64_scalar_planes(v):
        """The word planes of a scalar operand, or ``None`` when it cannot
        be split (a 64-bit *runtime* scalar would lose its high word)."""
        m32 = const_mask_for("pl.DT_FP32")
        i32 = dt_vf("pl.DT_INT32")
        lit = c_literal(v)
        if isinstance(lit, int):
            wlo, whi = b64_words(lit)
            return b64_i32(wlo), b64_i32(whi)
        if isinstance(lit, float):
            return None
        if DT_BYTES.get(getattr(getattr(v, "dtype", None), "name", ""), 4) == 8:
            return None
        lo, hi = fresh(), fresh()
        emit(f"{lo} = vf.full({sc.render(v)}, {m32}, dtype={i32})")
        emit(f"{hi} = vf.shift_right({lo}, 31, {m32})")
        return lo, hi

    def b64_cmp_planes(alo, ahi, blo, bhi, mode, unsigned):
        """Element-indexed predicate for a 64-bit ordering, or ``None``.

        AscendC's b64 vcmp is three 32-bit compares over the word planes
        (``__VF_VCMP_B64`` in the bisheng header: unsigned on the low plane,
        signed on the high one, selected by "high words equal"). The low plane
        is compared unsigned, which a signed compare gives once both sides
        carry a 2**31 bias -- one instruction cheaper than re-typing both
        planes to uint32.
        """
        m32 = const_mask_for("pl.DT_FP32")
        fn = MICRO_COMPARE_OPS.get(mode)
        strict = {"GE": "gt", "GT": "gt", "LT": "lt", "LE": "lt"}.get(mode)
        if fn is None or (strict is None and mode not in ("EQ", "NE")):
            return None
        e = fresh()
        if mode in ("EQ", "NE"):
            p0, p1 = fresh(), fresh()
            emit(f"{p0} = vf.eq({alo}, {blo}, {m32})")
            emit(f"{p1} = vf.eq({ahi}, {bhi}, {m32})")
            emit(f"{e} = vf.and_({p0}, {p1}, {m32})")
            if mode == "NE":
                ne = fresh()
                emit(f"{ne} = vf.not_({e}, {m32})")
                e = ne
            return e
        sb = b64_const("_b64_sb", -2147483648)
        au, bu = fresh(), fresh()
        emit(f"{au} = vf.xor({alo}, {sb}, {m32})")
        emit(f"{bu} = vf.xor({blo}, {sb}, {m32})")
        if unsigned:
            # An unsigned 64-bit ordering biases the high plane too.
            ah, bh = fresh(), fresh()
            emit(f"{ah} = vf.xor({ahi}, {sb}, {m32})")
            emit(f"{bh} = vf.xor({bhi}, {sb}, {m32})")
            ahi, bhi = ah, bh
        h1, he, l1, t1 = fresh(), fresh(), fresh(), fresh()
        emit(f"{h1} = vf.{strict}({ahi}, {bhi}, {m32})")
        emit(f"{he} = vf.eq({ahi}, {bhi}, {m32})")
        emit(f"{l1} = vf.{fn}({au}, {bu}, {m32})")
        emit(f"{t1} = vf.and_({he}, {l1}, {m32})")
        emit(f"{e} = vf.or_({h1}, {t1}, {m32})")
        return e

    def b64_carry(a, b, subtract):
        """The 0/1 carry-out of ``a + b`` or borrow-out of ``a - b``.

        CCE has ``vaddc``/``vsubc`` for exactly this, but their carry operand
        is a ``vector_bool`` and PyPTO Pro declares both destinations of a
        two-result vf op as RegTensor, so the intrinsic is unreachable from
        PyPTO Pro source (measured: "no known conversion from
        RegTensor<int32_t> to vector_bool&"). Materialising it through an
        unsigned compare costs three instructions and is exact.
        """
        m32 = const_mask_for("pl.DT_FP32")
        sb = b64_const("_b64_sb", -2147483648)
        au, bu, cm, cr = fresh(), fresh(), fresh(), fresh()
        emit(f"{au} = vf.xor({a}, {sb}, {m32})")
        emit(f"{bu} = vf.xor({b}, {sb}, {m32})")
        emit(f"{cm} = vf.lt({au}, {bu}, {m32})")
        emit(f"{cr} = vf.select({b64_const('_b64_one', 1)}, "
             f"{zeros_for('pl.DT_INT32')}, {cm})")
        return cr

    def b64_addsub_planes(alo, ahi, blo, bhi, subtract):
        """``a +- b`` over the word planes, carry propagated by hand."""
        m32 = const_mask_for("pl.DT_FP32")
        fn = "sub" if subtract else "add"
        rlo, h0, rhi = fresh(), fresh(), fresh()
        emit(f"{rlo} = vf.{fn}({alo}, {blo}, {m32})")
        # Subtracting borrows when the low words compare unsigned-less; adding
        # carries when the sum falls below the addend.
        cr = b64_carry(alo, blo, True) if subtract else b64_carry(rlo, alo, False)
        emit(f"{h0} = vf.{fn}({ahi}, {bhi}, {m32})")
        emit(f"{rhi} = vf.{fn}({h0}, {cr}, {m32})")
        return rlo, rhi

    def b64_mul_planes(alo, ahi, blo, bhi):
        """The low 64 bits of a 64x64 product.

        ``vf.mull`` is the 32x32 -> 64 long multiply, and it is *signed*
        (measured, b40: an unsigned reference misses 14 of 32 mixed-sign
        pairs). The unsigned high word it should have produced is
        ``smulhi + (a >> 31 & b) + (b >> 31 & a)``; the two cross terms then
        only need their low halves, which an ordinary 32-bit multiply gives.
        """
        m32 = const_mask_for("pl.DT_FP32")
        plo, phi = fresh(), fresh()
        emit(f"{plo}, {phi} = vf.mull({alo}, {blo}, {m32})")
        ma, mb, ca, cb, u0, u1 = (fresh(), fresh(), fresh(), fresh(),
                                  fresh(), fresh())
        emit(f"{ma} = vf.shift_right({alo}, 31, {m32})")
        emit(f"{mb} = vf.shift_right({blo}, 31, {m32})")
        emit(f"{ca} = vf.and_({ma}, {blo}, {m32})")
        emit(f"{cb} = vf.and_({mb}, {alo}, {m32})")
        emit(f"{u0} = vf.add({phi}, {ca}, {m32})")
        emit(f"{u1} = vf.add({u0}, {cb}, {m32})")
        x1, x2, xs, rhi = fresh(), fresh(), fresh(), fresh()
        emit(f"{x1} = vf.mul({alo}, {bhi}, {m32})")
        emit(f"{x2} = vf.mul({ahi}, {blo}, {m32})")
        emit(f"{xs} = vf.add({x1}, {x2}, {m32})")
        emit(f"{rhi} = vf.add({u1}, {xs}, {m32})")
        return plo, rhi

    def b64_shift_planes(alo, ahi, k, left, arithmetic=True):
        """A uniform 64-bit shift by a compile-time amount."""
        m32 = const_mask_for("pl.DT_FP32")
        k = int(k)
        if k <= 0:
            return alo, ahi
        if k >= 64:
            z = zeros_for("pl.DT_INT32")
            if left or not arithmetic:
                return z, z
            sgn = fresh()
            emit(f"{sgn} = vf.shift_right({ahi}, 31, {m32})")
            return sgn, sgn
        if left:
            if k >= 32:
                shi = fresh()
                emit(f"{shi} = vf.shift_left({alo}, {k - 32}, {m32})")
                return zeros_for("pl.DT_INT32"), shi
            t0, t1, t2, shi, slo = (fresh(), fresh(), fresh(), fresh(), fresh())
            # A right shift on an int32 register is arithmetic, so the bits
            # carried up out of the low word are masked to the k that fit.
            emit(f"{t0} = vf.shift_right({alo}, {32 - k}, {m32})")
            emit(f"{t1} = vf.and_({t0}, {b64_i32((1 << k) - 1)}, {m32})")
            emit(f"{t2} = vf.shift_left({ahi}, {k}, {m32})")
            emit(f"{shi} = vf.or_({t1}, {t2}, {m32})")
            emit(f"{slo} = vf.shift_left({alo}, {k}, {m32})")
            return slo, shi
        if k >= 32:
            slo, shi = fresh(), fresh()
            emit(f"{slo} = vf.shift_right({ahi}, {min(k - 32, 31)}, {m32})")
            if arithmetic:
                emit(f"{shi} = vf.shift_right({ahi}, 31, {m32})")
                return slo, shi
            return slo, zeros_for("pl.DT_INT32")
        t0, t1, t2, slo, shi = (fresh(), fresh(), fresh(), fresh(), fresh())
        emit(f"{t0} = vf.shift_right({alo}, {k}, {m32})")
        emit(f"{t1} = vf.and_({t0}, {b64_i32((1 << (32 - k)) - 1)}, {m32})")
        emit(f"{t2} = vf.shift_left({ahi}, {32 - k}, {m32})")
        emit(f"{slo} = vf.or_({t1}, {t2}, {m32})")
        emit(f"{shi} = vf.shift_right({ahi}, {k}, {m32})")
        return slo, shi

    def b64_reduce_planes(alo, ahi, kind, unsigned):
        """Whole-register max/min of a 64-bit value, result in element 0.

        The high plane reduces first; the low one then reduces only over the
        elements that tied on it, with the rest pushed to the neutral end of
        the *unsigned* order. Like the b32 reduces it is defined in lane 0
        alone, which is all the ``.single_value()`` store that follows one
        ever reads.
        """
        m32 = const_mask_for("pl.DT_FP32")
        sb = b64_const("_b64_sb", -2147483648)
        fn = "reduce_max" if kind == "max" else "reduce_min"
        neutral = sb if kind == "max" else b64_const("_b64_smax", 2147483647)
        hplane = ahi
        if unsigned:
            hu = fresh()
            emit(f"{hu} = vf.xor({ahi}, {sb}, {m32})")
            hplane = hu
        mh0, mh, eqm, lou, lok, ml0, mlo = (fresh(), fresh(), fresh(), fresh(),
                                            fresh(), fresh(), fresh())
        emit(f"{mh0} = vf.{fn}({hplane}, {m32})")
        emit(f"{mh} = vf.full({mh0}, {m32})")
        emit(f"{eqm} = vf.eq({hplane}, {mh}, {m32})")
        emit(f"{lou} = vf.xor({alo}, {sb}, {m32})")
        emit(f"{lok} = vf.select({lou}, {neutral}, {eqm})")
        emit(f"{ml0} = vf.{fn}({lok}, {m32})")
        emit(f"{mlo} = vf.xor({ml0}, {sb}, {m32})")
        if unsigned:
            rh = fresh()
            emit(f"{rh} = vf.xor({mh0}, {sb}, {m32})")
            return mlo, rh
        return mlo, mh0

    def b64_to_f32(alo, ahi, into=None):
        """``(float)value`` from the word planes, in element-indexed lanes.

        The unsigned correction for the low word rides on the *high* one:
        adding 2**32 to a float already at 2**32 rounds, and for ``value ==
        -1`` that rounding cancelled the whole value (measured, b40).
        """
        m32 = const_mask_for("pl.DT_FP32")
        c2p32 = b64_f32(2.0 ** 32)
        negm, fhi, fhi1, fhic, flo, fs, f = (fresh(), fresh(), fresh(), fresh(),
                                             fresh(), fresh(), fresh())
        emit(f"{negm} = vf.lt({alo}, {zeros_for('pl.DT_INT32')}, {m32})")
        emit(f"{fhi} = vf.astype({ahi}, {m32}, dtype={dt_vf('pl.DT_FP32')})")
        emit(f"{fhi1} = vf.adds({fhi}, 1.0, {m32})")
        emit(f"{fhic} = vf.select({fhi1}, {fhi}, {negm})")
        emit(f"{flo} = vf.astype({alo}, {m32}, dtype={dt_vf('pl.DT_FP32')})")
        emit(f"{fs} = vf.mul({fhic}, {c2p32}, {m32})")
        f = into or f
        emit(f"{f} = vf.add({fs}, {flo}, {m32})")
        return f

    def b64_from_f32(src, rm):
        """Round a float to a 64-bit integer, as two word planes.

        The high word is taken to *nearest* rather than floored, which keeps
        the residue inside a signed 32-bit lane: a floored residue reaches
        2**32 and would need a second split to convert.
        """
        m32 = const_mask_for("pl.DT_FP32")
        c2p32, c2m32 = b64_f32(2.0 ** 32), b64_f32(2.0 ** -32)
        i32, f32 = dt_vf("pl.DT_INT32"), dt_vf("pl.DT_FP32")
        near = "round_mode=pl.VFRoundMode.CAST_ROUND"
        fh, ghi0, fghi, fsub, rem = (fresh(), fresh(), fresh(), fresh(), fresh())
        emit(f"{fh} = vf.mul({src}, {c2m32}, {m32})")
        emit(f"{ghi0} = vf.astype({fh}, {m32}, dtype={i32}, {near})")
        emit(f"{fghi} = vf.astype({ghi0}, {m32}, dtype={f32})")
        emit(f"{fsub} = vf.mul({fghi}, {c2p32}, {m32})")
        emit(f"{rem} = vf.sub({src}, {fsub}, {m32})")
        slo, negs, bor, ghi = fresh(), fresh(), fresh(), fresh()
        emit(f"{slo} = vf.astype({rem}, {m32}, dtype={i32}, round_mode={rm})")
        emit(f"{negs} = vf.lt({slo}, {zeros_for('pl.DT_INT32')}, {m32})")
        emit(f"{bor} = vf.select({b64_const('_b64_one', 1)}, "
             f"{zeros_for('pl.DT_INT32')}, {negs})")
        emit(f"{ghi} = vf.sub({ghi0}, {bor}, {m32})")
        return slo, ghi

    def mask_for_width(nbytes, kw):
        """The mask register whose lanes are ``nbytes`` wide.

        EasyASC keys a cast's mask to the *destination* type; PyPTO Pro's
        ``vf.astype`` predicates on the *source* lanes. Carrying EasyASC's
        choice over unchanged compiles and runs, and returns garbage: a narrow
        kernel ends up predicating a 32-lane fp32 conversion with a 64-lane
        b16 mask. Fall back to EasyASC's mask when no width matches, which is
        the uniform-dtype case where the distinction does not arise.

        Only a mask still in its declared ALL state is substitutable: a
        written one (compare/update_mask) is a live lane selection, and
        grabbing it because the width happens to match silently drops the
        caller's predicate (the pad kernel's stores briefly ran under a
        counted keep mask this way).
        """
        for name in masks:
            dt = mask_dt.get(name)
            if (dt is not None and DT_BYTES.get(dt) == nbytes
                    and mask_pattern.get(name) == "ALL"):
                return use_mask(name)
        return mask_of(kw)

    for index, inst in enumerate(mm.instructions):
        op, kw = inst.opname, inst.kwargs
        flush_views()
        if sc.handle(op, kw):
            continue

        # A write through a sign-only view of the same integer width runs on
        # the cell as declared: the instruction computes the same bits either
        # way, and staying in place is what keeps ArgMax's transpose counter at
        # one instruction per row rather than an add plus a write-back vlogic.
        inplace_cell = None
        _wname = getattr(kw.get("dst"), "name", None)
        _wcell = regs.canonical.get(_wname) if _wname else None
        if _wcell is not None and _wname in regs.view and _wcell in regs.view \
                and op in SIGN_AGNOSTIC \
                and frozenset((regs.view[_wname][0],
                               regs.view[_wcell][0])) in SIGN_ONLY_PAIRS:
            inplace_cell = _wcell

        b64 = op not in B64_MOVE_ONLY and any(
            DT_BYTES.get(getattr(getattr(v, "dtype", None), "name", ""), 0) == 8
            for k, v in kw.items()
            if k != "mask" and hasattr(v, "reg_num"))
        if b64 and op not in B64_TRANSPARENT and op not in B64_EMULATED:
            gaps.append(f"micro:{op} on a 64-bit register -- {B64_REFUSED}")
            continue
        if b64 and op in B64_EMULATED and op != "micro_cast" and any(
                getattr(v, "reg_num", 1) != 1
                for k, v in kw.items() if hasattr(v, "reg_num")):
            # The emulation writes one 256-byte register, i.e. 32 elements. A
            # ``RegTraitNumTwo`` operand is 64, and joining half of it would
            # leave the other half undefined with nothing to say so.
            gaps.append(f"micro:{op} on a RegTraitNumTwo 64-bit register -- "
                        "the plane emulation covers one register's 32 "
                        "elements, not a two-register pair")
            continue
        if b64 and op in B64_EMULATED and not b64_plain_predicate(kw):
            # Every emulated form below computes on the *planes*, where a lane
            # is one element rather than one word, so a partial predicate would
            # have to be packed back down first. Nothing in the corpus needs
            # that, and guessing at it silently would write the wrong lanes.
            gaps.append(f"micro:{op} on a 64-bit register under a predicate "
                        "that is not all-lanes")
            continue

        if op == "create_maskreg":
            reg = kw["reg"]
            d = names.of(reg.name)
            masks[reg.name] = d
            forget_mask(reg.name)
            mask_dt[reg.name] = reg.dtype.name
            # ``init_mode`` is the pattern, and it is not always ALL:
            # ``MaskType.NONE`` is spelled ``ALLF`` and clears every lane.
            # Both front ends name the AscendC enum member, so the name
            # transfers; anything outside the set is refused rather than
            # quietly widened to ALL.
            pattern = getattr(reg.init_mode, "name", "ALL")
            if pattern not in MASK_PATTERNS:
                gaps.append(f"micro:create_maskreg pattern={pattern}")
                pattern = "ALL"
            mask_pattern[reg.name] = pattern
            # A b64 predicate is the paired b32 one (see B64_EMULATED), so it
            # is declared at the width the ops that read it actually run at.
            # ALL and ALLF are the same 256 bits under either spelling; a
            # counted pattern is not, and none of them reaches here.
            _mdt = DT_MAP[reg.dtype.name]
            if DT_BYTES.get(reg.dtype.name) == 8:
                _mdt = "pl.DT_FP32"
            emit(f"{d} = vf.create_mask(pattern=pl.MaskPattern.{pattern}, "
                 f"dtype={dt_vf(_mdt)})")

        elif op in ("create_reg", "create_var", "create_reglist"):
            # No declaration to emit. A ``RegList`` element arrives as a Reg
            # proxy named ``list[3]`` with a compile-time index, so it is a
            # register like any other once ``Names`` has made the name a legal
            # identifier -- the list itself is not a runtime object.
            pass

        elif op == "start_micro_loop":
            alias_cache.clear()
            join_of.clear()             # the name would be out of scope
            sc.expr.pop(kw["var"].name, None)
            # Counter expressions are snapshotted here: an update_mask inside
            # the loop reconstructs its count from the value the counter had on
            # entry, which is the only place the loop variable is still zero.
            counters.append(dict(sc.expr))
            loop_stops.append(sc.render(kw["stop"]))
            loop_starts.append(sc.render(kw["start"]))
            loop_steps.append(sc.render(kw["step"]))
            emit(f"for {kw['var'].name} in pl.range({sc.render(kw['start'])}, "
                 f"{sc.render(kw['stop'])}, {sc.render(kw['step'])}):")
            indent += 1

        elif op == "end_loop":
            alias_cache.clear()
            join_of.clear()
            if counters:
                counters.pop()
            if loop_stops:
                loop_stops.pop()
            if loop_starts:
                loop_starts.pop()
            if loop_steps:
                loop_steps.pop()
            indent -= 1

        elif op in ("start_if", "start_elif", "start_else", "end_if"):
            # A scalar branch inside the VF body. PyPTO Pro parses a real
            # Python if/elif/else wherever it parses statements -- the VF body
            # is walked by the same ``parse_statement`` the kernel body is,
            # inside a ``SectionKind.VF`` section -- and the C++ ConvertToSSA
            # pass merges the register cells the branches write. That is the
            # same shape AscendC produces: EasyASC's ``If`` inside a ``@vf()``
            # becomes a plain C ``if`` inside ``__VEC_SCOPE__``.
            #
            # Registers are stable cells here (see ``Names``), so a branch that
            # updates one writes the same identifier the code after the branch
            # reads, and the phi is pypto's to insert. A register whose FIRST
            # write is inside a branch would have no value on the other path;
            # ArgMax's tail branches all update accumulators seeded outside,
            # which is the shape this supports.
            #
            # Worth the branch: MoeFinalizeRouting hoists its bias handling to
            # once per group rather than once per route, because the runtime
            # branch *inside* the route loop measured 12-47% slower than the
            # select fold it replaces.
            # One piece of bookkeeping does not survive the boundary on its
            # own: an alias write still queued in ``pending_view`` would be
            # emitted into whichever block the walker is in when something
            # else forces the flush, not the one whose registers it reads.
            # Flush before the indent moves, so it lands where it belongs.
            flush_views()
            alias_cache.clear()             # a cell may hold either version
            join_of.clear()                 # so may a b64 join's cached planes
            if op == "start_if":
                branch_depth += 1
                branch_loop_depth.append(len(loop_stops))
            else:
                indent -= 1
            if op == "end_if":
                branch_depth -= 1
                if branch_loop_depth:
                    branch_loop_depth.pop()
            if op in ("start_if", "start_elif"):
                cond = render_condition(kw["cond"], sc, gaps, where="micro")
                emit(f"{'if' if op == 'start_if' else 'elif'} "
                     f"{cond if cond is not None else 'REFUSED_CONDITION'}:")
            elif op == "start_else":
                emit("else:")
            if op != "end_if":
                indent += 1

        elif op == "micro_slice_tensor":
            # A UB tile is one flat run to ``load_align`` / ``store_align``, so
            # a 2-D slice has to be flattened against the tile's row width.
            # Only the column offset used to survive here, which made every row
            # of a multi-row loop read and write row 0 -- invisible until now
            # because every operator ported before this one worked on [1, W]
            # tiles, where the row offset is always zero.
            src = kw["src"]
            base, prev = slices.get(src.name, (src.name, "0"))
            width = (list(getattr(src, "shape", None) or [0, 0]))[-1]
            row, col = (sc.render(o) for o in kw["offset"][:2])
            if row != "0" and not width:
                gaps.append("micro:slice of a tile whose row width is not "
                            "known at trace time")
            parts = [p for p in (
                prev if prev != "0" else None,
                f"({row}) * {width}" if row != "0" and width else None,
                col if col != "0" else None) if p]
            slices[kw["out"].name] = (base, " + ".join(parts) if parts else "0")

        elif op == "create_unalignreg":
            # PyPTO Pro allocates the shift register through a call rather than
            # a declaration, and keeps one name per side.
            reg = kw["reg"]
            d = names.of(reg.name)
            unalign_regs[reg.name] = d
            factory = ("vf.load_unalign_init()" if reg.role == "load"
                       else "vf.unalign_reg_for_store()")
            emit(f"{d} = {factory}")

        elif op == "micro_ub_cursor":
            # A cursor is an address, not a value: it needs no statement of its
            # own here. Recording the source's (base, offset) under the cursor's
            # name makes every later use render the SAME pointer expression,
            # which is what makes PyPTO Pro fold the chain onto one C++ pointer
            # variable -- and that variable is where POST_UPDATE writes the
            # advanced address back. Rendering it two different ways would give
            # the chain two pointers and break the walk.
            src = kw["src"]
            slices[kw["out"].name] = slices.get(src.name, (src.name, "0"))

        elif op in ("micro_ub2reg_unalign_pre", "micro_ub2reg_unalign",
                    "micro_reg2ub_unalign", "micro_reg2ub_unalign_post"):
            ureg = unalign_regs.get(kw["ureg"].name)
            if ureg is None:
                gaps.append(f"micro:{op} on an unaligned register that was "
                            "never created")
                continue
            key = "src" if op.startswith("micro_ub2reg") else "dst"
            base, off = slices.get(kw[key].name, (kw[key].name, "0"))
            ptr = base if off == "0" else f"{base} + {off}"
            if op == "micro_ub2reg_unalign_pre":
                emit(f"vf.load_unalign_pre({ureg}, {ptr})")
            elif op == "micro_ub2reg_unalign":
                d = dest(kw["dst"])
                stride = ("" if "stride" not in kw
                          else f", {sc.render(kw['stride'])}")
                emit(f"{d} = vf.load_unalign({ureg}, {ptr}{stride})")
                regs[kw["dst"].name] = d
            elif op == "micro_reg2ub_unalign":
                emit(f"vf.store_unalign({ptr}, {rd(kw['src'])}, {ureg}, "
                     f"{sc.render(kw['count'])}, post_update=True)")
            else:
                emit(f"vf.store_unalign_post({ptr}, {ureg}, "
                     f"{sc.render(kw['stride'])}, post_update=True)")

        elif op == "micro_ub2regcont":
            # An operand that was never sliced is the tile itself at offset 0 --
            # ``ub_to_reg_normal(reg, gidx_ub)`` on a bare VF parameter, which
            # transpose's index builders do. Indexing ``slices`` directly
            # raised KeyError there; every other datamove site already took
            # this default.
            base, off = slices.get(kw["src"].name, (kw["src"].name, "0"))
            dist = LOAD_DIST.get(kw.get("mode"), "MISSING")
            if dist == "MISSING":
                gaps.append(f"micro:ub2regcont mode={kw.get('mode')}")
                dist = None
            d = dest(kw["dst"])
            extra = f", dist={dist}" if dist else ""
            # State the register's type rather than letting PyPTO Pro infer
            # it from the tile. ``reinterpret(tab, DT.uint32)`` re-views a UB
            # tensor and the *tile* keeps the dtype it was declared with, so
            # inference brings the register back under the wrong label -- and
            # the label is what picks the instruction: an int32-labelled
            # register reached ``vadds`` against an operand the alias path had
            # re-viewed, and nothing in the ISA matches that pair. EasyASC
            # always knows this type; saying it costs nothing where the two
            # already agree. Only the plain load: a ``dist`` variant reads a
            # different element width than the register it fills.
            want = kw["dst"].dtype.name
            b64 = DT_BYTES.get(want) == 8
            if b64:
                # A b64 register cannot be moved by PyPTO Pro as a b64
                # register: ``DtypeToPtrType(INT64)`` casts the *pointer* to
                # ``int32_t*`` and leaves the register ``RegTensor<int64_t>``,
                # which no ``vlds`` overload accepts. AscendC's own b64
                # DataCopy casts both sides, so move the bits as int32 -- a
                # 64-lane int32 register is the same 256 bytes.
                want = "int"
            if dist is None and want in DT_MAP:
                extra += f", dtype={dt_vf(DT_MAP[want])}"
            if b64 and off != "0":
                # ...but then the two offset forms stop agreeing. PyPTO Pro
                # renders ``load_align(tile, off)`` as
                # ``vlds(dst, (__ubuf__ int32_t *)ptr, off, NORM)``, and vlds
                # scales ``off`` by the *pointer's* element -- 4 bytes, not the
                # tile's 8. ``tile + off`` is the other way round: the pointer
                # is declared at the tile's own C type and the cast is applied
                # after the arithmetic, so the step is 8 bytes (which is what
                # b34 measured, on the store). Reading a b64 tile at a non-zero
                # offset through the first form lands at half the intended
                # byte offset -- silently, and only where the offset is not
                # zero, which no public ArgMax case reaches. So fold it into
                # the pointer and let both directions use the tile's units.
                emit(f"{d} = vf.load_align({base} + {off}{extra})")
            else:
                emit(f"{d} = vf.load_align({base}, {off}{extra})")
            regs[kw["dst"].name] = d

        elif op == "micro_reg2ubcont" and kw["src"].name in wide_pairs:
            # The other half of the RegTraitNumTwo widen above. AscendC stores
            # the pair as two b32 runs one register apart
            # (``DataCopyImpl``: ``Interleave`` then two ``vsts``, the second
            # at ``VECTOR_REG_WIDTH / sizeof(uint32_t)``), which is 32 int64
            # elements on from the first.
            base, off = slices.get(kw["dst"].name, (kw["dst"].name, "0"))
            lo, hi = wide_pairs[kw["src"].name]
            pat = mask_pattern.get(getattr(kw.get("mask"), "name", None), "ALL")
            if pat != "ALL":
                gaps.append("micro:reg_num=2 store under a partial predicate")
                continue
            m32 = const_mask_for("pl.DT_FP32")
            emit(f"vf.store_align({base} + {off}, {lo}, {m32})")
            emit(f"vf.store_align({base} + {off} + 32, {hi}, {m32})")

        elif op == "micro_reg2ubcont" and DT_BYTES.get(
                kw["src"].dtype.name) == 8:
            # Same one-sided b64 bug as the load: move the bits as int32.
            base, off = slices.get(kw["dst"].name, (kw["dst"].name, "0"))
            if STORE_DIST.get(kw.get("mode"), "MISSING") not in (None, "MISSING"):
                gaps.append(f"micro:reg2ubcont on a 64-bit register with "
                            f"dist {kw.get('mode')}")
                continue
            emit(f"vf.store_align({base} + {off}, {rd(kw['src'])}, "
                 f"{const_mask_for('pl.DT_FP32')})")

        elif op == "micro_reg2ubcont":
            base, off = slices.get(kw["dst"].name, (kw["dst"].name, "0"))
            mode = kw.get("mode")
            dist = STORE_DIST.get(mode, "MISSING")
            if dist == "MISSING":
                gaps.append(f"micro:reg2ubcont mode={mode}")
                dist = None
            src = rd(kw["src"])
            mask = mask_of(kw)
            # EasyASC's DIST_PACK_Bn names the *source container* width -- a
            # downsample store of fp16 is DIST_PACK_B32, "take the low half of
            # each 32-bit word and compact". PyPTO Pro has one StoreDist.PACK
            # and derives the width from the register's dtype instead, so an
            # fp16-typed register packs at PK_B16 and shreds the result. The
            # bits are already where they belong (the narrowing cast put them
            # in the low halves); only the store's idea of the element width is
            # wrong, so re-type the register without moving anything.
            want = PACK_CONTAINER_BYTES.get(mode)
            src_bytes = DT_BYTES.get(kw["src"].dtype.name)
            if want and src_bytes and src_bytes < want:
                # A source already narrowed below the PACK container width: the
                # narrowing cast left the values in the even (low) lanes, and
                # PyPTO Pro has no width-changing re-type -- ``vf.xor`` requires
                # same-type operands, so the same-width bitcast cannot widen it.
                # Extract the even lanes with de_interleave and store them at
                # the narrow width instead (the fa/test_flex_attention cast+store
                # idiom, which the PACK store reproduces exactly).
                #
                # The PACK store this stands in for writes half a register and
                # the destination advances by that much, so the stand-in must
                # too: under an all-lanes mask it writes a whole register, the
                # de_interleave duplicate lands on the next store's elements,
                # and consecutive stores overlap -- which byte survives then
                # depends on completion order rather than program order. It
                # cost an MLA kernel columns 128-255 and 384-511 of every row.
                if mask_pattern.get(getattr(kw.get("mask"), "name", None),
                                    "ALL") != "ALL":
                    gaps.append(
                        "micro:reg2ubcont under a partial predicate needs a "
                        f"{want * 8}-bit PACK, and de_interleave's mask "
                        "replaces the predicate -- use select into an "
                        "unpredicated store")
                mask = half_mask_for(DT_MAP[kw['src'].dtype.name])
                lo, _hi = fresh(), fresh()
                emit(f"{lo}, {_hi} = vf.de_interleave({src}, {src})")
                src = lo
                dist = None
            elif want and DT_BYTES.get(kw["src"].dtype.name) != want:
                # The retype needs a mask at the container's width, and the
                # store then inherits it -- which silently discards whatever
                # predicate the instruction carried. An all-lanes predicate
                # loses nothing; a partial one loses the whole point, so say so
                # rather than emit a store that writes lanes it was told to
                # leave alone.
                if mask_pattern.get(getattr(kw.get("mask"), "name", None),
                                    "ALL") != "ALL":
                    gaps.append(
                        "micro:reg2ubcont under a partial predicate needs a "
                        f"{want * 8}-bit PACK retype, and the retype's mask "
                        "replaces the predicate -- use select into an "
                        "unpredicated store")
                mask = mask_for_width(want, kw)
                src = retype(src, f"pl.DT_UINT{want * 8}", mask)
            extra = f", dist={dist}" if dist else ""
            emit(f"vf.store_align({base} + {off}, {src}, {mask}{extra})")

        elif op == "micro_reg_reinterpret":
            dst_dt = kw["dst"].dtype.name
            src_dt = kw["src"].dtype.name
            # A width-changing view is a real thing EasyASC does -- rms_norm
            # reads a bf16 tile into an fp32 register by viewing the register
            # as bf16 and interleaving zeros under it -- so both lane widths
            # are recorded and ``dest`` normalises writes that arrive through
            # the narrow name back into the register's declared type. PyPTO
            # Pro (and CCE below it) gives a register ONE C++ type, fixed at
            # its first assignment, so a cell that is written at two widths
            # otherwise reaches the compiler as ``vcvt`` into a bf16 destination.
            if 8 in (DT_BYTES.get(dst_dt), DT_BYTES.get(src_dt)):
                # A view onto a 64-bit register is a pure name alias here: the
                # bridge already holds that register as an int32 one (see
                # B64_EMULATED), so the int32 view of an int64 register *is*
                # the register, and a sign-only 64-bit view changes no bit
                # either. Recording a view instead would make every read build
                # a ``RegTensor<int64_t>`` -- which no ``vbr`` overload accepts
                # (measured: the int64 scan failed to compile that way) and
                # which nothing downstream can de-interleave.
                regs.canonical[kw["dst"].name] = kw["src"].name
            else:
                regs.link(kw["dst"].name, kw["src"].name,
                          DT_MAP[dst_dt], DT_MAP[src_dt],
                          DT_BYTES.get(dst_dt), DT_BYTES.get(src_dt))

        elif op == "micro_cast" and getattr(kw["dst"], "reg_num", 1) == 2:
            # The only ``RegTraitNumTwo`` shape in the corpus: widen 64 int32
            # lanes into 64 int64 values held as two registers. PyPTO Pro has
            # no RegTrait, and it has no b64 vector ops at all -- the CCE ISA
            # carries no ``vector_s64`` operand type, and PyPTO Pro (unlike
            # AscendC, whose headers emulate every one of them) hands
            # ``RegTensor<int64_t>`` straight to intrinsics that have no such
            # overload. So this is emitted as the instruction sequence AscendC
            # itself expands to: sign-extend into a companion register and
            # interleave, which yields the two halves as (lo, hi) int32 pairs
            # -- exactly the bytes an int64 tile wants (measured, b34/C).
            cfg = kw["config"]
            dst, src = kw["dst"], kw["src"]
            why = None
            if DT_BYTES.get(kw["ddst"].name) != 8:
                why = f"reg_num=2 destination is {kw['ddst'].name}, not 64-bit"
            elif DT_BYTES.get(src.dtype.name) != 4:
                why = f"reg_num=2 widen from {src.dtype.name}"
            elif cfg.reg_layout.name != "ZERO" or cfg.round_mode.name != "CAST_NONE":
                why = (f"reg_num=2 widen with layout={cfg.reg_layout.name} "
                       f"round={cfg.round_mode.name}")
            if why:
                gaps.append(f"micro:{why}")
                continue
            m32 = const_mask_for("pl.DT_FP32")
            pad = fresh()
            if src.dtype.name.startswith("uint"):
                emit(f"{pad} = vf.full(0, {m32}, dtype={dt_vf('pl.DT_INT32')})")
            else:
                # vshrs by 31 is the arithmetic shift, so this is the sign
                # word -- the same one ``vf.unpack``'s own b64 path builds.
                emit(f"{pad} = vf.shift_right({rd(src)}, 31, {m32})")
            lo, hi = fresh(), fresh()
            emit(f"{lo}, {hi} = vf.interleave({rd(src)}, {pad})")
            wide_pairs[dst.name] = (lo, hi)

        elif op in B64_PLANE_OPS and b64:
            # The b64 arithmetic surface, emulated over the two int32 word
            # planes. Every recipe here was pinned against a numpy reference on
            # a 950PR first (tmp/pypto_pro/kernels/b40) -- these are the shapes
            # that measured correct, not the ones that read correct.
            if op == "micro_cast" and getattr(kw["dst"], "reg_num", 1) != 1:
                gaps.append("micro:cast on a RegTraitNumTwo 64-bit register")
                continue
            m32 = const_mask_for("pl.DT_FP32")
            if op == "micro_cast":
                cfg = kw["config"]
                src_dt = kw["src"].dtype.name
                dst_dt = kw["ddst"].name
                src_b, dst_b = DT_BYTES.get(src_dt), DT_BYTES.get(dst_dt)
                if src_b == 8 and dst_b == 8:
                    # int64 <-> uint64 moves no bit and the register is the
                    # same int32 one either way.
                    d = dest(kw["dst"])
                    emit(f"{d} = vf.move({rd(kw['src'])}, {m32})")
                    regs[kw["dst"].name] = d
                elif src_b == 8 and DT_MAP.get(dst_dt) == "pl.DT_FP32":
                    alo, ahi = b64_split(kw["src"])
                    d = dest(kw["dst"])
                    b64_to_f32(alo, ahi, into=d)
                    regs[kw["dst"].name] = d
                elif dst_b == 8 and DT_MAP.get(src_dt) == "pl.DT_FP32":
                    rm_name = cfg.round_mode.name
                    rm, _note = ROUND_MODE.get(rm_name, ("MISSING", None))
                    if rm in ("MISSING", None):
                        gaps.append(f"micro:cast round_mode={rm_name} into a "
                                    "64-bit register")
                        continue
                    lo, hi = b64_from_f32(rd(kw["src"]), rm)
                    b64_join(kw["dst"], lo, hi)
                else:
                    gaps.append(f"micro:cast {src_dt} -> {dst_dt} on a 64-bit "
                                "register has no word-plane form")
                continue

            if op in ("micro_vcmax", "micro_vcmin"):
                alo, ahi = b64_split(kw["src"])
                lo, hi = b64_reduce_planes(
                    alo, ahi, "max" if op == "micro_vcmax" else "min",
                    kw["src"].dtype.name.startswith("uint"))
                b64_join(kw["dst"], lo, hi)
                continue

            if op in ("micro_shiftls", "micro_shiftrs"):
                amount = c_literal(kw["v"])
                if not isinstance(amount, int):
                    gaps.append(f"micro:{op} on a 64-bit register with a "
                                "runtime shift amount")
                    continue
                alo, ahi = b64_split(kw["src"])
                lo, hi = b64_shift_planes(
                    alo, ahi, amount, op == "micro_shiftls",
                    arithmetic=not kw["src"].dtype.name.startswith("uint"))
                b64_join(kw["dst"], lo, hi)
                continue

            if op == "micro_vneg":
                alo, ahi = b64_split(kw["src"])
                z = zeros_for("pl.DT_INT32")
                lo, hi = b64_addsub_planes(z, z, alo, ahi, True)
                b64_join(kw["dst"], lo, hi)
                continue

            if op == "micro_compares":
                planes = b64_scalar_planes(kw["src2"])
                if planes is None:
                    gaps.append("micro:compares against a 64-bit runtime "
                                "scalar (the high word would be truncated)")
                    continue
                alo, ahi = b64_split(kw["src1"])
                mode = getattr(kw["mode"], "name", str(kw["mode"]))
                e = b64_cmp_planes(alo, ahi, planes[0], planes[1], mode,
                                   kw["src1"].dtype.name.startswith("uint"))
                if e is None:
                    gaps.append(f"micro:compares mode={mode} on a 64-bit "
                                "register")
                    continue
                b64_pair(e, into=kw["dst"].name)
                continue

            alo, ahi = b64_split(kw["src1"])
            blo, bhi = b64_split(kw["src2"])
            if op in ("micro_vadd", "micro_vsub"):
                lo, hi = b64_addsub_planes(alo, ahi, blo, bhi,
                                           op == "micro_vsub")
            elif op == "micro_vmul":
                lo, hi = b64_mul_planes(alo, ahi, blo, bhi)
            else:
                # min and max select on the *planes*, not on the interleaved
                # pair. Selecting whole registers is one instruction shorter --
                # pair the predicate once, select once -- and it is what this
                # branch did until it was measured: gcd runs four b64 orderings
                # back to back in its scan, and the paired-predicate form costs
                # **1.65x** on every int64 case (949 -> 1290 us on public 3,
                # 30.9 -> 57.2 on 6, 805 -> 1425 on 9; int16 and int32 are
                # byte-identical either way). The instruction count says the
                # opposite -- 46 against 50 in the loop body -- so the price is
                # not issue slots: a paired predicate stays live across the
                # select and each ordering mints two more mask registers, while
                # selecting on planes spends the predicate immediately.
                mode = "GT" if op == "micro_vmax" else "LT"
                e = b64_cmp_planes(alo, ahi, blo, bhi, mode,
                                   kw["src1"].dtype.name.startswith("uint"))
                lo, hi = fresh(), fresh()
                emit(f"{lo} = vf.select({alo}, {blo}, {e})")
                emit(f"{hi} = vf.select({ahi}, {bhi}, {e})")
            b64_join(kw["dst"], lo, hi)

        elif op == "micro_cast":
            cfg = kw["config"]
            d = dest(kw["dst"])
            args = [f"dtype={dt_vf(DT_MAP[kw['ddst'].name])}",
                    f"layout=pl.CastLayout.{cfg.reg_layout.name}"]
            rm_name = cfg.round_mode.name
            if rm_name in UNSUPPORTED_ROUND:
                # Not a gap: skipping the cast would leave the destination
                # register undefined, and approximating it would return
                # different numbers with no sign that anything happened.
                raise NotImplementedError(
                    f"{mm.func.__name__}: cast round_mode={rm_name} -- "
                    + UNSUPPORTED_ROUND[rm_name]
                )
            rm, note = ROUND_MODE.get(rm_name, ("MISSING", None))
            if rm == "MISSING":
                gaps.append(f"micro:cast round_mode={rm_name}")
                rm = None
            elif note:
                gaps.append(f"micro:{note}")
            src_bytes = DT_BYTES.get(kw["src"].dtype.name)
            dst_bytes = DT_BYTES.get(kw["ddst"].name)
            # PyPTO Pro's ``vf.astype`` rejects a round_mode on a widening /
            # no-precision-loss conversion ("only default CAST_RINT is
            # accepted", src=DT_FP16 dst=DT_FP32).  EasyASC still records a
            # round mode on those casts (its default CAST_RINT), but the
            # widening is exact so the mode is meaningless -- drop it rather
            # than emit an argument the runtime refuses.  Narrowing and
            # same-width float<->int casts keep theirs.
            widening = bool(src_bytes) and bool(dst_bytes) and dst_bytes > src_bytes
            if rm and not widening:
                args.append(f"round_mode={rm}")
            if getattr(cfg, "saturate", False):
                args.append("saturate=pl.SaturateMode.ON")
            m_name = getattr(kw.get("mask"), "name", None)
            if m_name in masks and mask_pattern.get(m_name) != "ALL":
                # A predicate that has been written (compare/update_mask) is
                # a live lane selection. astype predication is byte-granular
                # on the box: a widen under an fp32 counted mask count=3
                # writes dst lanes 0-2 and zeroes the rest, and a narrow
                # under fp32 count=3 equals one under b16 count=6. EasyASC
                # keys the mask to the destination type, which covers the
                # same bytes whichever lane width spells it -- so it passes
                # through unchanged. Width-substitution here would grab an
                # unrelated mask: the pad kernel's keep0/keep1 zeroing
                # predicates were silently replaced by an ALL mask.
                mask = use_mask(m_name)
            else:
                mask = mask_for_width(src_bytes, kw) if src_bytes else mask_of(kw)
            emit(f"{d} = vf.astype({rd(kw['src'])}, {mask}, {', '.join(args)})")
            regs[kw["dst"].name] = d

        elif op == "micro_vdiv" and kw.get("config") is not None and \
                str(getattr(kw["config"], "algo", "")) not in DIV_PLAIN:
            algo = str(getattr(kw["config"], "algo", ""))
            if algo not in DIV_0ULP:
                gaps.append(f"micro:div algo={algo} (PyPTO Pro's vf.div is "
                            "the bare vdiv; only INTRINSIC and the 0-ULP "
                            "modes are transcribed)")
                continue
            # ``MicroAPI::Div<T, &mode>`` with a 0-ULP algorithm is not one
            # instruction. ``vdiv`` is about one ulp, and CANN corrects it in
            # software -- ``DivPrecisionImpl``, asc/impl/basic_api/reg_compute/
            # dav_3510/kernel_reg_compute_vec_binary_impl.h -- by scoring the
            # residual ``|a - q*b|`` of the quotient and its two bit-pattern
            # neighbours and keeping the closest, with the operands scaled up
            # first when the dividend is small enough for that residual to
            # underflow. ``vf.div`` is the *raw* vdiv, so dropping the config
            # returns a different number: ROIAlign divides where its reference
            # divides and its accuracy gate has no slack, and three of twenty
            # public cases failed on the last bit of one bin size.
            #
            # Transcribed instruction for instruction. The only deviation is
            # that the bit-pattern compares run on the signed view: every
            # value they order has its sign bit forced on, and over that half
            # of the range the signed and unsigned orders are the same, which
            # keeps every literal inside int32.
            m = mask_of(kw)
            i32, f32 = "pl.DT_INT32", "pl.DT_FP32"
            a, b = rd(kw["src1"]), rd(kw["src2"])

            z = fresh()
            emit(f"{z} = vf.div({a}, {b}, {m})")
            zi = retype(z, i32, m, as_float=False)
            infn = fresh()
            emit(f"{infn} = vf.or_({zi}, "
                 f"{hoisted_const('_div_sign', -2147483648, i32)}, {m})")
            zero_cmp, inf_cmp = fresh(), fresh()
            emit(f"{zero_cmp} = vf.eq({z}, 0.0, {m})")
            emit(f"{inf_cmp} = vf.ge({infn}, -8388608, {m})")
            emit(f"{inf_cmp} = vf.or_({inf_cmp}, {zero_cmp}, {m})")

            ai = retype(a, i32, m, as_float=False)
            exp_bits, a_exp = fresh(), fresh()
            emit(f"{exp_bits} = vf.and_({ai}, "
                 f"{hoisted_const('_div_expmask', 2139095040, i32)}, {m})")
            emit(f"{exp_bits} = vf.shift_right({exp_bits}, 23, {m})")
            emit(f"{a_exp} = vf.sub({exp_bits}, "
                 f"{hoisted_const('_div_bias', 127, i32)}, {m})")
            need = fresh()
            emit(f"{need} = vf.lt({a_exp}, -64, {m})")
            k = fresh()
            emit(f"{k} = vf.sub({hoisted_const('_div_thr', -64, i32)}, "
                 f"{a_exp}, {m})")
            emit(f"{k} = vf.max({k}, {zeros_for(i32)}, {m})")
            emit(f"{k} = vf.adds({k}, 127, {need})")
            emit(f"{k} = vf.shift_left({k}, 23, {need})")
            scale = fresh()
            emit(f"{scale} = vf.select({retype(k, f32, m, as_float=False)}, "
                 f"{hoisted_const('_div_one', 1.0, f32)}, {need})")
            a_s, b_s, y = fresh(), fresh(), fresh()
            emit(f"{a_s} = vf.mul({a}, {scale}, {m})")
            emit(f"{b_s} = vf.mul({b}, {scale}, {m})")
            emit(f"{y} = vf.muls({b_s}, -1.0, {m})")

            z_pre, z_next = fresh(), fresh()
            emit(f"{z_pre} = vf.adds({zi}, -1, {m})")
            emit(f"{z_next} = vf.adds({zi}, 1, {m})")
            z_pre_f = retype(z_pre, f32, m, as_float=False)
            z_next_f = retype(z_next, f32, m, as_float=False)

            r, r_pre, r_next = fresh(), fresh(), fresh()
            for out, q in ((r, z), (r_pre, z_pre_f), (r_next, z_next_f)):
                emit(f"{out} = vf.move({a_s}, {m})")
                emit(f"{out} = vf.mul_add_dst({q}, {y}, {m})")
                emit(f"{out} = vf.abs({out}, {m})")

            best, cmp1, cmp2 = fresh(), fresh(), fresh()
            emit(f"{cmp1} = vf.lt({r}, {r_pre}, {m})")
            emit(f"{r} = vf.select({r}, {r_pre}, {cmp1})")
            emit(f"{best} = vf.select({z}, {z_pre_f}, {cmp1})")
            emit(f"{cmp2} = vf.lt({r_next}, {r}, {m})")
            emit(f"{best} = vf.select({z_next_f}, {best}, {cmp2})")
            d = dest(kw["dst"])
            emit(f"{d} = vf.select({z}, {best}, {inf_cmp})")
            regs[kw["dst"].name] = d

        elif op in ("micro_vmax", "micro_vmin") and b64:
            # A 64-bit min/max is the ordering predicate plus a bitwise
            # select, which is what AscendC's own b64 ``vmax`` is once
            # ``__VF_VCMP_B64`` has produced the mask: nothing here reads the
            # value as a number, so the operands stay interleaved and only the
            # predicate has to be widened from element lanes to word lanes.
            mode = "GT" if op == "micro_vmax" else "LT"
            e = b64_order(kw["src1"], kw["src2"], mode)
            if e is None:                          # unreachable: GT/LT are mapped
                gaps.append(f"micro:{op} on a 64-bit register")
                continue
            paired = b64_pair(e)
            d = dest(kw["dst"])
            emit(f"{d} = vf.select({rd(kw['src1'])}, {rd(kw['src2'])}, "
                 f"{paired})")
            regs[kw["dst"].name] = d

        elif op in MICRO_BINOPS:
            name, srcs = MICRO_BINOPS[op]
            d = dest(kw["dst"])
            # A b16 per-lane shift has no PyPTO Pro spelling; a b16 *uniform*
            # shift does. See ``plan_dup_consts`` for which is which.
            if (op in ("micro_shiftl", "micro_shiftr")
                    and DT_BYTES.get(kw["dst"].dtype.name) != 4):
                amount = dup_consts.get(kw["src2"].name)
                if amount is None:
                    gaps.append(
                        f"micro:{op} on {DT_BYTES.get(kw['dst'].dtype.name)}"
                        "-byte lanes with a per-lane amount (PyPTO Pro casts "
                        "the amount register to vector_s32 unconditionally)")
                    continue
                emit(f"{d} = vf.{name}({rd(kw['src1'])}, {amount}, "
                     f"{mask_of(kw)})")
                regs[kw["dst"].name] = d
                continue
            emit(f"{d} = vf.{name}({', '.join(rd(kw[s]) for s in srcs)}, {mask_of(kw)})")
            regs[kw["dst"].name] = d

        elif op in MICRO_FUSED2:
            name, (a_key, b_key) = MICRO_FUSED2[op]
            d = dest(kw["dst"])
            emit(f"{d} = vf.{name}({rd(kw[a_key])}, {rd(kw[b_key])}, "
                 f"{mask_of(kw)})")
            regs[kw["dst"].name] = d

        elif op == "micro_vadds" and b64:
            # The 64-bit add: low words wrap, and the carry out is "the
            # unsigned sum came out below the unsigned addend". CCE has
            # ``vaddc``/``vaddcs`` for exactly this, but their carry operand is
            # a ``vector_bool`` and PyPTO Pro declares both destinations of a
            # two-result vf op as RegTensor, so the intrinsic is unreachable
            # from PyPTO Pro source (measured: "no known conversion from
            # RegTensor<int32_t> to vector_bool&"). Materialising the carry
            # through a compare costs three more instructions and is exact.
            m32 = const_mask_for("pl.DT_FP32")
            i32 = dt_vf("pl.DT_INT32")
            alo, ahi = b64_split(kw["src"])
            ilo, ihi = fresh(), None
            lit = c_literal(kw["v"])
            if isinstance(lit, int):
                wlo, whi = b64_words(lit)
                emit(f"{ilo} = vf.full({wlo}, {m32}, dtype={i32})")
                # A non-negative immediate below 2**32 adds nothing to the high
                # word but the carry, which is every ``adds`` in the corpus.
                if whi:
                    ihi = fresh()
                    emit(f"{ihi} = vf.full({whi}, {m32}, dtype={i32})")
            elif DT_BYTES.get(getattr(getattr(kw["v"], "dtype", None),
                                      "name", ""), 4) == 8:
                gaps.append("micro:vadds of a 64-bit scalar (the high word "
                            "would be truncated)")
                continue
            else:
                ihi = fresh()
                emit(f"{ilo} = vf.full({sc.render(kw['v'])}, {m32}, "
                     f"dtype={i32})")
                emit(f"{ihi} = vf.shift_right({ilo}, 31, {m32})")
            sb = b64_const("_b64_sb", -2147483648)
            slo, au, su, cm, cr, shi = (fresh(), fresh(), fresh(), fresh(),
                                        fresh(), fresh())
            emit(f"{slo} = vf.add({alo}, {ilo}, {m32})")
            emit(f"{au} = vf.xor({alo}, {sb}, {m32})")
            emit(f"{su} = vf.xor({slo}, {sb}, {m32})")
            emit(f"{cm} = vf.lt({su}, {au}, {m32})")
            emit(f"{cr} = vf.select({b64_const('_b64_one', 1)}, "
                 f"{zeros_for('pl.DT_INT32')}, {cm})")
            if ihi is not None:
                h0 = fresh()
                emit(f"{h0} = vf.add({ahi}, {ihi}, {m32})")
                ahi = h0
            emit(f"{shi} = vf.add({ahi}, {cr}, {m32})")
            b64_join(kw["dst"], slo, shi)

        elif op == "micro_vaxpy":
            # ``vf.axpy`` reads its destination as the addend and writes it
            # back -- the same read-modify-write shape ``mul_add_dst`` has, and
            # legal for the same reason: PyPTO Pro's VF registers are mutable
            # cells, so the emitted assignment is the hardware instruction.
            #
            # The single rounding is the whole point of the op. A constant that
            # ``%f`` cannot spell therefore goes to ``mul_add_dst`` against a
            # bit-exact constant register, *not* to a separate multiply and add:
            # the caller uses this to recover a product's exact residual, and
            # two roundings would return a different number rather than a
            # slower one.
            d = dest(kw["dst"])
            lit = c_literal(kw["v"])
            creg = (None if not isinstance(lit, float) or _printable(lit)
                    else const_reg(lit, DT_MAP[kw["dst"].dtype.name],
                                   mask_of(kw)))
            if creg is not None:
                emit(f"{d} = vf.mul_add_dst({rd(kw['src'])}, {creg}, "
                     f"{mask_of(kw)})")
            else:
                emit(f"{d} = vf.axpy({rd(kw['src'])}, {sc.render(kw['v'])}, "
                     f"{mask_of(kw)})")
            regs[kw["dst"].name] = d

        elif op in MICRO_SCALAR_OPS:
            d = dest(kw["dst"])
            fn, v = MICRO_SCALAR_OPS[op], kw["v"]
            # EasyASC hands the immediate over already spelled as C source
            # (``"5.96e-08f"``, ``"(half)0.5f"``), so the value has to be read
            # back out before it can be judged.
            lit = c_literal(v)
            creg = (None if not isinstance(lit, float) or _printable(lit)
                    else const_reg(lit, DT_MAP[kw["dst"].dtype.name], mask_of(kw)))
            if creg is not None:
                # The scalar form would print the constant as 0.000000f; the
                # register form carries the exact bits instead.
                two = {"muls": "mul", "adds": "add", "maxs": "max",
                       "mins": "min"}.get(fn)
                if two is None:
                    gaps.append(f"micro:{op} constant {lit!r} cannot be spelled "
                                "as a PyPTO Pro float literal")
                else:
                    emit(f"{d} = vf.{two}({rd(kw['src'])}, {creg}, "
                         f"{mask_of(kw)})")
                    regs[kw["dst"].name] = d
            else:
                emit(f"{d} = vf.{fn}({rd(kw['src'])}, {sc.render(v)}, "
                     f"{mask_of(kw)})")
                regs[kw["dst"].name] = d

        elif op in MICRO_UNARY_OPS:
            d = dest(kw["dst"])
            emit(f"{d} = vf.{MICRO_UNARY_OPS[op]}({rd(kw['src'])}, {mask_of(kw)})")
            regs[kw["dst"].name] = d

        elif op in MICRO_REDUCE_OPS:
            fn, datablock = MICRO_REDUCE_OPS[op]
            d = dest(kw["dst"])
            extra = ", datablock=True" if datablock else ""
            emit(f"{d} = vf.{fn}({rd(kw['src'])}, {mask_of(kw)}{extra})")
            regs[kw["dst"].name] = d

        elif op == "micro_vf_barrier":
            pair = (str(kw["src"]), str(kw["dst"]))
            mode = MEM_BAR_MODE.get(pair)
            if mode is None:
                gaps.append(f"micro:vf_barrier {pair[0]}->{pair[1]}")
                continue
            emit(f"vf.mem_bar(mode=pl.MemBarMode.{mode})")

        elif op == "micro_updatemask":
            reg = kw["dst"]
            dtype_name = reg.dtype.name
            lanes = VF_REG_BYTES // DT_BYTES[dtype_name]
            entry = um_plan.get(index)
            counter = getattr(kw["cnt"], "name", None)
            # A per-iteration counter (``__as_is__``) lives in the loop body,
            # so it is read from the live expression table; the shrinking form
            # reconstructs from the value at loop entry.
            _as_is = entry is not None and entry[0] == "__as_is__"
            _look = sc.expr if _as_is else (counters[-1] if counters else sc.expr)
            base = _look.get(counter) if counter else None
            if entry is None or base is None:
                gaps.append(
                    f"micro:update_mask on {counter} cannot be rewritten as a "
                    "function of the loop variable")
                continue
            loop_var, ordinal, per_iter = entry
            if loop_var == "__as_is__":
                # Rebuilt fresh every iteration; the expression itself already
                # tracks the loop. ``plt`` treats the count as unsigned, so a
                # (theoretically) negative tail still needs the clamp.
                count = f"pl.max(0, {base})"
            elif loop_var is None:
                count = base if ordinal == 0 else f"({base} - {ordinal * lanes})"
            else:
                # The counter shrinks once per *iteration*, so what it has
                # given out is the iteration's ordinal times the lane count --
                # and the ordinal is the loop variable only when the loop
                # starts at zero. NMS's suppression row walks
                # ``range(row // 64, mask_chunks)``: reading the variable
                # itself charged every row for the chunks below its own
                # diagonal, so the tail of every row past the first tile came
                # out with an empty mask and kept the previous chunk's bits.
                _start = loop_starts[-1] if loop_starts else "0"
                _step = loop_steps[-1] if loop_steps else "1"
                if _step.strip() != "1":
                    gaps.append(
                        f"micro:update_mask on {counter} sits in a loop whose "
                        f"step is {_step}, and the ordinal it consumed lanes "
                        "by cannot be recovered without a division")
                    continue
                _i = loop_var if _start.strip() == "0" else f"({loop_var} - {_start})"
                taken = f"{_i} * {per_iter} + {ordinal}" if per_iter != 1 \
                    else _i
                consumed = f"({taken}) * {lanes}" if per_iter != 1 \
                    else f"{_i} * {lanes}"
                count = f"({base} - {consumed})"
                # ``plt`` post-updates a uint32 and saturates at zero, so
                # EasyASC's counter can never go negative. The subtraction
                # can, unless the loop runs exactly ceil(base / lanes) times
                # -- clamp when that is not visibly the trip count, because a
                # negative here reaches ``plt`` as a huge unsigned value and
                # turns an empty tail mask into a full one.
                trip = loop_stops[-1] if loop_stops else ""
                exact = (per_iter == 1
                         and exact_trips.get((trip, base)) == lanes)
                if not exact and (per_iter != 1 or trip.replace(" ", "") !=
                                  f"(({base}+{lanes}-1)//{lanes})".replace(" ", "")):
                    count = f"pl.max(0, {base} - {consumed})"
            d = names.of(reg.name)
            masks[reg.name] = d
            forget_mask(reg.name)
            # ``vf.update_mask(scalar)`` is counted, same as EasyASC's plt:
            # measured on the box with a mutex-grouped probe, count=7 opens
            # lanes 0-6, count=130 clamps at the lane count, and the b16
            # variant counts to 128 (count=100 -> lanes 0-99). An earlier
            # bitmap reading came from a probe whose output tile was bare
            # (uninitialized-UB artifact), not from update_mask itself.
            # dtype picks the lane width only. The spelling must survive the
            # runner's older PyPTO build, where the pybind DT_* coverage is
            # partial (integer family AND DT_FP16 are bare ints its parser
            # rejects -- mla_prolog died twice on norm, the first kernel with
            # an FP16 kwarg, while proj's BF16/FP32 parsed fine). BF16 is the
            # proven 2-byte spelling there.
            # ``plt_b8`` is selected by an INT8/UINT8 dtype and nothing else
            # (backend_cce_vf_ops.cpp: ``use_b8``), so a byte-lane mask has to
            # name an integer constant. That is safe here because the header
            # rebuilds every DT_* from its enum value at module scope, which is
            # what the runner's partial pybind coverage needs.
            _lanes_b = DT_BYTES[dtype_name]
            _mask_dt = {8: "pl.DT_FP32", 4: "pl.DT_FP32",
                        2: "pl.DT_BF16", 1: "pl.DT_UINT8"}.get(_lanes_b)
            if _mask_dt is None:
                gaps.append(f"micro:update_mask on {_lanes_b}-byte lanes")
                continue
            if branch_depth and len(loop_stops) <= branch_loop_depth[-1]:
                # Directly inside a branch the assignment cannot be the mask's
                # own cell: ``vf.update_mask`` goes through the parser's
                # ``let`` path, so it defines a new SSA version, and the phi
                # PyPTO Pro then inserts for the merge is declared from the
                # mask's *element* dtype -- ``bfloat16_t x;`` for a b16 mask,
                # which does not compile. Land in a temporary and ``pmov`` it
                # into the cell, which is an in-place write and needs no phi.
                #
                # Only *directly*: once the branch encloses a loop, the cell is
                # loop-carried and PyPTO Pro types it ``MaskReg`` (a CCE
                # ``vector_bool``), for which ``vmov`` has no overload -- the
                # move that fixes the merge is then what fails to compile
                # ("no known conversion from pto::MaskReg to vector_u8 &",
                # measured on a 950PR, engram pair VF). The loop's own phi
                # already owns the cell there, so the plain assignment is both
                # correct and the only spelling that builds.
                _um = fresh()
                emit(f"{_um} = vf.update_mask({count}, dtype={dt_vf(_mask_dt)})")
                if _lanes_b == 8:
                    _um = b64_pair(_um)
                emit(f"{d} = vf.move({_um}, {const_mask_for(_mask_dt)})")
                continue
            if _lanes_b == 8:
                # There is no ``plt_b64``, and the bridge holds a b64 register
                # as 64 int32 lanes (see B64_EMULATED), so its predicate is
                # ``plt_b32(count)`` with every *lane* doubled: pintlv_b32 of
                # the counted mask with itself, which ``vf.interleave`` on a
                # MaskReg emits. AscendC's own UpdateMaskImpl reaches a b64
                # mask with ``punpack`` instead, which doubles *bits* -- right
                # for its genuinely b64-typed ops, and here it would open only
                # the even lanes (measured both ways, b37).
                #
                # The count stays the element count either way: EasyASC's
                # post-update subtracts 32 and PyPTO Pro's subtracts 64, but
                # neither is read -- ``count`` is reconstructed at every site
                # above, and pypto's ``plt`` writes a fresh local.
                _um = fresh()
                emit(f"{_um} = vf.update_mask({count}, "
                     f"dtype={dt_vf(_mask_dt)})")
                _dump = fresh()
                emit(f"{d}, {_dump} = vf.interleave({_um}, {_um})")
                continue
            emit(f"{d} = vf.update_mask({count}, dtype={dt_vf(_mask_dt)})")

        elif op in ("micro_maskmov", "micro_maskand", "micro_maskor",
                    "micro_maskxor", "micro_masknot"):
            # Predicate logic, one instruction for one instruction. PyPTO Pro
            # reaches it through the *same* entry points as register logic:
            # ``vf.and_``/``or_``/``xor``/``not_``/``move`` are unified ops
            # whose destination kind is inferred from the FIRST positional
            # argument, so a MaskReg source declares a MaskReg destination and
            # the CCE backend emits ``pand``/``por``/``pxor``/``pnot``/``pmov``
            # instead of ``vand``/... (backend_cce_vf_ops.cpp ``IsDstMaskReg``;
            # the parser's ``_VF_UNIFIED_OPS`` is what types the dst, and it
            # deliberately ignores the trailing predicate so ``vf.or_(reg_a,
            # reg_b, preg)`` still lands on a register).
            #
            # That is the same instruction AscendC issues:
            # ``MicroAPI::MaskAnd`` -> ``MaskAndImpl`` -> ``pand(dst, src0,
            # src1, mask)`` (asc/impl/basic_api/reg_compute/dav_3510/
            # kernel_reg_compute_maskreg_impl.h), argument for argument.
            #
            # This replaces a four-instruction round trip through the register
            # file -- ``unsqueeze`` both sources, do the logic on lanes,
            # ``mask_gen_with_reg_tensor`` the result back -- which was written
            # when the predicate ops had not been found. The round trip was
            # also *wrong* for NOT: a complement built that way came back
            # sparing lanes 0 and 32 on a 950PR, which is why ``mask_not``
            # carried a gap. ``pnot`` is the hardware's own complement.
            # A partial predicate is *not* one instruction, because the two
            # sides disagree about the lanes it excludes. AscendC's MaskOr
            # leaves them at dst's previous value (easyasc's simulator blends
            # under the exec mask, ``_blend_mask_exec``); ``por`` zeroes them.
            # Measured on a 950PR rather than assumed -- ``dst`` all lanes,
            # both sources empty, predicate lanes 0-7: AscendC keeps lanes
            # 8-63 set, ``por`` returns all zero. ``mode=pl.MergeMode.MERGING``
            # does not close the gap either (same all-zero result): the merge
            # target is the fresh result register, not the named cell.
            #
            # So the blend is written out, and it stays in the mask file --
            # the result under the predicate, ORed with dst under its
            # complement. Four extra ``p*`` instructions on a path that used
            # to be refused outright.
            pred = kw.get("mask")
            pred_name = getattr(pred, "name", None)
            blend = mask_pattern.get(pred_name) != "ALL"
            srcs = ["src"] if op in ("micro_maskmov", "micro_masknot") else \
                ["src1", "src2"]
            fn = {"micro_maskmov": "move", "micro_masknot": "not_",
                  "micro_maskand": "and_", "micro_maskor": "or_",
                  "micro_maskxor": "xor"}[op]
            dst_name = kw["dst"].name
            d = names.of(dst_name)
            if not blend:
                args = ", ".join([use_mask(kw[k].name) for k in srcs]
                                 + [mask_of(kw)])
                emit(f"{d} = vf.{fn}({args})")
            else:
                all_mask = const_mask_for(DT_MAP[kw["dst"].dtype.name])
                keep = use_mask(dst_name)      # dst's previous lanes
                p_mask = use_mask(pred_name)
                full, taken, comp, held = fresh(), fresh(), fresh(), fresh()
                args = ", ".join([use_mask(kw[k].name) for k in srcs]
                                 + [all_mask])
                emit(f"{full} = vf.{fn}({args})")
                emit(f"{taken} = vf.and_({full}, {p_mask}, {all_mask})")
                emit(f"{comp} = vf.not_({p_mask}, {all_mask})")
                emit(f"{held} = vf.and_({keep}, {comp}, {all_mask})")
                emit(f"{d} = vf.or_({taken}, {held}, {all_mask})")
            masks[dst_name] = d
            forget_mask(dst_name)

        elif op == "micro_vdup" and b64:
            # One 64-bit immediate is two 32-bit dups woven together. When the
            # two words are the same bits (0 and -1, which is every sentinel
            # in the corpus once ``vnot`` has run) a single dup over all 64
            # lanes already lays down the right bytes.
            m32 = const_mask_for("pl.DT_FP32")
            i32 = dt_vf("pl.DT_INT32")
            lit = c_literal(kw["src"])
            if isinstance(lit, int):
                wlo, whi = b64_words(lit)
                if wlo == whi:
                    d = dest(kw["dst"])
                    emit(f"{d} = vf.full({wlo}, {m32}, dtype={i32})")
                    regs[kw["dst"].name] = d
                    continue
                rlo, rhi = fresh(), fresh()
                emit(f"{rlo} = vf.full({wlo}, {m32}, dtype={i32})")
                emit(f"{rhi} = vf.full({whi}, {m32}, dtype={i32})")
            elif DT_BYTES.get(getattr(getattr(kw["src"], "dtype", None),
                                      "name", ""), 4) == 8:
                gaps.append("micro:vdup of a 64-bit scalar into a 64-bit "
                            "register (the high word would be truncated)")
                continue
            else:
                # A runtime scalar: it fits int32, so the high word is its
                # sign, and vshrs by 31 is the arithmetic shift that gives it.
                rlo, rhi = fresh(), fresh()
                emit(f"{rlo} = vf.full({sc.render(kw['src'])}, {m32}, "
                     f"dtype={i32})")
                emit(f"{rhi} = vf.shift_right({rlo}, 31, {m32})")
            b64_join(kw["dst"], rlo, rhi)

        elif op == "micro_vdup":
            d = dest(kw["dst"])
            v = kw["src"]
            view = DT_MAP[kw["dst"].dtype.name]
            # ``reg.dup()`` broadcasts another *register's* first lane, and its
            # operand is a Reg rather than a scalar. It has to be read through
            # the register table: a ``RegList`` element is named ``list[3]``,
            # which is not the identifier the body declared it under, so
            # rendering it as a scalar emitted an undefined name -- valid
            # Python, and the PyPTO Pro parser refused the whole kernel with
            # "variable is not defined". ``reg_num`` is what tells a Reg from a
            # Var; both carry ``name`` and ``dtype``.
            lit = None if hasattr(v, "reg_num") else c_literal(v)
            creg = (None if not isinstance(lit, float) or _printable(lit)
                    else const_reg(lit, view, mask_of(kw)))
            if hasattr(v, "reg_num"):
                emit(f"{d} = vf.full({rd(v)}, {mask_of(kw)}, "
                     f"dtype={dt_vf(view)})")
            elif creg is not None:
                emit(f"{d} = vf.move({creg}, {mask_of(kw)})")
            else:
                emit(f"{d} = vf.full({sc.render(v)}, {mask_of(kw)}, "
                     f"dtype={dt_vf(view)})")
            regs[kw["dst"].name] = d

        elif op in ("micro_ub2reg", "micro_reg2ub"):
            # AscendC's DataCopy<T, DATA_BLOCK_COPY>. At blk_stride == 1 the
            # datablocks are back to back, which is the plain aligned move --
            # the simulator agrees: that case short-circuits to a straight
            # contiguous copy of one register's worth of elements.
            #
            # A real stride is the same instruction on both sides, and the
            # datablock is the same unit. Both front ends bottom out in the
            # *same* CCE intrinsic with the *same* field:
            #
            #   AscendC  MicroAPI::DataCopy<T, DataCopyMode::DATA_BLOCK_COPY>
            #              -> Reg::StoreAlign<T, DATA_BLOCK_COPY>(ptr, reg,
            #                 dataBlockStride, mask)
            #              -> vsstb(reg, ptr, (dataBlockStride << 16u), mask)
            #              (cann-9.2.0 asc/impl/basic_api/reg_compute/dav_3510/
            #               kernel_reg_compute_datacopy_store_impl.h:298)
            #   PyPTO    vf.store_align(ptr, reg, mask,
            #              data_copy_mode=DATA_BLOCK_COPY, block_stride=N)
            #              -> vsstb(reg, ptr, (N << 16u) | (rep & 0xFFFF), mask)
            #              (backend_cce_vf_ops.cpp, the DATA_BLOCK_COPY branch)
            #
            # -- so ``N`` is EasyASC's ``blk_stride`` unchanged, and the
            # simulator's ``(lane // c0) * (blk_stride * c0)`` is that field's
            # meaning rather than a second convention. The load side is
            # ``vsldb`` with the identical packing. PyPTO Pro reads the field
            # off a *kwarg* (``GetKwarg<int>``), so a runtime stride has no
            # spelling and stays a gap.
            stride = kw.get("blk_stride", 1)
            if not isinstance(stride, int):
                gaps.append(f"micro:{op} blk_stride is a runtime value "
                            f"({stride!r}); PyPTO Pro takes it as a kwarg int")
                continue
            # Stride 1 is the plain aligned move -- back-to-back datablocks --
            # and the contiguous form is what every other operator already
            # emits, so it stays as it was.
            blk = ("" if stride == 1 else
                   ", data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY"
                   f", block_stride={stride}")
            if op == "micro_ub2reg":
                base, off = slices.get(kw["src"].name, (kw["src"].name, "0"))
                d = dest(kw["dst"])
                if stride == 1:
                    emit(f"{d} = vf.load_align({base}, {off})")
                else:
                    emit(f"{d} = vf.load_align({base} + {off}, "
                         f"{mask_of(kw)}{blk})")
                regs[kw["dst"].name] = d
            else:
                base, off = slices.get(kw["dst"].name, (kw["dst"].name, "0"))
                emit(f"vf.store_align({base} + {off}, {rd(kw['src'])}, "
                     f"{mask_of(kw)}{blk})")

        elif op in ("micro_mask_to_ub", "micro_ub_to_mask"):
            # A predicate spilled to UB and read back. Both front ends reach
            # the same two CCE instructions, and the intermediate spellings
            # only look different:
            #
            #   AscendC  MicroAPI::StoreAlign(__ubuf__ T*, MaskReg&)
            #              -> psts(mask, (__ubuf__ uint32_t*)ptr, 0, NORM)
            #            MicroAPI::LoadAlign(MaskReg&, __ubuf__ T*)
            #              -> plds(mask, (__ubuf__ uint32_t*)ptr, 0, NORM)
            #   PyPTO    vf.store_align(tile_ptr, mask)   (MaskReg src, no
            #              predicate argument) -> the same psts
            #            mask = vf.load_align(tile_ptr)   (the destination was
            #              declared by vf.create_mask, so the backend routes
            #              the load to plds rather than vlds)
            #
            # ``NORM`` moves the whole 32-byte (256-bit) mask register on both
            # sides, so the UB footprint of a spilled mask is identical and a
            # kernel's own slot arithmetic carries over unchanged. The PACK/US
            # pair (16 bytes) is a different layout; nothing asks for it here
            # and taking it silently would halve every slot.
            side = "dst" if op == "micro_mask_to_ub" else "src"
            tensor = kw[side]
            base, off = slices.get(tensor.name, (tensor.name, "0"))
            if op == "micro_mask_to_ub":
                if mask_spill is not None and not off.strip().isdigit():
                    # A950 bench-build defect, bisected on the board
                    # 2026-08-15: bisheng's ``HiIPU VF Inside Auto-sync Pass``
                    # segfaults on a mask spill whose UB address advances with
                    # a loop induction variable. The same address takes a
                    # *value* store, and a spill to a fixed address compiles,
                    # so the predicate lands at a scratch tile the bridge owns
                    # and a plain copy carries the register's 32 bytes to the
                    # slot the kernel asked for. Same bytes, same place, two
                    # extra instructions per spill.
                    _sw = DT_BYTES.get(tensor.dtype.name, 4)
                    mask_spill[mm.func.__name__] = tensor.dtype.name
                    if "__mask_spill" not in seeded:
                        seeded.add("__mask_spill")
                        prologue.append(
                            "    _spill_lanes = vf.update_mask("
                            f"pl.const({MASK_SPILL_BYTES // _sw}, _PL_UINT32),"
                            f" dtype={dt_vf(DT_MAP[tensor.dtype.name])})")
                    _sper = max(1, MASK_SPILL_BYTES // _sw)
                    _sroom = max(1, MASK_SPILL_LANES // _sper)
                    _sslot = spill_site[0]
                    spill_site[0] += 1
                    if _sslot >= _sroom:
                        gaps.append(
                            f"micro:{mm.func.__name__} spills more than "
                            f"{_sroom} masks; the scratch tile has no slot "
                            "left and sharing one is the defect the slots "
                            "exist to avoid")
                        _sslot = _sslot % _sroom
                    _soff = _sslot * _sper
                    _sdst = ("_mask_spill" if _soff == 0
                             else f"_mask_spill + {_soff}")
                    emit(f"vf.store_align({_sdst}, "
                         f"{use_mask(kw['src'].name)})")
                    # ``psts`` and ``plds`` are the vector store and load
                    # queues, and nothing pairs them: the read-back has to be
                    # fenced or it returns whatever the slot held before. In a
                    # loop that is the *previous* iteration's predicate, which
                    # is a whole row of a suppression bitmap arriving one row
                    # late -- measured on the board, every row of NMS's matrix
                    # held its predecessor's bits.
                    emit("vf.mem_bar(mode=pl.MemBarMode.VST_VLD)")
                    _spv = fresh()
                    emit(f"{_spv} = vf.load_align(_mask_spill, {_soff})")
                    emit(f"vf.store_align({base} + {off}, {_spv}, "
                         "_spill_lanes)")
                    # And the slot is reused every trip, so the next spill's
                    # store must not overtake this read.
                    emit("vf.mem_bar(mode=pl.MemBarMode.VLD_VST)")
                else:
                    emit(f"vf.store_align({base} + {off}, "
                         f"{use_mask(kw['src'].name)})")
            else:
                # The destination cell is the MaskReg ``create_maskreg``
                # already declared; writing through its own name is what keeps
                # the backend's ``IsMaskRegVar`` true and what makes a mask
                # reloaded inside a loop visible across the back edge.
                name = kw["dst"].name
                d = names.of(name)
                masks[name] = d
                forget_mask(name)
                emit(f"{d} = vf.load_align({base} + {off})")

        elif op == "micro_datacopygather":
            # AscendC DataCopyGather (vgather2) == PyPTO Pro's Tile->Reg
            # vf.gather: per-element indices into a UB tile, mask required.
            #
            # A sliced source keeps its offset, the same way the scatter below
            # does: ``vf.gather``'s second argument is declared "source UB
            # pointer or source register" (ir/op/vf_ops.cpp) and the CCE
            # backend puts it through the same ``GetUBufPtr`` the scatter's
            # base goes through, so ``tile + off`` is the pointer the
            # instruction wants. AscendC reaches the same ``vgather2`` from the
            # same sliced tensor -- ``MicroAPI::DataCopyGather(dst, base +
            # off, idx, mask)`` -- so the two builds emit the same call.
            # (Refusing it used to cost the whole gather: the destination
            # register then read as never written and the arithmetic behind it
            # went with it.)
            base, off = slices.get(kw["src"].name, (kw["src"].name, "0"))
            src_ptr = base if off == "0" else f"{base} + {off}"
            d = dest(kw["dst"])
            idx = rd(kw["index"])
            mask = mask_of(kw)
            # ``vf.gather`` is the one register write with no ``dtype=``: it
            # types its result from the *tile*, and a tile carries the dtype
            # its group was declared with, not the dtype of the
            # ``reinterpret`` view the kernel handed to the VF. Both halves of
            # that matter and both were wrong:
            #
            #   same width  -- an int table read through ``reinterpret(tab,
            #     DT.uint32)`` produced an int32-labelled register, and the
            #     build then failed at a later ``vadd`` that had no mixed
            #     int32/uint32 overload;
            #   wider view  -- a bf16 stage read through ``reinterpret(tile,
            #     DT.float)`` produced a bf16 register, so the gather became
            #     ``vgather2_bc`` over an ``int16_t*`` and returned half-words
            #     where the kernel wanted 32-bit words. That one compiles.
            #
            # ``seed_reg`` states the type once, in the prologue.
            #
            # The type it states is the *unsigned* one for a signed-integer
            # destination -- see ``UNSIGNED_OF``: the runner's older backend
            # asks vgather2 for an index of the destination's own C type, and
            # there is no signed-index overload. A gather moves bits, so the
            # register is filled unsigned and re-typed to what EasyASC declared
            # right after, for one vlogic outside the tap loops.
            want = kw["dst"].dtype.name
            hw = UNSIGNED_OF.get(want, want)
            tile_dt = (storage_dtype or {}).get(
                getattr(kw["src"], "storage_key_name", None))
            if hw in DT_MAP and (hw != want or (tile_dt and hw != tile_dt)):
                seed_reg(d, DT_MAP[hw])
            # ``DataCopyGather`` from a *byte* table is the one shape whose
            # destination is wider than its source: MicroAPI declares
            # ``b8 src -> b16 dst`` and the ISA has the overload for it
            # (``__VF_VGATHER2(uint8_t, u16, u16, u8, v256)``, a byte read
            # zero-extended into a 16-bit lane).
            #
            # PyPTO Pro cannot ask for that overload. Its CCE backend derives
            # the source *pointer cast* from the destination register, so a b16
            # destination reads ``(__ubuf__ int16_t *)`` -- half-words at twice
            # the offset. Board-checked 2026-08-15: the gather returns
            # ``tab[2k] | tab[2k+1] << 8`` for index ``k``, silently.
            #
            # Seeding the destination b8 does reach the right instruction on
            # the box (CANN 9.2.0 casts the register to ``int16_t&`` itself),
            # but the runner's older backend does not cast the destination at
            # all, so that spelling has no viable overload there. The aligned
            # half-word that *contains* byte ``k`` is one b16 gather -- the
            # shape both builds agree on -- and ``k & 1`` picks the half.
            byte_table = (DT_BYTES.get(kw["src"].dtype.name) == 1
                          and DT_BYTES.get(want) == 2)
            if byte_table:
                view = DT_MAP[hw]
                half, ffreg, onereg = fresh(), int_const_for(view, 255), \
                    int_const_for(view, 1)
                emit(f"{half} = vf.shift_right({idx}, 1, {mask})")
                emit(f"{d} = vf.gather({src_ptr}, {half}, {mask})")
                lo, hi, par, odd = fresh(), fresh(), fresh(), fresh()
                emit(f"{lo} = vf.and_({d}, {ffreg}, {mask})")
                emit(f"{hi} = vf.shift_right({d}, 8, {mask})")
                emit(f"{par} = vf.and_({idx}, {onereg}, {mask})")
                emit(f"{odd} = vf.ne({par}, 0, {mask})")
                emit(f"{d} = vf.select({hi}, {lo}, {odd})")
            else:
                emit(f"{d} = vf.gather({src_ptr}, {idx}, {mask})")
            regs[kw["dst"].name] = d
            if hw != want and want in DT_MAP:
                regs[kw["dst"].name] = retype(d, DT_MAP[want], mask,
                                              as_float=False)

        elif op == "micro_datacopyscatter":
            # The mirror of the gather above, and the same instruction on both
            # sides: AscendC's ``MicroAPI::DataCopyScatter(dst, src, idx, mask)``
            # and PyPTO Pro's ``vf.scatter(base, src, idx, mask)`` both lower to
            # ``vscatter(src, base_ptr, idx, mask)``. Indices are element
            # offsets from the base and the mask is lane-wise -- a scatter
            # writes individual elements, not 32-byte blocks -- on both.
            #
            # Unlike ``vf.gather``, this one takes a *pointer*, so a sliced
            # destination keeps its offset the way ``store_align`` does.
            base, off = slices.get(kw["dst"].name, (kw["dst"].name, "0"))
            src = rd(kw["src"])
            # PyPTO Pro derives the index register's C type from the *data*
            # type and maps int32 data to an int32 index -- but the ISA only
            # declares ``vscatter(vector_s32, int32_t*, vector_u32, mask)``,
            # so that combination does not compile. fp32 data maps to the u32
            # index the hardware wants, and a scatter moves bits: re-view the
            # payload as fp32 and the same bytes land in the same places.
            if kw["src"].dtype.name == "int":
                src = retype(src, "pl.DT_FP32", mask_of(kw))
            emit(f"vf.scatter({base} + {off}, {src}, "
                 f"{rd(kw['index'])}, {mask_of(kw)})")

        elif op == "micro_squeeze":
            # Stream compaction, one instruction on both sides: AscendC's
            # ``MicroAPI::Squeeze(dst, src, mask)`` and PyPTO Pro's
            # ``vf.squeeze(src, mask)`` both emit ``vsqz``. The mask-selected
            # lanes keep their source order and land at the low end of dst;
            # the rest are zeroed.
            #
            # The two *modes* are named the same and defaulted the other way
            # round. AscendC's bare call is the plain compaction and the
            # STORE_REG template additionally advances the AR counter by the
            # selected-lane count; PyPTO Pro's ``gather_mode`` defaults to
            # ``MODE_STORED``, so leaving it out would silently turn every
            # ``store=False`` squeeze into the AR-advancing one. Spell the
            # mode on every call rather than inherit either default.
            #
            # vsqz needs dst and src to spell one vector element type -- the
            # backend inserts a reinterpret when they differ -- and EasyASC
            # already requires ``dst.dtype == src.dtype``, so naming the dst
            # dtype is what keeps the cell from being declared off the src.
            d = dest(kw["dst"])
            mode = "STORE_REG" if kw.get("store") else "NO_STORE_REG"
            emit(f"{d} = vf.squeeze({rd(kw['src'])}, {mask_of(kw)}, "
                 f"gather_mode=pl.SqueezeMode.{mode}, "
                 f"dtype={dt_vf(DT_MAP[kw['dst'].dtype.name])})")
            regs[kw["dst"].name] = d

        elif op == "micro_arange":
            # EasyASC carries the fully qualified AscendC enum
            # ("MicroAPI::IndexOrder::INCREASE_ORDER"); PyPTO Pro spells the
            # same two members under pl.IndexOrder.
            order = str(kw.get("mode", "")).rsplit("::", 1)[-1]
            if order not in ("INCREASE_ORDER", "DECREASE_ORDER"):
                gaps.append(f"micro:arange index_order={kw.get('mode')}")
                continue
            d = dest(kw["dst"])
            emit(f"{d} = vf.arange({sc.render(kw['v'])}, "
                 f"dtype={dt_vf(DT_MAP[kw['dst'].dtype.name])}, "
                 f"index_order=pl.IndexOrder.{order})")
            regs[kw["dst"].name] = d

        elif op == "micro_compare" and b64:
            mode = getattr(kw["mode"], "name", str(kw["mode"]))
            e = b64_order(kw["src1"], kw["src2"], mode)
            if e is None:
                gaps.append(f"micro:compare mode={mode} on a 64-bit register")
                continue
            b64_pair(e, into=kw["dst"].name)

        elif op in ("micro_compare", "micro_compares"):
            # dst is a MaskReg, so the result joins ``masks``: a later op that
            # predicates on it has to find a mask name, not a register name.
            mode = getattr(kw["mode"], "name", str(kw["mode"]))
            fn = MICRO_COMPARE_OPS.get(mode)
            if fn is None:
                gaps.append(f"micro:{op} mode={mode}")
                continue
            rhs = rd(kw["src2"]) if op == "micro_compare" else sc.render(kw["src2"])
            d = names.of(kw["dst"].name)
            emit(f"{d} = vf.{fn}({rd(kw['src1'])}, {rhs}, {mask_of(kw)})")
            masks[kw["dst"].name] = d
            forget_mask(kw["dst"].name)

        elif op == "micro_select":
            # EasyASC's select takes the mask it is predicated on as the
            # condition, which is the same argument PyPTO Pro calls ``mask``.
            d = dest(kw["dst"])
            emit(f"{d} = vf.select({rd(kw['src1'])}, {rd(kw['src2'])}, "
                 f"{mask_of(kw)})")
            regs[kw["dst"].name] = d

        elif op == "micro_unsqueeze":
            # ``MicroAPI::Unsqueeze`` / ``vusqz``: the mask's exclusive prefix
            # count, one lane per bit. There is no source operand on either
            # side -- the result is a pure function of the predicate -- so the
            # EasyASC in-place destination is just the register the value
            # lands in.
            d = dest(kw["dst"])
            emit(f"{d} = vf.unsqueeze({mask_of(kw)}, "
                 f"dtype={dt_vf(DT_MAP[kw['dst'].dtype.name])})")
            regs[kw["dst"].name] = d

        elif op == "micro_squeeze":
            # ``MicroAPI::Squeeze`` / ``vsqz``: stream compaction. The two
            # GatherMaskMode spellings are the same instruction; STORE_REG
            # additionally advances the AR accumulate SPR.
            mode = "STORE_REG" if kw.get("store") else "NO_STORE_REG"
            d = dest(kw["dst"])
            emit(f"{d} = vf.squeeze({rd(kw['src'])}, {mask_of(kw)}, "
                 f"gather_mode=pl.SqueezeMode.{mode}, "
                 f"dtype={dt_vf(DT_MAP[kw['dst'].dtype.name])})")
            regs[kw["dst"].name] = d

        elif op == "micro_clear_spr":
            emit("vf.clear_spr()")

        elif op == "micro_histograms":
            # ``dhistv2`` / ``chistv2``. Read-modify-write on both sides: PyPTO
            # Pro spells the accumulator as the assignment target, which is
            # what ``dest`` already returns for the same register.
            binv = getattr(kw.get("bin_group"), "name", str(kw.get("bin_group")))
            modev = getattr(kw.get("mode"), "name", str(kw.get("mode")))
            if binv not in ("BIN0", "BIN1"):
                gaps.append(f"micro:histograms bin_group={binv} "
                            "(PyPTO Pro has BIN0/BIN1 only)")
                continue
            if modev not in ("ACCUMULATE", "FREQUENCY"):
                gaps.append(f"micro:histograms mode={modev}")
                continue
            d = dest(kw["dst"])
            emit(f"{d} = vf.histograms({rd(kw['src'])}, {mask_of(kw)}, "
                 f"bin_type=pl.BinType.{binv}, "
                 f"hist_type=pl.HistType.{modev})")
            regs[kw["dst"].name] = d

        elif op == "micro_gather":
            # The register-to-register ``MicroAPI::Gather``. PyPTO Pro folds it
            # into ``vf.gather`` and tells the two forms apart by whether the
            # source carries a ``TileType`` -- but only since upstream
            # ``4c835a12`` (2026-08-07). Every released build before that, the
            # evaluation runner's included, sends *all* of ``vf.gather``
            # through ``GetUBufPtr``, which rejects a register source outright:
            #
            #   AI算子执行失败: GetOrCreateVFTilePtr expects a tile expr, got Var
            #
            # -- raised while the kernel is still being generated, so nothing
            # reaches the device. MLA's pair routes lost 16 of 20 public cases
            # to it while the box (CANN 9.2.0) ran all 20.
            #
            # The permutation itself is dtype-agnostic and the Tile->Reg gather
            # does the same one from UB, so the register goes to a bridge-owned
            # slot first and is gathered back out of it. One store, one fence,
            # one gather and one fence against a single ``vselr``: it is the
            # slower spelling, and it is the one that runs on both builds.
            #
            # The slot is declared unsigned for a signed-integer register, for
            # the reason ``UNSIGNED_OF`` states -- the index cast follows the
            # gather's *destination*, and the destination follows the tile.
            d = dest(kw["dst"])
            want = kw["src"].dtype.name
            hw = UNSIGNED_OF.get(want, want)
            if hw not in DT_MAP or want not in DT_MAP:
                gaps.append(f"vf:{mm.func.__name__} gathers a register of "
                            f"{want}, which has no UB slot type")
                continue
            if reg_spill is None:
                gaps.append(f"vf:{mm.func.__name__} gathers a register, which "
                            "needs the caller to carry a spill slot")
                continue
            held = reg_spill.setdefault(mm.func.__name__, hw)
            if held != hw:
                gaps.append(f"vf:{mm.func.__name__} needs a {hw} and a {held} "
                            "register-gather slot; the bridge allocates one")
                continue
            lanes = const_mask_for(DT_MAP[hw])
            emit(f"vf.store_align(_reg_spill, {rd(kw['src'])}, {lanes})")
            emit("vf.mem_bar(mode=pl.MemBarMode.VST_VLD)")
            emit(f"{d} = vf.gather(_reg_spill, {rd(kw['index'])}, {lanes})")
            # The slot is reused by the next gather, and by the next trip of
            # the loop this one sits in.
            emit("vf.mem_bar(mode=pl.MemBarMode.VLD_VST)")
            regs[kw["dst"].name] = d
            if hw != want:
                regs[kw["dst"].name] = retype(d, DT_MAP[want], lanes,
                                              as_float=False)

        elif op == "micro_gatherb":
            # ``MicroAPI::GatherB``: the 32-byte DataBlock gather, merged into
            # ``vf.gather`` under DATA_BLOCK_LOAD. The index is a byte offset.
            base, off = slices.get(kw["src"].name, (kw["src"].name, "0"))
            d = dest(kw["dst"])
            emit(f"{d} = vf.gather({base} + {off}, {rd(kw['index'])}, "
                 f"{mask_of(kw)}, "
                 f"data_copy_mode=pl.DataCopyMode.DATA_BLOCK_LOAD)")
            regs[kw["dst"].name] = d

        elif op in ("micro_interleave", "micro_dinterleave"):
            fn = "interleave" if op == "micro_interleave" else "de_interleave"
            d0, d1 = dest(kw["dst0"]), dest(kw["dst1"])
            emit(f"{d0}, {d1} = vf.{fn}({rd(kw['src0'])}, {rd(kw['src1'])})")
            regs[kw["dst0"].name], regs[kw["dst1"].name] = d0, d1

        elif op == "micro_ub2reginterleave":
            # The dual-destination load: one issue reads 2*VL elements and
            # splits them even/odd. PyPTO Pro spells it as a load_align whose
            # dist is DINTLV, returning a tuple.
            base, off = slices.get(kw["src"].name, (kw["src"].name, "0"))
            dist = LOAD_DIST.get(kw.get("mode"), "MISSING")
            if dist == "MISSING":
                gaps.append(f"micro:ub2reginterleave mode={kw.get('mode')}")
                continue
            d0, d1 = dest(kw["dst0"]), dest(kw["dst1"])
            # The register width is the *dist's*, not the tile's. A b64 tile
            # read with DINTLV_B32 fills two b32 registers -- that is the whole
            # point of the instruction, it splits each 64-bit element into its
            # word planes. PyPTO Pro types the destinations from the tile
            # unless told otherwise, so an int64 staging tile came back as
            # ``RegTensor<int64_t>`` and neither the ``vlds`` that filled it
            # nor the ``vsts`` that spilled it had an overload. EasyASC always
            # declares the destination Reg at its real width; say it.
            want = kw["dst0"].dtype.name
            wide = f", dtype={dt_vf(DT_MAP[want])}" if want in DT_MAP else ""
            emit(f"{d0}, {d1} = vf.load_align({base}, {off}, "
                 f"dist={dist}{wide})")
            regs[kw["dst0"].name], regs[kw["dst1"].name] = d0, d1

        elif op == "micro_reg2ubinterleave":
            # The mirror: one issue writes 2*VL elements from two registers.
            base, off = slices.get(kw["dst"].name, (kw["dst"].name, "0"))
            dist = STORE_DIST.get(kw.get("mode"), "MISSING")
            if dist == "MISSING":
                gaps.append(f"micro:reg2ubinterleave mode={kw.get('mode')}")
                continue
            emit(f"vf.store_align({base} + {off}, {rd(kw['src0'])}, "
                 f"{rd(kw['src1'])}, {mask_of(kw)}, dist={dist})")

        else:
            why = NO_COUNTERPART.get(op)
            gaps.append(f"micro:{op}" + (f" ({why})" if why else ""))
            dst = kw.get("dst")
            if dst is not None and hasattr(dst, "name"):
                regs[dst.name] = f"UNMAPPED_{op}"
                emit(f"{regs[dst.name]} = None  # TODO no PyPTO Pro mapping for {op}")

    # A width-changing write on the last instruction has no next iteration to
    # normalise it in.
    flush_views()

    # Pins nothing reads, dropped before ``cse`` numbers anything. ``Scalars``
    # names a pending folded reader where the scalar it mentions is
    # overwritten, and inside a VF body that point can sit outside the block
    # the expression was written in: ResizeBilinear's row recurrence left 116
    # such lines, every one of them dead, and the ones that mentioned the
    # inner loop variable put it outside its own loop -- PyPTO Pro refused the
    # kernel and the board went 0/20 against main's 18/20. A live pin is the
    # point of the mechanism and stays; this only removes the ones whose name
    # appears nowhere but their own assignment.
    for _pin in sorted(n for n in sc.materialised if n.startswith("_pin")):
        _word = re.compile(rf"\b{re.escape(_pin)}\b")
        _mine = [i for i, line in enumerate(lines)
                 if re.match(rf"^\s*{re.escape(_pin)} = ", line)]
        if _mine and not any(_word.search(l) for i, l in enumerate(lines)
                             if i not in _mine):
            for i in reversed(_mine):
                del lines[i]

    lines = prologue + check_names_in_scope(cse(lines, prefix="_m"),
                                           "_m", mm.func.__name__)
    params = list(inspect.signature(mm.func).parameters)
    if mask_spill is not None and mm.func.__name__ in mask_spill:
        params.append("_mask_spill")
    if reg_spill is not None and mm.func.__name__ in reg_spill:
        params.append("_reg_spill")
    return ("@pl.vector_function\ndef " + mm.func.__name__
            + f"({', '.join(params)}):\n" + "\n".join(lines))


def carry_shared_get_bufs(instructions, cube, vec):
    """Give each section its own ``get_buf`` for a buffer both of them touch.

    A tile handle is scoped to the section that bound it, so a buffer both
    halves of a mix kernel use needs one ``.next()`` per section, taken at the
    same points or the two cursors drift apart. ``get_buf`` is a *declaration*
    though, and auto_sync hands each one to a single stream. MLA's split-K
    decode kernel is the case: the cube takes the L1 key tile (whole-width GM
    fill, then the mmad) while the vector inserts the rope columns into it,
    because a windowed UB -> L1 fill is the vector core's to run -- and the
    vector body then named a variable bound in the cube's scope, which PyPTO
    Pro rejects outright.

    Carrying the whole run of ``get_buf``s across is what keeps the cursors in
    phase: the same instructions in the same program order rotate the same
    way. The scalar sub-program rides along for the same reason it does in
    ``relocate_window_fills`` -- the index a carried ``get_buf`` names has to
    be defined on the side that now reads it, and a scalar the side does not
    need folds away without emitting a line.
    """
    _DECL = {"create_tensor", "create_dbuf", "create_gm_tensor", "get_buf",
             "slice_tensor", "slice_gm_tensor", "reinterpret",
             "create_var", "create_varlist"}
    # name -> owning buffer, over the kernel's own stream.
    root = {}
    for i in instructions:
        # A view records its result under ``out`` or under ``dst``, depending
        # on the opcode -- taking only one of them loses the chain.
        out = getattr(i.kwargs.get("out") or i.kwargs.get("dst"), "name", None)
        if i.opname == "get_buf" and out:
            root[out] = i.kwargs["buf"].name
        elif i.opname in ("slice_tensor", "reinterpret") and out:
            src = getattr(i.kwargs.get("src"), "name", None)
            if src in root:
                root[out] = root[src]

    def _used(part):
        seen = set()
        for i in part:
            if i.opname in _DECL:
                continue
            for v in i.kwargs.values():
                for item in (v if isinstance(v, (list, tuple)) else (v,)):
                    n = getattr(item, "name", None)
                    if n in root:
                        seen.add(root[n])
        return seen

    def _owned(part):
        return {i.kwargs["buf"].name for i in part if i.opname == "get_buf"}

    scalar_ops = (set(Scalars.BINOPS) | set(Scalars.UNOPS)
                  | set(Scalars.NILOPS) | {"var_assign", "create_var"})
    out = []
    for part, other in ((cube, vec), (vec, cube)):
        want = (_used(part) - _owned(part)) & _owned(other)
        if not want:
            out.append(part)
            continue
        add = {id(i) for i in instructions
               if (i.opname == "get_buf"
                   and i.kwargs["buf"].name in want)
               or i.opname in scalar_ops}
        keep = {id(i) for i in part}
        out.append([i for i in instructions
                    if id(i) in keep or id(i) in add])
    return out[0], out[1]


def literal_int(x):
    """``x`` as a Python int when it is one, else ``None``.

    ``Scalars.render`` prints a bare integer only for a genuine ``int`` (or a
    ``c_literal`` that resolves to one), so this is the test for "would render
    as an address" -- anything else puts a name where a constant belongs.
    """
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    v = c_literal(x)
    return None if isinstance(v, bool) or not isinstance(v, int) else v


def fractal_copy_row(inst):
    """The literal destination row of a ``gm_to_l1`` into an L1 tile, or None.

    ``gm_to_l1`` is the plain strided copy, which is how a source that is
    *already* fractal is loaded -- a FRACTAL_NZ KV cache needs no repack, so
    the transfer is ``n_burst`` runs of ``burst_len`` fractal rows with a
    destination gap of ``dst_stride`` rows (all three in 32-byte blocks).

    ``TLoadCubeNZ2NZ`` is that transfer exactly -- ``nBurst`` fractal column
    groups, ``lenBurst = validRow * 32`` bytes each, destination pitch
    ``TileData::Rows * 32`` -- so the mapping is one ``pl.load`` from a source
    declared ``pl.NZ`` into the destination tile, with the row offset carried
    by the address (``row_window_offset``'s alias). A *row-major* view of the
    same bytes would also describe it, but PyPTO Pro refuses one: `Mat tiles
    require layout in {NZ, ZN}`. See
    ``agent/references/pypto-bridge/cce-cross-reference.md``.

    Returns the row; 0 means the destination is the tile itself.
    """
    if inst.opname != "gm_to_l1":
        return None
    off = list(getattr(inst.kwargs.get("dst"), "offset", None) or [])
    if not off:
        return 0
    if len(off) != 2:
        return None
    row, col = literal_int(off[0]), literal_int(off[1])
    if col != 0 or row is None or row < 0 or row % 16:
        return None
    return row


def row_window_offset(inst):
    """The literal row offset of a GM->L1 window fill that can be an alias.

    PyPTO Pro's ``pl.load`` fills a Mat tile from its origin, so the bridge used
    to stage every windowed GM->L1 fill through UB. The offset it will not take
    as an argument is expressible as an *address*: an NZ Mat tile
    ``[Rows, Cols]`` holds ``Cols / C0`` fractal column blocks of ``Rows * 32``
    bytes each, and inside a block row ``r`` sits at ``r * 32`` -- so a second
    tile group **declared with the same shape** at ``base + row * 32`` loads
    straight into ``row..`` of the parent, from the cube, in one DMA.

    The declared shape has to be the parent's: ``TLoadCubeND2NZ`` passes
    ``loop3DstStride = TileData::Rows`` (unit 32 B) to
    ``copy_gm_to_cbuf_multi_nd2nz``, which is the destination's fractal-column
    stride -- the same parameter AscendC exposes as ``Nd2NzParams::
    dstNzC0Stride``. Shrinking the alias to the window's height would shrink
    that stride and scatter the block. Read out of
    ``$ASCEND_HOME_PATH/include/pto/npu/a5/TLoad.hpp``; the procedure is
    ``agent/references/pypto-bridge/cce-cross-reference.md``.

    Returns ``None`` unless every condition the address form needs holds:

    * a **row** window -- a column offset moves whole fractal blocks and would
      need ``Cols`` to change, which is the stride above;
    * a **literal** offset -- ``Scalars.render`` prints a bare integer only for
      a genuine ``int``, so anything else would put a name where an address
      belongs;
    * a **fractal-aligned** offset, so the alias starts on a 16-row boundary
      and the parent's row padding cannot land inside the window.
    """
    if inst.opname not in ("gm_to_l1_nd2nz", "gm_to_l1_dn2nz"):
        return None
    off = list(getattr(inst.kwargs.get("dst"), "offset", None) or [])
    if len(off) != 2:
        return None
    row, col = literal_int(off[0]), literal_int(off[1])
    if row is None or col != 0 or row <= 0 or row % 16:
        return None
    return row


def relocate_window_fills(instructions, cube, vec):
    """Hand cube-side GM->L1 *window* fills to the vector section as well.

    ``pl.load`` fills a Mat tile from its origin and a Mat tile cannot be
    sliced, so the only PyPTO Pro op that takes a destination row offset is
    ``pl.insert`` -- and it reads a fractal-Z tile out of UB, which the cube
    core cannot address. (``pl.insert`` with a Mat source compiles and writes
    nothing: measured on board, the destination came back untouched.) The
    vector core owns UB and can write L1 on MTE3, so it can run the whole
    GM -> UB(ND) -> UB(NZ) -> insert staging; what it cannot do is know when
    the cube is done reading. The instruction therefore stays in *both*
    streams and the emitter renders the cube's half as a rendezvous.

    SparseFlashAttention's dense and short schedules are what need it: they
    fill one L1 query tile a sequence position at a time, ``head_span`` rows
    each, because the ``group`` heads of one position are the only rows a
    constant GM stride can walk.
    """
    def _window(inst):
        if inst.opname not in ("gm_to_l1_nd2nz", "gm_to_l1_dn2nz"):
            return False
        off = list(getattr(inst.kwargs.get("dst"), "offset", None) or [])
        # A whole-tile destination carries no offset at all. Anything that is
        # not a literal zero is a window -- a run-time one included, which is
        # the case that matters.
        return len(off) == 2 and any(
            not (isinstance(o, int) and o == 0) for o in off)

    # A fill the address form can serve stays where it is: it is one cube-side
    # ``pl.load`` and needs neither UB nor a rendezvous.
    relocated = {id(i) for i in cube
                 if _window(i) and row_window_offset(i) is None}
    if not relocated:
        return cube, vec, ()
    # Which DBuff each tensor came out of, so the fill's destination window can
    # be traced back to the buffer whose slot it is.
    _buf_of = {}
    for i in instructions:
        if i.opname == "get_buf":
            _buf_of[i.kwargs["out"].name] = i.kwargs["buf"].name
        elif i.opname in ("slice_tensor", "reinterpret"):
            _s = getattr(i.kwargs.get("src"), "name", None)
            _o = getattr(i.kwargs.get("out") or i.kwargs.get("dst"),
                         "name", None)
            if _s in _buf_of and _o is not None:
                _buf_of[_o] = _buf_of[_s]
    _reloc_bufs = {_buf_of[_n] for i in instructions if id(i) in relocated
                   for _n in (getattr(i.kwargs.get("dst"), "name", None),)
                   if _n in _buf_of}
    # The fill's extents and its destination row are cube-side scalars, and a
    # scalar the vector stream never sees renders as a bare name PyPTO Pro then
    # rejects ("variable is not defined"). Carry the whole scalar sub-program
    # across rather than chasing the dependency closure through slice offsets
    # and tensor views: these opcodes only bind names in the expression
    # rebuilder, so a scalar the vector side does not need costs nothing --
    # ``Scalars.handle`` folds it and emits no line at all.
    scalar_ops = (set(Scalars.BINOPS) | set(Scalars.UNOPS)
                  | set(Scalars.NILOPS) | {"var_assign", "create_var"})
    # Taken from the *kernel's* stream, not from the cube half: a slice records
    # its bounds on the tensor it produces rather than in the instruction's
    # kwargs, so ``prune_unused_vars`` cannot see that the fill's destination
    # row is live and drops its definition from both sides. AscendC never
    # notices -- it inlines a temp var's expression at its use -- but the
    # bridge renders the bare name and PyPTO Pro rejects it.
    carried = {id(i) for i in instructions if i.opname in scalar_ops}
    # A scalar read out of GM is part of that sub-program too. Carrying the
    # arithmetic but not the load leaves the vector side holding the
    # declaration with no assignment -- ``blk = 0`` -- and nothing says so:
    # paged decode assembles a key tile out of cache blocks whose physical
    # index is a ``block_table`` read, so every relocated half read block 0 of
    # the pool instead of its own. Measured on the 950 2026-08-25: exact at one
    # key tile, wrong from two up, with the same trace AscendC runs correctly.
    #
    # GM sources only. An on-chip ``GetValueFrom`` reads a tile the cube owns,
    # and the vector core must not. Like the arithmetic above, a carried read
    # the vector side does not need costs nothing: the GM form binds a name to
    # a subscript expression and emits no line.
    gm_reads = {id(i) for i in instructions
                if i.opname == "GetValueFrom"
                and getattr(i.kwargs.get("src"), "__class__", None)
                is not None
                and i.kwargs["src"].__class__.__name__ == "GMTensor"}
    carried |= gm_reads
    # And the handle the window is a slice of. A tile handle is per section --
    # each one takes its own slot from the group -- so the vector half needs a
    # ``get_buf`` of its own, and it has to land on the slot the cube half is
    # on. That holds only if the vector half rotates the buffer exactly as
    # often as the cube does, so *every* ``get_buf`` on the destination buffer
    # is carried, not just the fill's own: carrying one of two rotations puts
    # the two sections a slot apart from the second task onwards, which is a
    # wrong answer with nothing to say so. With all of them carried the two
    # streams hold the same rotation sequence, and the ``_cross_side`` fold in
    # the emitter pulls both next() calls to the block prefix they share.
    getbufs = {id(i) for i in instructions if i.opname == "get_buf"
               and i.kwargs["buf"].name in _reloc_bufs}
    carried |= getbufs
    # And the control flow the fill sits inside. ``prune_empty_blocks`` dropped
    # the loop from the vector stream while it had nothing in it, and a
    # rendezvous the cube runs once per trip against a vector that runs it once
    # per task is a hang, not a slowdown: SparseFlashAttention's dense schedule
    # fills its query tile inside ``for row in range(valid_seq)``.
    openers = {"start_loop", "start_micro_loop", "start_if"}
    middles = {"start_elif", "start_else"}
    closers = {"end_loop", "end_if"}
    need, stack = set(), []
    for n, i in enumerate(instructions):
        op = i.opname
        if op in openers:
            stack.append([n])
        elif op in middles:
            if stack:
                stack[-1].append(n)
        elif op in closers:
            if stack:
                block = stack.pop() + [n]
                if any(x in need for x in block):
                    need.update(block)
        elif id(i) in relocated or id(i) in getbufs:
            for block in stack:
                need.update(block)
    carried |= {id(instructions[n]) for n in need}
    # And the slice that names the destination window. A tile handle is per
    # section -- each one takes its own slot from the group -- so a slice
    # registered only in the cube pass makes the vector section insert into the
    # *cube's* handle. Only the fill's own operands are carried: ``get_buf``
    # and the rest move a DBuff cursor, and a second consumer of that would
    # rotate the vector section onto the wrong slot.
    operands = {id(i.kwargs.get(k)) for i in instructions if id(i) in relocated
                for k in ("dst", "src") if i.kwargs.get(k) is not None}
    # The carried GM reads name slices of their own -- ``block_table[b:b+1]``
    # -- and a slice registered only in the cube pass leaves the vector side
    # without coordinates for it.
    operands |= {id(i.kwargs["src"]) for i in instructions if id(i) in gm_reads}
    carried |= {id(i) for i in instructions
                if i.opname in ("slice_tensor", "slice_gm_tensor")
                and id(i.kwargs.get("out")) in operands}
    # ``vec`` is a subsequence of the kernel's stream by identity (the control
    # flow instructions are the *same objects* in both), so rebuilding it from
    # the stream is what keeps the fills in program order.
    seen = {id(i) for i in vec}
    vec = [i for i in instructions
           if id(i) in seen or id(i) in relocated or id(i) in carried]
    return cube, vec, relocated


def free_crosscore_events(instructions):
    """Two cross-core event ids the kernel's own handshakes do not use."""
    used = set()
    for inst in instructions:
        op = inst.opname
        if op not in CROSSCORE:
            continue
        fid = inst.kwargs.get("flag_id", 0)
        if op in ("cube_ready", "wait_cube"):
            used.add(2 * fid)
        elif op in ("vec_ready", "wait_vec"):
            used.add(2 * fid + 1)
        else:
            used.add(fid)
    # PyPTO Pro's cross-core space is [0, 16). Falling back on a used id would
    # be a hang, not a slowdown, so an exhausted space is refused instead.
    free = [e for e in range(16) if e not in used]
    return tuple(free[:2]) if len(free) >= 2 else ()


# --------------------------------------------------------------------------- kernel
def transpile_kernel(kern, out_name, gaps, instructions=None, sync=None,
                     side="vector", side_streams=None, gm_row_pitch=None,
                     gm_layout=None, auto_mutex=None, grid_only_cube=False, mask_spill=None,
                     reg_spill=None,
                     nz_stage_bytes=NZ_STAGE_BYTES, relocated=None,
                     relocate_events=(0, 1), chunked_publish=False,
                     mutex_depth=None, hoist_invariant_scalars=False,
                     merge_siblings=False, mutex_aliases=None):
    """Emit one ``@pl.jit`` kernel.

    ``instructions`` defaults to the kernel's own stream. The explicit-sync
    path passes the side stream that ``insert_auto_sync`` has already been
    through, because that is where the event instructions live.

    ``sync`` is a ``SyncEmitter``, a ``{side: SyncEmitter}`` mapping, or
    ``None``. With one, the kernel declares ``auto_mutex=False`` and every
    handshake is translated; without one, ``auto_mutex=True`` owns
    synchronisation and the markers are dropped. A mix kernel needs the mapping
    because its two sections run on different cores: the flag ids come from two
    pools and each section drains its own.
    """
    if side_streams is None:
        side_streams = [
            (side, list(kern.instructions if instructions is None else instructions)),
        ]
    # Instructions the caller has handed to the vector section although they
    # belong to the cube's stream too -- see ``relocate_window_fills``.
    relocated = set(relocated or ())
    # The launch parameters this kernel was traced with. They are the witness,
    # not a promise -- but a *specialised* kernel (one dtype, one head
    # dimension) is dispatched with no other value, so pinning them is what
    # lets a pitch written as a Python constant compare equal to the same
    # pitch written as the parameter. Only plain ints: a shape Var the trace
    # folded to something else would pin a lie.
    param_pin = {n: int(v.value)
                 for n, v in (getattr(kern, "_last_bound_args", None)
                              or {}).items()
                 if v.__class__.__name__ == "Var"
                 and isinstance(getattr(v, "value", None), int)}
    # The prescans below want to see every buffer the kernel touches, whichever
    # side ends up using it: a tile group is declared once and both sections
    # take slots from it.
    stream = [inst for _, part in side_streams for inst in part]
    # How many presets each cross-core flag arms with, straight off the mutex
    # the kernel declared -- see the CROSSCORE handler for why the number is
    # load-bearing in both directions.
    _cc_depth = {m.flag_id: getattr(m, "depth", 1)
                 for m in getattr(kern, "crosscore_mutex", ())
                 if getattr(m, "flag_id", None) is not None}
    # A kernel whose declaration overruns its own handoff buffers can say so
    # from its binding rather than from the shared kernel source, which the
    # AscendC target reads too -- ``mutex_depth`` is an int for every flag or
    # a ``{flag_id: depth}`` mapping, and only ever caps.
    if isinstance(mutex_depth, int):
        _cc_depth = {f: min(d, mutex_depth) for f, d in _cc_depth.items()}
    elif mutex_depth:
        _cc_depth = {f: min(d, mutex_depth.get(f, d))
                     for f, d in _cc_depth.items()}
    loop_vars = []
    # A cube stream never asks for the cross-arm rule: pinning a scalar the
    # mmad mapping needs to fold stops it proving an N-subtile loop runs once,
    # and the matmul silently disappears.
    _has_mmad = any(i.opname == "mmad" for i in stream)
    sc = Scalars(plan_materialised_scalars(
                     stream, aggressive=False, cross_arm=not _has_mmad,
                     hoist_invariant=hoist_invariant_scalars),
                 lambda line: emit(line), gaps=gaps,
                 wide_anchor="pl.get_block_idx()")
    gm_views, ub_views, tiles, groups = {}, {}, {}, {}
    gm_rank = {}
    # ---- flat GM -> 2-D view plan ------------------------------------
    # PyPTO Pro's load/store take element coordinates *per tensor axis*; the
    # row pitch comes entirely from the tensor's own shape. A kernel that
    # passes flat 1-D GM and strides in scalars (mla) therefore cannot use a
    # 1-D parameter: the DMA has no pitch and reads the tile's declared width
    # off the end of the buffer (box: S=1 survives, S=64 device-faults).
    # Every such GM gets ONE pitch from the ops that touch it; the parameter
    # is emitted 2-D, the host wrapper reshapes to [-1, pitch], and every
    # coordinate splits into [flat // pitch, flat % pitch].
    # ---- "is this scalar at most one?" -------------------------------
    # A burst count of one is the difference between one ``pl.load`` and a
    # loop, and a Var's trace-time ``value`` cannot answer it: EasyASC's slice
    # inference writes ``n_burst = Var((a + 1) - a)`` for an ``a:a+1`` window,
    # where one is structural, and a kernel writes ``n_burst = Var(rows //
    # burst_rows)``, where one is whatever this witness happened to produce.
    # Reading the hint for the second kind collapses a multi-burst copy to its
    # first burst with nothing said -- adaptive_avg_pool_3d's global-pool route
    # traces its fused row count as 1 precisely because the witness leaves that
    # route switched off.
    #
    # So prove it instead, from the scalar's own definition. ``_var_def`` maps
    # a name to the single instruction that writes it (a name written twice --
    # a slot counter, a loop-carried accumulator -- has no single definition
    # and stays opaque), and ``_linear`` folds the additive part of the
    # definition graph into ``{leaf: coefficient} + constant``. That is enough
    # for ``(a + 1) - a`` to cancel to 1 without evaluating ``a``.
    _var_def, _var_multi = {}, set()
    for _finst in stream:
        _wv = _finst.kwargs.get("out")
        if _wv is None or not hasattr(_wv, "name"):
            continue
        if _finst.opname == "create_var":
            # The declaration only counts as a definition when nothing
            # assigns over it; ``_var_def`` keeps the later writer.
            _var_def.setdefault(_wv.name, _finst)
            continue
        if _wv.name in _var_def and _var_def[_wv.name].opname != "create_var":
            _var_multi.add(_wv.name)
        _var_def[_wv.name] = _finst

    _leaf_obj = {}

    def _linear(v, depth=0):
        """``(terms, constant)`` for ``v``, terms keyed by opaque leaf name."""
        if isinstance(v, bool):
            return None
        if isinstance(v, int):
            return ({}, v)
        name = getattr(v, "name", None)
        if name is None or depth > 24:
            return None
        _leaf_obj[name] = v
        opaque = ({name: 1}, 0)
        if name in _var_multi:
            return opaque
        inst = _var_def.get(name)
        if inst is None:
            return opaque                      # kernel parameter, loop index
        k = inst.kwargs
        if inst.opname == "create_var":
            init = k.get("init_value")
            return ({}, init) if isinstance(init, int) else opaque
        if inst.opname == "var_assign":
            return _linear(k.get("src"), depth + 1)
        if inst.opname in ("var_add", "var_sub"):
            lhs, rhs = _linear(k.get("a"), depth + 1), _linear(k.get("b"), depth + 1)
            if lhs is None or rhs is None:
                return opaque
            sign = 1 if inst.opname == "var_add" else -1
            terms = dict(lhs[0])
            for t, c in rhs[0].items():
                terms[t] = terms.get(t, 0) + sign * c
                if terms[t] == 0:
                    del terms[t]
            return (terms, lhs[1] + sign * rhs[1])
        if inst.opname == "var_mul":
            lhs, rhs = _linear(k.get("a"), depth + 1), _linear(k.get("b"), depth + 1)
            if lhs is None or rhs is None:
                return opaque
            if not lhs[0]:
                lhs, rhs = rhs, lhs            # keep the scaled side on the left
            if rhs[0]:
                return opaque                  # leaf * leaf is not linear
            return ({t: c * rhs[1] for t, c in lhs[0].items()}, lhs[1] * rhs[1])
        return opaque

    def _at_most_one(v):
        """Does this scalar provably never exceed one?

        Two proofs, and both appear as burst counts: a value that folds to a
        constant <= 1, and ``Min(1, x)`` -- what a kernel writes for "this
        item's last row, if it has one". Neither reads a traced value.
        """
        lin = _linear(v)
        if lin is not None:
            terms, const = lin
            if not terms and isinstance(const, int):
                return const <= 1
            # ``base + Min(1, x) - base``: the cancellation leaves one leaf
            # standing alone, and that leaf is what the bound is about.
            if len(terms) == 1 and const == 0:
                leaf, coeff = next(iter(terms.items()))
                if (coeff == 1 and leaf in _leaf_obj
                        and leaf != getattr(v, "name", None)):
                    return _at_most_one(_leaf_obj[leaf])
        name = getattr(v, "name", None)
        inst = _var_def.get(name) if name and name not in _var_multi else None
        if inst is not None and inst.opname == "var_assign":
            return _at_most_one(inst.kwargs.get("src"))
        if inst is not None and inst.opname == "Min":
            return (_at_most_one(inst.kwargs.get("a"))
                    or _at_most_one(inst.kwargs.get("b")))
        return False

    _f2d_slice_base = {}
    _f2d_rank = {}
    _f2d_flat = set()        # GM whose declared shape is one flat run
    _f2d_ub_rows = {}        # UB tensor name -> rows its buffer declares
    gm_flat2d = {}           # base name -> pitch expression text
    gm_flat2d_pitch = gm_flat2d
    for _finst in stream:
        _fop, _fk = _finst.opname, _finst.kwargs
        if _fop in BUF_DECL_OPS or _fop == "create_tensor":
            _b = _fk.get("val")
            if _b is not None and getattr(_b, "shape", None):
                # A run-time row count is not one row. Only a literal 1 lets a
                # pad copy skip the row coordinate, so anything the trace does
                # not pin -- a ``Var``-shaped L1 weight plane, say -- has to
                # take the shaped branch rather than crash the int().
                _rows = _b.shape[0]
                _f2d_ub_rows[_b.name] = (
                    int(_rows) if isinstance(_rows, int) else 0)
        elif _fop == "get_buf":
            _f2d_ub_rows[_fk["out"].name] = _f2d_ub_rows.get(_fk["buf"].name, 1)
        elif _fop in ("slice_tensor", "reinterpret"):
            _o = _fk.get("out") or _fk.get("dst")
            if _o is not None:
                _f2d_ub_rows[_o.name] = _f2d_ub_rows.get(_fk["src"].name, 1)
        if _fop in ("create_gm_tensor", "split_workspace"):
            _t = _fk["val"]
            _f2d_rank[_t.name] = len(_t.shape)
            # ``[N]`` and ``[1, N]`` are the same buffer. EasyASC's attention
            # kernels spell a flat GM the first way and every vec_only kernel
            # spells it the second, so recognising only the first left the
            # 2-D plan unreachable for most of the corpus -- and a pad copy
            # that advances one *row* per burst then had no row to advance.
            if len(_t.shape) == 1 or (len(_t.shape) == 2 and _t.shape[0] == 1):
                _f2d_flat.add(_t.name)
        elif _fop in ("slice_gm_tensor", "reshape_gm_tensor"):
            _src = _fk["src"].name
            _f2d_slice_base[_fk["out"].name] = _f2d_slice_base.get(_src, _src)
    # The pitch is contract knowledge -- the trace freezes the pad DMA's byte
    # extents and only nd2nz carries N_src, so the binding names each flat
    # GM's row pitch as a kernel-parameter expression. Any 1-D GM a 2-D DMA
    # touches without a declared pitch is a gap, never a silent flat load.
    # The same declaration serves a *shaped* base: a GM the kernel reshapes is
    # split back onto the base's axes with the extents the trace froze, and a
    # trace freezes an int. Where the real trailing extent is a launch
    # parameter -- an NMS suppression row is ``row_words`` wide, and that grows
    # with N -- the literal is right only for the witness. Naming the base in
    # ``gm_row_pitch`` replaces it with the parameter expression.
    # A GM tensor whose *bytes* are already fractal is declared ``pl.NZ``, and
    # then a Mat destination takes the NZ2NZ load rather than a repack. Only the
    # binding knows: the trace records a plain strided ``gm_to_l1``, which says
    # the source needs no conversion but not what layout it is in.
    gm_layout = {k: str(v).upper() for k, v in (gm_layout or {}).items()}
    _bad_layout = sorted(set(gm_layout.values()) - {"ND", "NZ", "ZN", "DN"})
    if _bad_layout:
        raise ValueError(f"gm_layout: unknown layout(s) {_bad_layout}")

    gm_base_pitch = {}
    for _fname, _fexpr in (gm_row_pitch or {}).items():
        if _fname in _f2d_flat:
            gm_flat2d[_fname] = f"({_fexpr})"
        else:
            gm_base_pitch[_fname] = f"({_fexpr})"
    for _finst in stream:
        _fop, _fk = _finst.opname, _finst.kwargs
        _gmt = _ubt = None
        if _fop in ("gm_to_l1_nd2nz", "gm_to_l1_dn2nz"):
            _gmt = _fk.get("src")
        elif _fop == "ub_to_gm_pad":
            _gmt, _ubt = _fk.get("dst"), _fk.get("src")
        elif _fop == "gm_to_ub_pad":
            _gmt, _ubt = _fk.get("src"), _fk.get("dst")
        if _gmt is None:
            continue
        # A pad copy into or out of a *one-row* tile never needs a row
        # coordinate. Its lowering is a single ``pl.load``/``pl.store`` or the
        # burst loop, and both put the whole address in the last coordinate:
        # the loop advances it by ``burst_len + stride``, which is the address
        # DataCopyPad itself computes, and a flat tensor has exactly that one
        # coordinate. Demanding a pitch there refuses a copy the target
        # expresses exactly -- dynamic_quant stages its ``[rows, width]``
        # matrix through a flat band and reached the gate on all three of its
        # GM tensors. A multi-row tile is the case the pitch exists for: it
        # takes the shaped two-dimensional branch below, whose ``[row,
        # column]`` a flat tensor cannot supply.
        if _ubt is not None and _f2d_ub_rows.get(_ubt.name, 1) == 1:
            continue
        _fname = getattr(_gmt, "name", None)
        _base = _f2d_slice_base.get(_fname, _fname)
        if _f2d_rank.get(_base, 0) == 1 and _base not in gm_flat2d:
            gaps.append(f"kernel:{_fop} on flat 1-D GM {_base} without a "
                        "binding gm_row_pitch entry")

    def _gm2d_coords(base, off):
        # Split a flat offset into [row, col] against the base's pitch. Only
        # flat GM bases the scan planned for; everything else passes through.
        # A ``[1, N]`` base arrives as ``["0", flat]`` -- the leading axis is
        # the literal row 0 of a one-row tensor, so the flat run is entirely
        # in the column coordinate and that is what splits.
        if base not in gm_flat2d or off is None:
            return off
        if len(off) == 1:
            flat = off[0]
        elif len(off) == 2 and str(off[0]) == "0":
            flat = off[1]
        else:
            return off
        if gm_layout.get(base) == "NZ":
            # PyPTO Pro addresses a 2-D tensor as ``row * cols + col`` whatever
            # its layout, and an NZ tensor's ``cols`` is the whole buffer
            # divided by the fractal height -- not a pitch any kernel can name.
            # So the flat offset rides the column and the row stays 0, which is
            # exactly the address the trace computed.
            return ["0", f"({flat})"]
        ptext = gm_flat2d[base]
        f = f"({flat})"
        return [f"{f} // {ptext}", f"{f} % {ptext}"]

    # A ``reshape_gm_tensor`` view keyed by its own name: the shape the kernel
    # indexes it with, and the shape the host actually passes. The buffer is
    # the same bytes either way, so the only thing to lower is the coordinate.
    gm_reshape = {}

    def _bare(text):
        """A rendered extent stripped of the parentheses rendering added."""
        t = str(text).replace(" ", "")
        while t.startswith("(") and t.endswith(")"):
            depth = 0
            for i, ch in enumerate(t):
                depth += (ch == "(") - (ch == ")")
                if depth == 0 and i < len(t) - 1:
                    return t          # ``(a)+(b)`` -- the pair is not outermost
            t = t[1:-1]
        return t

    def _reshape_coords(view, off):
        """Re-express a coordinate in a reshaped GM view on the base's axes.

        EasyASC's ``GMTensor.reshape`` is a pure re-declaration -- same buffer,
        same element order -- so a coordinate converts by flattening it against
        the view's own trailing extents and splitting the result against the
        base's. Both shapes are rendered expressions, so a reshape whose
        extents are runtime scalars converts at runtime too.
        """
        plan = gm_reshape.get(view)
        if plan is None or not off:
            return off
        vshape, bshape = plan
        if len(off) != len(vshape) or not bshape:
            return off
        # The flatten and the split cancel when the two shapes agree on every
        # extent below the first. PyPTO computes an address linearly --
        # ``sum(coord[a] * prod(bshape[a+1:]))`` -- and the flat offset is
        # ``sum(coord[a] * prod(vshape[a+1:]))``, so equal trailing extents
        # make the round trip the identity and the coordinate passes through.
        # Worth recognising rather than emitting: the general form is a
        # division and a remainder per DMA issue, and this is the shape a
        # re-declaration takes when it exists to *name* a pitch the trace
        # froze wrong -- the host hands over a tensor of the view's shape.
        if (len(vshape) == len(bshape)
                and [_bare(d) for d in vshape[1:]] == [_bare(d) for d in bshape[1:]]):
            return off
        flat, stride = None, None
        for axis in range(len(vshape) - 1, -1, -1):
            term = str(off[axis]) if stride is None else f"({off[axis]}) * {stride}"
            flat = term if flat is None else f"{flat} + {term}"
            stride = (f"{vshape[axis]}" if stride is None
                      else f"({stride}) * ({vshape[axis]})")
        # A single-axis base is already flat; anything wider peels its extents
        # off the right, which is C order and therefore EasyASC's own.
        if len(bshape) == 1:
            return [f"({flat})"]
        coords, rest = [], f"({flat})"
        for axis in range(len(bshape) - 1, 0, -1):
            coords.append(f"{rest} % ({bshape[axis]})")
            rest = f"({rest} // ({bshape[axis]}))"
        coords.append(rest)
        return list(reversed(coords))

    tile_shape, tile_span = {}, {}
    gm_params, body, decls = [], [], []
    indent = 2
    ub_addr = mutex_id = tile_seq = 0
    shared_vf_mutex = None
    shared_win_mutex = None
    space_addr = dict.fromkeys(MEM_SPACE, 0)
    taken = set()
    scratch_groups = {}

    declared, ub_origin, ub_offset = {}, {}, {}
    ub_span_val = {}
    ub_step1 = {}
    # A tile that a pad copy addresses at a non-zero offset -- in *any*
    # dimension -- can never carry a valid shape of its own.
    # ``pl.set_validshape(tile, ...)`` is sticky and it is the tile's, not the
    # view's: once the parent says it is one row tall, every later
    # ``pl.load``/``pl.store`` through ``tile[1:2, ...]`` is silently dropped
    # -- no error, the destination rows simply keep whatever they held. A
    # second ``set_validshape`` on the view does not undo it. Measured on the
    # 950 (probes e04-e07, 2026-08-15): parent shape set => row 1 dead; no
    # parent shape, every transfer through its own window with its own valid
    # shape => all rows correct, at a width narrower than the declared one,
    # and across a rotating two-slot group.
    #
    # The column case is the same defect and answers louder. paged decode's
    # flash state is one ``[1, 64]`` tile holding the row maxima at lane 0 and
    # the row sums at lane 32; the whole-tile transfer pins the parent to
    # ``[1, rows]`` and the lane-32 window then sits entirely outside it. The
    # 950 reports "the address for MTE2 to read UB and MTE3 to read L1/UB is
    # out of bounds" on all 32 vector cores (2026-08-25) -- not a dropped
    # transfer this time, a fault. Keying the rule on the row offset alone let
    # it through, so it keys on every dimension.
    #
    # So find those roots up front and address them only through windows.
    _root_of, _view_off = {}, {}
    for inst in stream:
        if inst.opname in ("slice_tensor", "reinterpret"):
            _src = getattr(inst.kwargs.get("src"), "name", None)
            _out = getattr(inst.kwargs.get("out") or inst.kwargs.get("dst"),
                           "name", None)
            if _src is not None and _out is not None:
                _root_of[_out] = _root_of.get(_src, _src)
                if inst.opname == "slice_tensor":
                    _view_off[_out] = inst.kwargs.get("offset") or []
    offset_windowed = set()
    for inst in stream:
        if inst.opname not in ("gm_to_ub_pad", "ub_to_gm_pad"):
            continue
        _n = getattr(inst.kwargs.get(
            "dst" if inst.opname == "gm_to_ub_pad" else "src"), "name", None)
        _o = _view_off.get(_n) or []
        # A ``Var`` offset has no compile-time value, and ``None != 0`` puts it
        # in the set: an offset the bridge cannot prove is zero is one it has
        # to assume is not.
        if any(getattr(_v, "value", _v) != 0 for _v in _o):
            offset_windowed.add(_root_of.get(_n, _n))
    buf_of_tensor, sliced, buf_used = {}, set(), set()
    for inst in stream:
        if inst.opname == "get_buf":
            buf_of_tensor[inst.kwargs["out"].name] = inst.kwargs["buf"].name
            buf_used.add(inst.kwargs["buf"].name)
        elif inst.opname in ("slice_tensor", "reinterpret"):
            key = "src"
            src = inst.kwargs[key].name
            out = getattr(inst.kwargs.get("out") or inst.kwargs.get("dst"), "name", None)
            if src in buf_of_tensor:
                if inst.opname == "slice_tensor":
                    sliced.add(buf_of_tensor[src])
                if out is not None:
                    buf_of_tensor[out] = buf_of_tensor[src]

    # Which mmad operand each cube buffer ends up feeding. The two frameworks
    # orient the right-hand operand differently -- EasyASC's ``mmad`` takes
    # ``src_b`` as [N, K] while PyPTO Pro's ``pl.matmul`` takes ``rhs`` as
    # [K, N] (its own k04_matmul declares the B tile ``[TILE_K, TILE_N]``) --
    # so every tile on the B side has to be transposed relative to EasyASC:
    # the declared shape, the load order, and the valid extents all swap.
    # Checked on the 950: with EasyASC's orientation carried over unchanged the
    # product is finite, plausible and wrong; with the swap it is exact to fp16
    # rounding.
    b_side, b_transposed, a_transposed = set(), set(), set()
    # EasyASC declares the implicit ``_l0a`` / ``_l0b`` fragments as ``half``
    # whatever the kernel's dtype is, and AscendC simply reinterprets them.
    # PyPTO Pro type-checks the move: a bf16 ``Mat`` tile into a ``half``
    # ``Right`` tile is a compile error deep in TMov. Take the operand's dtype
    # from the L1 tile that actually feeds it.
    # ... and with a fixed [128, 128] shape, which only matched by luck for the
    # kernels whose tile is 128 square. The fp32 family tiles 64x64x128, so its
    # L1 tile is [64, 128] and the move into a [128, 128] fragment is refused.
    # Both the dtype and the shape come from the L1 tile that feeds it.
    buf_shape = {}
    for inst in stream:
        if inst.opname in BUF_DECL_OPS or inst.opname == "create_tensor":
            buf = inst.kwargs.get("val")
            if buf is not None and getattr(buf, "shape", None) is not None:
                buf_shape[buf.name] = list(buf.shape)

    # PyPTO Pro's matmul writes a whole Acc tile. After the trace-time splitn
    # expansion (shortcuts/matmul.py under target=pypto) every sub-column mmad
    # carries a *static* ``dst_col0``, so an L0C that receives more than one
    # column block is declared one Acc tile per block and the export fans out
    # over the same blocks. ``slice_root`` resolves a slice chain to the
    # tensor it was cut from -- create_tensor L0Cs are not DBuffs, so
    # ``buf_of_tensor`` never learns about them.
    slice_root = {}
    for inst in stream:
        if inst.opname == "slice_tensor":
            o = inst.kwargs.get("out") or inst.kwargs.get("dst")
            src = inst.kwargs.get("src")
            if o is not None and src is not None:
                slice_root[o.name] = slice_root.get(src.name, src.name)
    l0c_cols = {}
    for inst in stream:
        if inst.opname != "mmad":
            continue
        c0 = inst.kwargs.get("dst_col0", 0)
        if not isinstance(c0, int):
            continue
        dname = inst.kwargs["dst"].name
        # ``buf_of_tensor`` already follows a slice back to the DBuff it came
        # out of, so it answers first: an L0C that is a DBuff has to be keyed
        # by the buffer, not by the per-slot tensor the trace happened to
        # name, or every rotation looks like a different accumulator. A
        # resident ``Tensor`` L0C has no entry and falls through to the slice
        # root, which is what it was keyed by before.
        base = buf_of_tensor.get(dname, slice_root.get(dname, dname))
        l0c_cols.setdefault(base, set()).add(c0)
    l0c_split = {}
    for base, cs in l0c_cols.items():
        cols = sorted(cs)
        if len(cols) < 2:
            continue
        step = cols[1] - cols[0]
        if step <= 0 or any(b - a != step for a, b in zip(cols, cols[1:])):
            gaps.append(f"kernel:mmad column blocks on {base} are not "
                        f"evenly spaced: {cols}")
            continue
        l0c_split[base] = cols
    l0c_slots = {}
    # A *DBuff* L0C takes the column blocks as alias groups over its own
    # storage rather than as independent accumulators. The two forms exist
    # for the same reason and differ in one thing: a resident tensor's drain
    # can fan out over the block tiles, but a DBuff's rotates, and the drain
    # reads the whole declared width in one ``pl.move`` -- which is what
    # AscendC does too, one ``l0c_to_ub`` of the whole accumulator. So the
    # blocks stay addressable for the mmad and invisible to everything else.
    l0c_alias_groups = {}     # (dbuff name, col0) -> group variable
    l0c_alias_tiles = {}      # dbuff name -> {col0: tile variable}
    group_addr = {}
    group_mutex = {}
    # Retyped views that need a tile of their own rather than riding the one
    # they alias. An *inline* compute op takes its element width from the
    # register it fills, so a re-view can share the tile. Three readers cannot,
    # and for the same reason: they read the width off the tile's *declared*
    # dtype. A DMA takes its element size from it -- ``pl.store`` refused the
    # half/float pair outright -- and a VF the kernel hands the view to takes
    # its **offsets** from it: ``vf.load_align(tile, off)`` and
    # ``vf.store_align(tile + off, ...)`` both count the tile's own elements.
    # A 64-bit staging tile passed to an int32 gather as
    # ``exp.reinterpret(DT.int)`` therefore stored its second register 64
    # *int64* elements along instead of 64 words: group 0 landed, every group
    # after it left the words it should have written holding whatever UB had,
    # and nothing said so. (The gather itself is not the reason -- ``vf.gather``
    # takes its width from the destination register, which the seed above pins.)
    retype_own = set()
    _retyped = {}
    # base buffer -> {dtype name: declared shape}, for the views whose base is
    # rotated: a double-buffered alias has to advance with the buffer it
    # aliases, so its ``next()`` is emitted beside the base's rather than once.
    retype_plan = {}
    for _rinst in stream:
        if _rinst.opname == "reinterpret":
            _rk = _rinst.kwargs
            if _rk["dst"].dtype.name != _rk["src"].dtype.name:
                _retyped[_rk["dst"].name] = (_rk["src"].name,
                                             _rk["dst"].dtype.name,
                                             list(_rk["dst"].shape))
        else:
            _users = ()
            if _rinst.opname in ("gm_to_ub_pad", "ub_to_gm_pad"):
                _users = (_rinst.kwargs["dst" if _rinst.opname == "gm_to_ub_pad"
                                        else "src"],)
            elif _rinst.opname in ("GetValueFrom", "SetValueTo"):
                # A scalar read takes its element width from the tile's
                # declared dtype too, and ``pl.getval`` is where that bites
                # hardest: it does not reinterpret, it *converts*. NMS writes
                # an fp32 to UB and reads the slot back through
                # ``reinterpret(..., DT.uint32)`` to look at its sign bit --
                # how it decides a negative-zero denominator -- and got a
                # converted number instead of the bit pattern.
                # UnsortedSegmentSum is the same defect the other way round:
                # an fp16 row block widened into ``reinterpret(row_ub,
                # DT.float)`` and scatter-added element by element rode the
                # int32 tile, so every fp32 bit pattern arrived as a number
                # near 1e9 -- right sign, ~10^9 too large, fp16 output all
                # infinities. Neither said a word.
                _users = (_rinst.kwargs["src"],)
            elif _rinst.opname == "call_micro":
                _users = tuple(_a for _a in _rinst.kwargs["args"]
                               if _a.__class__.__name__ == "Tensor")
            elif _rinst.opname in ("GetValueFrom", "SetValueTo"):
                # A scalar read is the third consumer that takes its width off
                # the tile. ``pl.getval(tile, i)`` steps by the *tile's* dtype,
                # so a float view of an int32 staging block read through the
                # base tile returns the word converted, not reinterpreted: a
                # 1.0f weight comes back as 1065353216.0 and every product is
                # off by 1e9. The simulator hides it -- it reinterprets.
                _users = (_rinst.kwargs["src"],)
            elif _rinst.opname in _SORT_TILE_ARGS:
                # A sort instruction states its operand types outright --
                # ``TSORT32`` static-asserts the index tile is ``uint32_t`` --
                # and reads them off the declared dtype, exactly as a DMA
                # does. A kernel that writes lane indices through an int32
                # view and sorts through the uint32 one reached the assert
                # with the int32 tile.
                _users = tuple(_rinst.kwargs.get(_k)
                               for _k in _SORT_TILE_ARGS[_rinst.opname])
            for _ub in _users:
                _rn = getattr(_ub, "name", None)
                for _cand in (_rn, slice_root.get(_rn), buf_of_tensor.get(_rn)):
                    if _cand in _retyped:
                        retype_own.add(_cand)
                        _src, _dt, _shape = _retyped[_cand]
                        _base = slice_root.get(_src,
                                               buf_of_tensor.get(_src, _src))
                        retype_plan.setdefault(_base, {})[_dt] = _shape
    # Which alias tile each rotated base is currently on, refreshed wherever
    # the base's own ``next()`` lands.
    retype_group = {}
    retype_cur = {}
    # One-element box so the op loop can rebind it: set by ``atomic_add``,
    # cleared by ``atomic_end``, read by every store emitted in between.
    atomic_mode = [None]

    # ``l0c_to_ub`` into a shifted window of a UB tensor: ``pl.move`` cannot
    # offset its destination, but it does honor the dst tile's declared row
    # pitch (sub 0 of the same drain pattern lands correctly through the base
    # tile). Each distinct static window therefore becomes an *alias group* --
    # same shape and dtype as the base, addrs = base + (row*cols + col)*bytes
    # -- and a move through it writes exactly the window, at the base pitch.
    # The declared extent of a shifted alias overshoots the base tensor's end
    # by the offset; the move's validshape never reaches the overshoot, and
    # the kernel's own cube/vector flags order window writes against base
    # reads exactly as they ordered base-tile writes.
    #
    # ``ub_to_l1_nz`` publishes a UB block the vector core already wrote in
    # fractal-Z order, so there is no ND->NZ conversion to do -- only the
    # placement, which is ``pl.insert``. What the source cannot say in PyPTO
    # Pro is its *fractal-column stride*: an NZ tile's columns sit its own
    # 16-aligned row count apart, and a carrier like MLA's is deliberately one
    # datablock wider than that to miss a UB bank conflict. One insert per
    # fractal column removes the question -- a single-column source has no
    # stride to disagree about -- so each column becomes its own NZ-declared
    # alias at the element offset AscendC computes for it,
    # ``row0 * C0 + col0 * M_src`` (``build_offset_expr_nz``), and the
    # destination coordinate places it.
    ub_nz_views = {}

    def _static_int(v):
        v = getattr(v, "value", v) if not isinstance(v, int) else v
        return v if isinstance(v, int) else None

    def _nz_publish_plan(inst):
        """(root, dtype, [(element offset, rows)], columns) or None."""
        src = inst.kwargs.get("src")
        if src is None or not getattr(src, "shape", None):
            return None
        rows = _static_int(inst.kwargs.get("m_src"))
        cols = _static_int(inst.kwargs.get("n_src"))
        pitch = _static_int(inst.kwargs.get("M_src"))
        row0 = _static_int(inst.kwargs.get("src_row0", 0))
        col0 = _static_int(inst.kwargs.get("src_col0", 0))
        if None in (rows, cols, pitch, row0, col0):
            return None
        c0 = max(1, 32 // DT_BYTES[src.dtype.name])
        root = buf_of_tensor.get(src.name, slice_root.get(src.name, src.name))
        offsets = [(row0 * c0 + (col0 + j * c0) * pitch, rows)
                   for j in range((cols + c0 - 1) // c0)]
        return root, src.dtype.name, offsets, c0

    for inst in stream:
        if inst.opname != "ub_to_l1_nz":
            continue
        _plan = _nz_publish_plan(inst)
        if _plan is None:
            continue          # the emit branch gaps a non-static publish
        ub_nz_views.setdefault(_plan[0], set()).update(_plan[2])

    ub_windows = {}
    for inst in stream:
        if inst.opname != "l0c_to_ub":
            continue
        _d = inst.kwargs.get("dst")
        _offs = list(getattr(_d, "offset", None) or [])
        if not _offs or all(o == 0 for o in _offs):
            continue
        if len(_offs) != 2 or not all(isinstance(o, int) for o in _offs):
            continue          # the translate branch gaps non-static windows
        # A window of a *rotating* buffer answers to ``buf_of_tensor``: the
        # slice's parent is one ``get_buf`` handle, and there is one handle
        # per call site, so keying on it would declare an alias for a name the
        # declaration loop never sees. The DBuff is the thing that owns
        # storage, and its aliases rotate with it.
        _root = buf_of_tensor.get(_d.name, slice_root.get(_d.name, _d.name))
        ub_windows.setdefault(_root, set()).add((_offs[0], _offs[1]))
    for inst in stream:
        if inst.opname != "l0c_to_ub":
            continue
        _d, _src = inst.kwargs.get("dst"), inst.kwargs.get("src")
        _sroot = slice_root.get(_src.name,
                                buf_of_tensor.get(_src.name, _src.name))
        if _sroot not in l0c_split:
            continue
        _offs = list(getattr(_d, "offset", None) or [0, 0])
        if len(_offs) != 2 or not all(isinstance(o, int) for o in _offs):
            continue
        _droot = buf_of_tensor.get(_d.name, slice_root.get(_d.name, _d.name))
        # A drain of ``l0c[:, a:b]`` fills the destination from *its* column
        # zero: the source window moves, the destination does not. Indexing
        # the destination by the block's absolute Acc column instead put the
        # second half of a split drain 256 columns too far right and gave it
        # a negative valid width. SparseFlashAttention's latent Dv publishes
        # exactly that way (two 256-column halves into one 256-wide tile).
        _srco = list(getattr(_src, "offset", None) or [0, 0])
        _sc0 = (_srco[1] if len(_srco) == 2 and isinstance(_srco[1], int)
                else 0)
        _nval = inst.kwargs.get("N")
        _nval = getattr(_nval, "value", _nval)
        for _c0 in l0c_split[_sroot]:
            _rel = _c0 - _sc0
            if _rel < 0 or (isinstance(_nval, int) and _rel >= _nval):
                continue
            if (_offs[0], _offs[1] + _rel) != (0, 0):
                ub_windows.setdefault(_droot, set()).add(
                    (_offs[0], _offs[1] + _rel))

    # ---- UB -> L1 staging ---------------------------------------------
    # ``ub_to_l1_nd2nz`` is one AscendC helper and, here, a ``pl.move`` plus
    # one ``pl.insert`` per fractal column. The target's own flash-attention
    # kernels spell the layout half the same way: ``pl.move`` rewrites the UB
    # block from ND into a *second* UB tile declared ``layout=pl.NZ``. The
    # placement half is ``pl.insert`` (TINSERT), the only UB->L1 path that
    # takes a ``[row, col]`` offset, and it documents an NZ source.
    #
    # **One insert per fractal column, not one per block.** TINSERT walks the
    # source's fractal columns at the *source's* stride and the destination's
    # at the destination's, and an NZ block's stride is its own 16-aligned row
    # count -- so a block shorter than the L1 buffer lands only its first
    # fractal column and leaves the rest of L1 as it was. Probed on the box
    # 2026-08-15 across (8 -> 16), (32 -> 64) and (64 -> 128) rows: whole-block
    # inserts write 16 of 128 columns, per-column inserts are exact at every
    # row offset. A one-column source has no stride to disagree about, and the
    # destination coordinate picks the column. This is also what the AscendC
    # helper does -- ``UB2L1_ND2NZ`` is a loop of ``nsrc / C0``
    # ``copy_ubuf_to_cbuf`` calls, one per fractal column.
    #
    # The staging group is one slot: the move and its inserts are adjacent and
    # ``auto_mutex`` orders them, and a second slot would cost the same UB
    # again -- 16 KB on the D128 flash body, which has 23 KB left.
    # Two UB->L1 publishes live in this file and ``chunked_publish`` picks
    # between them. This one reserves a whole fractal-Z copy of every source
    # and places it one fractal column at a time: board-probed exact at any
    # row offset, and the right answer whenever the copies fit. The other
    # (``pub_scratch`` / ``nz_chunking``, above) converts a chunk at a time
    # under a byte budget genpkg re-fits, and it exists because they do not
    # always fit -- SparseFlashAttention's dense body wants 81920 B of staging
    # in a kernel with about 3 KB of UB to spare. It is off by default: a
    # whole-block insert lands only its first fractal column when the block is
    # shorter than its destination, which is the very thing the per-column
    # loop below was written to avoid, so a kernel opts in only when the
    # budget leaves it no choice.
    nz_stage = {}          # source root buffer -> (group variable, [column groups])
    nz_stage_spec = {}     # source root buffer -> (shape, dtype name)
    for inst in stream:
        if inst.opname != "ub_to_l1_nd2nz":
            continue
        _s = inst.kwargs.get("src")
        if _s is None or not getattr(_s, "shape", None):
            continue
        _sroot = buf_of_tensor.get(_s.name, _root_of.get(_s.name, _s.name))
        nz_stage_spec[_sroot] = (list(_s.shape), _s.dtype.name)

    # Which sections touch each buffer (by root name). A one-slot UB tile
    # used by a single section never crosses the cube/vector boundary, so it
    # can live as a bare ``pl.make_tile`` and spend no mutex id -- the ids
    # are a hard 0-31 (Ascend C Mutex ISASI) and a qr-sized kernel overflows
    # them with room to spare otherwise.
    sec_of = {}
    _DECL_OPS = ("create_tensor", "create_gm_tensor",
                 "get_buf", "slice_tensor", "slice_gm_tensor", "reinterpret",
                 "create_var", "create_varlist") + BUF_DECL_OPS
    for _sname, _part in side_streams:
        for inst in _part:
            # Declarations ride both streams of a mix kernel by construction;
            # only *uses* say which side actually touches a buffer.
            if inst.opname in _DECL_OPS:
                continue
            # ``call_micro`` carries its operands in a list -- a tensor whose
            # only use on a side is as a VF argument (mla: the cube-written
            # score read back by the softmax VFs) must still count as touched
            # there, or that section never takes its ``.next()`` and the VF
            # call references a tile bound in the other section's scope.
            for v in inst.kwargs.values():
                for item in (v if isinstance(v, (list, tuple)) else (v,)):
                    n = getattr(item, "name", None)
                    if not n:
                        continue
                    root = buf_of_tensor.get(n, slice_root.get(n, n))
                    sec_of.setdefault(root, set()).add(_sname)

    # UB tensors only VF code ever touches stay bare ``pl.make_tile``:
    # the V pipe is program-ordered and ``vf.mem_bar`` covers VST->VLD, so
    # they need no auto_mutex handshake and spend no mutex id. Anything a
    # DMA (or any other engine) touches must live in a group -- auto_mutex
    # orders cross-pipe access through the group mutex, and a VF-written
    # bare tile DMA'd out reads as uninitialised UB on the box.
    ub_engine_touched = set()
    for _pinst in stream:
        if _pinst.opname in ("call_micro",) + _DECL_OPS:
            continue
        for _v in _pinst.kwargs.values():
            for _item in (_v if isinstance(_v, (list, tuple)) else (_v,)):
                _n = getattr(_item, "name", None)
                if _n:
                    _r = buf_of_tensor.get(_n, slice_root.get(_n, _n))
                    ub_engine_touched.add(_r)

    l0_dtype, l0_shape = {}, {}
    # A kernel can feed the same L0 operand from L1 tiles of different
    # geometry (qrd: w_uq_qr's [384, 128] and w_uk's [256, 128] both go
    # through ``_l0b``). PyPTO Pro checks the move against the fragment's
    # declared TileType, so one group cannot serve both -- each distinct
    # (shape, dtype) becomes its own group and every get_buf slot picks the
    # group of the L1 tile that will actually feed it.
    l0_variants = {}   # dst_buf -> ordered unique [(shape_t, dtype), ...]
    slot_variant = {}  # slot tensor name -> (shape_t, dtype)
    # The matmul shortcut reinterprets the slot before the move
    # (``reinterpret(l0b[cnt], dtype)``), so the move's dst name is the
    # reinterpret's out -- resolve it back to the get_buf slot the group
    # pick will actually see.
    reint_root = {}
    for inst in stream:
        if inst.opname == "reinterpret":
            _o, _s = inst.kwargs.get("dst"), inst.kwargs.get("src")
            if _o is not None and _s is not None:
                reint_root[_o.name] = reint_root.get(_s.name, _s.name)
    # A splitk matmul slices the L1 operand at the K-loop's induction variable,
    # and both the slice extent and its offset arrive here as runtime ``Var``s
    # -- EasyASC's ``l1_to_l0`` defaults ``n_dst`` to ``src.span``, and a span
    # built from ``CeilDiv(Min(total_k - _subk, split_k), c0) * c0`` has no
    # compile-time value. The fallback below then declares the fragment at the
    # whole L1 tile, and PyPTO Pro -- which, unlike AscendC, validates
    # ``pl.move`` against the destination TileType -- reads ``offset +
    # fragment`` past the end of the source (device error 507015, MHA
    # flash/naive D128 on 2026-08-15; D64 escaped only because there the L1
    # tile is already one chunk wide).
    #
    # Both bounds are recoverable without trusting a witness: the K loop has
    # static start/stop/step, and every operator between it and the span is
    # monotone. So carry an interval per scalar. ``hi`` is what the fragment
    # must hold and ``lo`` is what the offset may leave -- an upper bound on
    # the extent is always safe (the fragment is declared big enough for any
    # iteration, and the mmad's ``set_validshape`` still pins the real K).
    span_hi, span_lo = {}, {}       # scalar name -> interval end, or absent
    _multi_def = set()
    # A mix kernel's declaration-scope scalars ride BOTH side streams as the
    # same instruction objects, so a plain walk of the concatenation sees every
    # one of them written twice and writes the whole analysis off as
    # reassigned. Walk each instruction once.
    _seen_inst = set()
    _uniq_stream = []
    for _i in stream:
        if id(_i) in _seen_inst:
            continue
        _seen_inst.add(id(_i))
        _uniq_stream.append(_i)
    # EasyASC declares every temp as ``Var(0)`` and fills it with the next
    # instruction, so a ``create_var`` is a seed, not a second write -- count
    # it and every scalar would look reassigned and lose its interval. What
    # does disqualify a name is two real writes (the value depends on where
    # you stand) or a write that reads itself, which is a loop-carried
    # counter whose interval the seed alone cannot bound.
    _seen_def = set()
    for inst in _uniq_stream:
        if inst.opname == "create_var":
            continue
        _o = inst.kwargs.get("out", inst.kwargs.get("val"))
        _on = getattr(_o, "name", None)
        if _on is None:
            continue
        if _on in _seen_def or any(
                getattr(inst.kwargs.get(k), "name", None) == _on
                for k in ("a", "b", "src")):
            _multi_def.add(_on)
        _seen_def.add(_on)

    def _iv(v):
        """Interval of ``v`` as (lo, hi); either end may be None for unknown."""
        if isinstance(v, int):
            return v, v
        _n = getattr(v, "name", None)
        if _n is None or _n in _multi_def:
            return None, None
        return span_lo.get(_n), span_hi.get(_n)

    def _bind_iv(out, lo, hi):
        _n = getattr(out, "name", None)
        if _n is None or _n in _multi_def:
            return
        if lo is None:
            span_lo.pop(_n, None)
        else:
            span_lo[_n] = lo
        if hi is None:
            span_hi.pop(_n, None)
        else:
            span_hi[_n] = hi

    def _iv_handle(op, kw):
        """Propagate the interval through one scalar instruction."""
        if op == "var_assign":
            return _bind_iv(kw.get("out"), *_iv(kw.get("src")))
        if op == "create_var":
            _in = kw.get("init_value")
            _vn = getattr(kw.get("val"), "name", None)
            if _vn is not None and _vn not in _seen_def and isinstance(_in, int):
                _bind_iv(kw["val"], _in, _in)
            return
        if op not in ("var_add", "var_sub", "var_mul", "var_div", "Min",
                      "Max", "CeilDiv"):
            return
        (alo, ahi), (blo, bhi) = _iv(kw.get("a")), _iv(kw.get("b"))
        lo = hi = None
        if op == "Min":
            # min is monotone in both operands, and one known side already
            # caps the result -- which is the whole point here: ``split_k``
            # is a literal even when ``total_k - _subk`` is not.
            _his = [x for x in (ahi, bhi) if x is not None]
            hi = min(_his) if _his else None
            lo = None if alo is None or blo is None else min(alo, blo)
        elif op == "Max":
            hi = None if ahi is None or bhi is None else max(ahi, bhi)
            _los = [x for x in (alo, blo) if x is not None]
            lo = max(_los) if _los else None
        elif op == "var_add":
            hi = None if ahi is None or bhi is None else ahi + bhi
            lo = None if alo is None or blo is None else alo + blo
        elif op == "var_sub":
            hi = None if ahi is None or blo is None else ahi - blo
            lo = None if alo is None or bhi is None else alo - bhi
        elif op in ("var_mul", "var_div", "CeilDiv"):
            # Only the non-negative case, which is every shape and index
            # EasyASC builds here; a negative operand makes the monotone
            # argument false, so leave it unknown.
            if (alo is not None and alo >= 0 and blo is not None
                    and blo >= 0 and ahi is not None and bhi is not None):
                if op == "var_mul":
                    lo, hi = alo * blo, ahi * bhi
                elif blo > 0:
                    lo = alo // bhi
                    hi = (ahi // blo if op == "var_div"
                          else (ahi + blo - 1) // blo)
        _bind_iv(kw.get("out"), lo, hi)

    _lstack = []
    for inst in _uniq_stream:
        if inst.opname == "start_loop":
            _kw = inst.kwargs
            _v = getattr(_kw.get("var"), "name", None)
            _st, _sp, _sd = (_kw.get(k) for k in ("start", "stop", "step"))
            if (_v is not None and _v not in _multi_def
                    and all(isinstance(x, int) for x in (_st, _sp, _sd))
                    and _sd > 0 and _sp > _st):
                span_lo[_v] = _st
                span_hi[_v] = _st + ((_sp - _st - 1) // _sd) * _sd
                _lstack.append(_v)
            else:
                _lstack.append(None)
            continue
        if inst.opname == "end_loop":
            if _lstack:
                _v = _lstack.pop()
                if _v is not None:
                    # The induction variable is dead outside its loop, but the
                    # scalars derived from it keep the interval it gave them.
                    span_lo.pop(_v, None)
                    span_hi.pop(_v, None)
            continue
        _iv_handle(inst.opname, inst.kwargs)
        if inst.opname == "l1_to_bt":
            # The BT tile must never be declared WIDER than the L1 row it
            # takes. ``pl.move`` dispatches to ``block.insert`` the moment the
            # destination is a super-block of the source
            # (``_maybe_dispatch_to_insert``), and a single insert lands one
            # vector register rather than the row -- source that parses,
            # compiles, and adds a bias table nothing filled. EasyASC declares
            # one fixed-size ``_btbuf`` slot for every kernel, so left alone
            # that [1, 512] slot swallows every [1, N] bias.
            _btn = getattr(inst.kwargs.get("dst"), "name", None)
            # An int8 matmul reinterprets the fp32 ``_btbuf`` to int32, so the
            # destination can be a view rather than the slot itself.
            _btn = reint_root.get(_btn, _btn)
            _bt_buf = buf_of_tensor.get(_btn, slice_root.get(_btn, _btn))
            _btn_elems = inst.kwargs.get("n")
            if _bt_buf is None:
                gaps.append("kernel:l1_to_bt destination has no BT buffer")
            elif not isinstance(_btn_elems, int):
                # ``Var.value`` is a witness snapshot, not a compile-time
                # constant, and a tile shape has to be static here.
                gaps.append(
                    f"kernel:l1_to_bt copies a runtime element count "
                    f"({_btn_elems}); the PyPTO Pro Bias tile needs a static "
                    "width")
            elif l0_shape.get(_bt_buf, [1, _btn_elems])[-1] != _btn_elems:
                gaps.append(
                    f"kernel:l1_to_bt fills {_bt_buf} at two widths "
                    f"({l0_shape[_bt_buf][-1]} and {_btn_elems}); one Bias "
                    "tile geometry per buffer")
            else:
                l0_shape[_bt_buf] = [1, _btn_elems]
            continue
        if inst.opname != "l1_to_l0":
            continue
        src_dt = getattr(getattr(inst.kwargs.get("src"), "dtype", None), "name", None)
        _srcn = getattr(inst.kwargs.get("src"), "name", None)
        # A whole-tensor move has no slice to resolve and no DBuff behind it:
        # ``matmul`` with ``splitn`` loads the *whole* A operand once, so the
        # L1 tile arrives under its own name. Falling through to None dropped
        # that fragment from the variant plan, and the A side then reused the
        # K-split QK fragment -- a [64, 64] declaration for a [64, 256] move,
        # which reads past the bank and returns NaN. Only the family whose two
        # matmuls happen to want the same fragment (SparseFlashAttention's
        # Dk=512 gather) came out right.
        src_buf = buf_of_tensor.get(_srcn, slice_root.get(_srcn, _srcn))
        dst_buf = buf_of_tensor.get(getattr(inst.kwargs.get("dst"), "name", None))
        if dst_buf is not None and src_buf in buf_shape:
            l0_shape[dst_buf] = buf_shape[src_buf]
            # The fragment must be the size of one move, not of the L1 tile
            # it extracts from: a [512, 128] bf16 L1 operand is 128 KB and
            # L0A/L0B are 64 KB, so declaring the fragment at L1 size makes
            # the very first move overrun the bank (device error 507015,
            # bisected on mla_prolog's proj kernel). After the splitn
            # expansion every l1_to_l0 carries static m_dst/n_dst; the B side
            # swaps axes the same way its offsets swap.
            # ``Var.value`` is a witness snapshot, not a compile-time
            # constant (grouped_matmul folded a valid_m through it to 0), so
            # only a plain int is trusted. Anything else clamps to the mmad's
            # single-issue window: one move never feeds the cube more than a
            # [128, 128] fragment, and L0A/L0B are exactly two of those.
            _md, _nd = inst.kwargs.get("m_dst"), inst.kwargs.get("n_dst")
            _blk = (_md if isinstance(_md, int) else _iv(_md)[1],
                    _nd if isinstance(_nd, int) else _iv(_nd)[1])
            # The fragment is declared in PyPTO Pro's orientation, which is
            # [M, K] for Left and [K, N] for Right. EasyASC slices the L1 tile
            # in *its* coordinates, so an operand whose two frameworks disagree
            # swaps: a plain B ([N, K] there, [K, N] here) and a transposed A
            # (physically [K, M] there, [M, K] here). The transposed B and the
            # plain A already agree.
            _b_swap = ((inst.kwargs.get("dst_position") == "L0B")
                       != bool(inst.kwargs.get("src_is_transpose")))
            if _b_swap:
                _blk = (_blk[1], _blk[0])
            _src_shape = list(buf_shape[src_buf])
            # What one move may read is capped by where it starts: the source
            # slice begins at (src_row0, src_col0) and the fragment runs from
            # there, so anything past ``src_extent - max_offset`` is off the
            # end of the L1 tile.
            _off_max = [_iv(inst.kwargs.get(k))[1]
                        for k in ("src_row0", "src_col0")]
            if _b_swap:
                _src_shape = [_src_shape[1], _src_shape[0]]
                _off_max = [_off_max[1], _off_max[0]]
            _room = [_s if _o is None else max(_s - _o, 0)
                     for _o, _s in zip(_off_max, _src_shape)]
            # How big one move may be is a byte budget -- the 64 KB L0 bank --
            # but only a *fully static* block may spend it. When both m_dst and
            # n_dst are plain ints the move size is known, so take it: conv_2d's
            # partial route declares a [16, 512] fp32 window (32 KB) and cutting
            # it to [16, 128] left the mmad contracting a quarter of K -- no
            # error, just a wrong product (max_abs_err 70.6 against 5.1e-05 for
            # the honest fragment, board 2026-08-14). When either is a Var the
            # size is unknown at compile time and the single-issue window is the
            # only safe guess; widening to the whole L1 tile instead would be a
            # guess too, and it splits variants that used to merge -- mla_prolog
            # went from one [128, 128] group to [128, 128] + [128, 256] and ran
            # the kernel out of mutex ids.
            _want = tuple(min(_b if _b is not None else _s, _s, _r)
                          for _b, _s, _r in zip(_blk, _src_shape, _room))
            _wide = DT_BYTES.get(src_dt)
            _static = None not in _blk
            # What one fragment may occupy is *half* the bank, not all of it:
            # EasyASC declares ``_l0a`` / ``_l0b`` as DBuffs and the group is
            # allocated with two slots, so a window that fills the bank on its
            # own puts the second slot past the end of L0. That is not a
            # numerical error -- the move faults the card with 507015, which is
            # what GRU's fp32 recurrence did on the board with a [128, 128] fp32
            # B fragment (64 KB, twice 128 KB). At 16 bit the same [128, 128] is
            # 32 KB and two of them are exactly the bank, which is why the
            # corpus never showed it.
            _slot_cap = L0_BANK_BYTES // 2
            # L0A holds [M, K] and L0B (after the swap above) holds [K, N], so K
            # is axis 1 on the A side and axis 0 on the B side.
            _kax = 0 if inst.kwargs.get("dst_position") == "L0B" else 1
            _oax = 1 - _kax
            if _static and _wide and _want[0] * _want[1] * _wide <= _slot_cap:
                _blk = _want
            else:
                _blk = tuple(min(_w, 128) for _w in _want)
                # Give the byte budget back out of the axis that is not the
                # contraction. Clamping the *reduction* axis is not a tiling
                # choice, it is a shorter contraction, and the result is wrong
                # rather than slow; the other axis is the fragment's declared
                # M/N, which the mmad takes from the Acc tile rather than from
                # here, so narrowing it costs capacity and nothing else as long
                # as it still covers the block the kernel aims at.
                if _wide:
                    _fit = _slot_cap // (_wide * max(_blk[_kax], 1)) // 16 * 16
                    if _fit < _blk[_oax]:
                        _blk = tuple(_fit if _i == _oax else _v
                                     for _i, _v in enumerate(_blk))
                if _static and _blk[_kax] < _want[_kax]:
                    gaps.append(
                        f"kernel:l1_to_l0 fragment K={_want[_kax]} does not fit "
                        f"the {L0_BANK_BYTES // 1024} KB L0 bank at "
                        f"{_want} {src_dt} - needs a K-blocked matmul_acc")
                if _wide and _blk[_oax] * _blk[_kax] * _wide > _slot_cap:
                    gaps.append(
                        f"kernel:l1_to_l0 fragment {_blk} {src_dt} does not fit "
                        f"one slot of the {L0_BANK_BYTES // 1024} KB L0 bank")
            _vkey = (_blk, src_dt or "?")
            _vl = l0_variants.setdefault(dst_buf, [])
            if _vkey not in _vl:
                _vl.append(_vkey)
            _dn = inst.kwargs["dst"].name
            _dn = reint_root.get(_dn, _dn)
            if slot_variant.get(_dn, _vkey) != _vkey:
                gaps.append(f"kernel:l1_to_l0 slot {_dn} fed from L1 tiles "
                            "of different shapes")
            slot_variant[_dn] = _vkey
        for key in ("dst", "src"):
            name = getattr(inst.kwargs.get(key), "name", None)
            if name is None:
                continue
            # A DBuff slot resolves through get_buf; a plain create_tensor L1
            # feeding the cube resolves through its slice chain, or is the
            # buffer itself when the matmul takes it whole. Without that last
            # fallback a ``Tensor(..., Position.L1)`` handed straight to a
            # matmul never reached ``b_side``, so its declaration was not
            # swapped and its GM load was not transposed -- silently right only
            # while the tile was square.
            resolved = buf_of_tensor.get(name, slice_root.get(name, name))
            if resolved is None:
                continue
            # PyPTO Pro's rhs is physically [K, N]. An EasyASC B fed through
            # ``.T`` (src_is_transpose) is already [K, N] on L1 and passes
            # through untouched; only a plain B -- physically [N, K], the
            # grouped_matmul convention -- needs the swap treatment. Running
            # the swap on a transposed B double-transposes it: measured on
            # the box as a plausible, uniformly wrong product (mla proj).
            if key == "dst" and src_dt is not None:
                l0_dtype[resolved] = src_dt
            if inst.kwargs.get("dst_position") == "L0B":
                (b_side if not inst.kwargs.get("src_is_transpose")
                 else b_transposed).add(resolved)
            elif (inst.kwargs.get("dst_position") == "L0A"
                  and inst.kwargs.get("src_is_transpose")):
                a_transposed.add(resolved)

    # An L1 tile the *vector* side fills is a different case again. A B operand
    # loaded from GM is transposed on the way in (``order`` reversed above), so
    # declaring it [K, N] and loading it swapped agree. ``pl.insert`` does not
    # transpose: the bytes land as the UB tile had them, [N, K]. What makes the
    # cube read that as [K, N] is the *Mat tile's layout* -- pypto's own
    # ``test_insert_transpose_right`` publishes exactly this shape and gets
    # ``L @ d^T`` from a ZN Mat where an NZ one gives ``L @ d``. So an
    # insert-filled B keeps its EasyASC declaration for the insert and gains a
    # second, ZN-layout view at the same address for the plain-B move; a ``.T``
    # use reads the base view, which is already the orientation it wants.
    # (Probed on the box: one storage, both views, both products exact.)
    # An L1 tile read as the rhs *both* ways cannot have one declaration serve
    # both. Attention is where that happens: the key tile is the plain B of QK
    # ([N, K] = [key, feature]) and the transposed B of PV ([K, N] = the same
    # bytes read the other way round), so swapping the declaration for the
    # plain use leaves the transposed one slicing a tile that is no longer the
    # shape it thinks. Give it the same treatment an inserted B gets: keep
    # EasyASC's declaration, load GM plain, and let the *plain* use read the ZN
    # alias. Measured before the fix: SparseFlashAttention's dense PV moved
    # ``l0b[128, 128]`` out of ``l1k[128, 256]`` at row offset 128, and its
    # first PV tile came back 3x off with the score and the probability both
    # exact.
    #
    # A GM fill into a *window* of the tile lands in the same place. It has to
    # go GM -> UB -> insert (``pl.load`` fills a Mat tile from its origin), so
    # its bytes arrive in EasyASC's orientation whatever the declaration says,
    # exactly as a vector publish's do. MLA's split-K decode is what asks:
    # its query tile is one L1 buffer holding the nope and rope halves side by
    # side, filled by two column-window loads and read as the rhs of one
    # mmad with the concatenated K.
    insert_filled = set(b_transposed)
    for inst in stream:
        _windowed = False
        if inst.opname in ("gm_to_l1_nd2nz", "gm_to_l1_dn2nz"):
            _o = list(getattr(inst.kwargs.get("dst"), "offset", None) or [])
            _windowed = len(_o) == 2 and any(
                not (isinstance(x, int) and x == 0) for x in _o)
        # ``gm_to_l1`` counts for the same reason a windowed nd2nz does: it
        # writes the tile in the orientation the *source* already has, so a
        # B operand read out of it wants the second, ZN view rather than a
        # transposed declaration. Declaring it transposed puts the wrong
        # ``TileData::Rows`` in the DMA's destination stride and the wrong
        # column count in ``TLoadCubeNZ2NZ``'s ``nBurst`` -- both silent.
        if (inst.opname in ("ub_to_l1_nd2nz", "ub_to_l1_nz", "ub_to_l1")
                or _windowed or fractal_copy_row(inst) is not None):
            _d = inst.kwargs.get("dst")
            _n = getattr(_d, "name", None)
            if _n is None:
                continue
            _r = buf_of_tensor.get(_n, slice_root.get(_n, _n))
            if _r is not None:
                insert_filled.add(_r)
    # Which of those windows can skip the staging entirely -- see
    # ``row_window_offset``. Collected here rather than in the emitter because
    # the alias groups are declared when the buffer is, which is earlier in the
    # walk than the fill that uses them.
    row_window_offsets, row_window_inst = {}, {}
    for inst in stream:
        _ro = row_window_offset(inst)
        if _ro is None:
            continue
        _n = getattr(inst.kwargs.get("dst"), "name", None)
        if _n is None:
            continue
        _r = buf_of_tensor.get(_n, slice_root.get(_n, _n))
        if _r is None:
            continue
        row_window_offsets.setdefault(_r, set()).add(_ro)
        row_window_inst[id(inst)] = (_r, _ro)

    # ``gm_to_l1`` writes the same tile at the same kind of row offset, so it
    # wants the same aliases; a zero offset needs none.
    fractal_copy_inst = {}
    for inst in stream:
        _fr = fractal_copy_row(inst)
        if _fr is None:
            continue
        _n = getattr(inst.kwargs.get("dst"), "name", None)
        if _n is None:
            continue
        _r = buf_of_tensor.get(_n, slice_root.get(_n, _n))
        if _r is None:
            continue
        fractal_copy_inst[id(inst)] = (_r, _fr)
        if _fr:
            row_window_offsets.setdefault(_r, set()).add(_fr)

    b_zn = b_side & insert_filled
    b_side -= insert_filled
    # The same trick on the *left*. An L1 tile the vector side inserted holds
    # the bytes the UB tile had -- for attention's P that is [key, query],
    # contraction-major -- and the mmad wants [query, key] in L0A. PyPTO Pro's
    # ``pl.move`` has no transpose flag, but a Mat declared ZN moving into an
    # NZ Left takes TMovToLeft's SFractal-mismatch branch (TExtractToATrans)
    # and flips the fractal, which is the logical transpose; that is what its
    # own ``test_insert_zn_transpose_left`` publishes, on exactly this shape
    # (a vector-produced contraction-major P against a plain B value). So an
    # inserted A read through ``.T`` gets the same second view its B-side
    # counterpart gets, declared [M, K] the way the L0A tile is.
    a_zn = a_transposed & insert_filled

    zn_group, zn_cur = {}, {}
    row_group, row_cur = {}, {}

    def _row_alias(buf, decl_shape, space, slots=2):
        """One Mat view per row offset a GM->L1 window fill of ``buf`` uses.

        Same declared shape as the base -- that is the whole point, see
        ``row_window_offset`` -- at ``base + row * 32`` bytes, with the base's
        mutex ids so ``auto_mutex`` still sees one buffer. Slot ``i`` of the
        alias overlays slot ``i`` of the base because both are declared from
        one address with the same slot stride, and the ``.next()`` rides the
        base's so the two cursors never drift apart.
        """
        offs = row_window_offsets.get(buf.name)
        if not offs:
            return
        _bg = groups.get(buf.name)
        _ids = group_mutex.get(_bg)
        if _bg is None or not _ids:
            gaps.append(f"kernel:{buf.name} is filled at a row offset with "
                        "no group to alias")
            return
        for _off in sorted(offs):
            row_group[(buf.name, _off)] = alloc_group(
                f"{buf.name}_r{_off}", list(decl_shape),
                l0_dtype.get(buf.name, buf.dtype.name), buf.name in sliced,
                slots=slots, space=space,
                addr=group_addr[_bg] + _off * 32, mutex_ids=_ids)

    def _zn_alias(buf, base_shape, space, slots=2):
        """A second Mat view of one L1 storage, declared transposed in ZN.

        The move to L0B transposes a ZN Mat and passes an NZ one through, so a
        tile the vector side inserted as [N, K] is read as the rhs the matmul
        wants without any data movement. The same holds on the left, where the
        inserted tile is [K, M] and L0A wants [M, K]. Same address, same mutex
        ids: one buffer, two labels, and ``auto_mutex`` still sees one.
        """
        if buf.name not in b_zn and buf.name not in a_zn:
            return
        _bg = groups.get(buf.name)
        _ids = group_mutex.get(_bg)
        if _bg is None or not _ids:
            gaps.append(f"kernel:{buf.name} is an inserted matmul operand "
                        "with no group to alias")
            return
        zn_group[buf.name] = alloc_group(
            f"{buf.name}_zn", [base_shape[1], base_shape[0]],
            l0_dtype.get(buf.name, buf.dtype.name), buf.name in sliced,
            slots=slots, space=space, addr=group_addr[_bg], mutex_ids=_ids,
            layout="ZN")

    def _nz_view_aliases(name, dtype_name, slots, base_addr, slot_bytes,
                         mutex_ids=None):
        """One NZ-declared single-column view per ``ub_to_l1_nz`` publish.

        Same storage, one label per fractal column: the column's element
        offset becomes the alias's address and its shape is ``[rows, C0]``,
        which is one fractal column exactly. Slot ``i`` of the alias overlays
        slot ``i`` of the buffer, so a rotating carrier's views rotate with it.
        """
        _isz = DT_BYTES[dtype_name]
        _c0 = max(1, 32 // _isz)
        for _off, _rows in sorted(ub_nz_views.get(name, ())):
            _key = f"__ubnz_{name}_{_off}_{_rows}"
            if _key in groups:
                continue
            groups[_key] = alloc_group(
                f"{name}_nz{_off}", [_rows, _c0], dtype_name, False,
                slots=slots, space="UB",
                shared_mutex="window" if mutex_ids is None else False,
                mutex_ids=mutex_ids,
                addr=([base_addr + _si * slot_bytes + _off * _isz
                       for _si in range(slots)] if slots > 1
                      else base_addr + _off * _isz),
                layout="NZ")

    def _nz_view_next(name, dtype_name, pick="next"):
        """Take this section's handle on each NZ column view of ``name``."""
        nonlocal tile_seq
        _c0 = max(1, 32 // DT_BYTES[dtype_name])
        for _off, _rows in sorted(ub_nz_views.get(name, ())):
            _g = groups.get(f"__ubnz_{name}_{_off}_{_rows}")
            if _g is None:
                continue
            tile_seq += 1
            _tv = f"t{tile_seq}_{name}_nz{_off}"
            emit(f"{_tv} = {_g}.{pick}()")
            tiles[f"__ubnz_{name}_{_off}_{_rows}"] = _tv
            tile_shape[_tv] = [_rows, _c0]

    def emit(line):
        body.append("    " * indent + line)

    # Where a section's tile handles go. PyPTO Pro lowers each block to its own
    # C++ scope, so a handle taken inside one loop is not a name the next loop
    # can see -- and a staging pair is shared by every publish in the kernel,
    # which is how SparseFlashAttention's dense schedule ended up naming its
    # query staging from the key loop and its probability staging from the same
    # tile. Emitting them at the top of the section is what other tile handles
    # already do, and a one-slot group has no cursor phase to disturb.
    sec_head = [0]

    def emit_at_head(line):
        body.insert(sec_head[0], "    " * 2 + line)
        sec_head[0] += 1

    def pub_scratch(tag, kind, shape, dtype_name, layout=None):
        """A UB staging tile for a fractal-Z publish, one per shape and dtype.

        Keyed by shape rather than by the buffer it stages, so the L1 publishes
        of a kernel that has several -- SparseFlashAttention's dense schedule
        publishes both its probability tile and its query tile -- share one
        pair. ``auto_mutex`` serialises the two, which they already were.
        """
        nonlocal tile_seq
        key = f"__{kind}_{dtype_name}_{shape[0]}x{shape[1]}"
        if key not in groups:
            groups[key] = alloc_group(f"{tag}_{kind}", list(shape), dtype_name,
                                      True, slots=1, space="UB", layout=layout)
        if f"__nx_{key}" not in tiles:
            tile_seq += 1
            tv = f"t{tile_seq}_{tag}_{kind}"
            emit_at_head(f"{tv} = {groups[key]}.next()")
            tiles[key] = tv
            tiles[f"__nx_{key}"] = tv
            tile_shape[tv] = list(shape)
        return tiles[key]

    def pub_col(tag, shape, dtype_name, col):
        """One fractal column block of a publish's NZ staging tile.

        ``pl.insert`` places a *single* block: measured on board with an
        [8, 64] fp32 staging tile going into a [16, 2048] L1 tile, columns 0-7
        landed and 8-63 were never written at all. So the placement is one call
        per block, each through an alias at that block's own address -- which
        is also what leaves no room for the two tiles' fractal pitches to
        disagree when they are different heights, and the staging tile's height
        is the *source's* (``pl.move`` refuses unequal shapes).

        NZ pads the row count to the 16-row fractal, so block ``c`` begins
        ``align16(rows) * C0`` elements into the tile.
        """
        nonlocal tile_seq
        _c0w = 32 // DT_BYTES[dtype_name]
        base_key = f"__nz_{dtype_name}_{shape[0]}x{shape[1]}"
        key = f"{base_key}_c{col}"
        if key not in groups:
            _bg = groups[base_key]
            _rows16 = (int(shape[0]) + 15) // 16 * 16
            groups[key] = alloc_group(
                f"{tag}_nz_c{col}", [int(shape[0]), _c0w], dtype_name, True,
                slots=1, space="UB", layout="NZ",
                addr=(group_addr[_bg]
                      + col * _rows16 * _c0w * DT_BYTES[dtype_name]),
                mutex_ids=group_mutex[_bg])
        if f"__nx_{key}" not in tiles:
            tile_seq += 1
            tv = f"t{tile_seq}_{tag}_nz_c{col}"
            emit_at_head(f"{tv} = {groups[key]}.next()")
            tiles[key] = tv
            tiles[f"__nx_{key}"] = tv
            tile_shape[tv] = [int(shape[0]), _c0w]
        return tiles[key]

    def nz_chunking(rows, cols, elem_bytes, budget, whole_ok):
        """Rows x columns per staging chunk, or None when nothing fits.

        ``whole_ok`` asks for the single-tile form first: TMOV converts ND->NZ
        in one instruction when the source window *is* a whole tile, and only
        a windowed or chunked publish needs the extra ND hop.
        """
        blk = max(1, 32 // elem_bytes)

        def nzbytes(r, c):
            return ((r + 15) // 16 * 16
                    * ((c + blk - 1) // blk * blk) * elem_bytes)

        if whole_ok and nzbytes(rows, cols) <= budget:
            return rows, cols, True
        best = None
        for c in range(cols // blk * blk, 0, -blk):
            c = min(c, cols)
            for r in range(rows // 16 * 16 or 16, 0, -16):
                r = min(r, rows)
                if 2 * nzbytes(r, c) > budget:
                    continue
                cnt = (-(-rows // r)) * (-(-cols // c))
                if best is None or cnt < best[0]:
                    best = (cnt, r, c)
                break
        return (best[1], best[2], False) if best else None

    block_start = []
    burst_seq = [0]

    def open_block():
        """Remember how much body existed when this block opened."""
        block_start.append(len(body))

    def close_block():
        """Close a block, filling an empty one with ``pass``.

        A refused instruction inside a branch emits nothing, and a branch with
        nothing in it is not valid Python -- the whole module then fails to
        parse, which turns a reported gap into an unreadable artefact.
        """
        opened = block_start.pop() if block_start else len(body)
        if len(body) == opened:
            emit("pass")

    def burst_plan(kw, gm_operand, loading):
        """How to reproduce this pad-copy's burst geometry, or ``None``.

        EasyASC's pad-copy is a strided rectangle -- ``n_burst`` rows of
        ``burst_len_byte``, GM pitch ``burst_len + src_stride``, UB pitch
        ``burst_len + dst_stride * 32B``. ``pl.load``/``pl.store`` carry none
        of that: they copy a tile's own shape from an offset. Dropping the
        difference is silent, and did go unnoticed -- a multi-burst kernel
        returned values well outside the data range, differently under each
        sync mode, and looked like a conditionals bug for a while.

        Two shapes are reproducible:

        ``"single"``
            One burst. ``pl.load`` is exactly this, and it is what every
            hardware-validated kernel uses.
        ``("loop", n_burst, burst_len, ub_step, ("advance", gm_step), per)``
            One small copy per burst into a sub-view, ``tile[0:1,
            b*S:b*S+L]``, which keeps the parent's row stride, against a GM
            coordinate whose last axis advances ``burst_len + src_stride``
            elements. Measured on the 950 (b12): exact, three runs.

            ``per`` is the 32-byte block in elements when *both* strides are a
            structural zero, and ``None`` otherwise. With no strides the two
            pitches are the burst itself up to the 32-byte rounding, so the
            whole rectangle collapses to one contiguous run exactly when
            ``burst_len % per == 0`` -- which no trace value can decide,
            because the burst length is a host scalar. The emitter asks at run
            time and folds the loop to a single wide copy when it holds.

        ``ub_step`` is *not* ``burst_len``. EasyASC's pad copy lands each burst
        on a 32-byte boundary -- ``dst_step = align32(burst_len_byte) +
        dst_stride * 32`` in the simulator, which is the DataCopyPad contract --
        so packing the bursts at ``burst_len`` silently shifts every row but
        the first whenever the burst is not a multiple of 32 B. That was the
        original loop form, and it happened to be right only because every
        multi-burst copy reached so far had a 32 B-aligned burst.

        The two directions mirror each other and do not share kwarg names:
        a load carries ``dst_stride`` (UB, blocks) and ``src_stride_byte`` (GM),
        a store carries ``src_stride`` (UB, blocks) and ``dst_stride_byte``
        (GM). Reading them the same way for both is wrong in the quiet
        direction -- the check passes on geometry it never looked at.
        """
        n_burst = kw.get("n_burst")
        if n_burst is None or sc.render(n_burst) == "1":
            return "single"
        # One burst, proved from the definition graph rather than read off
        # the trace -- see ``_at_most_one``.
        name = getattr(n_burst, "name", "")
        if _at_most_one(n_burst):
            return "single"

        def _is_zero(v):
            """True only for a structural zero, never for a traced one."""
            if v is None or (isinstance(v, int) and v == 0):
                return True
            return sc.render(v) == "0"

        size = getattr(getattr(gm_operand, "dtype", None), "size", None)
        blen_raw = kw.get("burst_len_element", kw.get("burst_len_byte"))
        blen_is_bytes = "burst_len_element" not in kw
        ub_stride = kw.get("dst_stride") if loading else kw.get("src_stride")
        gm_stride = kw.get("src_stride_byte") if loading else kw.get("dst_stride_byte")
        reasons = []
        if size is None or blen_raw is None:
            reasons.append("geometry is not known at trace time")
            blen_text = per = None
        else:
            # Element counts throughout: the UB step is a slice bound and the
            # GM step a coordinate, and neither is a byte offset.
            per = 32 // size                     # elements per 32 B block
            blen_text = f"({sc.render(blen_raw)})"
            if blen_is_bytes:
                blen_text = f"({blen_text} // {size})"
            ub_step = f"(({blen_text} + {per - 1}) // {per}) * {per}"
            # A stride is dropped only when it is a *literal* zero. Deciding
            # from the traced value instead would silently drop a runtime
            # stride that happened to be 0 at trace time -- the same freeze
            # the burst length used to have.
            if not _is_zero(ub_stride):
                ub_step += f" + ({sc.render(ub_stride)}) * {per}"

        # The GM side advances ``burst_len + src_stride`` *elements* per burst.
        # That is the DMA's own definition and it needs no case analysis:
        # PyPTO Pro's coordinates address the tensor linearly (``row * pitch +
        # column``, unclamped -- rms_norm has shipped a column offset many
        # pitches wide since the first submission), so incrementing the last
        # coordinate by the burst pitch lands on exactly the address
        # DataCopyPad would.
        #
        # The earlier form advanced one tensor *row* per burst, which is the
        # same address only while a burst is one row wide. A kernel that fuses
        # several rows into one 32-byte-aligned burst -- adaptive_avg_pool_3d's
        # global-pool route packs ``32 / gcd(row_bytes, 32)`` of them -- then
        # re-read the first rows and dropped the rest, silently, and no trace
        # value could tell the two apart: the witness sees the fused count as
        # 1 exactly when the route it belongs to is switched off.
        if not reasons:
            step = blen_text
            if not _is_zero(gm_stride):
                # Both directions record the GM gap in bytes
                # (``src_stride_byte`` / ``dst_stride_byte`` in
                # stub_functions/vec/datamove.py); only the UB side counts in
                # 32-byte blocks.
                step = f"({blen_text} + (({sc.render(gm_stride)}) // {size}))"
            # A copy with no gap on either side is one contiguous run
            # whenever the burst is a whole number of 32-byte blocks: GM
            # continues at ``+burst_len`` and UB's align32 rounding is a
            # no-op. Hand the block size over so the emitter can test it.
            #
            # "No gap" does not have to be structural. A stride that is a host
            # scalar is zero or not zero at run time, and the run-time test the
            # burst length already needs can carry it: Maximum's ``rowscalar``
            # pads each row up to a register multiple, so its ``dst_stride`` is
            # ``row_stride // C0 - ceil(inner / C0)`` -- a Var that is *zero*
            # for every row already block-aligned, which is the shape the
            # family is for. Gating on a structural zero left that copy as 40
            # single-row DMAs against AscendC's one, and the same-box A/B put
            # it at 5.8x the AscendC device time, the worst of the 20.
            fuse_guards = [f"({sc.render(v)})" for v in (gm_stride, ub_stride)
                           if not _is_zero(v)]
            fuse = (per, fuse_guards)
            return ("loop", sc.render(n_burst), blen_text, ub_step,
                    ("advance", step), fuse)

        why = ("kernel:pad copy has a burst geometry PyPTO Pro cannot express: "
               + "; ".join(sorted(set(reasons))))
        if why not in gaps:
            gaps.append(why)
        gaps.append(f"kernel:{op} n_burst={name or sc.render(n_burst)}")
        return None

    # ------------------------------------------------------- mutex budget
    # ``auto_mutex`` locks a tile group's id immediately before an op and
    # releases it immediately after, and the parser folds refs whose ids
    # overlap into one lock. The ids are a hard 0-31 (Ascend C Mutex ISASI),
    # which is enough for every kernel that names its buffers one per role --
    # and not for one that names them one per 64-wide chunk of a 512-wide
    # head. GQA's any-D body declares eight of everything and wants 62.
    #
    # ``merge_siblings`` gives one id to a *class* of interchangeable
    # buffers: same memory space, same shape, same dtype, and the same
    # (opname, argument name) signature everywhere they appear. Those are
    # exactly the buffers an author wrote as a list comprehension, and the
    # lock structure the class produces is the one a single rotated buffer
    # would produce -- every member is acquired in the same position against
    # the same partners, so no acquisition order is reversed and no wait
    # cycle appears. What it costs is ordering the members against each
    # other, which the chunk loop they live in already does. It is off by
    # default: a kernel that fits the budget keeps the ids it had.
    sibling_of = {}
    if merge_siblings:
        _sig, _decl = {}, {}
        for _minst in stream:
            if _minst.opname in ("create_tensor", "create_dbuf"):
                _b = _minst.kwargs.get("val", _minst.kwargs.get("buf"))
                _bn = getattr(_b, "name", None)
                _bp = getattr(getattr(_b, "position", None), "name", None)
                if _bn and _bp:
                    _decl[_bn] = (_bp, tuple(_b.shape), _b.dtype.name)
                continue
            for _mk, _mv in _minst.kwargs.items():
                for _mt in (_mv if isinstance(_mv, (list, tuple)) else (_mv,)):
                    _mn = getattr(_mt, "name", None)
                    if _mn is None or not hasattr(_mt, "position"):
                        continue
                    _mr = buf_of_tensor.get(
                        _mn, slice_root.get(_mn, _root_of.get(_mn, _mn)))
                    _sig.setdefault(_mr, set()).add((_minst.opname, _mk))
        _classes = {}
        for _bn, _bd in sorted(_decl.items()):
            if _bn not in _sig:
                continue
            _classes.setdefault(_bd + (frozenset(_sig[_bn]),), []).append(_bn)
        for _members in _classes.values():
            if len(_members) > 1:
                for _bn in _members:
                    sibling_of[_bn] = _members[0]
    sibling_ids = {}     # (class representative, slots) -> ids

    def alloc_group(name, shape, dtype_name, sliced_flag, slots=2, space="UB",
                    addr=None,
                    shared_mutex=False, mutex_ids=None, layout=None,
                    extra_bytes=0, conflict_key=None):
        """Declare a tile group in one memory space and return its variable name.

        ``slots=2`` is EasyASC's ``DBuff``: two buffers rotated by ``get_buf``.
        ``slots=1`` is a plain ``Tensor(..., Position.UB)``, which EasyASC keeps
        resident -- filled once and read across iterations, so there is nothing
        to rotate. It still goes through a tile group rather than ``pl.make_tile``
        so that ``auto_mutex`` keeps guarding it; a one-slot group simply never
        alternates.

        ``space`` is an EasyASC position name. Every stop on the cube datapath
        has its own base address, so they get their own bump counters; ``ub_addr``
        stays the UB one because that is the number ``resources()`` checks and
        the one genpkg re-fits a tile against.
        """
        nonlocal ub_addr, mutex_id
        gname = f"g_{name}"
        # A mix kernel walks the cube and vector streams in turn and both
        # carry the buffer declarations, so the same group arrives twice.
        # Declaring it twice is not a duplicate line, it is two groups at
        # two addresses under one name: the Cube would fill the first and
        # the vector core read the second. One declaration, one address.
        if gname in declared:
            if declared[gname] != (list(shape), dtype_name, space):
                gaps.append(f"kernel:{name} is declared twice with "
                            "different geometry")
            return gname
        # PyPTO Pro's tile template static-asserts that a row-major tile with
        # no fractal layout has a 32-byte-aligned row: ``Cols * sizeof(T) %
        # alignedSize == 0``.  AscendC has no such rule, so an EasyASC tensor
        # is free to be one byte wider than its useful extent -- the fusion
        # mask row is ``[1, MAX_KEY_LENGTH + 1]`` because out-of-range scatter
        # indices land on a sentinel column past the end.  That declaration
        # reaches bisheng as ``Tile<Vec, uint8, 1, 8193>`` and fails to
        # compile, which is how both SparseFlashAttention fusion routes were
        # dead while the public set scored 20/20 without ever taking one.
        #
        # A *single-row* tile's column count is a capacity, not a pitch:
        # nothing addresses across rows, so rounding it up to the datablock is
        # unobservable and the spare bytes are simply never read.  With more
        # than one row the width *is* the row pitch and widening it would move
        # every row, so that stays as-authored -- across every operator in the
        # tree only two tiles are misaligned at all and both have one row.
        if shape[0] == 1 and layout is None:
            _rb = shape[1] * DT_BYTES[dtype_name]
            if _rb % 32:
                _lanes = max(1, 32 // DT_BYTES[dtype_name])
                shape = [1, (shape[1] + _lanes - 1) // _lanes * _lanes]
        declared[gname] = (list(shape), dtype_name, space)
        # ``valid_shape=[-1, -1]`` declares a runtime extent. Left/Right have
        # none, so declaring one is at best noise and at worst the corruption
        # above.
        vs = (", valid_shape=[-1, -1]"
              if sliced_flag and space not in ("L0A", "L0B") else "")
        # A tile whose *storage* is fractal-Z says so in its declaration; the
        # shape stays logical, which is what keeps ``pl.move`` shape-checking
        # against the ND tile it converts from. The bytes do not: NZ rounds the
        # row count to a 16-row fractal and the column count to one datablock,
        # so the reservation below has to ask for the padded rectangle or the
        # next group starts inside this one.
        if layout is not None:
            vs = f", layout=pl.{layout}" + vs
        group_addr[gname] = space_addr[space] if addr is None else addr
        if shared_mutex == "window":
            # Alias windows are written by a single pipe (FIX); like the
            # VF-scratch pool below, duplicate ids on one pipe are a no-op,
            # and distinct ids would blow the hard 0-31 budget once the
            # score and PV windows coexist.
            nonlocal shared_win_mutex
            if shared_win_mutex is None:
                shared_win_mutex = mutex_id
                mutex_id += 1
            ids = [shared_win_mutex] * slots
        elif shared_mutex:
            # VF-private scratch: the V pipe is program-ordered, so these
            # groups need no distinct mutex -- they exist only because the
            # runner's older PyPTO build has no bare ``pl.make_tile`` (its
            # official examples and every board-passing package use
            # ``make_tile_group`` exclusively; a bare make_tile in the norm
            # kernel died there four submissions running). One id shared by
            # all such groups keeps qr-sized kernels inside the hard 0-31
            # budget; the box accepts duplicate ids and the extra ordering
            # is a no-op within one pipe.
            nonlocal shared_vf_mutex
            if shared_vf_mutex is None:
                shared_vf_mutex = mutex_id
                mutex_id += 1
            ids = [shared_vf_mutex] * slots
        elif mutex_ids is not None:
            # An alias over another group's storage: the same ids, so
            # ``auto_mutex`` orders a write through one view against a read
            # through the other exactly as it would through one view.
            ids = list(mutex_ids)
        else:
            _skey = sibling_of.get(
                conflict_key if conflict_key is not None else name)
            _prev = sibling_ids.get((_skey, slots)) if _skey else None
            if _prev is None:
                # A caller-declared lifetime alias: two buffers the kernel
                # author knows are never live at the same time, so one mutex
                # id serves both.  The budget is a hard 32 and the allocator
                # has no liveness of its own, so without this a kernel with
                # two disjoint phases -- a flash loop and the fold behind its
                # barrier -- runs out of ids while half of them are dead.
                #
                # Declared rather than inferred, for the same reason
                # ``gm_row_pitch`` is: the fact lives in the kernel's
                # structure, and an allocator that guessed it wrong would
                # over-share a mutex between two live buffers, which is a
                # deadlock rather than a wrong answer.  Both sides must be
                # written by the same core, since a shared id across the
                # cube/vector boundary orders two sections that the stream
                # order says nothing about.
                _donor = (mutex_aliases or {}).get(name)
                if _donor is not None:
                    _dids = group_mutex.get(f"g_{_donor}")
                    if _dids is None:
                        gaps.append(
                            f"kernel:mutex alias {name} -> {_donor} names a "
                            "buffer that is not declared before it")
                    elif len(_dids) < slots:
                        gaps.append(
                            f"kernel:mutex alias {name} -> {_donor} has "
                            f"{len(_dids)} slot(s) for {slots}")
                    else:
                        _prev = list(_dids[:slots])
            ids = list(_prev) if _prev is not None else [
                mutex_id + i for i in range(slots)]
            if _skey and _prev is None:
                sibling_ids[(_skey, slots)] = list(ids)
        target = MEM_SPACE.get(space)
        if target is None:
            gaps.append(f"kernel:no PyPTO Pro memory space for position {space}")
            target = "Vec"
        group_mutex[gname] = list(ids)
        # ``addrs`` takes either one base -- slot i lands at base + i *
        # slot_size -- or one address per slot. An alias group over another
        # group's storage needs the second form: its slots are the *base
        # group's* stride apart, not its own narrower one, and a single base
        # would walk the second slot straight into the next block.
        _ga = group_addr[gname]
        _atxt = ("[" + ", ".join(hex(int(a)) for a in _ga) + "]"
                 if isinstance(_ga, (list, tuple)) else hex(int(_ga)))
        decls.append(
            f"    {gname} = pl.make_tile_group(type=pl.TileType(shape={list(shape)}, "
            f"dtype={DT_MAP[dtype_name]}, target_memory=pl.MemorySpace.{target}{vs}), "
            f"addrs={_atxt}, mutex_ids={ids})")
        if addr is None:
            # An explicit addr is an alias window over an existing
            # group's storage -- it consumes no new bytes.
            _rows, _cols = shape[0], shape[1]
            if layout == "NZ":
                _c0 = 32 // DT_BYTES[dtype_name]
                _rows = (_rows + 15) // 16 * 16
                _cols = (_cols + _c0 - 1) // _c0 * _c0
            space_addr[space] += (slots * _rows * _cols
                                  * DT_BYTES[dtype_name] + extra_bytes)
        if space == "UB":
            # Overflow is NOT reported as a gap: the transpiled source and the
            # returned ub total stay honest, emit() raises on the reservation,
            # and genpkg re-fits tile knobs against the same number.
            ub_addr = max(space_addr["UB"], ub_addr)
        if not shared_mutex and mutex_ids is None and ids[0] == mutex_id:
            mutex_id += slots
        if mutex_id > 32:
            gaps.append("kernel:mutex_id exhausted (>32) - needs lifetime "
                        "reuse")
        return gname

    # ---- get_buf slot folding plan -------------------------------------
    # EasyASC's ``buf[cnt]`` names a slot: every get_buf with the same counter
    # value is the same tile, and ``cnt += 1`` is what advances it. PyPTO
    # Pro's ``group.next()`` advances on every call, so all get_bufs of one
    # (buffer, counter generation) must fold into a single next() -- and that
    # next() must sit in a block that contains every use: the proj kernel
    # loads L1 inside an If/Else arm and consumes it after the branch, so
    # folding by "first use" alone would leave the tile bound inside one arm.
    _gb_idx_vars = set()
    for _pinst in (i for _, _pt in side_streams for i in _pt):
        if _pinst.opname == "get_buf":
            _ixn = getattr(_pinst.kwargs.get("index"), "name", None)
            if _ixn:
                _gb_idx_vars.add(_ixn)
    fold_next = {}     # id(get_buf inst) -> group record
    # ------------------------------------------------------- DBuff slot phase
    # EasyASC's ``buf[i]`` means slot ``i % n``; PyPTO Pro's group has no
    # index, only a cursor. Emitting ``next()`` per distinct index expression
    # is right only while consecutive picks step the index by one -- a lag-1
    # software pipeline breaks it, because stage B of task t-1 is picked
    # *after* stage A of task t. Two picks per iteration on a two-slot group
    # then never shift the phase, and B reads the slot A is about to write
    # (MHA naive: the output row is the right row divided by another task's
    # softmax denominator, so it comes back scaled by a per-row constant --
    # clean for 2 tasks per core, wrong for 1, 3 and 4, board 2026-08-16).
    #
    # What the cursor needs is the *difference* between two index expressions,
    # so normalise every scalar to a linear form: a map of opaque atoms to
    # integer coefficients plus a constant. Structurally identical temps hash
    # to the same atom, which is the value numbering this needs, and the
    # difference of two forms is a plain integer exactly when the picks are a
    # fixed distance apart. ``previous()`` and ``current()`` then say what
    # ``next()`` cannot: one behind, and the same slot again.
    _lin = {}

    def _lin_atom(key):
        return ({key: 1}, 0)

    def _lin_of(v):
        if isinstance(v, int):
            return ({}, v)
        _n = getattr(v, "name", None)
        if _n is None:
            return None
        if _n in _lin:
            return _lin[_n]
        return _lin_atom(("var", _n))

    def _lin_key(form):
        if form is None:
            return None
        _c, _k = form
        return (tuple(sorted((repr(a), n) for a, n in _c.items() if n)), _k)

    def _lin_add(x, y, sign=1):
        if x is None or y is None:
            return None
        _c = dict(x[0])
        for _a, _n in y[0].items():
            _c[_a] = _c.get(_a, 0) + sign * _n
            if _c[_a] == 0:
                del _c[_a]
        return (_c, x[1] + sign * y[1])

    def _lin_scale(x, k):
        if x is None:
            return None
        return ({_a: _n * k for _a, _n in x[0].items()}, x[1] * k)

    def _lin_delta(a, b):
        """``a - b`` as a plain int, or None when the two are not a fixed
        distance apart."""
        _d = _lin_add(a, b, sign=-1)
        if _d is None or _d[0]:
            return None
        return _d[1]

    def _lin_bind(out, form):
        _n = getattr(out, "name", None)
        if _n is None:
            return
        if _n in _multi_def or form is None:
            _lin[_n] = _lin_atom(("var", _n))
            return
        _lin[_n] = form

    def _lin_handle(op, kw):
        _out = kw.get("out", kw.get("val"))
        if getattr(_out, "name", None) is None:
            return
        _a, _b = _lin_of(kw.get("a")), _lin_of(kw.get("b"))
        if op == "var_assign":
            return _lin_bind(_out, _lin_of(kw.get("src")))
        if op == "create_var":
            _in = kw.get("init_value")
            _vn = getattr(_out, "name", None)
            if _vn is not None and _vn not in _seen_def:
                return _lin_bind(_out, _lin_of(_in) if _in is not None else None)
            return
        if op == "var_add":
            return _lin_bind(_out, _lin_add(_a, _b))
        if op == "var_sub":
            return _lin_bind(_out, _lin_add(_a, _b, sign=-1))
        if op == "var_mul":
            if _b is not None and not _b[0]:
                return _lin_bind(_out, _lin_scale(_a, _b[1]))
            if _a is not None and not _a[0]:
                return _lin_bind(_out, _lin_scale(_b, _a[1]))
        # Everything else is opaque, but *structurally* opaque: two temps built
        # the same way from the same operands share one atom, which is what
        # lets ``task_begin + step`` written twice compare equal.
        _k = (op, _lin_key(_a), _lin_key(_b))
        if None in (_lin_key(_a), _lin_key(_b)):
            _k = ("var", getattr(_out, "name", None))
        _lin_bind(_out, _lin_atom(_k))

    for inst in _uniq_stream:
        if inst.opname == "start_loop":
            # The trace binds the induction variable to its start value, which
            # would make every index inside the body look loop-invariant. Keep
            # it symbolic so the body's picks compare against each other and
            # the exit value can be substituted in below.
            _lv = getattr(inst.kwargs.get("var"), "name", None)
            if _lv is not None:
                _lin[_lv] = _lin_atom(("loop", _lv))
            continue
        _lin_handle(inst.opname, inst.kwargs)

    # A rotation counter (``stage_count += 1``) is one name standing for a
    # different value at every program point, so the static form above leaves
    # it an atom. Give it a *running* value instead: an increment by a literal
    # keeps the same atom and moves the constant, which is what makes
    # ``prev_slot = stage_count - 1`` one behind the stage_count beside it and
    # ``last_slot = stage_count - 1`` after the loop the same slot the last
    # iteration wrote. Anything else about the name is unknowable, so it gets
    # a fresh atom and the pick falls back to ``next()``.
    class _LinName:
        """A bare name, so a scalar parsed out of condition text can be looked
        up through the same ``_lin_of``."""

        def __init__(self, name):
            self.name = name

    _epoch = [0]

    def _fresh(name):
        _epoch[0] += 1
        return _lin_atom(("gen", name, _epoch[0]))

    def _counter_delta(inst, name):
        """``k`` when *inst* is ``name = name +/- k`` for a literal k."""
        _kw = inst.kwargs
        _a, _b = _kw.get("a"), _kw.get("b")
        _an = getattr(_a, "name", None)
        _bn = getattr(_b, "name", None)
        if inst.opname == "var_add":
            if _an == name and isinstance(_b, int):
                return _b
            if _bn == name and isinstance(_a, int):
                return _a
        elif inst.opname == "var_sub" and _an == name and isinstance(_b, int):
            return -_b
        return None

    def _subst(form, val):
        """Resolve every reassigned name in *form* to its running value."""
        if form is None:
            return None
        _out = ({}, form[1])
        for _a, _n in form[0].items():
            _sub = val.get(_a[1]) if (_a[0] == "var"
                                      and _a[1] in _multi_def) else None
            if _sub is None:
                _sub = ({_a: 1}, 0)
            _out = _lin_add(_out, _lin_scale(_sub, _n))
            if _out is None:
                return None
        return _out

    # What each scalar is built from, transitively: a get_buf whose index
    # depends on nothing the loop writes picks the same slot on every
    # iteration, and EasyASC means exactly that -- ``ub_score[stage1_count]``
    # inside a per-row loop is one slot for all rows. Emitting the pick inside
    # that loop advances the cursor per row instead, which is right only while
    # the row count is one (MHA decode: correct at S=1, half the keys missing
    # at S=2, board 2026-08-16).
    _deps = {}
    for inst in _uniq_stream:
        _o = inst.kwargs.get("out", inst.kwargs.get("val"))
        _on = getattr(_o, "name", None)
        if _on is None:
            continue
        _d = set()
        for _k in ("a", "b", "src", "init_value", "index"):
            _v = inst.kwargs.get(_k)
            _vn = getattr(_v, "name", None)
            if _vn:
                _d.add(_vn)
                _d |= _deps.get(_vn, set())
        _deps[_on] = _deps.get(_on, set()) | _d

    _blk_writes, _loop_var = {}, {}
    for _sname, _part in side_streams:
        _open = []
        for _pinst in _part:
            _opn = _pinst.opname
            if _opn in ("start_loop", "start_if", "start_elif", "start_else"):
                if _opn in ("start_elif", "start_else") and _open:
                    _open.pop()
                _blk_writes[(id(_pinst), _sname)] = set()
                if _opn == "start_loop":
                    _loop_var[id(_pinst)] = getattr(
                        _pinst.kwargs.get("var"), "name", None)
                _open.append((id(_pinst), _sname))
                continue
            if _opn in ("end_loop", "end_if"):
                if _open:
                    _open.pop()
                continue
            _o = _pinst.kwargs.get("out", _pinst.kwargs.get("val"))
            _on = getattr(_o, "name", None)
            if _on is None:
                continue
            for _bk in _open:
                _blk_writes[_bk].add(_on)

    # Which blocks enclose a pick of each buffer, per side. A constant index
    # is invariant in *every* loop, so the dependency walk below trims it all
    # the way out -- but hoisting a pick past a loop that also rotates the
    # group changes the phase every later pick is read against, and EasyASC's
    # ``buf[0]`` is an absolute slot. So a constant pick is trimmed only out of
    # loops that hold no other pick of the same buffer.
    _pick_blocks = {}
    for _sname, _part in side_streams:
        _p = []
        for _pinst in _part:
            _opn = _pinst.opname
            if _opn in ("start_loop", "start_if"):
                _p.append(id(_pinst))
            elif _opn in ("start_elif", "start_else"):
                if _p:
                    _p.pop()
                _p.append(id(_pinst))
            elif _opn in ("end_loop", "end_if"):
                if _p:
                    _p.pop()
            elif _opn == "get_buf":
                _pick_blocks.setdefault(
                    (_pinst.kwargs["buf"].name, _sname), []).append(list(_p))

    def _trim_constant(path, buf_name, sname, here):
        """How far out a constant-index pick may be hoisted.

        Outward past every block, stopping at the first *loop* that also holds
        another pick of the same buffer: that loop advances the cursor, so the
        phase the constant slot is read against differs per iteration and the
        pick has to be retaken inside it.
        """
        _others = [_o for _o in _pick_blocks.get((buf_name, sname), [])
                   if _o != here]
        _keep = len(path)
        for _i in range(len(path) - 1, -1, -1):
            _bid = path[_i]
            if _bid in _loop_var and any(_bid in _o for _o in _others):
                break
            _keep = _i
        return list(path[:_keep])

    def _trim_invariant(path, ix, sname):
        """Drop the innermost blocks the index provably does not vary across.

        Only a *loop* is worth leaving: hoisting out of an ``if`` alone would
        make the pick unconditional without changing the phase, so the trim is
        applied only when it clears at least one loop. Blocks between that loop
        and the pick come with it, since a path is a prefix.
        """
        # A copy, always: ``path`` is the walk's live stack and the record
        # outlives this instruction.
        _ixn = getattr(ix, "name", None)
        if _ixn is None:
            return list(path)
        _names = {_ixn} | _deps.get(_ixn, set())
        _keep, _loops = len(path), 0
        for _i in range(len(path) - 1, -1, -1):
            _bid = path[_i]
            if _loop_var.get(_bid) in _names:
                break
            if _blk_writes.get((_bid, sname), set()) & _names:
                break
            _keep = _i
            if _bid in _loop_var:
                _loops += 1
        return list(path[:_keep] if _loops else path)

    # Per loop, how far each reassigned name moves in one body and from which
    # iteration it starts moving. A counter incremented under a guard on the
    # induction variable -- EasyASC writes its two-stage pipelines as one loop
    # with ``if step < n`` and ``if step > 0`` around the halves -- is still
    # affine in that variable inside its own guard, just offset by where the
    # guard first holds. That offset is the whole relation between the two
    # counters, and without it the consumer's pick cannot be placed behind the
    # producer's (MHA decode: correct up to two key tiles, wrong from the
    # third, board 2026-08-16).
    _CMP = re.compile(r"^\s*(\w+)\s*(<=|>=|<|>)\s*([\w]+)\s*$")

    def _guard_first(cond, lv):
        """First induction value at which *cond* holds, as a linear form."""
        _t = getattr(cond, "expr", None)
        import os as _os
        if _os.environ.get("PYPTO_DBG_GUARD"):
            import sys as _sys
            print(f"GUARD lv={lv} cond={_t!r}", file=_sys.stderr)
        if not isinstance(_t, str):
            return None
        _m = _CMP.match(_t)
        if _m is None or _m.group(1) != lv:
            return None
        _op, _rhs = _m.group(2), _m.group(3)
        if _op in ("<", "<="):
            return ({}, 0)                     # true from the loop's start
        _r = (({}, int(_rhs)) if _rhs.lstrip("-").isdigit()
              else _lin_of(_LinName(_rhs)))
        if _r is None:
            return None
        return _lin_add(_r, ({}, 1)) if _op == ">" else _r

    def _guard_count(g, loop_inst):
        """How many iterations of *loop_inst* satisfy *g*, as a linear form.

        A guard bounded by the loop's own extent -- which is how EasyASC
        writes a peeled pipeline -- makes the two halves run the same number
        of times, and that is what lets two counters under different guards
        stay a fixed distance apart across the loop above them.
        """
        _lo, _st = loop_inst.kwargs.get("start"), loop_inst.kwargs.get("step")
        _stop = _lin_of(loop_inst.kwargs.get("stop"))
        if not isinstance(_lo, int) or _st != 1 or _stop is None:
            return None
        if g is None:
            return _lin_add(_stop, ({}, _lo), sign=-1)
        _lv = getattr(loop_inst.kwargs.get("var"), "name", None)
        _t = getattr(g.kwargs.get("cond"), "expr", None)
        _m = _CMP.match(_t) if isinstance(_t, str) else None
        if _m is None or _m.group(1) != _lv:
            return None
        _op, _rhs = _m.group(2), _m.group(3)
        _r = (({}, int(_rhs)) if _rhs.lstrip("-").isdigit()
              else _lin_of(_LinName(_rhs)))
        if _r is None:
            return None
        if _op == "<":
            return _lin_add(_r, ({}, _lo), sign=-1)
        if _op == "<=":
            return _lin_add(_lin_add(_r, ({}, 1)), ({}, _lo), sign=-1)
        if _op == ">":
            return _lin_add(_stop, _lin_add(_r, ({}, 1)), sign=-1)
        return _lin_add(_stop, _r, sign=-1)

    _loop_moves = {}
    for _sname, _part in side_streams:
        _open, _ifs = [], []
        for _pinst in _part:
            _opn = _pinst.opname
            if _opn == "start_loop":
                _open.append((id(_pinst), {}, len(_ifs), _pinst))
                _loop_moves[(id(_pinst), _sname)] = _open[-1][1]
                continue
            if _opn in ("start_if", "start_elif", "start_else"):
                if _opn != "start_if" and _ifs:
                    _ifs.pop()
                _ifs.append(_pinst)
                continue
            if _opn == "end_if":
                if _ifs:
                    _ifs.pop()
                continue
            if _opn == "end_loop":
                if _open:
                    _open.pop()
                continue
            _o = _pinst.kwargs.get("out", _pinst.kwargs.get("val"))
            _on = getattr(_o, "name", None)
            if _on is None or _on not in _multi_def or _opn == "create_var":
                continue
            _k = _counter_delta(_pinst, _on)
            _inner = _open[-1][3] if _open else None
            for _lid, _mv, _ifdepth, _ in _open:
                # One optional guard between the loop and the write; anything
                # deeper is not a shape this can reason about.
                _g = _ifs[_ifdepth:]
                _prev = _mv.get(_on, "unset")
                _entry = ((_k, _g[0] if len(_g) == 1 else None, _inner)
                          if (_k is not None and len(_g) <= 1) else None)
                if _prev != "unset" and _prev != _entry:
                    _entry = None
                _mv[_on] = _entry

    # Buffers with an absolute (constant-index) pick, and the loops that hold
    # it. A PyPTO Pro tile group has a cursor, not an index, so ``buf[0]``
    # means "the same slot on every pass" only while the number of picks per
    # iteration of that loop is a multiple of the slot count. It is not in
    # general -- LSTM's recurrence seeds the state once and then takes one
    # slot per timestep, so a body takes ``seq + 1`` -- and the phase then
    # shifts by one per iteration and the cube reads the slot the vector is
    # about to write. Every section that picks the buffer pads its count back
    # up to a multiple at the end of that body, which costs at most n-1 picks
    # per iteration and nothing else: a picked tile nobody reads is inert.
    _phase_loops = {}
    hoist_before = {}  # id(block-opening inst) -> [group record, ...]
    _gb_consumed = set()
    for _pinst in (i for _, _pt in side_streams for i in _pt):
        if _pinst.opname in ("get_buf", "set_constant_to_l1"):
            continue
        for _v in _pinst.kwargs.values():
            for _item in (_v if isinstance(_v, (list, tuple)) else (_v,)):
                _n = getattr(_item, "name", None)
                if _n:
                    _gb_consumed.add(_n)
    _cross_side = {}   # (buffer, counter generation) -> records, one per side
    for _sname, _part in side_streams:
        _gen, _path, _grp = {}, [], {}
        # Where the cursor of each group stands, as the linear form of the
        # index whose slot it is on.
        _cursor, _lstack = {}, []
        _cursor_rec = {}   # buffer -> the record the cursor sits on
        _val = {}          # reassigned name -> running linear value

        def _unguard(rec):
            """Lift a pick out of every branch it sits in.

            ``previous()`` and ``current()`` are read against the cursor, so
            the pick that last advanced it has to advance on *every* pass --
            a producer inside ``if step < n`` skips the drain iteration and
            leaves the consumer one slot too far back. A pick has no effect
            beyond choosing a tile, so hoisting it out of the guard is free.
            """
            if rec is None:
                return
            # Only branches *inside* the pick's innermost loop come off. A
            # path with no loop in it is the peeled prologue/epilogue of the
            # pipeline itself, and lifting that out of its own guard puts the
            # pick above the producer's, which then reads a slot chosen
            # before anything was written (MHA naive: right at 2 and 4 tasks
            # per core, wrong at 1 and 3 -- so a 32-core box passes and the
            # 28-core runner does not).
            while (rec["path"] and rec["path"][-1] not in _loop_var
                   and any(_b in _loop_var for _b in rec["path"])):
                rec["path"].pop()
        for _pinst in _part:
            _opn = _pinst.opname
            _wn = getattr(_pinst.kwargs.get("out",
                                            _pinst.kwargs.get("val")), "name", None)
            if (_wn in _multi_def and _opn not in ("get_buf", "start_loop",
                                                   "end_loop")):
                if _opn == "create_var":
                    _iv0 = _pinst.kwargs.get("init_value")
                    if _wn not in _val:
                        _val[_wn] = (({}, _iv0) if isinstance(_iv0, int)
                                     else _fresh(_wn))
                else:
                    _k = _counter_delta(_pinst, _wn)
                    _cur = _val.get(_wn)
                    _val[_wn] = (_lin_add(_cur, ({}, _k)) if
                                 (_k is not None and _cur is not None)
                                 else _fresh(_wn))
            if _opn == "start_loop":
                _lv = getattr(_pinst.kwargs.get("var"), "name", None)
                _lo, _stopf, _st = (_pinst.kwargs.get("start"),
                                    _lin_of(_pinst.kwargs.get("stop")),
                                    _pinst.kwargs.get("step"))
                _mv = _loop_moves.get((id(_pinst), _sname), {})
                _guarded = set()
                for _n, _e in _mv.items():
                    _k, _g, _inner = _e if _e else (None, None, None)
                    if _g is not None:
                        _guarded.add(_n)
                    _ok = (_k is not None and _st == 1 and _lv is not None
                           and _val.get(_n) is not None)
                    if _ok and _inner is _pinst:
                        # Written directly in this body: the name is its entry
                        # value plus one move per iteration since its guard
                        # first held.
                        _first = (({}, _lo) if _g is None else
                                  _guard_first(_g.kwargs.get("cond"), _lv))
                        _ok = _first is not None
                        if _ok:
                            _val[_n] = _lin_add(
                                _val[_n],
                                _lin_scale(_lin_add(_lin_atom(("loop", _lv)),
                                                    _first, sign=-1), _k))
                    elif _ok:
                        # Written in a loop further in: how far it moves per
                        # iteration of *this* loop is that loop's guarded trip
                        # count, and two counters whose counts are the same
                        # form move together even though neither total is
                        # known -- which is the whole relation between the two
                        # halves of a peeled pipeline.
                        _cnt = _guard_count(_g, _inner)
                        _ok = _cnt is not None
                        if _ok:
                            _val[_n] = _lin_add(
                                _val[_n],
                                _lin_atom(("iters", id(_pinst), _sname,
                                           _lin_key(_cnt), _k)))
                            _guarded.add(_n)
                    if not _ok:
                        _val[_n] = _fresh(_n)
                _lstack.append((_lv, _stopf, _st, _guarded))
            elif _opn == "end_loop" and _lstack:
                # Leaving the loop, the cursor sits where the last iteration
                # left it. For a unit step that is the induction variable at
                # ``stop - 1``; substitute it so a pick after the loop can
                # still be compared against the picks inside it.
                _lv, _lstop, _lstep, _guarded = _lstack.pop()
                _atom = ("loop", _lv)

                def _exit_value(_f, _last=None, _atom=_atom):
                    _co = _f[0].get(_atom, 0) if _f else 0
                    if not _co:
                        return _f
                    if _last is None:
                        return None
                    return _lin_add(
                        _lin_add(_f, ({_atom: _co}, 0), sign=-1),
                        _lin_scale(_last, _co))

                _last_v = (_lin_add(_lstop, ({}, 1), sign=-1)
                           if (_lv is not None and _lstop is not None
                               and _lstep == 1) else None)
                for _bn, _cl in list(_cursor.items()):
                    _cursor[_bn] = _exit_value(_cl, _last_v)
                for _n, _f in list(_val.items()):
                    # A guarded counter's exit value is not the body's form at
                    # the last induction value -- the guard may have stopped
                    # it earlier -- so it leaves the loop unknown.
                    _val[_n] = (_fresh(_n) if _n in _guarded
                                else (_exit_value(_f, _last_v) or _fresh(_n)))
            if _opn in ("start_loop", "start_if"):
                _path.append(id(_pinst))
            elif _opn in ("start_elif", "start_else"):
                if _path:
                    _path.pop()
                _path.append(id(_pinst))
            elif _opn in ("end_loop", "end_if"):
                if _path:
                    _path.pop()
                continue
            _out = getattr(_pinst.kwargs.get("out"), "name", None)
            if _opn != "get_buf" and _out in _gb_idx_vars:
                _gen[_out] = _gen.get(_out, 0) + 1
            if _opn != "get_buf":
                continue
            _ix = _pinst.kwargs.get("index")
            _ixn = getattr(_ix, "name", None)
            _ikey = ((_ixn, _gen.get(_ixn, 0)) if _ixn
                     else _ix if isinstance(_ix, int) else str(_ix))
            _key = (_pinst.kwargs["buf"].name, _sname, _ikey)
            _rec = _grp.get(_key)
            if _rec is None:
                _bufn = _pinst.kwargs["buf"].name
                _pl = _subst(_lin_of(_ix), _val)
                _cl = _cursor.get(_bufn)
                _d = _lin_delta(_pl, _cl) if _cl is not None else None
                if _d in (0, -1):
                    _pick = "current" if _d == 0 else "previous"
                    _unguard(_cursor_rec.get(_bufn))
                else:
                    # Either the index advanced (the ordinary case) or the two
                    # are not a fixed distance apart, and then advancing is
                    # what the old, index-blind emission always did.
                    _pick = "next"
                    _cursor[_bufn] = _pl
                _const_ix = isinstance(_ix, int)
                _rec = {"buf": _pinst.kwargs["buf"], "outs": [],
                        "path": (_trim_constant(_path, _bufn, _sname, _path)
                                 if _const_ix
                                 else _trim_invariant(_path, _ix, _sname)),
                        "side": _sname, "pick": _pick, "emitted": False,
                        "const_ix": _const_ix}
                _grp[_key] = _rec
                if _pick == "next":
                    _cursor_rec[_bufn] = _rec
                else:
                    _unguard(_rec)
                if _const_ix:
                    # An absolute slot has to be taken on every pass or the two
                    # vector sub-blocks -- one of which may own no rows -- walk
                    # the cursor different distances and publish to different
                    # halves of the double buffer.
                    _unguard(_rec)
                    # Only a pick that sits *inside* a loop can drift: one
                    # taken once, at the top of the kernel, is on whatever
                    # phase it is on and stays there. Recording those too
                    # would put a dead counter in every kernel that names a
                    # slot, and a scalar in a hot loop is not free here.
                    _in_loops = {_b for _b in _rec["path"] if _b in _loop_var}
                    if _in_loops:
                        _phase_loops.setdefault(_bufn, set()).update(_in_loops)
                # Declaration-adjacent get_bufs ride both streams of a mix
                # kernel as the same instruction objects, so the plan key
                # carries the side -- an id() alone lets the vector record
                # overwrite the cube one and its next() then lands in the
                # wrong section's scope.
                fold_next[(id(_pinst), _sname)] = _rec
            else:
                _k = 0
                while (_k < len(_rec["path"]) and _k < len(_path)
                       and _rec["path"][_k] == _path[_k]):
                    _k += 1
                _rec["path"] = _rec["path"][:_k]
                fold_next[(id(_pinst), _sname)] = _rec
            _rec["outs"].append(_pinst.kwargs["out"].name)
            _rec.setdefault("first_path", None)
            if _rec["first_path"] is None:
                _rec["first_path"] = list(_path)
        for _gkey, _rec in _grp.items():
            _cross_side.setdefault((_gkey[0], _gkey[2]), []).append(_rec)

    # EasyASC picks a slot with an explicit counter, and that counter advances
    # in the kernel body -- once per increment, seen by both halves of a mix
    # kernel. ``group.next()`` is per section, so the two sections stay on the
    # same slot only while their rotations sit at the same block depth. The
    # vector half routinely uses a slot inside a guard the cube half does not
    # have (a subblock handed no live rows skips the whole epilogue), and
    # rotating there leaves it one slot behind the Cube for every tile after
    # it -- reading the buffer the fixpipe filled two handoffs ago, with
    # nothing to say so. So a buffer both sides rotate folds to the block
    # prefix they share, not to each side's own.
    for _recs in _cross_side.values():
        if len(_recs) < 2:
            continue
        _common = list(_recs[0]["path"])
        for _r in _recs[1:]:
            _k = 0
            while (_k < len(_common) and _k < len(_r["path"])
                   and _common[_k] == _r["path"][_k]):
                _k += 1
            _common = _common[:_k]
        for _r in _recs:
            _r["path"] = list(_common)

    # An anchor deeper than the folded common block means the next() has
    # to be emitted before entering the block that holds the first use.
    for _recs in _cross_side.values():
        for _rec in _recs:
            _fp = _rec.get("first_path") or []
            if len(_fp) > len(_rec["path"]):
                hoist_before.setdefault(_fp[len(_rec["path"])], []).append(_rec)

    def _phase_counter(buf_name):
        return f"_phase_{buf_name}"

    def _phase_pad(buf_name, n_slots):
        """Lines that walk the cursor on to the next multiple of *n_slots*.

        The count is kept at run time rather than derived, because the number
        of picks a body takes is a trip count -- LSTM's is the sequence length
        -- and because a pick under a guard is one the other vector sub-block
        may not take. What matters is only that every section leaves the loop
        body on the same phase it entered on; which phase that is does not,
        since a rotation of the slots is a relabelling.
        """
        _c = _phase_counter(buf_name)
        return [f"for _pad_{buf_name} in pl.range(0, "
                f"(({n_slots} - {_c} % {n_slots}) % {n_slots}), 1):",
                f"    _tpad_{buf_name} = {groups[buf_name]}.next()",
                f"    {_c} += 1"]
    # A handle taken on one side and *used* on the other. ``get_buf`` is a
    # declaration, so auto_sync puts it in exactly one stream -- but a buffer
    # both sections touch needs a handle in both, because a tile variable is
    # scoped to the section that bound it. The split-K decode kernel is the
    # case: it takes its L1 query tile on the cube side and fills the rope
    # half of it from the vector side (a windowed UB->L1 insert, which only
    # the vector core can run), and the vector body then named a variable
    # bound in the cube's scope -- PyPTO Pro rejects it outright.
    #
    # Only an un-rotated record mirrors safely. One ``.next()`` per section
    # keeps the two on the same slot; cloning a rotation would need both
    # cursors to advance the same number of times, and the guards the two
    # sections do not share cannot promise that.
    section_clones = {}
    if side_streams and len(side_streams) > 1:
        # Per *buffer*, not per index group: a buffer indexed two different
        # ways has one record per (side, index), and a side that holds any of
        # them already has a handle.
        _buf_sides, _buf_recs = {}, {}
        for _ck, _crecs in _cross_side.items():
            _buf_sides.setdefault(_ck[0], set()).update(
                _r["side"] for _r in _crecs)
            _buf_recs.setdefault(_ck[0], []).extend(_crecs)
        for _bufn in sorted(_buf_recs):
            _crecs = _buf_recs[_bufn]
            for _sn, _ in side_streams:
                if (_sn in _buf_sides[_bufn]
                        or _sn not in (sec_of.get(_bufn) or set())):
                    continue
                if len(_crecs) > 1 or any(
                        _r["path"] or _r.get("first_path") for _r in _crecs):
                    gaps.append(
                        f"kernel:get_buf on {_bufn} is taken in one section "
                        f"and used in {_sn}, and it rotates -- the two "
                        "cursors cannot be kept in phase")
                    continue
                section_clones.setdefault(_sn, []).append(
                    dict(_crecs[0], side=_sn, emitted=False))

    # One body per section. PyPTO Pro puts the tile groups outside both
    # sections and the sections side by side, so the walk runs once per side
    # over a shared allocator: same groups, same mutex ids, one body each.
    # The sentinel is what keeps the bodies apart through cse and the dead
    # scalar sweep, which both want to see the lines as one list.
    def _emit_folded_getbuf(_rec):
        nonlocal tile_seq
        if not any(_on in _gb_consumed for _on in _rec["outs"]):
            _rec["emitted"] = True
            return
        buf = _rec["buf"]
        _pick = _rec.get("pick", "next")
        gkey = buf.name
        variants = l0_variants.get(buf.name, [])
        if variants:
            gkey = (buf.name, 0)
            for _on in _rec["outs"]:
                _vk = slot_variant.get(_on)
                if _vk is not None:
                    gkey = (buf.name, variants.index(_vk))
                    break
            # The variants alias one buffer, and behind them EasyASC has ONE
            # rotation counter incremented per matmul whichever geometry that
            # matmul asked for. Advancing only the variant in hand would let
            # the QK and PV operands both sit on slot 0 and overwrite each
            # other; advancing all of them keeps slot k the same slot for
            # every geometry, which is what the single counter means.
            for _vi in range(len(variants)):
                if (buf.name, _vi) != gkey:
                    tile_seq += 1
                    emit(f"t{tile_seq}_{buf.name}__v{_vi} = "
                         f"{groups[(buf.name, _vi)]}.{_pick}()")
        tile_seq += 1
        tv = f"t{tile_seq}_{buf.name}"
        emit(f"{tv} = {groups[gkey]}.{_pick}()")
        if _pick == "next" and buf.name in _phase_loops:
            emit(f"{_phase_counter(buf.name)} += 1")
        for _on in _rec["outs"]:
            tiles[_on] = tv
        if buf.name in l0c_split and not isinstance(gkey, tuple):
            # The column-block aliases rotate with the slot they overlay, so
            # their ``next()`` rides the same fold point. Column 0 *is* the
            # base tile.
            _amap = {l0c_split[buf.name][0]: tv}
            for _c0 in l0c_split[buf.name][1:]:
                _ag = l0c_alias_groups.get((buf.name, _c0))
                if _ag is None:
                    continue
                tile_seq += 1
                _atv = f"t{tile_seq}_{buf.name}_c{_c0}"
                emit(f"{_atv} = {_ag}.{_pick}()")
                tile_shape[_atv] = [list(buf.shape)[0],
                                    l0c_split[buf.name][1] - l0c_split[buf.name][0]]
                _amap[_c0] = _atv
            l0c_alias_tiles[buf.name] = _amap
        if not isinstance(gkey, tuple):
            # A shifted UB window over a rotating buffer advances with it, so
            # the alias handle is taken at the same fold point the base's is.
            for _ro, _co in sorted(ub_windows.get(buf.name, ())):
                _wg = groups.get(f"__ubwin_{buf.name}_{_ro}_{_co}")
                if _wg is None:
                    continue
                tile_seq += 1
                _wtv = f"t{tile_seq}_{buf.name}_w{_ro}_{_co}"
                emit(f"{_wtv} = {_wg}.{_pick}()")
                tiles[f"__ubwin_{buf.name}_{_ro}_{_co}"] = _wtv
                tile_shape[_wtv] = list(buf.shape)
            _nz_view_next(buf.name, l0_dtype.get(buf.name, buf.dtype.name),
                          _pick)
        if isinstance(gkey, tuple):
            _vshape, _ = variants[gkey[1]]
            tile_shape[tv] = list(_vshape)
        else:
            tile_shape[tv] = list(buf.shape)
        if buf.name in zn_group:
            tile_seq += 1
            _zv = f"t{tile_seq}_{buf.name}_zn"
            emit(f"{_zv} = {zn_group[buf.name]}.{_pick}()")
            zn_cur[buf.name] = _zv
            tile_shape[_zv] = [list(buf.shape)[1], list(buf.shape)[0]]
        for _roff in sorted(row_window_offsets.get(buf.name, ())):
            _rk = (buf.name, _roff)
            if _rk not in row_group:
                continue
            tile_seq += 1
            _rv = f"t{tile_seq}_{buf.name}_r{_roff}"
            emit(f"{_rv} = {row_group[_rk]}.{_pick}()")
            row_cur[_rk] = _rv
            tile_shape[_rv] = list(tile_shape[tv])
        # A re-typed alias of a rotated buffer advances with it. Emitting the
        # pair together is what keeps the two cursors on the same slot; the
        # alias shares the base's address and mutex ids, so auto_mutex still
        # sees one buffer and the ordering is the base's.
        for _dt, _shape in sorted(retype_plan.get(buf.name, {}).items()):
            _ak = (buf.name, _dt)
            if _ak not in retype_group:
                _bg = groups.get(buf.name)
                _ids = group_mutex.get(_bg)
                if _bg is None or not _ids:
                    gaps.append(f"kernel:reinterpret of {buf.name} to {_dt} "
                                "has no group to alias")
                    continue
                retype_group[_ak] = alloc_group(
                    f"{buf.name}_as_{_dt}", _shape, _dt, True,
                    slots=len(_ids), space="UB",
                    addr=group_addr[_bg], mutex_ids=_ids)
            tile_seq += 1
            _av = f"t{tile_seq}_{buf.name}_as_{_dt}"
            emit(f"{_av} = {retype_group[_ak]}.next()")
            retype_cur[_ak] = _av
            tile_shape[_av] = list(_shape)
        _rec["emitted"] = True

    # Which events each section touches. Only those get armed and drained
    # there: the region markers ride both streams of a mix kernel, and a
    # cube-pipe event armed on the vector core names a pipe it does not have.
    from .sync import events_used as _events_used
    side_events = {name: _events_used(st) for name, st in side_streams} \
        if sync is not None else {}
    for _side_name, stream in side_streams:
        _sync = sync.get(_side_name) if isinstance(sync, dict) else sync
        body.append(SECTION_MARK + _side_name)
        sec_head[0] = len(body)
        indent = 2
        _loop_stack = []
        for _bn in sorted(_phase_loops):
            if _pick_blocks.get((_bn, _side_name)):
                emit(f"{_phase_counter(_bn)} = 0")
        loop_vars.clear()
        sc.expr.clear()
        _cc_run = {}
        # The mask-spill scratch (see ``micro_mask_to_ub``) is declared with
        # the section's other tiles, not at the call site: a call site can sit
        # inside a loop that runs zero times, and a name bound there is not
        # bound when the second call site reads it.
        for _sdt in sorted({_d for _n, _d in (mask_spill or {}).items()
                            if any(i.opname == "call_micro"
                                   and i.kwargs.get("name") == _n
                                   for i in stream)}):
            _skey = f"__mask_spill_{_sdt}"
            if _skey not in groups:
                groups[_skey] = alloc_group(
                    f"mask_spill_{_sdt}", [1, MASK_SPILL_LANES], _sdt,
                    False, slots=1, space="UB")
            if _skey + "_tile" not in tiles:
                tile_seq += 1
                _sv = f"t{tile_seq}_mask_spill_{_sdt}"
                emit(f"{_sv} = {groups[_skey]}.next()")
                tiles[_skey + "_tile"] = _sv
                tile_shape[_sv] = [1, MASK_SPILL_LANES]
        # And the register-gather slot (see ``micro_gather``), on the same
        # terms: declared with the section's tiles, one group per dtype, one
        # whole vector register wide.
        for _rdt in sorted({_d for _n, _d in (reg_spill or {}).items()
                            if any(i.opname == "call_micro"
                                   and i.kwargs.get("name") == _n
                                   for i in stream)}):
            _rkey = f"__reg_spill_{_rdt}"
            _rlanes = REG_SPILL_BYTES // DT_BYTES[_rdt]
            if _rkey not in groups:
                groups[_rkey] = alloc_group(
                    f"reg_spill_{_rdt}", [1, _rlanes], _rdt,
                    False, slots=1, space="UB")
            if _rkey + "_tile" not in tiles:
                tile_seq += 1
                _rv = f"t{tile_seq}_reg_spill_{_rdt}"
                emit(f"{_rv} = {groups[_rkey]}.next()")
                tiles[_rkey + "_tile"] = _rv
                tile_shape[_rv] = [1, _rlanes]
        _pending_clones = list(section_clones.get(_side_name, ()))
        for inst in stream:
            op, kw = inst.opname, inst.kwargs
            # Mirrored handles (above) go in at this section's top level, as
            # soon as the group they name has been declared -- the buffer's
            # own ``create_dbuf`` rides both streams, so that point is always
            # ahead of the use that needs the handle. Emitting them inside a
            # block would rotate the cursor once per trip against a cube that
            # rotates once.
            if _pending_clones and indent == 2:
                for _rec in list(_pending_clones):
                    if _rec["buf"].name in groups:
                        _emit_folded_getbuf(_rec)
                        _pending_clones.remove(_rec)
            if op not in CROSSCORE:
                _cc_run.clear()
            for _rec in hoist_before.get(id(inst), ()):
                # Control-flow instructions ride both streams of a mix
                # kernel as the same objects; only this side's plans fire.
                if _rec["side"] == _side_name and not _rec["emitted"]:
                    _emit_folded_getbuf(_rec)
            if _sync is not None:
                lines = _sync.translate(inst, loop_vars[-1] if loop_vars else None)
                if lines is not None:
                    for line in lines:
                        emit(line)
                    continue
            if sc.handle(op, kw):
                continue

            if op == "create_gm_tensor":
                t = kw["val"]
                gm_rank[t.name] = list(t.shape)
                # A mix kernel's declarations ride both streams, and a tensor
                # both halves touch -- the band the vector core writes the
                # recurrent state into and the cube reads back -- would arrive
                # twice. One parameter, as ``split_workspace`` already has it;
                # two is not a wider signature, it is a duplicate argument name
                # and the module does not parse.
                if (not t.name.startswith("_tmp_")
                        and not any(n == t.name for n, _, _ in gm_params)):
                    gm_params.append((t.name, list(t.shape), t.dtype.name))

            elif op == "split_workspace":
                # AscendC carves this out of the runner-provided workspace
                # blob; PyPTO Pro has no workspace surface, so the region
                # becomes one more GM parameter and the host wrapper
                # allocates it (torch.empty -- never zeros, the runner has
                # no ZerosLike). Parameter order follows instruction order,
                # which is how genpkg matches ``kern.workspace_shapes``.
                t = kw["val"]
                ws_name = (kw.get("name") or "")
                if not ws_name or ws_name.startswith("_tmp_"):
                    ws_name = f"ws_arg{sum(1 for n, _, _ in gm_params if n.startswith('ws_arg'))}"
                gm_rank[t.name] = list(t.shape)
                gm_rank[ws_name] = list(t.shape)
                # A mix kernel's declaration rides both streams; one parameter.
                if not any(n == ws_name for n, _, _ in gm_params):
                    gm_params.append((ws_name, list(t.shape), t.dtype.name))
                if t.name != ws_name:
                    gm_views[t.name] = (ws_name, ["0"] * len(t.shape))

            elif op in BUF_DECL_OPS:
                buf = kw["val"]
                space = buf.position.name
                if space not in MEM_SPACE:
                    gaps.append(f"kernel:{op} in position {space}")
                    continue
                # EasyASC declares ``_l0a`` / ``_l0b`` / ``_btbuf`` for every
                # kernel, vec-only ones included, so allocating each one on sight
                # would hand a pure elementwise operator three tile groups it never
                # touches and burn six mutex ids doing it. UB stays unconditional:
                # its addresses are what ``resources()`` checks and what genpkg
                # re-fits against, and they should not move because a kernel grew a
                # branch that skips a buffer.
                if space != "UB" and buf.name not in buf_used:
                    continue
                nslots = BUF_SLOTS[op]
                variants = l0_variants.get(buf.name, [])
                if variants and space in ("L0A", "L0B"):
                    # One EasyASC ``_l0a`` / ``_l0b`` DBuff, several fragment
                    # geometries: the QK product moves a [tile_m, D] operand
                    # and the PV product a [tile_m, TILE_N] one out of the
                    # same buffer. AscendC reinterprets one allocation, so the
                    # variants are *aliases*, not neighbours -- laying them
                    # end to end asks for 96 KB of a 64 KB L0A on the D64
                    # flash body, and the kernel device-faults (507015).
                    # Same base, same mutex ids, and the space bumps by the
                    # widest variant.
                    _slots = nslots
                    _vsz = [int(_vs[0]) * int(_vs[1])
                            * DT_BYTES[_vd if _vd != "?" else buf.dtype.name]
                            for _vs, _vd in variants]
                    _stride = max(_vsz)
                    _base = space_addr[space]
                    _v0 = None
                    for _vi, (_vshape, _vdt) in enumerate(variants):
                        _nm = (buf.name if len(variants) == 1
                               else f"{buf.name}__v{_vi}")
                        _dtn = _vdt if _vdt != "?" else buf.dtype.name
                        _g = alloc_group(
                            _nm, list(_vshape), _dtn, buf.name in sliced,
                            slots=_slots, space=space,
                            addr=[_base + _si * _stride
                                  for _si in range(_slots)],
                            mutex_ids=None if _v0 is None
                            else group_mutex[_v0],
                            # The variants are one EasyASC buffer, so it is
                            # that buffer's name the instruction stream --
                            # and therefore the conflict map -- knows them by.
                            conflict_key=buf.name)
                        groups[(buf.name, _vi)] = _g
                        if _v0 is None:
                            _v0 = _g
                    # One allocation, `slots` slots of the widest variant --
                    # which is what the single AscendC DBuff behind these is.
                    space_addr[space] += _slots * _stride
                    if space == "UB":
                        ub_addr = max(space_addr["UB"], ub_addr)
                    groups[buf.name] = groups[(buf.name, 0)]
                    continue
                base_shape = l0_shape.get(buf.name, buf.shape)
                shape = ([base_shape[1], base_shape[0]] if buf.name in b_side
                         else base_shape)
                groups[buf.name] = alloc_group(
                    buf.name, shape, l0_dtype.get(buf.name, buf.dtype.name),
                    buf.name in sliced, slots=nslots, space=space)
                _zn_alias(buf, base_shape, space)
                _row_alias(buf, shape, space, slots=nslots)
                if space == "UB" and buf.name in ub_windows:
                    # The same shifted-window aliases a resident UB tensor
                    # gets, over a rotating buffer: one alias group per static
                    # window, ``slots`` slots at the base group's stride so
                    # slot i of the window overlays slot i of the buffer. The
                    # ``.next()`` rides the base's, below.
                    _bslots = len(group_mutex[groups[buf.name]])
                    _bisz = DT_BYTES[l0_dtype.get(buf.name, buf.dtype.name)]
                    _bslot_sz = int(shape[0]) * int(shape[1]) * _bisz
                    _bbase = group_addr[groups[buf.name]]
                    for _ro, _co in sorted(ub_windows[buf.name]):
                        _wkey = f"__ubwin_{buf.name}_{_ro}_{_co}"
                        if _wkey in groups:
                            continue
                        _wo = (_ro * int(shape[1]) + _co) * _bisz
                        # PyPTO Pro refuses a tile group whose mutex ids
                        # repeat, so a rotating alias cannot share one id the
                        # way a single-slot window does. The base group's ids
                        # are distinct and are the ordering this wants anyway:
                        # a write through the window orders against a read
                        # through the buffer exactly as if both went through
                        # the buffer.
                        groups[_wkey] = alloc_group(
                            f"{buf.name}_w{_ro}_{_co}", list(shape),
                            l0_dtype.get(buf.name, buf.dtype.name), False,
                            slots=_bslots, space="UB",
                            mutex_ids=group_mutex[groups[buf.name]],
                            addr=[_bbase + _si * _bslot_sz + _wo
                                  for _si in range(_bslots)])
                if space == "UB" and buf.name in ub_nz_views:
                    _nzslots = len(group_mutex[groups[buf.name]])
                    _nzdt = l0_dtype.get(buf.name, buf.dtype.name)
                    _nz_view_aliases(
                        buf.name, _nzdt, _nzslots,
                        group_addr[groups[buf.name]],
                        int(shape[0]) * int(shape[1]) * DT_BYTES[_nzdt],
                        mutex_ids=group_mutex[groups[buf.name]])
                if space == "L0C" and buf.name in l0c_split:
                    # One alias group per column block past the first. An Acc
                    # tile is NZ over 16-wide fractal columns, so block ``c0``
                    # begins ``c0 * align16(M)`` elements into the tile, and an
                    # alias declared at that address with the same M has the
                    # same fractal stride -- it *is* the block. The ids are the
                    # base group's, which is what ``mutex_ids`` is for: a write
                    # through the alias orders against a read through the base
                    # exactly as if both went through the base.
                    _cols = l0c_split[buf.name]
                    _splitn = _cols[1] - _cols[0]
                    _rows16 = ((int(shape[0]) + 15) // 16) * 16
                    _isz = DT_BYTES[l0_dtype.get(buf.name, buf.dtype.name)]
                    _slots = len(group_mutex[groups[buf.name]])
                    _base_addr = group_addr[groups[buf.name]]
                    _slot_sz = int(shape[0]) * int(shape[1]) * _isz
                    for _c0 in _cols[1:]:
                        l0c_alias_groups[(buf.name, _c0)] = alloc_group(
                            f"{buf.name}_c{_c0}", [shape[0], _splitn],
                            l0_dtype.get(buf.name, buf.dtype.name),
                            buf.name in sliced, slots=_slots, space=space,
                            addr=[_base_addr + _si * _slot_sz
                                  + _c0 * _rows16 * _isz
                                  for _si in range(_slots)],
                            mutex_ids=group_mutex[groups[buf.name]])

            elif op == "create_tensor":
                # A resident UB buffer. Unlike a DBuff it is never handed out by
                # get_buf -- the Tensor *is* the tile -- so it is registered here
                # and the single slot is taken once, at the point of declaration.
                buf = kw["val"]
                space = getattr(getattr(buf, "position", None), "name", None)
                if space is None:
                    continue
                if space not in MEM_SPACE:
                    gaps.append(f"kernel:create_tensor in position {space}")
                    continue
                if space == "UB":
                    if declared.get(buf.name) == ("pending",):
                        # Declarations ride both streams; the group was
                        # allocated on first sight and the per-section
                        # ``.next()`` lands below, on the side whose stream
                        # actually uses the tensor.
                        secs = sec_of.get(buf.name) or {_side_name}
                        if (_side_name in secs
                                and f"__nx_{_side_name}_{buf.name}" not in tiles):
                            tile_seq += 1
                            tv = f"t{tile_seq}_{buf.name}"
                            emit(f"{tv} = {groups[buf.name]}.next()")
                            tiles[buf.name] = tv
                            tiles[f"__cur_{buf.name}"] = tv
                            tiles[f"__nx_{_side_name}_{buf.name}"] = tv
                            tile_shape[tv] = list(buf.shape)
                        for _ro, _co in sorted(ub_windows.get(buf.name, ())):
                            _wkey = f"__ubwin_{buf.name}_{_ro}_{_co}"
                            if _wkey not in groups:
                                _wo = (_ro * list(buf.shape)[1] + _co) \
                                    * DT_BYTES[buf.dtype.name]
                                groups[_wkey] = alloc_group(
                                    f"{buf.name}_w{_ro}_{_co}",
                                    list(buf.shape), buf.dtype.name, False,
                                    slots=1, space="UB", shared_mutex="window",
                                    addr=group_addr[groups[buf.name]] + _wo)
                            if (_side_name == "cube"
                                    and f"__nx_cube_{_wkey}" not in tiles):
                                tile_seq += 1
                                _wtv = f"t{tile_seq}_{buf.name}_w{_ro}_{_co}"
                                emit(f"{_wtv} = {groups[_wkey]}.next()")
                                tiles[_wkey] = _wtv
                                tiles[f"__nx_cube_{_wkey}"] = _wtv
                                tile_shape[_wtv] = list(buf.shape)
                        if buf.name in ub_nz_views:
                            _nz_view_aliases(
                                buf.name, buf.dtype.name, 1,
                                group_addr[groups[buf.name]], 0,
                                mutex_ids=group_mutex[groups[buf.name]])
                            if f"__nx_nz_{_side_name}_{buf.name}" not in tiles:
                                tiles[f"__nx_nz_{_side_name}_{buf.name}"] = 1
                                _nz_view_next(buf.name, buf.dtype.name)
                        continue
                    if buf.name in declared:
                        continue
                    declared[buf.name] = (list(buf.shape), buf.dtype.name, space)
                    # VF-private tensors (nothing but VF code touches them)
                    # need no auto_mutex ordering, but they still live in a
                    # single-slot group: the board's PyPTO has no bare
                    # ``pl.make_tile``. They all share one mutex id so a
                    # qr-sized kernel stays inside the hard 0-31 budget.
                    groups[buf.name] = alloc_group(
                        buf.name, list(buf.shape), buf.dtype.name,
                        buf.name in sliced, slots=1, space=space,
                        shared_mutex=buf.name not in ub_engine_touched)
                    declared[buf.name] = ("pending",)
                    secs = sec_of.get(buf.name) or {_side_name}
                    if (_side_name in secs
                            and f"__nx_{_side_name}_{buf.name}" not in tiles):
                        tile_seq += 1
                        tv = f"t{tile_seq}_{buf.name}"
                        emit(f"{tv} = {groups[buf.name]}.next()")
                        tiles[buf.name] = tv
                        tiles[f"__cur_{buf.name}"] = tv
                        tiles[f"__nx_{_side_name}_{buf.name}"] = tv
                        tile_shape[tv] = list(buf.shape)
                    for _ro, _co in sorted(ub_windows.get(buf.name, ())):
                        _wkey = f"__ubwin_{buf.name}_{_ro}_{_co}"
                        if _wkey not in groups:
                            _wo = (_ro * list(buf.shape)[1] + _co) \
                                * DT_BYTES[buf.dtype.name]
                            groups[_wkey] = alloc_group(
                                f"{buf.name}_w{_ro}_{_co}",
                                list(buf.shape), buf.dtype.name, False,
                                slots=1, space="UB", shared_mutex="window",
                                addr=group_addr[groups[buf.name]] + _wo)
                        if (_side_name == "cube"
                                and f"__nx_cube_{_wkey}" not in tiles):
                            tile_seq += 1
                            _wtv = f"t{tile_seq}_{buf.name}_w{_ro}_{_co}"
                            emit(f"{_wtv} = {groups[_wkey]}.next()")
                            tiles[_wkey] = _wtv
                            tiles[f"__nx_cube_{_wkey}"] = _wtv
                            tile_shape[_wtv] = list(buf.shape)
                    if buf.name in ub_nz_views:
                        _nz_view_aliases(
                            buf.name, buf.dtype.name, 1,
                            group_addr[groups[buf.name]], 0,
                            mutex_ids=group_mutex[groups[buf.name]])
                        if f"__nx_nz_{_side_name}_{buf.name}" not in tiles:
                            tiles[f"__nx_nz_{_side_name}_{buf.name}"] = 1
                            _nz_view_next(buf.name, buf.dtype.name)
                    continue
                if buf.name in l0c_split and space == "L0C":
                    cols = l0c_split[buf.name]
                    splitn = cols[1] - cols[0]
                    slot_shape = [buf.shape[0], splitn]
                    groups[buf.name] = alloc_group(
                        buf.name, slot_shape, buf.dtype.name,
                        buf.name in sliced, slots=len(cols), space=space)
                    slot_map = {}
                    for c0 in cols:
                        tile_seq += 1
                        tv = f"t{tile_seq}_{buf.name}_c{c0}"
                        emit(f"{tv} = {groups[buf.name]}.next()")
                        tile_shape[tv] = slot_shape
                        slot_map[c0] = tv
                    l0c_slots[buf.name] = slot_map
                    tiles[buf.name] = slot_map[cols[0]]
                    tiles[f"__cur_{buf.name}"] = slot_map[cols[0]]
                    continue
                # Same treatment the DBuff path gives a cube operand: an L0
                # fragment is declared at the size of one move, and a plain B
                # is declared [K, N] because PyPTO Pro's rhs is physically
                # [K, N] while EasyASC writes it [N, K]. Both were missing
                # here, so a ``Tensor(..., Position.L1)`` handed whole to a
                # matmul kept its EasyASC shape while the offsets and the
                # valid shape around it were already swapped -- invisible
                # while the tile was square (every ported B until now), a
                # parse error the moment it is not (GQA's one-shot body
                # declares [Skv, D] = [256, 128] and moves column 128).
                base_shape = l0_shape.get(buf.name, list(buf.shape))
                shape = ([base_shape[1], base_shape[0]] if buf.name in b_side
                         else base_shape)
                groups[buf.name] = alloc_group(
                    buf.name, shape, l0_dtype.get(buf.name, buf.dtype.name),
                    buf.name in sliced, slots=1, space=space)
                _zn_alias(buf, base_shape, space, slots=1)
                tile_seq += 1
                tv = f"t{tile_seq}_{buf.name}"
                emit(f"{tv} = {groups[buf.name]}.next()")
                tiles[buf.name] = tv
                tiles[f"__cur_{buf.name}"] = tv
                tile_shape[tv] = list(buf.shape)
                if buf.name in zn_group:
                    tile_seq += 1
                    _zv = f"t{tile_seq}_{buf.name}_zn"
                    emit(f"{_zv} = {zn_group[buf.name]}.next()")
                    zn_cur[buf.name] = _zv
                    tile_shape[_zv] = [buf.shape[1], buf.shape[0]]

            elif op == "create_varlist":
                vl = kw["varlist"]
                sc.varlists[vl.name] = int(vl.length)

            elif op == "create_var":
                v, init = kw["val"], kw.get("init_value")
                # ``int`` alone missed floats: a float initialiser fell through
                # to a literal 0, which is right for 0.0 by luck and wrong for
                # anything else. Keep the type too -- an ``int`` where the
                # kernel declared a float scalar changes what the arithmetic
                # around it does.
                literal = ((float_literal(float(init)) or repr(float(init)))
                           if getattr(v.dtype, "name", None) == "float"
                           and isinstance(init, (int, float))
                           else init if isinstance(init, int) else None)
                # A bare Python literal is an int32 to PyPTO Pro, and an int32
                # is the wrong container for a 64-bit suppression word or an
                # unsigned bit pattern: the recurrence built on it silently
                # runs 32 bits wide. ``pl.const`` is the only place the target
                # accepts a scalar dtype, so a Var declared at any width other
                # than the default int32/fp32 pair is seeded through it.
                _dtn = getattr(v.dtype, "name", None)
                _wide = WIDE_SCALAR_DT.get(_dtn)
                if _wide is not None:
                    literal = (f"pl.const({literal if literal is not None else 0}"
                               f", {dt_vf(_wide)})")
                if v.name in sc.materialised:
                    # A carried scalar needs a real binding before the loop that
                    # updates it; an uninitialised one starts at zero, which is
                    # what EasyASC's ``Var`` does.
                    emit(f"{v.name} = {literal if literal is not None else 0}")
                    sc.expr[v.name] = v.name
                elif literal is not None:
                    sc.expr[v.name] = str(literal)

            elif op == "start_loop":
                _loop_stack.append(id(inst))
                var = kw["var"].name
                sc.expr.pop(var, None)
                loop_vars.append(var)
                start = sc.render(kw["start"])
                stop, step = sc.render(kw["stop"]), sc.render(kw["step"])
                # A loop whose step already covers its whole range runs at most
                # once, so inside the body the variable *is* the start value. Say
                # so: EasyASC's ``matmul(splitn=)`` expands into one mmad per
                # column strip, each aimed at ``dst_col0 = <loop var>``, and with
                # ``split_n == tile_n`` -- which is every GroupedMatmul kernel --
                # there is exactly one strip at offset zero. PyPTO Pro's
                # ``pl.matmul`` writes the whole destination tile, so without this
                # the strip offset reads as a sub-rectangle write and the mmad is
                # refused, over a value that is provably zero.
                if _covers_range(stop, step):
                    sc.expr[var] = start
                emit(f"for {var} in pl.range({start}, {stop}, {step}):")
                indent += 1
                open_block()
                taken = set()

            elif op == "end_loop":
                _lid = _loop_stack.pop() if _loop_stack else None
                for _bn in sorted(_phase_loops):
                    if (_lid in _phase_loops[_bn]
                            and _pick_blocks.get((_bn, _side_name))):
                        for _pl_line in _phase_pad(
                                _bn, len(group_mutex[groups[_bn]])):
                            emit(_pl_line)
                close_block()
                indent -= 1
                taken = set()
                if loop_vars:
                    loop_vars.pop()

            elif op in ("start_if", "start_elif", "start_else", "end_if"):
                # PyPTO Pro takes a real Python if/elif/else inside @pl.jit; its
                # parser walks ast.If and the C++ ConvertToSSA pass inserts the phi
                # nodes, so branches only have to come out as source. ``taken`` is
                # cleared the way the loop handlers clear it: a tile bound in one
                # branch is not bound after the branch closes.
                if op != "start_if":
                    close_block()
                    indent -= 1
                if op in ("start_if", "start_elif"):
                    cond = render_condition(kw["cond"], sc, gaps)
                    emit(f"{'if' if op == 'start_if' else 'elif'} "
                         f"{cond if cond is not None else 'REFUSED_CONDITION'}:")
                elif op == "start_else":
                    emit("else:")
                if op != "end_if":
                    indent += 1
                    open_block()
                taken = set()

            elif op in ("break_loop", "continue_loop"):
                # PyPTO Pro's parser walks ``ast.Break`` / ``ast.Continue``
                # inside a ``pl.range`` body, so the DSL's own early exit is
                # already the target's. This is what lets a data-dependent
                # ``while`` be written as a bounded loop that leaves early --
                # the only sequential-recurrence shape a traced DSL can emit.
                emit("break" if op == "break_loop" else "continue")

            elif op == "get_buf":
                _rec = fold_next.get((id(inst), _side_name))
                if _rec is None:
                    gaps.append(f"kernel:get_buf on {kw['buf'].name} missing "
                                "from the fold plan")
                    continue
                if not _rec["emitted"]:
                    _emit_folded_getbuf(_rec)

            elif op == "slice_tensor":
                tiles[kw["out"].name] = tiles[kw["src"].name]
                span = [sc.render(s) for s in kw["span"]]
                ub_views[kw["out"].name] = span
                ub_span_val[kw["out"].name] = [
                    getattr(sv, "value", sv) for sv in kw["span"]]
                tile_span[tiles[kw["src"].name]] = span
                # Whether the window starts at the tile's own origin and walks
                # it one element at a time. ``set_validshape`` can say how much
                # of a tile is live but not where the live part starts, so a
                # shifted or strided window has to go the long way round.
                offsets = [sc.render(o) for o in kw.get("offset", [])]
                ub_offset[kw["out"].name] = offsets
                _steps = [str(t) for t in kw.get("step", [])]
                ub_step1[kw["out"].name] = _steps in (["1", "1"], [])
                ub_origin[kw["out"].name] = (
                    offsets == ["0", "0"] and _steps == ["1", "1"])

            elif op == "slice_gm_tensor":
                base = gm_views.get(kw["src"].name, (kw["src"].name, None))[0]
                gm_views[kw["out"].name] = (
                    base, _reshape_coords(kw["src"].name,
                                          [sc.render(o) for o in kw["offset"]]))

            elif op == "reshape_gm_tensor":
                # Same buffer, different declared shape. The host passes one
                # tensor, so the view is an alias of it and every coordinate
                # taken against the view converts back on the way to a DMA.
                src, out = kw["src"], kw["out"]
                base = gm_views.get(src.name, (src.name, None))[0]
                gm_views[out.name] = (base, None)
                gm_rank[out.name] = list(out.shape)
                _bshape = gm_rank.get(base) or list(src.shape)
                _brender = [sc.render(d) for d in _bshape]
                if len(_brender) >= 2 and base in gm_base_pitch:
                    _brender[-1] = gm_base_pitch[base]
                gm_reshape[out.name] = (
                    [sc.render(d) for d in out.shape], _brender)

            elif op == "set_hf32":
                # HF32 is a reduced-precision fp32 matmul mode, and it is a mode:
                # ``asc_enable_hf32()`` turns it on, ``asc_set_fp32_mode()`` turns
                # it off. CANN's own gemm kernels wrap a region in
                # ``SetHF32Mode(1) ... SetHF32Mode(0)``, so 0 is the resting state,
                # and PyPTO Pro never emits either -- it has no HF32 surface at all,
                # so its matmuls run in the default fp32 mode. Disabling HF32 is
                # therefore already true here and the call is dropped; *enabling* it
                # is a real gap, because nothing in PyPTO Pro can express it.
                if kw.get("enable"):
                    gaps.append("kernel:set_hf32(True) - PyPTO Pro has no HF32 mode")

            elif op == "set_constant_to_l1":
                # AscendC's mmad contracts the full declared tile, so ragged
                # shapes must zero the L1 slack first. PyPTO Pro's matmul
                # honours ``set_validshape`` on the L1 tile (bitwise-verified
                # on grouped_matmul's ragged K), so the fill has no reader:
                # every load emits its own valid extents. Dropped, not a gap.
                pass

            elif op == "gm_to_l1":
                # The plain strided GM -> L1 copy: the source is already in the
                # layout the cube wants, so there is no repack -- ``n_burst``
                # runs of ``burst_len`` fractal rows, source gap ``src_stride``,
                # destination gap ``dst_stride``, all in 32-byte blocks. This is
                # how a FRACTAL_NZ KV cache is read.
                #
                # It maps onto one NZ2NZ ``pl.load``: ``TLoadCubeNZ2NZ``
                # takes ``nBurst`` from the source's fractal-group count,
                # ``lenBurst`` from ``validRow`` (32-byte fractal rows) and
                # ``dstStride`` from ``TileData::Rows``, which is the same four
                # numbers ``gm_to_l1`` carries. That needs a source declared
                # ``pl.NZ``; a *row-major* view of the same bytes would also
                # describe the copy, but PyPTO Pro refuses one on a Mat tile
                # (``Mat tiles require layout in {NZ, ZN}``).
                dst, src = kw["dst"], kw["src"]
                base, off = gm_views.get(src.name, (src.name, ["0", "0"]))
                _fk = fractal_copy_inst.get(id(inst))
                _tile0 = tiles.get(dst.name)
                if _fk is None or _tile0 is None:
                    gaps.append(
                        f"kernel:{op} destination is not an L1 tile at a "
                        "fractal-aligned literal row")
                    continue
                if gm_layout.get(base) != "NZ":
                    gaps.append(
                        f"kernel:{op} reads {base} as a plain strided copy, so "
                        "the source is already fractal; declare it NZ in the "
                        "binding (gm_layout) -- a Mat tile takes NZ2NZ and "
                        "PyPTO Pro refuses a row-major Mat view of it")
                    continue
                _fv = _tile0 if not _fk[1] else row_cur.get(_fk)
                if _fv is None:
                    gaps.append(f"kernel:{op} into row {_fk[1]} of {_tile0} "
                                "has no alias group")
                    continue
                _nb = literal_int(kw.get("n_burst"))
                _bl = literal_int(kw.get("burst_len"))
                _ss = literal_int(kw.get("src_stride"))
                _ds = literal_int(kw.get("dst_stride"))
                if None in (_nb, _bl, _ss, _ds):
                    gaps.append(f"kernel:{op} has a run-time burst geometry "
                                f"(n_burst={kw.get('n_burst')}, "
                                f"burst_len={kw.get('burst_len')}, "
                                f"src_stride={kw.get('src_stride')}, "
                                f"dst_stride={kw.get('dst_stride')})")
                    continue
                _vrows, _vcols = tile_shape.get(_fv, [None, None])
                _dt = dst.dtype.name
                _c0 = max(1, 32 // DT_BYTES[_dt])
                # ``dstStride`` is ``TileData::Rows * 32``, so the gap the
                # kernel asked for has to be the one the tile already has.
                # Anything else would need a second stride, which the load has
                # no argument for.
                if _ds + _bl != _vrows:
                    gaps.append(
                        f"kernel:{op} wants a destination pitch of "
                        f"{_ds + _bl} fractal rows; {_fv} is {_vrows}")
                    continue
                if _nb * _c0 != _vcols:
                    gaps.append(f"kernel:{op} moves {_nb} fractal groups into "
                                f"a tile {_vcols} columns wide")
                    continue
                # ``gmStride`` is ``BaseShape2D``'s rows * 32 bytes, and
                # ``BaseShape2D`` is the *host view's* shape. So the fractal
                # height the host declares has to be the one this burst walks;
                # for an NZ parameter that height is what the binding names,
                # and there is no second stride to express anything else.
                if base in gm_flat2d:
                    if not expr_equiv(f"({_ss + _bl})", gm_flat2d[base],
                                      pin=param_pin):
                        gaps.append(
                            f"kernel:{op} steps {_ss + _bl} fractal rows "
                            f"between groups; {base} declares "
                            f"{gm_flat2d[base]}. For an NZ parameter the "
                            "binding names the host view's row count, which "
                            "is the only stride the load reads")
                        continue
                # The trace's flat offset becomes a coordinate of the
                # declared rank -- PyPTO Pro checks the two against each other
                # ("Offset dimensions (1) != tensor dimensions (2)") -- and for
                # an NZ tensor that is ``[0, flat]``, not a split.
                off = _gm2d_coords(base, off)
                emit(f"pl.set_validshape({_fv}, [{_bl}, {_vcols}])")
                emit(f"pl.load({_fv}, {base}, [{', '.join(off)}])")

            elif op == "gm_to_l1_pad":
                # The flat GM->L1 burst, and the reason it exists beside
                # ``gm_to_l1_nd2nz`` is that it does NOT fractalise. That is
                # what a bias row needs: nd2nz would cut a [1, N] vector into
                # 16-column blocks and the L1->C2 copy that follows would carry
                # only the first one.
                #
                # ``pl.load`` fills a Mat tile from its own origin and takes no
                # burst geometry, so the only shape of this copy that lowers is
                # the one that covers the destination tile exactly. A partial
                # fill, a source stride between bursts or a destination row gap
                # each mean something ``pl.load`` cannot say, and guessing would
                # leave part of the tile holding whatever the last kernel left.
                dst, src = kw["dst"], kw["src"]
                tile = tiles.get(dst.name)
                if tile is None:
                    gaps.append("kernel:gm_to_l1_pad destination is not a tile")
                    continue
                _shape = tile_shape.get(tile)
                if _shape is None or len(_shape) < 2:
                    gaps.append("kernel:gm_to_l1_pad destination tile has no "
                                "declared 2-D shape")
                    continue
                _isz = dst.dtype.size
                _dstr = kw.get("dst_stride")
                _rows = expr_equiv(f"({sc.render(kw.get('n_burst'))})",
                                   f"({_shape[0]})", pin=param_pin)
                _cols = expr_equiv(f"({sc.render(kw.get('burst_len_byte'))})",
                                   f"({_shape[-1]}) * {_isz}", pin=param_pin)
                if not (isinstance(_dstr, int) and _dstr == 0 and _rows and _cols):
                    gaps.append(
                        f"kernel:gm_to_l1_pad moves "
                        f"{sc.render(kw.get('n_burst'))} x "
                        f"{sc.render(kw.get('burst_len_byte'))} B into a "
                        f"{_shape} tile (dst_stride="
                        f"{sc.render(_dstr) if _dstr is not None else '?'}); "
                        "pl.load only fills the whole declared tile")
                    continue
                base, off = gm_views.get(src.name, (src.name, ["0", "0"]))
                off = _gm2d_coords(base, off) or ["0", "0"]
                emit(f"pl.set_validshape({tile}, [{_shape[0]}, {_shape[-1]}])")
                emit(f"pl.load({tile}, {base}, [{', '.join(off)}])")

            elif op in ("gm_to_l1_nd2nz", "gm_to_l1_dn2nz"):
                # GM -> L1. EasyASC spells the fractal-Z repack out in the opcode
                # name; PyPTO Pro's ``pl.load`` into a ``Mat`` tile *is* that repack,
                # and ``order`` picks which way round the source is read. ``order``
                # elements are absolute axes of the tensor, so a 3-D weight gets
                # ``[1, 2]`` (ND) or ``[2, 1]`` (DN), not ``[0, 1]``.
                dst, src = kw["dst"], kw["src"]
                base, off = gm_views.get(src.name, (src.name, ["0", "0"]))
                rank = len(gm_rank.get(base, [0, 0]))
                axes = list(range(max(0, rank - 2), rank)) or [0, 1]
                order = axes if op == "gm_to_l1_nd2nz" else list(reversed(axes))
                tile = tiles.get(dst.name)
                if tile is None:
                    gaps.append(f"kernel:{op} destination is not a tile")
                    continue
                # On the B side PyPTO Pro wants the transpose of EasyASC's tile, so
                # a straight load becomes a transposing one and vice versa.
                # Resolve the destination the same way ``b_side`` was built: a
                # DBuff slot answers to ``buf_of_tensor``, but an L1 weight
                # declared as a plain ``Tensor`` only answers to its slice
                # chain, and looking it up the narrow way returns ``None`` --
                # which is not in ``b_side``, so the load came out
                # untransposed and the mmad contracted W instead of W^T. GRU's
                # recurrent weight is exactly that shape of declaration: the
                # first timestep (h = 0) was exact and every later one wrong.
                b_operand = buf_of_tensor.get(
                    dst.name, slice_root.get(dst.name, dst.name)) in b_side
                if b_operand:
                    order = list(reversed(order))
                # ``M_dst`` is the padded row count the mmad will read back. It has
                # to be the tile's own first dimension, or the fragment the cube
                # sees is not the one that was filled.
                m_dst = kw.get("M_dst")
                rows = tile_shape.get(tile, [None])[0]
                if isinstance(m_dst, int) and rows is not None and m_dst != rows:
                    gaps.append(f"kernel:{op} M_dst={m_dst} is not the L1 tile's "
                                f"{rows} rows")
                    continue
                extent = [sc.render(kw["M"]), sc.render(kw["N"])]
                if b_operand:
                    extent.reverse()
                off = _gm2d_coords(base, off)
                # ``N_src`` is the GM row pitch this DMA walks. PyPTO Pro has
                # no per-call pitch: ``pl.load`` reads it off the tensor's own
                # second dimension, which is what the binding's
                # ``gm_row_pitch`` declared. When the two disagree the load
                # strides by the wrong number and nothing says so -- MLA's
                # decode-pair body loads Q head by head (``N_src =
                # QNopeHeadStride``) out of a tensor the binding had declared
                # at ``QNopeRowStride``, and with S = 1 that is Nq*D instead of
                # D: every query row but the first came from the wrong place.
                # The fix is a per-kernel ``gm_row_pitch`` entry plus a host
                # reshape to match, so refuse the mismatch rather than emit it.
                # Only when both are bare parameter *names*. A D-specialised
                # kernel spells its pitch with the literal it was built for
                # (``N * 64`` against a binding that declared ``N * D``), and
                # those are the same number -- refusing them would gap every
                # MHA kernel. Two different named strides are the case that is
                # never a specialisation.
                _nsrc = kw.get("N_src")
                if _nsrc is not None and base in gm_flat2d:
                    def _pnorm(x):
                        return str(x).replace("(", "").replace(")", "").strip()
                    _a, _b = _pnorm(sc.render(_nsrc)), _pnorm(gm_flat2d[base])
                    if _a != _b and _a.isidentifier() and _b.isidentifier():
                        gaps.append(
                            f"kernel:{op} walks {base} at N_src={_a} but the "
                            f"binding declared its row pitch as {_b}")
                        continue
                if base in gm_flat2d:
                    # The 1-D parameter became [-1, pitch]; a plain load maps
                    # tile axes to the tensor's two axes, a transposing one
                    # reverses them -- same rule as the native 2-D case.
                    axes = [0, 1]
                    order = axes if op == "gm_to_l1_nd2nz" else [1, 0]
                    if b_operand:
                        order = list(reversed(order))
                ordering = "" if order == axes else f", order={order}"
                _dwin = list(getattr(dst, "offset", None) or [])
                _dr0 = sc.render(_dwin[0]) if len(_dwin) == 2 else "0"
                _dc0 = sc.render(_dwin[1]) if len(_dwin) == 2 else "0"
                # A relocated fill takes the staged path whatever the offset
                # renders as: the two sections fold scalars independently, and
                # a shortcut only one of them takes would leave the rendezvous
                # below with one half.
                _reloc = id(inst) in relocated
                if not _reloc and (_dr0, _dc0) == ("0", "0"):
                    # The whole-tile fill needs the same pitch agreement the
                    # window path below checks. ``pl.load`` walks the source a
                    # declared row at a time -- the pitch the binding named --
                    # while EasyASC's ND2NZ walks it ``N_src`` at a time, and
                    # nothing in the lowering can express a second stride. The
                    # two agree for every operand whose rows are sequence
                    # positions and disagree for one whose rows are *heads*:
                    # GQA's decode Q tile is ``group`` consecutive heads of one
                    # position, ``dim`` apart, in a tensor whose rows are
                    # ``nq * dim`` wide. Only row 0 then lands where the mmad
                    # reads it, which on the board is a clean signature -- head
                    # ``h % group == 0`` exact to 2e-5, every other head a valid
                    # softmax over garbage scores -- and no error at all.
                    _wsrc = kw.get("N_src")
                    _wrows = sc.render(kw.get("M", 1))
                    if (base in gm_flat2d and _wrows != "1"
                            and not (_wsrc is not None
                                     and expr_equiv(f"({sc.render(_wsrc)})",
                                                    gm_flat2d[base],
                                                    pin=param_pin))):
                        gaps.append(
                            f"kernel:{op} reads GM rows "
                            f"{sc.render(_wsrc)} apart, not the tensor's "
                            f"{gm_flat2d[base]}; name this kernel's pitch in "
                            "the binding (gm_row_pitch_per_kernel) and pass "
                            "the tensor reshaped to match")
                        continue
                    emit(f"pl.set_validshape({tile}, [{extent[0]}, {extent[1]}])")
                    emit(f"pl.load({tile}, {base}, [{', '.join(off)}]{ordering})")
                    continue
                # A *window* of the L1 tile. ``pl.load`` fills a Mat tile from
                # its own origin and a Mat tile cannot be sliced, so the only
                # form that takes a row offset is ``pl.insert`` -- which reads
                # a fractal-Z tile out of UB. Stage the block there: GM -> UB
                # (ND) -> UB (NZ) -> insert, the same three steps the UB->L1
                # publish takes, with a DMA in front instead of a move.
                # AscendC needs none of this: its ND2NZ offsets the destination
                # pointer by ``row * C0`` and writes L1 directly.
                #
                # SparseFlashAttention's dense schedule is what needs it. It
                # fills one L1 query tile a sequence position at a time,
                # ``head_span`` rows each, because the ``group`` heads of one
                # position are the only rows a constant GM stride can walk.
                # A row window is served from the cube by an alias -- the
                # address form below -- so it is not the case this guard is
                # about, which is a *staged* fill with no vector section to
                # hand it to.
                if (not _reloc and _side_name != "vector"
                        and id(inst) not in row_window_inst):
                    gaps.append(
                        f"kernel:{op} fills a window of {tile} from the cube "
                        "section; PyPTO Pro has no L1 destination offset and "
                        "the cube core cannot stage through UB")
                    continue
                if b_operand:
                    # Only a B still declared *swapped* has nowhere to put the
                    # staged block: the insert does not transpose. One that
                    # kept EasyASC's declaration and reads the rhs through its
                    # ZN alias takes the bytes exactly as they are staged.
                    gaps.append(f"kernel:{op} into a window of a B operand")
                    continue
                if base not in gm_flat2d:
                    gaps.append(f"kernel:{op} into a window of {tile} needs a "
                                "named GM row pitch")
                    continue
                _nsrc = kw.get("N_src")
                if _nsrc is None or not expr_equiv(f"({sc.render(_nsrc)})",
                                                   gm_flat2d[base],
                                                   pin=param_pin):
                    gaps.append(f"kernel:{op} into a window reads GM rows "
                                f"{sc.render(_nsrc)} apart, not the tensor's "
                                f"{gm_flat2d[base]}")
                    continue
                _pn = sc.render(kw["N"])
                if not _pn.isdigit():
                    gaps.append(f"kernel:{op} into a window has a runtime "
                                f"column count {_pn}")
                    continue
                # The address form: one cube-side DMA into an alias declared at
                # the parent's shape and ``row * 32`` bytes in. Everything the
                # whole-tile path needs has been checked above -- the named row
                # pitch and the agreement between it and ``N_src`` -- and the
                # rest is ``row_window_offset``'s. No UB, no ND->NZ move, no
                # rendezvous: the staged path below costs the vector core the
                # DMA *and* a Vec->Vec transform of every byte, on the core
                # that is also running the elementwise work.
                _rwin = row_window_inst.get(id(inst))
                if _rwin is not None and _rwin in row_cur:
                    _rt = row_cur[_rwin]
                    emit(f"pl.set_validshape({_rt}, "
                         f"[{extent[0]}, {extent[1]}])")
                    emit(f"pl.load({_rt}, {base}, "
                         f"[{', '.join(off)}]{ordering})")
                    continue
                if _rwin is not None:
                    # The relocator already declined to stage this one, so the
                    # staged path below is not a fallback -- say so instead of
                    # emitting half a rendezvous.
                    gaps.append(
                        f"kernel:{op} into row {_rwin[1]} of {tile} has no "
                        "alias group; the buffer was not declared through a "
                        "rotating group")
                    continue
                _prows = tile_shape.get(tile, [None])[0]
                _pcols, _pdt = int(_pn), dst.dtype.name
                _plan = nz_chunking(_prows, _pcols, DT_BYTES[_pdt],
                                    nz_stage_bytes, False)
                if _plan is None:
                    gaps.append(f"kernel:{op} staging does not fit in "
                                f"{nz_stage_bytes} B even at one datablock")
                    continue
                _prw, _pcw, _ = _plan
                # Both sides have now cleared every check, so the rendezvous is
                # balanced: either both emit their half or both gapped out.
                #
                # UB is the vector core's memory, so a cube-side fill of an L1
                # *window* cannot be expressed at all -- the staged publish
                # below is the only form that takes a destination row offset
                # and it reads out of UB. The vector core can issue all three
                # steps and writes the same L1, so the caller has handed this
                # instruction to that section as well and the two sides meet
                # here.
                #
                # Two flags, because the tile is reused: the cube posts
                # ``_ev_war`` once it has reached this point again (which is
                # past every read of the previous round's tile, all of them
                # MTE1), the vector fills, and the cube waits for ``_ev_raw``
                # before reading. The cube posts before it waits, so the first
                # round needs no preset.
                if _reloc and not relocate_events:
                    gaps.append(
                        f"kernel:{op} into a window has to be handed to the "
                        "vector section, and the kernel's own handshakes "
                        "leave no free cross-core event pair")
                    continue
                if _reloc:
                    _ev_war, _ev_raw = relocate_events
                    if _side_name != "vector":
                        emit("pl.system.set_cross_core(pipe=pl.PipeType.MTE1, "
                             f"event_id={_ev_war}, "
                             "sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)")
                        emit("pl.system.wait_cross_core(pipe=pl.PipeType.S, "
                             f"event_id={_ev_raw}, "
                             "sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)")
                        continue
                    emit("pl.system.wait_cross_core(pipe=pl.PipeType.S, "
                         f"event_id={_ev_war}, "
                         "sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)")
                _pm = extent[0]
                _pnz = pub_scratch(dst.name, "nz", [_prw, _pcw], _pdt, "NZ")
                _pnd = pub_scratch(dst.name, "ndx", [_prw, _pcw], _pdt)
                _pmstatic = _pm.isdigit()
                for _prb in range(0, _prows, _prw):
                    _pguard = _prb > 0 and not (_pmstatic and int(_pm) > _prb)
                    if _pguard:
                        emit(f"if {_pm} > {_prb}:")
                        indent += 1
                    _prh = min(_prw, _prows - _prb)
                    _pre = (str(min(_prh, int(_pm) - _prb)) if _pmstatic
                            else f"pl.min({_prh}, {_pm} - {_prb})")
                    for _pcb in range(0, _pcols, _pcw):
                        _pcwv = min(_pcw, _pcols - _pcb)
                        _pgr = (off[0] if not _prb else f"({off[0]}) + {_prb}")
                        _pgc = (off[1] if not _pcb else f"({off[1]}) + {_pcb}")
                        _pvs = f"[{_pre}, {_pcwv}]"
                        emit(f"pl.set_validshape({_pnd}, {_pvs})")
                        emit(f"pl.load({_pnd}, {base}, [{_pgr}, {_pgc}]"
                             f"{ordering})")
                        # Convert at the declared height -- see the note on the
                        # UB->L1 publish below: the ND->NZ move spaces its
                        # fractal columns by the *valid* row count and the
                        # insert reads them the *declared* count apart.
                        emit(f"pl.set_validshape({_pnz}, [{_prw}, {_pcwv}])")
                        emit(f"pl.move({_pnz}, {_pnd})")
                        if _pre != str(_prw):
                            emit(f"pl.set_validshape({_pnz}, {_pvs})")
                        _pdr = (_dr0 if not _prb else f"({_dr0}) + {_prb}")
                        _pdc = (_dc0 if not _pcb else f"({_dc0}) + {_pcb}")
                        emit(f"pl.insert({tile}, {_pnz}, [{_pdr}, {_pdc}])")
                    if _pguard:
                        indent -= 1
                if _reloc:
                    emit("pl.system.set_cross_core(pipe=pl.PipeType.MTE3, "
                         f"event_id={relocate_events[1]}, "
                         "sync_mode=pl.CrossCoreSyncMode.INTRA_BLOCK)")

            elif (op == "ub_to_l1_nz"
                  or (op == "ub_to_l1_nd2nz" and chunked_publish)):
                # UB -> L1. PyPTO Pro's ``pl.move`` refuses Vec->Mat outright
                # (``_supported_move_paths`` in its block_ops), and the path it
                # does publish is the one its own FlashAttention tests use:
                # convert the UB tile to fractal-Z *in UB* with a Vec->Vec
                # ``pl.move``, then ``pl.insert`` that NZ tile into the L1
                # buffer at a row/column offset, on MTE3. That is exactly what
                # AscendC's UB2L1_ND2NZ does in one call -- its column-fractal
                # loop with ``blockLen=1`` is the ND->NZ transform, and the
                # sliced destination is the insert offset.
                #
                # ``ub_to_l1_nz`` is the same publish with the conversion
                # already done, so it skips the move; its source tile has to
                # have been declared NZ, which the bridge cannot see, so it
                # stays a gap until a kernel needs it.
                dst, src = kw["dst"], kw["src"]
                l1 = tiles.get(dst.name)
                src_tile = tiles.get(src.name)
                if l1 is None or src_tile is None:
                    gaps.append(f"kernel:{op} operand is not a tile")
                    continue
                if op == "ub_to_l1_nz":
                    # The conversion is already done -- the vector core wrote
                    # the block in fractal-Z order -- so only the placement is
                    # left, and it goes one fractal column at a time through
                    # the NZ aliases declared with the carrier. AscendC's
                    # ``UB2L1_NZ`` is the same shape: ``blockCount`` copies of
                    # ``blockLen = m_src`` datablocks, the source advancing by
                    # its own ``M_src`` and the destination by ``align16(m_dst)``.
                    _plan = _nz_publish_plan(inst)
                    if _plan is None:
                        gaps.append(
                            "kernel:ub_to_l1_nz has a runtime extent or "
                            "offset; the fractal column geometry has to be "
                            "compile-time")
                        continue
                    _nzroot, _nzdt, _nzcols, _nzc0 = _plan
                    _dr = sc.render(kw.get("dst_row0", 0))
                    _dc = sc.render(kw.get("dst_col0", 0))
                    _bad = False
                    for _j, (_off, _rows) in enumerate(_nzcols):
                        _cv = tiles.get(f"__ubnz_{_nzroot}_{_off}_{_rows}")
                        if _cv is None:
                            gaps.append("kernel:ub_to_l1_nz column view "
                                        f"missing for {_nzroot}[+{_off}]")
                            _bad = True
                            break
                        _cdst = _dc if not _j else f"({_dc}) + {_j * _nzc0}"
                        emit(f"pl.insert({l1}, {_cv}, [{_dr}, {_cdst}])")
                    if _bad:
                        continue
                    continue
                _sbase = slice_root.get(src.name,
                                        buf_of_tensor.get(src.name, src.name))
                _sshape = tile_shape.get(src_tile)
                if _sshape is None:
                    _sshape = list(getattr(src, "shape", []))
                if len(_sshape) != 2:
                    gaps.append(f"kernel:{op} source tile is not 2-D")
                    continue
                # A sliced source is a *sub-block of a wider tile*, which is the
                # one thing ``pl.move``'s offset argument is for. The staging
                # tile is therefore the window's shape, not the parent's, and
                # only its static extents can size a declaration -- a runtime
                # one falls back on the parent's and is trimmed by the valid
                # shape below.
                # ``ub_span_val`` unwraps a ``Var`` to the value it carried at
                # trace time, which is a witness and not a shape: reading it
                # here declared a 32-row staging tile as 4 rows because the
                # trace happened to run four. Only a span that *renders* as a
                # decimal literal is compile-time.
                _swin = list(ub_views.get(src.name) or [])
                _nzshape = list(_sshape)
                for _ax in (0, 1):
                    _e = _swin[_ax] if _ax < len(_swin) else None
                    if isinstance(_e, str) and _e.isdigit():
                        _nzshape[_ax] = int(_e)
                _soff = [str(o) for o in ub_offset.get(src.name, [])] or ["0", "0"]
                _sdt = src.dtype.name
                _m = sc.render(kw.get("m_src", _nzshape[0]))
                _nraw = kw.get("n_src", _nzshape[1])
                _n = sc.render(_nraw)
                _r0 = sc.render(kw.get("dst_row0", 0))
                _c0d = sc.render(kw.get("dst_col0", 0))
                _elb = DT_BYTES[_sdt]
                _blk = max(1, 32 // _elb)
                _rows, _cols = _nzshape[0], _nzshape[1]
                if _n.isdigit():
                    _cols = min(_cols, int(_n))

                # One whole-tile ``pl.move`` is the cheap publish: TMOV
                # converts ND->NZ, and nothing else is needed. It is only
                # available when the source window *is* the source tile --
                # TEXTRACT, the offset form, refuses to change layout, so a
                # window or a chunk needs an ND hop and therefore two staging
                # tiles instead of one.
                #
                # ``_rows``/``_cols`` are the *live* extent, and the live width
                # can be narrower than the declared tile: SparseFlashAttention's
                # generic route stages 64 columns of key at a time into a
                # [32, 128] gather tile. Asking the declared shapes whether this
                # is a whole tile then answers yes while the plan sizes staging
                # to the live 64, and the emitted ``pl.move(nz_32x64, src_32x128)``
                # is rejected at parse time -- 17 hidden cases, every one of them
                # on the one route the public set never takes. So ask the extent
                # that is actually being moved.
                _plan = nz_chunking(
                    _rows, _cols, _elb, nz_stage_bytes,
                    _soff == ["0", "0"] and [_rows, _cols] == list(_sshape))
                if _plan is None:
                    gaps.append(
                        f"kernel:{op} staging does not fit in "
                        f"{nz_stage_bytes} B even at one datablock")
                    continue
                _rw, _cw_max, _whole = _plan
                _nzshape = [_rw, _cw_max]
                _nz = pub_scratch(_sbase, "nz", _nzshape, _sdt, "NZ")
                _nd = None if _whole else pub_scratch(_sbase, "ndx",
                                                      _nzshape, _sdt)
                _mstatic = _m.isdigit()
                for _rbeg in range(0, _rows, _rw):
                    _rh = min(_rw, _rows - _rbeg)
                    # A row chunk past the live rows must not run at all: its
                    # valid extent would be zero or negative. The count is a
                    # run-time value here, so the guard is too.
                    _guard = _rbeg > 0 and not (_mstatic and int(_m) > _rbeg)
                    if _guard:
                        emit(f"if {_m} > {_rbeg}:")
                        indent += 1
                    _rows_expr = (str(min(_rh, int(_m) - _rbeg)) if _mstatic
                                  else (f"pl.min({_rh}, {_m} - {_rbeg})"
                                        if _rows > _rw else _m))
                    _sr0 = (_soff[0] if not _rbeg
                            else f"{_soff[0]} + {_rbeg}" if _soff[0] != "0"
                            else str(_rbeg))
                    _dr = (_r0 if not _rbeg
                           else f"{_r0} + {_rbeg}" if _r0 != "0"
                           else str(_rbeg))
                    for _cbeg in range(0, _cols, _cw_max):
                        _cw = min(_cw_max, _cols - _cbeg)
                        _sc0 = (_soff[1] if not _cbeg
                                else f"{_soff[1]} + {_cbeg}" if _soff[1] != "0"
                                else str(_cbeg))
                        _dc = (_c0d if not _cbeg
                               else f"{_c0d} + {_cbeg}" if _c0d != "0"
                               else str(_cbeg))
                        _cvs = f"{_cw if _cols > _cw_max else _n}"
                        _vs = f"[{_rows_expr}, {_cvs}]"
                        # The two halves of the publish disagree about what a
                        # fractal column block is worth: the ND->NZ ``pl.move``
                        # lays the blocks down ``valid_rows`` apart, while
                        # ``pl.insert`` reads them the *declared* height apart.
                        # Converting under a short valid shape therefore writes
                        # a compacted image the insert then mis-reads -- with a
                        # 32-row tile carrying 4 live rows, measured on board,
                        # destination block 2 came back holding source block 3.
                        # So convert at the declared height (the extra rows are
                        # in-tile and stale) and let only the insert carry the
                        # live count, which is also the half that must stay
                        # honest: it is the one writing into L1.
                        _fvs = f"[{_rw}, {_cvs}]"
                        # Valid shape first: it is sticky on the tile, so
                        # setting it after the conversion would leave the next
                        # round's move working to the previous round's extent.
                        if _whole:
                            emit(f"pl.set_validshape({_nz}, {_fvs})")
                            emit(f"pl.move({_nz}, {src_tile})")
                        else:
                            # The ND hop needs its own valid shape even though
                            # it is copying a whole declared tile: a staging
                            # pair is shared by every publish in the kernel and
                            # the valid shape is sticky, so a GM->L1 window fill
                            # that ran first leaves *its* row count behind.
                            # SparseFlashAttention's dense query fill sets
                            # ``head_span`` rows; the probability publish that
                            # followed then landed 4 live rows in every 16-row
                            # chunk of L1 and the PV came back 3x off with the
                            # score and the probability both exact.
                            emit(f"pl.set_validshape({_nd}, [{_rh}, {_cw}])")
                            emit(f"pl.move({_nd}, {src_tile}, "
                                 f"[{_sr0}, {_sc0}])")
                            emit(f"pl.set_validshape({_nz}, {_fvs})")
                            emit(f"pl.move({_nz}, {_nd})")
                        for _b0 in range(0, _cw, _blk):
                            _bt = pub_col(_sbase, _nzshape, _sdt,
                                          _b0 // _blk)
                            _bp = ""
                            if _b0 and not _cvs.isdigit():
                                # A run-time width may stop short of the
                                # declared one; a block past it must not run.
                                emit(f"if ({_cvs}) > {_b0}:")
                                _bp = "    "
                            emit(f"{_bp}pl.set_validshape({_bt}, "
                                 f"[{_rows_expr}, {_blk}])")
                            _bc = _dc if not _b0 else (
                                f"({_dc}) + {_b0}" if _dc != "0" else str(_b0))
                            emit(f"{_bp}pl.insert({l1}, {_bt}, "
                                 f"[{_dr}, {_bc}])")
                    if _guard:
                        indent -= 1

            elif op == "l1_to_l0":
                # L1 -> L0A/L0B is ``pl.move`` on the mte1 pipe; the destination's
                # memory space already says which operand it is.
                dst, src = kw["dst"], kw["src"]
                d, s = tiles.get(dst.name), tiles.get(src.name)
                if d is None or s is None:
                    gaps.append("kernel:l1_to_l0 operand is not a tile")
                    continue
                r0k, c0k = kw.get("src_row0", 0), kw.get("src_col0", 0)
                _sroot = buf_of_tensor.get(
                    src.name, slice_root.get(src.name, src.name))
                if (_sroot in b_zn and not kw.get("src_is_transpose")):
                    # The inserted tile read as the rhs: same bytes, ZN label,
                    # and the offsets are EasyASC's [N, K] ones seen from
                    # [K, N] -- the same swap a GM-loaded B gets.
                    _zs = zn_cur.get(_sroot)
                    if _zs is None:
                        gaps.append(f"kernel:l1_to_l0 has no ZN view of "
                                    f"{_sroot}")
                        continue
                    s = _zs
                    r0k, c0k = c0k, r0k
                elif (kw.get("src_is_transpose")
                      and kw.get("dst_position") == "L0A"):
                    # Transposed A. ``pl.move`` has no transpose argument, so
                    # the flip comes from the source's *label*: a ZN Mat into
                    # an NZ Left is the transposing extract. Only an inserted
                    # tile needs it -- a GM-loaded A is oriented by its load --
                    # and the offsets are EasyASC's physical [K, M] ones seen
                    # from [M, K], the same swap the plain-B path makes.
                    if _sroot not in a_zn:
                        gaps.append("kernel:l1_to_l0 src_is_transpose into "
                                    "L0A from a tile no vector insert fills; "
                                    "the layout has to be chosen at the "
                                    "GM->L1 load instead")
                        continue
                    _zs = zn_cur.get(_sroot)
                    if _zs is None:
                        gaps.append(f"kernel:l1_to_l0 has no ZN view of "
                                    f"{_sroot}")
                        continue
                    s = _zs
                    r0k, c0k = c0k, r0k
                elif kw.get("src_is_transpose"):
                    # Transposed B: the L1 tile is physically [K, N] already
                    # and EasyASC slices it in physical coordinates -- both
                    # the layout and the offsets pass through unchanged.
                    pass
                elif _sroot in b_side:
                    # Plain B: L1 was declared and loaded swapped to [K, N],
                    # so the EasyASC [N, K] offsets swap with it.
                    r0k, c0k = c0k, r0k
                # No ``set_validshape`` here. Left/Right tiles take their geometry
                # from the declared TileType and ignore it -- setting it anyway is
                # not merely inert, it corrupts the fragment: a 32-row slab came
                # back NaN with it and exact without. The mmad therefore always
                # contracts the full declared K, which is why the binding pads K on
                # the host, and the M/N extents are applied where they do work, on
                # the Acc tile before the store.
                r0, c0 = sc.render(r0k), sc.render(c0k)
                emit(f"pl.move({d}, {s}, [{r0}, {c0}])")

            elif op == "l1_to_bt":
                # L1 -> BT/C2 is ``pl.move`` on mte1, the same instruction that
                # feeds L0A/L0B; the destination's ``Bias`` memory space is the
                # only thing that makes it the bias table. The widening the A5
                # MTE1 does for an fp16/bf16 row into the fp32 table is the
                # move's own conversion, so no cast is emitted for it.
                dst, src = kw["dst"], kw["src"]
                d, s_ = tiles.get(dst.name), tiles.get(src.name)
                if d is None or s_ is None:
                    gaps.append("kernel:l1_to_bt operand is not a tile")
                    continue
                # The move must be spelled WITHOUT an offset. An offset turns
                # the call into a sub-block extraction, and a Mat->Bias
                # extraction moves nothing at all: board-measured 2026-08-24 at
                # [1, 64] fp32, where the matmul then added the bias table a
                # PREVIOUS launch had left behind. Two variants of one kernel
                # differing only in ``pl.move(bb, bs)`` vs
                # ``pl.move(bb, bs, [0, 0])`` -- the second added 10.5651 when
                # its own row said 20.5651, the first was exact. The table is
                # device state that outlives a launch, so giving each variant
                # the same bias values hides this completely; that is how the
                # first pass of this experiment "passed".
                #
                # A non-zero source offset therefore has no spelling here at
                # all. ``matmul``'s splitn path wants one -- each N-tile stages
                # bias[:, n0:n0+valid_n] -- so refuse rather than emit a move
                # that silently keeps the last tile's bias.
                _soff = (list(getattr(src, "offset", None) or []) + [0, 0])[:2]
                _sr, _sc = (sc.render(o) for o in _soff)
                if (_sr, _sc) != ("0", "0"):
                    raise NotImplementedError(
                        f"{out_name}: l1_to_bt stages a bias slice at "
                        f"[{_sr}, {_sc}]. PyPTO Pro's Mat->Bias move only "
                        "carries data with no offset -- an offset form was "
                        "measured on the board moving nothing and leaving the "
                        "previous launch's bias table in place. Stage the "
                        "slice into its own L1 row instead, or keep the "
                        "kernel on the AscendC target."
                    )
                emit(f"pl.move({d}, {s_})")

            elif op == "mmad":
                # ``mmad(..., bias=)`` adds the bias table into the product, and
                # ``pl.matmul`` takes it as a FOURTH POSITIONAL operand -- the
                # parser rejects the ``bias_tile=`` spelling, which upstream's
                # own test_matmul_bias.py pins from both sides. Anything the
                # emitted call cannot carry raises rather than recording a gap:
                # dropping a bias does not make a slower kernel, it makes a
                # different function, and no consumer would catch it (a drop
                # records no gap, and genpkg writes its package whatever the
                # gaps say).
                _bias = kw.get("bias")
                _bias_tile = None
                if _bias is not None:
                    if not kw.get("is_init", True):
                        # ``pl.matmul_acc`` has no bias operand. EasyASC's own
                        # ``mmad`` already fences this ("bias is only valid on
                        # the is_init K-tile"), so this is the bridge stating
                        # the constraint rather than inheriting it silently.
                        raise NotImplementedError(
                            f"{out_name}: mmad carries a bias on an accumulate "
                            "tile (is_init=False). PyPTO Pro's accumulating "
                            "form, pl.matmul_acc, has no bias operand -- put "
                            "the bias on the init K-tile."
                        )
                    if _bias.dtype.name != "float":
                        # The Mmad tables allow an int32 bias for int8@int8, but
                        # every PyPTO Pro Bias tile seen so far is fp32 and the
                        # int32 table has not been tried on the board. Refuse
                        # rather than emit a declaration nothing has validated.
                        raise NotImplementedError(
                            f"{out_name}: mmad bias is {_bias.dtype.name}; the "
                            "PyPTO Pro Bias tile has only been validated as "
                            "fp32 (int8@int8 wants an int32 table, untried)."
                        )
                    _bias_tile = tiles.get(_bias.name)
                    if _bias_tile is None:
                        raise NotImplementedError(
                            f"{out_name}: mmad bias operand {_bias.name!r} did "
                            "not resolve to a tile, so the bias would be lost. "
                            "It has to reach the cube through a BT buffer that "
                            "``l1_to_bt`` fills."
                        )
                dst, a, b_ = kw["dst"], kw["src_a"], kw["src_b"]
                d, ta, tb = (tiles.get(dst.name), tiles.get(a.name), tiles.get(b_.name))
                mmad_base = buf_of_tensor.get(dst.name,
                                              slice_root.get(dst.name, dst.name))
                r0, c0 = kw.get("dst_row0", 0), kw.get("dst_col0", 0)
                if mmad_base in l0c_alias_tiles and isinstance(c0, int):
                    # A split L0C DBuff: the block's alias is the destination
                    # tile and the offset is consumed by the pick.
                    d = l0c_alias_tiles[mmad_base].get(c0)
                    if d is None:
                        gaps.append(f"kernel:mmad column {c0} has no Acc alias "
                                    f"on {mmad_base}")
                        continue
                    c0 = 0
                elif mmad_base in l0c_slots and isinstance(c0, int):
                    # A split L0C: the static column block picks the Acc tile
                    # and the offset is consumed by the pick.
                    d = l0c_slots[mmad_base].get(c0)
                    if d is None:
                        gaps.append(f"kernel:mmad column {c0} has no Acc tile "
                                    f"on {mmad_base}")
                        continue
                    c0 = 0
                if d is None or ta is None or tb is None:
                    gaps.append("kernel:mmad operand is not a tile")
                    continue
                # PyPTO Pro's matmul writes the whole L0C tile. EasyASC can aim a
                # product at a sub-rectangle, and silently dropping that offset
                # would put the block in the wrong place.
                if any(not (isinstance(v, int) and v == 0) for v in (r0, c0)):
                    r0s, c0s = sc.render(r0), sc.render(c0)
                    if (r0s, c0s) != ("0", "0"):
                        gaps.append(f"kernel:mmad writes L0C at [{r0s}, {c0s}] - "
                                    "pl.matmul writes the whole destination tile")
                        continue
                # EasyASC hands the cube explicit m/n/k; PyPTO Pro reads them off
                # the tiles, so the contraction length has to be pinned here or a
                # short k-tile multiplies through the stale columns beside it --
                # on the FRAGMENTS, not just the accumulator: the rope mmad's
                # [64, 64] L0 fragment carried Drope=32 real lanes and 32 lanes
                # of unwritten L1, and the K=0 probe still scored nonzero until
                # the fragments were pinned to the splitk chunk's K.
                m, n = sc.render(kw["M"]), sc.render(kw["N"])
                _k_kw = kw.get("K")
                if _k_kw is not None:
                    _k = sc.render(_k_kw)
                    # Pin the CONTRACTION axis only; leave M and N at the
                    # fragment's declared extent. Narrowing those corrupts the
                    # fragment, which is what the l1_to_l0 branch above records
                    # from the other side, and GroupedMatmul reproduces exactly:
                    # a 32-row group came back NaN with [m, k] and exact with
                    # [rows_a, k], on every dtype and shape tried. The K pin is
                    # the part that earns its place -- the rope mmad's [64, 64]
                    # fragment carries Drope=32 real lanes beside 32 of
                    # unwritten L1, and the K=0 probe scored nonzero until K was
                    # pinned -- so keep it and give the other axis back its
                    # declaration.
                    _rows_a = (tile_shape.get(ta) or [None])[0]
                    _cols_b = (tile_shape.get(tb) or [None, None])[-1]
                    _ma = m if _rows_a is None else str(_rows_a)
                    _nb = n if _cols_b is None else str(_cols_b)
                    emit(f"pl.set_validshape({ta}, [{_ma}, {_k}])")
                    emit(f"pl.set_validshape({tb}, [{_k}, {_nb}])")
                emit(f"pl.set_validshape({d}, [{m}, {n}])")
                if kw.get("is_init", True):
                    _bias_arg = f", {_bias_tile}" if _bias_tile is not None else ""
                    emit(f"pl.matmul({d}, {ta}, {tb}{_bias_arg})")
                else:
                    # ``is_init=False`` is EasyASC's K-block accumulate, which is
                    # exactly ``dst = acc + lhs @ rhs`` with the accumulator in
                    # place.
                    emit(f"pl.matmul_acc({d}, {d}, {ta}, {tb})")

            elif op == "l0c_to_gm_nz2nd":
                dst, src = kw["dst"], kw["src"]
                base, off = gm_views.get(dst.name, (dst.name, ["0", "0"]))
                # A flat GM output carries its row pitch in the binding, the
                # same way a flat nd2nz source does: the fixpipe writes ``M``
                # rows of ``N`` columns and needs the row coordinate, not the
                # element one. Without this a 1-D accumulator reached the
                # store with a single coordinate and the emitter indexed past
                # the end of it.
                off = _gm2d_coords(base, off)
                tile = tiles.get(src.name)
                if tile is None:
                    gaps.append("kernel:l0c_to_gm_nz2nd source is not a tile")
                    continue
                extra = []
                if kw.get("relu"):
                    extra.append("relu_pre_mode=pl.ReluPreMode.NormalRelu")
                # ``scale``/``offset`` are the fixpipe requant terms. At 1.0/0 they
                # are the identity; anything else needs the quant path, which takes
                # a bit pattern rather than a float and is not derivable here.
                if kw.get("scale", 1.0) != 1.0 or kw.get("offset", 0) != 0:
                    gaps.append("kernel:l0c_to_gm_nz2nd with a fixpipe requant "
                                f"(scale={kw.get('scale')}, offset={kw.get('offset')})")
                    continue
                if kw.get("hif8_hybrid"):
                    gaps.append("kernel:l0c_to_gm_nz2nd hif8_hybrid")
                    continue
                if atomic_mode[0]:
                    extra.append(f"atomic={atomic_mode[0]}")
                tail = ("" if not extra else ", " + ", ".join(extra))
                exp_base = slice_root.get(src.name, buf_of_tensor.get(src.name,
                                                                      src.name))
                if exp_base in l0c_slots:
                    # The split L0C leaves one store per column block. Later
                    # blocks may fall entirely past a ragged N, so each one
                    # guards on the runtime extent; the N the tile exports is
                    # the block's own remainder, never more than the block.
                    #
                    # *Which* blocks this store owns comes from the source
                    # view. A kernel that drains the whole wide accumulator
                    # passes the base tensor and fans out over every block; one
                    # that keeps an independent accumulator per column block --
                    # a filter gradient holding four kernel positions in one
                    # L0C -- stores ``l0c[:, c:c+W]`` once per block, each to
                    # its own GM address. Fanning that one out too stored block
                    # 0 under every position's offset and dropped the rest.
                    cols = sorted(l0c_slots[exp_base])
                    splitn = (cols[1] - cols[0]) if len(cols) > 1 else None
                    m_expr = sc.render(kw["M"])
                    n_expr = sc.render(kw["N"])
                    _voff = ub_offset.get(src.name) or []
                    _vcol = 0
                    if len(_voff) == 2 and str(_voff[1]).strip().isdigit():
                        _vcol = int(_voff[1])
                    _vspan = (ub_span_val.get(src.name) or [None, None])[-1]
                    _reach = (_vcol + _vspan) if isinstance(_vspan, int) else None
                    owned = [c for c in cols if c >= _vcol
                             and (_reach is None or c < _reach)]
                    for c0 in owned:
                        tv = l0c_slots[exp_base][c0]
                        rel = c0 - _vcol
                        pad = ""
                        if rel:
                            emit(f"if ({n_expr}) > {rel}:")
                            pad = "    "
                        n_slot = (f"pl.min(({n_expr}) - {rel}, {splitn})"
                                  if splitn else n_expr)
                        col_off = off[1] if not rel else f"({off[1]}) + {rel}"
                        emit(f"{pad}pl.set_validshape({tv}, [{m_expr}, {n_slot}])")
                        emit(f"{pad}pl.store({base}, {tv}, "
                             f"[{off[0]}, {col_off}]{tail})")
                    continue
                emit(f"pl.set_validshape({tile}, [{sc.render(kw['M'])}, "
                     f"{sc.render(kw['N'])}])")
                emit(f"pl.store({base}, {tile}, [{', '.join(off)}]{tail})")

            elif op == "l0c_to_ub":
                # The Cube drains L0C straight into UB so the vector core can run
                # an epilogue on it. As of 2026-08 PyPTO Pro has no Bias memory
                # space and no bias operand on ``pl.matmul``, so this is the only
                # way a fused epilogue -- bias, activation -- can exist at all
                # here. That is a **temporary** gap, not a design position:
                # upstream intends to add bias, so a kernel routed through UB for
                # this reason is a candidate to route back through BT once it
                # lands. (grouped_matmul is the operator this cost: 13 of its 20
                # public cases had no kernel at all until the epilogue moved to
                # UB, which is also what made it the first ported operator
                # needing both halves of the chip.)
                #
                # ``pl.move`` on the Acc->Vec path rides FIX, a Cube pipe, so the
                # move is issued in the cube section and read in the vector one.
                # ``auto_mutex`` guards tile-group rotation within one core and
                # never emits a cube/vector handshake, so the kernel has to carry
                # its own -- ``cube_ready`` / ``wait_vec`` and friends, which
                # translate below one for one.
                dst, src = kw["dst"], kw["src"]
                tile, acc = tiles.get(dst.name), tiles.get(src.name)
                if tile is None or acc is None:
                    gaps.append("kernel:l0c_to_ub endpoint is not a tile")
                    continue
                # A sliced dst aliases its base tile and ``pl.move``
                # cannot offset its destination, so a shifted window routes
                # through its alias group (declared beside the base tensor;
                # see the ``ub_windows`` prescan).
                _doff = ub_offset.get(dst.name)
                if _doff and any(o != "0" for o in _doff):
                    try:
                        _ro, _co = (int(x) for x in _doff)
                    except ValueError:
                        gaps.append("kernel:l0c_to_ub dst window offset is "
                                    f"not static: {_doff}")
                        continue
                    _root = buf_of_tensor.get(
                        dst.name, slice_root.get(dst.name, dst.name))
                    _wt = tiles.get(f"__ubwin_{_root}_{_ro}_{_co}")
                    if _wt is None:
                        gaps.append("kernel:l0c_to_ub window alias missing "
                                    f"for {_root}[{_ro},{_co}]")
                        continue
                    tile = _wt
                if kw.get("scale", 1.0) != 1.0 or kw.get("offset", 0) != 0 \
                        or kw.get("hif8_hybrid"):
                    gaps.append("kernel:l0c_to_ub with a fixpipe requant")
                    continue
                mode = ACC_TO_VEC.get(kw.get("dual_mode", 1))
                if mode is None:
                    gaps.append(f"kernel:l0c_to_ub dual_mode {kw.get('dual_mode')}")
                    continue
                mode_name, pl_mode = mode
                if mode_name == "SINGLE" and kw.get("sub_block_id"):
                    # SINGLE writes one subblock and the id picks which; PyPTO Pro
                    # has no such selector on ``move``, it is the subblock that
                    # runs the code. Emitting subblock 0's move for both would
                    # drop half the tile.
                    gaps.append("kernel:l0c_to_ub SINGLE into subblock 1")
                    continue
                extra = ", relu_pre_mode=pl.ReluPreMode.NormalRelu" \
                    if kw.get("relu") else ""
                _sroot = slice_root.get(src.name,
                                        buf_of_tensor.get(src.name, src.name))
                # The drain's ``M`` is the Acc tile's DECLARED row count, never
                # the number of rows being copied. L0C's 16-column planes are
                # laid out by ``pl.matmul`` at the declared pitch and stay
                # there; ``set_validshape`` on an Acc tile only tells the drain
                # what stride to *read* them at, so a short M makes plane k
                # start ``valid_m * 16`` in over data written at ``tile_m * 16``
                # -- lane 16 then holds L0C row ``r + valid_m``. The dual-mode
                # split point follows the same number, so a short M also halves
                # the tile at ``valid_m / 2`` instead of at the declared half.
                # Board-probed on the 950 (2026-08-16, accprobe2): declared M
                # is right for both SPLITN and SPLITM, and the number of rows
                # that actually move is the *destination* tile's, so widening M
                # here copies no more than before. MLA's resident body drains a
                # [128, 64] Acc 64 rows at a time and was reading query 16a+c
                # in lane c for subblock a.
                def _acc_valid_m(_acc_tile, _fallback):
                    _sh = tile_shape.get(_acc_tile)
                    _m = _sh[0] if _sh else None
                    return str(_m) if isinstance(_m, int) else sc.render(_fallback)
                if _sroot in l0c_slots:
                    # One Acc tile per splitn column block: drain each block
                    # into its own window of the dst (the representative-slot
                    # form set the whole-tensor width on a block tile, which
                    # is the PTO_ASSERT that trapped core 0).
                    _cols = sorted(l0c_slots[_sroot])
                    _splitn = (_cols[1] - _cols[0]) if len(_cols) > 1 else None
                    _n_expr = sc.render(kw["N"])
                    _doff = ub_offset.get(dst.name) or ["0", "0"]
                    _droot = buf_of_tensor.get(
                        dst.name, slice_root.get(dst.name, dst.name))
                    # The destination is filled from its own column zero
                    # whatever Acc column the source window starts at -- see
                    # the ``ub_windows`` prescan.
                    _srco = list(getattr(src, "offset", None) or [0, 0])
                    _sc0 = (_srco[1] if len(_srco) == 2
                            and isinstance(_srco[1], int) else 0)
                    _nval = getattr(kw.get("N"), "value", kw.get("N"))
                    _cols = [_c for _c in _cols
                             if _c - _sc0 >= 0
                             and not (isinstance(_nval, int)
                                      and _c - _sc0 >= _nval)]
                    _bad = False
                    for _c0 in _cols:
                        try:
                            _ro = int(_doff[0])
                            _co = int(_doff[1]) + _c0 - _sc0
                        except ValueError:
                            gaps.append("kernel:l0c_to_ub split drain into a "
                                        f"non-static dst window {_doff}")
                            _bad = True
                            break
                        if (_ro, _co) == (0, 0):
                            continue
                        if tiles.get(f"__ubwin_{_droot}_{_ro}_{_co}") is None:
                            gaps.append("kernel:l0c_to_ub window alias "
                                        f"missing for {_droot}[{_ro},{_co}]")
                            _bad = True
                            break
                    if _bad:
                        continue
                    for _c0 in _cols:
                        _atv = l0c_slots[_sroot][_c0]
                        _rel = _c0 - _sc0
                        _ro, _co = int(_doff[0]), int(_doff[1]) + _rel
                        _dtv = (tiles.get(f"__ubwin_{_droot}_{_ro}_{_co}")
                                if (_ro, _co) != (0, 0) else tile)
                        _pad = ""
                        if _rel:
                            emit(f"if ({_n_expr}) > {_rel}:")
                            _pad = "    "
                        _n_slot = (f"pl.min(({_n_expr}) - {_rel}, {_splitn})"
                                   if _splitn else _n_expr)
                        emit(f"{_pad}pl.set_validshape({_atv}, "
                             f"[{_acc_valid_m(_atv, kw['M'])}, {_n_slot}])")
                        emit(f"{_pad}pl.move({_dtv}, {_atv}, "
                             f"acc_to_vec_mode=pl.AccToVecMode."
                             f"{pl_mode}{extra})")
                    continue
                # A *column window* of the Acc tensor. ``pl.move``'s third
                # positional argument extracts a sub-block from a wider source
                # -- the same offset EasyASC spelled as a slice -- and the
                # ``set_validshape`` above states the window's extent, not the
                # tensor's. Without it every chunk of a multi-chunk drain
                # published column block 0: the first chunk was right, the rest
                # silently repeated it, and nothing in the source said so
                # because the slice had already been folded into the tile name.
                _soff = ub_offset.get(src.name) or []
                _win = ""
                if any(o != "0" for o in _soff):
                    if len(_soff) != 2:
                        gaps.append("kernel:l0c_to_ub source window is not "
                                    f"two-dimensional: {_soff}")
                        continue
                    _win = f", [{_soff[0]}, {_soff[1]}]"
                emit(f"pl.set_validshape({acc}, "
                     f"[{_acc_valid_m(acc, kw['M'])}, "
                     f"{sc.render(kw['N'])}])")
                emit(f"pl.move({tile}, {acc}{_win}, "
                     f"acc_to_vec_mode=pl.AccToVecMode.{pl_mode}{extra})")

            elif op == "ub_to_l1_nd2nz":
                # UB ND block -> L1 NZ buffer at a [row, col] offset. See the
                # ``nz_stage`` prescan: ``pl.move`` for the layout, then
                # ``pl.insert`` for the placement, which is what PyPTO Pro's
                # own FA kernels do and the only UB->L1 form that takes an
                # offset.
                dst, src = kw["dst"], kw["src"]
                l1_tile, ub_tile = tiles.get(dst.name), tiles.get(src.name)
                if l1_tile is None or ub_tile is None:
                    gaps.append("kernel:ub_to_l1_nd2nz operand is not a tile")
                    continue
                _sroot = buf_of_tensor.get(src.name,
                                           _root_of.get(src.name, src.name))
                _spec = nz_stage_spec.get(_sroot)
                if _spec is None:
                    gaps.append("kernel:ub_to_l1_nd2nz source has no staging "
                                "tile")
                    continue
                _sh, _dtn = _spec
                _c0w = 32 // DT_BYTES[_dtn]
                # NZ pads the row count to the 16-row fractal, whatever the
                # dtype's column width is.
                _rows16 = ((int(_sh[0]) + 15) // 16) * 16
                _cols = int(_sh[1]) // _c0w
                if _cols < 1 or int(_sh[1]) % _c0w:
                    gaps.append(f"kernel:ub_to_l1_nd2nz width {_sh[1]} is not a "
                                f"multiple of the {_dtn} fractal column {_c0w}")
                    continue
                if _sroot not in nz_stage:
                    # The block, then one alias per fractal column over the
                    # same bytes. The NZ form pads the row count to the
                    # fractal, so the block occupies ``align16(rows) * cols``
                    # -- the declared shape under-reserves it, and the target's
                    # own FA kernel keeps a row of margin on top of that.
                    _pad = ((_rows16 + 16) * int(_sh[1])
                            - int(_sh[0]) * int(_sh[1])) * DT_BYTES[_dtn]
                    _g = alloc_group(f"{_sroot}_nz", list(_sh), _dtn, False,
                                     slots=1, space="UB", layout="NZ",
                                     extra_bytes=max(0, _pad),
                                     conflict_key=_sroot)
                    _base = group_addr[_g]
                    _cgs = [alloc_group(
                        f"{_sroot}_nz_c{_c}", [int(_sh[0]), _c0w], _dtn, True,
                        slots=1, space="UB", layout="NZ",
                        addr=_base + _c * _rows16 * _c0w * DT_BYTES[_dtn],
                        mutex_ids=group_mutex[_g]) for _c in range(_cols)]
                    nz_stage[_sroot] = (_g, _cgs)
                _g, _cgs = nz_stage[_sroot]
                # The extent is the copy's, not the tile's: a decode body
                # publishes ``local_rows`` of an eight-row band. It rides the
                # *column* tiles -- narrowing the block itself would narrow
                # its fractal stride too, and the aliases are laid out at the
                # declared one.
                _m = sc.render(kw.get("m_src", _sh[0]))
                _n = sc.render(kw.get("n_src", _sh[1]))
                _ub_off = ub_offset.get(src.name)
                _srcv = ub_tile
                if (_ub_off and len(_ub_off) == 2 and _ub_off != ["0", "0"]
                        and ub_step1.get(src.name, True)):
                    _ssh = tile_shape.get(ub_tile) or _sh
                    _srcv = (f"{ub_tile}[{_ub_off[0]}:{_ssh[0]}, "
                             f"{_ub_off[1]}:{_ssh[1]}]")
                tile_seq += 1
                _nzv = f"t{tile_seq}_{_sroot}_nz"
                emit(f"{_nzv} = {_g}.next()")
                tile_shape[_nzv] = list(_sh)
                emit(f"pl.move({_nzv}, {_srcv})")
                _doff = ub_offset.get(dst.name) or ["0", "0"]
                if len(_doff) != 2:
                    gaps.append("kernel:ub_to_l1_nd2nz destination window "
                                f"{_doff} is not two-dimensional")
                    continue
                _static_n = _n.isdigit()
                for _c in range(_cols):
                    if _static_n and int(_n) <= _c * _c0w:
                        break
                    tile_seq += 1
                    _cv = f"t{tile_seq}_{_sroot}_nz_c{_c}"
                    emit(f"{_cv} = {_cgs[_c]}.next()")
                    tile_shape[_cv] = [int(_sh[0]), _c0w]
                    _pad = ""
                    if not _static_n and _c:
                        # A runtime width may stop short of the declared one.
                        emit(f"if ({_n}) > {_c * _c0w}:")
                        _pad = "    "
                    emit(f"{_pad}pl.set_validshape({_cv}, [{_m}, {_c0w}])")
                    _col = (f"{_doff[1]}" if not _c
                            else f"({_doff[1]}) + {_c * _c0w}")
                    emit(f"{_pad}pl.insert({l1_tile}, {_cv}, "
                         f"[{_doff[0]}, {_col}])")

            elif op in ("sort32", "mergesort4", "mergesort_2seq"):
                # The C310 vector sort ISA, which both targets reach -- EasyASC
                # through ``vbs``/``vmrgsort4`` with the repeat and the per-list
                # lengths spelled in the instruction's config words, PyPTO Pro
                # through TSORT32/TMRGSORT, which read the same numbers off the
                # tiles. So the translation is: say the extents.
                #
                # Board-measured on a 950PR (2026-08-15) rather than read off a
                # header, because the pto headers are not in the pypto source
                # tree: ``pl.sort32`` sorts every 32-element group of its source
                # descending into (score, index) fp32 pairs; ``pl.mrgsort``
                # merges *four* consecutive runs of ``block_len`` **words** and
                # repeats over the source extent; ``pl.mrgsort2`` merges two
                # runs of any two lengths, taken from the source tiles' valid
                # shapes.
                _names = {"sort32": ("dst", "src", "idx"),
                          "mergesort4": ("dst", "src"),
                          "mergesort_2seq": ("dst", "src1", "src2")}[op]
                _t = [tiles.get(kw[nm].name) for nm in _names]
                if any(x is None for x in _t):
                    gaps.append(f"kernel:{op} on an operand that is not a tile")
                    continue
                if op == "sort32":
                    _rep = sc.render(kw["repeat"])
                    emit(f"pl.set_validshape({_t[1]}, [1, ({_rep}) * 32])")
                    emit(f"pl.set_validshape({_t[2]}, [1, ({_rep}) * 32])")
                    emit(f"pl.set_validshape({_t[0]}, [1, ({_rep}) * 64])")
                    emit(f"pl.sort32({_t[0]}, {_t[1]}, {_t[2]})")
                elif op == "mergesort4":
                    # ``block_len`` is a compile-time attribute of the op, so
                    # the run length has to be a literal -- which it is in the
                    # corpus, where the ladder's step is chosen per branch.
                    _len = kw["length_per_seq"]
                    _len = getattr(_len, "value", _len)
                    if not isinstance(_len, int):
                        gaps.append(f"kernel:{op} needs a compile-time "
                                    "length_per_seq (pl.mrgsort's block_len is "
                                    "an op attribute, not an operand)")
                        continue
                    _rep = sc.render(kw["repeat"])
                    _span = f"({_rep}) * {4 * _len * 2}"
                    emit(f"pl.set_validshape({_t[1]}, [1, {_span}])")
                    emit(f"pl.set_validshape({_t[0]}, [1, {_span}])")
                    emit(f"pl.mrgsort({_t[0]}, {_t[1]}, block_len={_len * 2})")
                else:
                    # EasyASC's two-sequence merge has no scratch operand and
                    # PyPTO Pro's wants one. Board-measured, the scratch is
                    # only read when ``dst`` aliases a source -- 64 words were
                    # enough to merge 4096 pairs -- so the bridge owns a small
                    # one rather than a copy of the destination, which would
                    # not fit beside the two running buffers a merge ladder
                    # already holds.
                    _s1, _s2 = sc.render(kw["size1"]), sc.render(kw["size2"])
                    if "__mrg_tmp" not in groups:
                        groups["__mrg_tmp"] = alloc_group(
                            "mrgsort_tmp", [1, MRGSORT_TMP_WORDS], "float",
                            False, slots=1, space="UB")
                    if "__mrg_tmp_tile" not in tiles:
                        tile_seq += 1
                        _tv = f"t{tile_seq}_mrgsort_tmp"
                        emit(f"{_tv} = {groups['__mrg_tmp']}.next()")
                        tiles["__mrg_tmp_tile"] = _tv
                        tile_shape[_tv] = [1, MRGSORT_TMP_WORDS]
                    emit(f"pl.set_validshape({_t[1]}, [1, ({_s1}) * 2])")
                    emit(f"pl.set_validshape({_t[2]}, [1, ({_s2}) * 2])")
                    emit(f"pl.set_validshape({_t[0]}, "
                         f"[1, (({_s1}) + ({_s2})) * 2])")
                    # The IR argument order is (dst, src0, tmp, src1); the
                    # Python wrapper's own signature says otherwise and does
                    # not reorder, which writes the merge into a source.
                    emit(f"pl.mrgsort2({_t[0]}, {_t[1]}, "
                         f"{tiles['__mrg_tmp_tile']}, {_t[2]}, "
                         "exhausted=False)")

            elif op == "ub_to_ub":
                # ``pl.insert`` (TINSERT) would be the shape-true mapping, but
                # it is broken on the 950pr build (probed 2026-08-12: row 0
                # lands, later rows mis-pitch, some offsets no-op entirely).
                # Until a build passes that probe, windowed UB->UB copies have
                # to ride VF registers (see mla.py's qk_place_vf).
                gaps.append("kernel:ub_to_ub - pl.insert broken on the 950pr "
                            "build, route through a VF instead")
                continue

            elif op in CROSSCORE:
                # EasyASC's cube/vec handshake and PyPTO Pro's are the same
                # primitive under two names: a flag id, the local pipe that
                # posts or waits on it, and how far the signal reaches. The
                # reach is what the op name carries -- ``cube_ready`` talks to
                # both vector subblocks of its own core, ``allcube_ready`` to
                # every core, ``intracore_allvec_*`` between the two subblocks
                # -- so it picks the sync mode and the rest passes through.
                verb, mode = CROSSCORE[op]
                pipe = getattr(kw.get("pipe"), "name", None)
                if pipe not in PIPE_MAP:
                    gaps.append(f"kernel:{op} on pipe {pipe}")
                    continue
                # AscendC's cube->vec and vec->cube flags are two physical
                # spaces, so EasyASC's mutexes reuse one flag_id for both
                # directions. PyPTO Pro has a single event space: sharing the
                # id lets a side consume its own post (the qr relay lost
                # sparse tokens at large T). Split by direction instead --
                # cube->vec on 2N, vec->cube on 2N+1.
                _fid = kw.get("flag_id", 0)
                # EasyASC's CvMutex/VcMutex arms ``depth`` presets and drains
                # as many at kernel end, letting the producer run ``depth``
                # handshakes ahead. Consecutive identical posts or waits only
                # ever appear as that arming or its drain, so a run is exactly
                # one mutex's depth and capping the run caps the pipelining.
                #
                # The declared depth is load-bearing in both directions. Too
                # deep is a data race against a shallower handoff buffer: MLA's
                # ub_score/l1p/ub_pv are one deep against the default depth 2,
                # and round r+1's FIX drains land while the vector side still
                # reads round r (all-NaN with rerun drift). Too shallow is a
                # deadlock: LSTM's state_mutex declares depth 2 against a
                # 2-slot ``state_l1``, and at depth 1 the cube's step-r wait on
                # the vector closes a cycle with the vector's step-r wait on
                # the cube (any shape needing a second recurrent tile, and
                # every projection shape).
                #
                # So follow the kernel: cap each run at the depth its mutex
                # declares. A flag with no declared mutex is a hand-rolled
                # handshake, which arms nothing, so one is its own cap.
                _cc_key = (op, _fid)
                _seen = _cc_run.get(_cc_key, 0)
                if _seen >= _cc_depth.get(_fid, 1):
                    continue
                _cc_run[_cc_key] = _seen + 1
                if op in ("cube_ready", "wait_cube"):
                    _eid = 2 * _fid
                elif op in ("vec_ready", "wait_vec"):
                    _eid = 2 * _fid + 1
                else:
                    _eid = _fid
                emit(f"pl.system.{verb}_cross_core(pipe=pl.PipeType.{PIPE_MAP[pipe]}, "
                     f"event_id={_eid}, "
                     f"sync_mode=pl.CrossCoreSyncMode.{mode})")

            elif op in ("GetValueFrom", "SetValueTo"):
                # One element in or out of a buffer. ``pl.getval`` / ``pl.setval``
                # take a *linear* element offset, and PyPTO Pro's subscript sugar
                # ``buf[i, j]`` is the same primitive with the linearisation done
                # by its own parser.
                #
                # Which of the two to emit is not a style choice. A tile's row
                # pitch is its declared width and is static, so flattening it
                # here is exact. A GM tensor's is not: every non-unit axis is
                # declared ``pl.DYNAMIC`` and the trace's own extent is a
                # witness, not the runtime shape. Flattening against the witness
                # read the right element only when the two happened to agree --
                # a strided ``[outer * classes, inner]`` view indexed by
                # coordinate silently read row ``r`` of the *witness* pitch.
                # The subscript form multiplies by the parameter's own dynamic
                # dimension instead, so it is right at every shape.
                src = kw["src"]
                gm = src.__class__.__name__ == "GMTensor"
                if gm:
                    holder, off = gm_views.get(src.name, (src.name, None))
                    off = _gm2d_coords(holder, off)
                    # The declared rank, which is what the subscript must match:
                    # a flat GM the 2-D plan claimed is declared rank 2 whatever
                    # the trace said.
                    rank = 2 if holder in gm_flat2d else len(gm_rank.get(holder) or ())
                    if holder is None or off is None or len(off) != rank or not rank:
                        gaps.append(f"kernel:{op} on a GM tensor whose "
                                    "coordinates do not match its declared rank")
                        continue
                    where = f"{holder}[{', '.join(str(o) for o in off)}]"
                    if op == "GetValueFrom":
                        sc.materialised.add(sc._name(kw["out"]))
                        sc._bind(kw["out"], where)
                    else:
                        emit(f"{where} = {sc.render(kw['dst'])}")
                    continue
                holder = tiles.get(src.name)
                off = ub_offset.get(src.name)
                width = (tile_shape.get(holder) or [0, 0])[-1]
                if holder is None or off is None or len(off) != 2 or not width:
                    gaps.append(f"kernel:{op} from a buffer whose element "
                                "offset is not known at trace time")
                    continue
                where = (off[1] if off[0] == "0"
                         else f"({off[0]}) * {width} + {off[1]}")
                if op == "GetValueFrom":
                    sc.materialised.add(sc._name(kw["out"]))
                    sc._bind(kw["out"], f"pl.getval({holder}, {where})")
                else:
                    emit(f"pl.setval({holder}, {where}, {sc.render(kw['dst'])})")

            elif op == "reinterpret":
                # A re-view of the same storage under a different (often dynamic)
                # shape. PyPTO Pro carries the extent on the tile, so this is the
                # same aliasing ``slice_tensor`` does plus a new span.
                if kw.get("packed_view_axis") is not None:
                    gaps.append("kernel:reinterpret with a packed view axis")
                    continue
                src_tile = tiles.get(kw["src"].name)
                if src_tile is None:
                    gaps.append("kernel:reinterpret source is not a tile")
                    continue
                span = [sc.render(s) for s in (kw.get("dst_span") or [])]
                _rdt, _sdt = kw["dst"].dtype.name, kw["src"].dtype.name
                if _rdt != _sdt and kw["dst"].name in retype_own:
                    # An *inline* compute op can read the retyped view off the
                    # same tile, because the register it fills states its own
                    # type. A DMA, a VF and a scalar cannot: all three read the
                    # width off the tile's declared dtype -- the DMA for its
                    # element size, the VF for every ``load_align`` /
                    # ``store_align`` offset inside it, and ``pl.getval`` /
                    # ``pl.setval`` for the element they convert. Give the
                    # view a tile of its own at the same
                    # address, sharing the base group's mutex ids so the two
                    # orderings stay one.
                    _rbase = slice_root.get(kw["src"].name,
                                            buf_of_tensor.get(kw["src"].name,
                                                              kw["src"].name))
                    _cur = retype_cur.get((_rbase, _rdt))
                    if _cur is not None:
                        # Rotated base: the alias cursor moved with it.
                        tiles[kw["dst"].name] = _cur
                        if len(span) == 2:
                            ub_views[kw["dst"].name] = span
                            tile_span[_cur] = span
                        continue
                    _rg = groups.get(_rbase)
                    if _rg is None or len(group_mutex.get(_rg, [])) != 1:
                        gaps.append(
                            "kernel:reinterpret to a different dtype needs a "
                            "single-slot UB tensor to alias")
                        continue
                    _rkey = f"__retype_{_rbase}_{_rdt}"
                    if _rkey not in groups:
                        groups[_rkey] = alloc_group(
                            f"{_rbase}_as_{_rdt}", list(kw["dst"].shape), _rdt,
                            True, slots=1, space="UB",
                            addr=group_addr[_rg], mutex_ids=group_mutex[_rg])
                    if f"__nx_{_rkey}" not in tiles:
                        tile_seq += 1
                        _rtv = f"t{tile_seq}_{_rbase}_as_{_rdt}"
                        emit(f"{_rtv} = {groups[_rkey]}.next()")
                        tiles[_rkey] = _rtv
                        tiles[f"__nx_{_rkey}"] = _rtv
                        tile_shape[_rtv] = list(kw["dst"].shape)
                    tiles[kw["dst"].name] = tiles[_rkey]
                    if len(span) == 2:
                        ub_views[kw["dst"].name] = span
                        tile_span[tiles[_rkey]] = span
                    continue
                tiles[kw["dst"].name] = src_tile
                if len(span) == 2:
                    ub_views[kw["dst"].name] = span
                    tile_span[src_tile] = span

            elif op in ("gm_to_ub_pad", "ub_to_gm_pad"):
                loading = op == "gm_to_ub_pad"
                # A store inside ``with atomic_add()`` accumulates instead of
                # overwriting; PyPTO Pro spells that per store rather than as a
                # mode. A load never carries it.
                atail = ("" if loading or not atomic_mode[0]
                         else f", atomic={atomic_mode[0]}")
                ub_key, gm_key = ("dst", "src") if loading else ("src", "dst")
                tile = tiles.get(kw[ub_key].name)
                # A GM operand handed over whole -- ``gm_to_ub_pad(stage,
                # boxes, ...)`` -- never went through ``slice_tensor``, so it
                # has no recorded view. Its origin is the tensor's own, which
                # is what the other two DMA sites already default to.
                base, off = gm_views.get(
                    kw[gm_key].name, (kw[gm_key].name, ["0", "0"]))
                off = _gm2d_coords(base, off)
                span = ub_views.get(kw[ub_key].name)
                # The burst geometry is the DMA contract: a pad copy moves
                # ``burst_len_element`` columns of each of ``n_burst`` rows,
                # whatever the UB slice spans (ub_out is DSTORE wide, its
                # store writes output_dim columns). The span keeps the row
                # count when n_burst is absent; the column count defers to
                # the burst length.
                _braw = kw.get("burst_len_element", kw.get("burst_len_byte"))
                _bytes_unit = "burst_len_element" not in kw
                _dtb = DT_BYTES[kw[ub_key].dtype.name]
                _btrace = getattr(_braw, "value", _braw)
                if _btrace is not None and _bytes_unit:
                    _btrace = _btrace // _dtb
                _span_w = (ub_span_val.get(kw[ub_key].name)
                           or [None, None])[-1]
                # An unsliced tile has no view span, so nothing above bounds
                # the copy and the store moves the whole declared tile -- a
                # 6 KB output tile writing 6 KB where the burst says one item's
                # rows. The burst geometry is still the contract, so derive the
                # span from it: this is the same rule as the branch below, for
                # the operand that never went through ``slice_tensor``.
                if (span is None and tile is not None and _braw is not None
                        and (tile_shape.get(tile) or [1])[0] == 1):
                    _blen = sc.render(_braw)
                    if _bytes_unit:
                        _blen = f"({_blen}) // {_dtb}"
                    _nb = kw.get("n_burst")
                    # ``Min(row_batch, tile_rows - row)`` with a one-row batch
                    # is one burst too, and it does not render as the literal
                    # "1". Without the proof the tile has no span, nothing sets
                    # its valid shape, and the copy moves whatever the *last*
                    # copy left there -- the whole declared tile on the first
                    # trip. MoeFinalizeRouting's fp32 batched path stores its
                    # group-A rows that way: a 4096-element tile written to a
                    # ``hidden``-sized window, which ran off the end of the
                    # output tensor and faulted the vector core once the
                    # sibling stopped leaving a narrower shape behind.
                    if (_nb is None or sc.render(_nb) == "1"
                            or _at_most_one(_nb)):
                        span = ["1", _blen]
                if (span and len(span) == 2 and _braw is not None
                        and _btrace is not None and _span_w is not None
                        and _btrace != _span_w):
                    _blen = sc.render(_braw)
                    if _bytes_unit:
                        _blen = f"({_blen}) // {_dtb}"
                    _nburst = kw.get("n_burst")
                    span = [sc.render(_nburst) if _nburst is not None
                            else span[0], _blen]
                # A window of a multi-row tile, taken from its origin, against
                # a plain slice of GM: that is one shaped two-dimensional copy
                # and nothing else. PyPTO Pro's load and store are 2-D and
                # carry their extents at runtime, so this is correct at every
                # tail -- where the burst form below has to reason about
                # strides in numbers read off the trace, and freezes any that
                # varies. Tried first for that reason, not for speed, though it
                # is also one DMA instead of ``rows``.
                rows_declared = (tile_shape.get(tile) or [1])[0]
                _windowed = (_root_of.get(kw[ub_key].name, kw[ub_key].name)
                             in offset_windowed)

                def _shaped_advance_ok():
                    """Does one 2-D DMA land where the burst geometry says?

                    ``pl.load``/``pl.store`` advance one GM *row pitch* per
                    row. A pad copy advances ``burst_len + src_stride``
                    elements per burst. Those are the same address exactly
                    when the kernel derived the stride from the pitch, which
                    is the ordinary window-of-a-wider-tensor idiom -- and they
                    are *not* when the stride is a gathered row distance.
                    SparseFlashAttention's key gather passes
                    ``(index1 - index0) * pitch - d_k`` for a two-row burst;
                    read as one two-row rectangle that returns the row *after*
                    the first index instead of the second, silently, and only
                    where the witness happened to draw consecutive indices.

                    Anything this cannot decide falls through to the burst
                    form, which reproduces the geometry a burst at a time.
                    """
                    _nb = kw.get("n_burst")
                    if (_nb is None or sc.render(_nb) == "1"
                            or _at_most_one(_nb)):
                        return True          # one burst has no pitch to match
                    _pitch = gm_flat2d.get(base)
                    if _pitch is None:
                        return True          # no pitch named, nothing to check
                    _blen = kw.get("burst_len_element",
                                   kw.get("burst_len_byte"))
                    if _blen is None:
                        return False
                    _esz = DT_BYTES[kw[ub_key].dtype.name]
                    _adv = f"({sc.render(_blen)})"
                    if "burst_len_element" not in kw:
                        _adv = f"({_adv} // {_esz})"
                    _gs = (kw.get("src_stride_byte") if loading
                           else kw.get("dst_stride_byte"))
                    if not (_gs is None or (isinstance(_gs, int) and _gs == 0)
                            or sc.render(_gs) == "0"):
                        _adv = f"({_adv} + (({sc.render(_gs)}) // {_esz}))"
                    return expr_equiv(_adv, _pitch)

                if (tile is not None and off and span and len(span) == 2
                        and rows_declared > 1
                        and ub_origin.get(kw[ub_key].name)
                        and _shaped_advance_ok()):
                    _t = tile
                    if _windowed:
                        # Row 0 of a tile whose row 1 is written through a
                        # window: it has to be a window too, or its valid
                        # shape pins the tile to one row and kills row 1.
                        _t = (f"{tile}[0:(0) + {span[0]}, "
                              f"0:(0) + {span[1]}]")
                    emit(f"pl.set_validshape({_t}, [{span[0]}, {span[1]}])")
                    if loading:
                        emit(f"pl.load({_t}, {base}, [{', '.join(off)}])")
                    else:
                        emit(f"pl.store({base}, {_t}, [{', '.join(off)}]{atail})")
                    continue
                # Same shaped copy, but the UB window starts at a non-origin
                # column (e.g. the second rope half): a tile sub-view carries
                # the offset, so it is still one 2-D DMA.
                # Row count does not gate this by itself: a [1, 128] rope
                # tile's second half is a column window at offset 64, and the
                # burst fallback would flatten it back to the origin.
                #
                # What *does* gate it is the window's own row extent. ``span[0]``
                # is the burst count, and on a one-row tile a burst is a run
                # along the single row, not a row of its own -- asking for
                # ``tile[0:2, 4096:...]`` of a ``[1, 8192]`` tile is a window
                # the tile does not contain. MoeFinalizeRouting's
                # double-buffered staging is exactly that shape (two rows of
                # residual into the far half of a flat tile) and the 950
                # answered with a vector-core exception, 507035. More than one
                # burst on a one-row tile belongs on the burst path below,
                # which walks the runs.
                # ROIAlign's fp32 output drain is the same shape from the
                # other direction: ``n_burst`` ROIs out of one flat
                # [1, 61440] pool, each a ``pooled_stride`` further along
                # the row -- a run of bursts, not a rectangle.
                ub_off = ub_offset.get(kw[ub_key].name)
                if (tile is not None and off and span and len(span) == 2
                        and ub_off and len(ub_off) == 2
                        and ub_step1.get(kw[ub_key].name, True)
                        and ub_off != ["0", "0"]
                        and (rows_declared > 1 or span[0] == "1")
                        and _shaped_advance_ok()):
                    win = (f"{tile}[{ub_off[0]}:({ub_off[0]}) + {span[0]}, "
                           f"{ub_off[1]}:({ub_off[1]}) + {span[1]}]")
                    if _windowed:
                        # Put the declared shape back before addressing the
                        # window, the same way the single-burst path below
                        # does. A sibling copy at the origin leaves the tile
                        # pinned to *its* burst, and the window's extents are
                        # counted against that -- so the far half lands outside
                        # a region one burst wide. Restoring the parent is the
                        # remedy that works: a ``set_validshape`` on the view
                        # sets the *tile's* shape, so it cannot undo a pin, it
                        # only writes another one.
                        _decl = tile_shape.get(tile)
                        if _decl and len(_decl) == 2:
                            emit(f"pl.set_validshape({tile}, "
                                 f"[{_decl[0]}, {_decl[1]}])")
                    if loading:
                        emit(f"pl.load({win}, {base}, [{', '.join(off)}])")
                    else:
                        emit(f"pl.store({base}, {win}, [{', '.join(off)}]{atail})")
                    continue
                plan = burst_plan(kw, kw[gm_key], loading)
                if plan is None:
                    continue
                if plan == "single":
                    # One burst is one run, and it begins where the slice said
                    # it did. ``pl.load(tile, ...)`` always fills from the
                    # tile's origin, so a window starting at a non-zero column
                    # -- the far half of a double-buffered staging tile --
                    # would otherwise land on top of the near half, with the
                    # two halves' handshakes still believing they own separate
                    # memory. MoeFinalizeRouting's fp32 batched path is that
                    # shape: ``row_batch`` is 1 for a four-byte dtype, so the
                    # burst count is provably one and the copy lands here
                    # rather than on the sub-view branch above; group B wrote
                    # over group A and the three fp32 batched public cases came
                    # back with errors in the thousands. The row extent is 1
                    # because that is what ``"single"`` means -- ``span[0]``
                    # may still be a ``min(1, rows_left)`` expression, and a
                    # one-row tile does not contain a taller window.
                    _sub = None
                    if (span and len(span) == 2 and ub_off and len(ub_off) == 2
                            and ub_off != ["0", "0"]
                            and ub_step1.get(kw[ub_key].name, True)):
                        _rows = "1" if rows_declared == 1 else span[0]
                        _sub = (f"{tile}[{ub_off[0]}:({ub_off[0]}) + {_rows}, "
                                f"{ub_off[1]}:({ub_off[1]}) + {span[1]}]")
                    if _sub is not None:
                        # The window's columns are counted against the tile's
                        # *valid* shape, and the sibling copy at column zero
                        # sets that to its own burst -- so the far half of a
                        # double-buffered tile lands outside a region one burst
                        # wide and the 950 answers with 507035. Put the
                        # declared shape back first, which is the shape the
                        # multi-burst path leaves in place and the one the
                        # vector function reads through.
                        _decl = tile_shape.get(tile)
                        if _decl and len(_decl) == 2:
                            emit(f"pl.set_validshape({tile}, "
                                 f"[{_decl[0]}, {_decl[1]}])")
                        if loading:
                            emit(f"pl.load({_sub}, {base}, [{', '.join(off)}])")
                        else:
                            emit(f"pl.store({base}, {_sub}, "
                                 f"[{', '.join(off)}]{atail})")
                    else:
                        if span:
                            emit(f"pl.set_validshape({tile}, [{span[0]}, {span[1]}])")
                        if loading:
                            emit(f"pl.load({tile}, {base}, [{', '.join(off)}])")
                        else:
                            emit(f"pl.store({base}, {tile}, [{', '.join(off)}]{atail})")
                else:
                    _, n_burst, blen, ub_step, gm_mode, fuse = plan
                    # Usually a one-row tile used as a flat buffer holding
                    # ``n_burst`` runs. Both the burst length and the UB step
                    # are rendered as expressions: a kernel that picks its
                    # burst geometry from a host scalar (one wide burst when
                    # the rows are contiguous, one burst per row when they are
                    # not) has neither fixed at trace time.
                    #
                    # A *multi-row* window reaches here only when the shaped
                    # copy above refused it, which means the GM rows are not
                    # one pitch apart -- SparseFlashAttention's key gather.
                    # Then each burst is a row of its own: the flat trick would
                    # need the row offset folded into the column, and the fold
                    # to one wide copy is not available at all, because the
                    # rows it would join are not adjacent in GM.
                    _rowwin = None
                    if rows_declared > 1:
                        _w = (tile_shape.get(tile) or [None, None])[1]
                        if _w is None or not expr_equiv(ub_step, str(_w)):
                            gaps.append(
                                f"kernel:{op} writes {n_burst} bursts into a "
                                f"multi-row window whose UB step ({ub_step}) "
                                f"is not the tile pitch ({_w})")
                            continue
                        _rowwin = (ub_off[0] if ub_off and len(ub_off) == 2
                                   else "0")
                        fuse = None
                    # One DMA per burst, where the AscendC build issues one
                    # strided DataCopyPad. Say so: it is the only lowering
                    # PyPTO Pro can express here, and a kernel author who
                    # knows the shape can often avoid needing it.
                    note = (
                        f"perf:{op} becomes one pl.load per burst, where "
                        "AscendC issues one strided DataCopyPad. "
                        "PyPTO Pro reads the destination pitch "
                        "off the tile's declared width -- a compile-time "
                        "template argument -- while DataCopyPad derives it "
                        "from align32(burst_len), so a pitch that varies with "
                        "the shape cannot be a single strided copy. "
                        "The price is the burst count, so it scales with "
                        "whatever bounds n_burst. ResizeBilinear public "
                        "2026-08-14 pays nothing (device time +0.1%, every one "
                        "of 20 cases within 2.3%) because its bursts are few; "
                        "WeightQuantBatchMatmul public 2026-08-16 walks the "
                        "rows of an M tile and pays 1.13x at M = 8, 1.30x at "
                        "M = 16 and 1.64-1.66x from M = 32 up, where the tile "
                        "fills at 32 rows -- worth about 0.55 of its hidden "
                        "score, more than that port's whole SIMT rewrite. "
                        "Do not read the ResizeBilinear number as general. "
                        "A copy with no "
                        "stride on either side carries a run-time test and "
                        "folds itself back to one DMA whenever the burst fills "
                        "whole 32-byte blocks; what is left here is the "
                        "strided case, where keeping the burst length a "
                        "multiple of the block is the kernel author's move.")
                    if note not in gaps:
                        gaps.append(note)
                    burst_seq[0] += 1
                    b = f"_burst{burst_seq[0]}"
                    emit(f"_bs{burst_seq[0]} = {ub_step}")
                    s = f"_bs{burst_seq[0]}"
                    emit(f"_bp{burst_seq[0]} = {gm_mode[1]}")
                    trips, width = n_burst, blen
                    if fuse:
                        # Fold the whole rectangle into one copy when it is
                        # contiguous at run time. ``_bf`` is 1 exactly when the
                        # burst fills whole 32-byte blocks, and then the loop
                        # runs once over ``n_burst * burst_len`` elements --
                        # the same bytes from the same GM address, in one DMA
                        # instead of n_burst of them. AdaptiveAvgPool3D's
                        # global-pool route is the case that pays for this:
                        # 384 single-row bursts against one 12 KB copy.
                        emit(f"_bn{burst_seq[0]} = {n_burst}")
                        # ``* pl.min(1, _bn)`` keeps an empty transfer empty:
                        # without it a zero-burst copy would fold to one burst
                        # of zero elements and slice the tile at [0:0].
                        _per, _guards = fuse
                        # Every guard is a stride that has to be zero for the
                        # rectangle to be contiguous. The test is on |stride|,
                        # not the stride: a UB pitch spelled ``floor(w / C0) -
                        # ceil(w / C0)`` is 0 or *-1*, and clamping the negative
                        # away would read an overlap as "no gap".
                        _gtext = "".join(
                            f" * (1 - (pl.min(1, (pl.max(({g}), (0 - ({g})))))))"
                            for g in _guards)
                        emit(f"_bf{burst_seq[0]} = (1 - (pl.min(1, "
                             f"({blen}) % {_per}))) * (pl.min(1, "
                             f"_bn{burst_seq[0]})){_gtext}")
                        emit(f"_bt{burst_seq[0]} = _bn{burst_seq[0]} - "
                             f"_bf{burst_seq[0]} * (_bn{burst_seq[0]} - 1)")
                        emit(f"_bw{burst_seq[0]} = ({blen}) * (1 + "
                             f"_bf{burst_seq[0]} * (_bn{burst_seq[0]} - 1))")
                        trips = f"_bt{burst_seq[0]}"
                        width = f"_bw{burst_seq[0]}"
                    emit(f"for {b} in pl.range(0, {trips}, 1):")
                    indent += 1
                    # The window starts where the slice said it did. A burst
                    # walk over a *sub-view* of a flat tile -- the far half of
                    # a double-buffered staging tile -- would otherwise run
                    # from the tile's origin and overwrite the other half.
                    # ROIAlign drains its fp32 output the same way, one
                    # burst per ROI out of ``pool[0:1, off_out:...]``:
                    # dropping the column reads the resident feature
                    # planes back instead.
                    _ub_base = (ub_off[1] if ub_off and len(ub_off) == 2
                                and ub_off[1] != "0" else None)
                    if _rowwin is not None:
                        _r = (f"{b}" if _rowwin == "0"
                              else f"({_rowwin}) + {b}")
                        _c = _ub_base or "0"
                        win = (f"{tile}[{_r}:({_r}) + 1, "
                               f"{_c}:({_c}) + {width}]")
                    else:
                        _at = f"{b} * {s}" if _ub_base is None \
                            else f"{_ub_base} + {b} * {s}"
                        win = f"{tile}[0:1, {_at}:{_at} + {width}]"
                    # The burst pitch rides the last coordinate whatever the
                    # rank: a flat GM has only one, a 2-D one keeps its row.
                    step_var = f"_bp{burst_seq[0]}"
                    if len(off) == 1:
                        coords = f"({off[0]}) + {b} * {step_var}"
                    else:
                        coords = (", ".join(off[:-1])
                                  + f", ({off[-1]}) + {b} * {step_var}")
                    if _rowwin is not None:
                        # The same tile takes an explicit valid shape on its
                        # tail copy, and a tile that mixes the two has to
                        # write both everywhere or the sticky one wins.
                        emit(f"pl.set_validshape({win}, [1, {width}])")
                    if loading:
                        emit(f"pl.load({win}, {base}, [{coords}])")
                    else:
                        emit(f"pl.store({base}, {win}, [{coords}]{atail})")
                    indent -= 1
                    # The sub-view sets the tile's valid shape to the window, so
                    # the tile is left describing the *last* burst. No restore is
                    # emitted because every consumer pins its own extent first --
                    # the elementwise path before each op, the single-burst path
                    # before each move -- and the register path addresses raw
                    # offsets. Measured that way on the 950: exact, both sync modes.

            elif op == "call_micro":
                # A VF operand may be a *view* of a tile, not the tile: EasyASC
                # writes ``compute_vf(q[head_offset], ...)`` to give one head its
                # own window of a staged band. Handing the parent tile over
                # instead silently reruns head 0 for every head and leaves the
                # rest of the band at whatever UB held -- which is how a rope
                # kernel came back mostly NaN once the row count crossed into
                # the per-row branch. PyPTO Pro refuses ``tile + offset`` outside
                # a VF section ("use tile[i:i+h, j:j+w] slice syntax") and takes
                # the slice, so the offset rides in the slice bounds. The window
                # runs to the end of the tile, which is what the pointer-bump
                # view means; the VF reads only the chunks it was given.
                args = []
                for a in kw["args"]:
                    if a.__class__.__name__ != "Tensor":
                        args.append(sc.render(a))
                        continue
                    tile = tiles[a.name]
                    off = ub_offset.get(a.name)
                    if not off or ub_origin.get(a.name, True):
                        args.append(tile)
                        continue
                    shape = tile_shape.get(tile) or []
                    if (len(off) != 2 or len(shape) != 2
                            or not ub_step1.get(a.name, True)):
                        gaps.append(
                            f"kernel:call_micro passes a view of {tile} that is "
                            "not a unit-step window")
                        args.append(tile)
                        continue
                    # Both offsets ride the slice. A row offset is what the
                    # decode bodies use -- one VF launch per row of a staged
                    # band, ``ub_score[slot][row:row + 1, :]`` -- and the
                    # PyPTO Pro parser takes a runtime slice bound, so the
                    # window is exact even when the row index is a loop
                    # variable. The window runs to the end of the tile in
                    # both axes, which is what the pointer-bump view means.
                    args.append(f"{tile}[{off[0]}:{shape[0]}, "
                                f"{off[1]}:{shape[1]}]")
                # A VF whose mask spill had to be re-routed (see
                # ``micro_mask_to_ub``) takes the bridge's scratch as a
                # trailing operand. One group per dtype, one slot, allocated
                # the first time a call needs it.
                _sdt = (mask_spill or {}).get(kw["name"])
                if _sdt is not None:
                    args.append(tiles[f"__mask_spill_{_sdt}_tile"])
                _rdt = (reg_spill or {}).get(kw["name"])
                if _rdt is not None:
                    args.append(tiles[f"__reg_spill_{_rdt}_tile"])
                emit(f"{kw['name']}({', '.join(args)})")

            elif op in ("start_auto_sync", "end_auto_sync"):
                # These bracket the synchronised region, which is exactly where the
                # preset arming and the destructor drain belong -- but a kernel
                # that hand-writes its pipeline has no such region. Six preset
                # ``SEvent``s inside ``with nullcontext()`` (MoeFinalizeRouting's
                # MTE2/V/MTE3 pipeline) armed nothing at all and hung the board
                # with 507034. A preset with no region is armed at
                # ``create_sevent`` instead, and drained at the end of the
                # section body, where the AscendC template's destructor sits.
                if _sync is not None:
                    # ``_sync`` is this section's emitter; ``_ev_here`` narrows
                    # it further to the events this section's stream actually
                    # touches, so a cube-pipe event never gets armed on the
                    # vector core. Absent side streams it is ``None``, which
                    # means "no filter" and leaves the single-section path as
                    # it was.
                    _ev_here = side_events.get(_side_name)
                    for line in (_sync.counter_decls(_ev_here)
                                 + _sync.presets(_ev_here)
                                 if op == "start_auto_sync"
                                 else _sync.releases(_ev_here)):
                        emit(line)

            elif op == "barrier":
                # ``bar_all()`` and its pipe-specific kin. On the explicit-sync
                # path SyncEmitter translates these; under auto_mutex they reach
                # the main chain, and the manual drains a kernel carries (the
                # V->MTE2 edge auto_sync lacks) still matter. Same table as
                # sync.BARRIER_FOR_PIPE.
                from .sync import BARRIER_FOR_PIPE
                pipe_name = getattr(kw.get("pipe"), "name", None) or "ALL"
                bar_fn = BARRIER_FOR_PIPE.get(pipe_name)
                if bar_fn is None:
                    gaps.append(f"kernel:barrier on pipe {pipe_name}")
                    continue
                emit(f"pl.system.{bar_fn}()")

            elif op in ("reset_cache", "inline"):
                pass

            elif op in ("atomic_add", "atomic_end", "set_atomic_type"):
                # ``with atomic_add()`` is a *mode* in AscendC -- SetAtomicAdd()
                # arms the fixpipe/MTE3 writeback and SetAtomicNone() disarms it,
                # so every store between the two accumulates. PyPTO Pro carries
                # the same thing as a per-store keyword, ``pl.store(...,
                # atomic=pl.AtomicType.AtomicAdd)``, so the region becomes a flag
                # the stores inside it read. ``set_atomic_type`` is EasyASC
                # telling the backend which SetAtomicAdd<T> to call; PyPTO Pro
                # takes the type from the destination tensor and needs nothing.
                if op == "atomic_add":
                    atomic_mode[0] = "pl.AtomicType.AtomicAdd"
                elif op == "atomic_end":
                    atomic_mode[0] = None

            elif op == "call_simt":
                # Not a gap. A gap says "no mapping yet" and leaves the rest of the
                # kernel emitted, which for a dropped SIMT call means source that
                # compiles and computes the wrong thing. PyPTO Pro has no SIMT
                # execution model at all -- no thread id, no lane mask, no VF_CALL
                # -- so there is nothing to map onto and no version of this kernel
                # worth handing back.
                raise NotImplementedError(
                    f"{out_name}: call_simt({kw.get('name', '?')!r}) -- "
                    + UNSUPPORTED["call_simt"]
                )

            elif op in UNSUPPORTED:
                raise NotImplementedError(f"{out_name}: {op} -- {UNSUPPORTED[op]}")

            else:
                why = NO_COUNTERPART.get(op)
                gaps.append(f"kernel:{op}" + (f" ({why})" if why else ""))

        # A preset event armed at its declaration (no ``auto_sync`` region to
        # hang it on) is drained here, which is where the AscendC template's
        # destructor drains it.
        if _sync is not None:
            for _drain in _sync.pending_drains():
                body.append("        " + _drain)

    # Drop carried scalars nothing reads. EasyASC advances a DBuff slot counter
    # by hand; PyPTO Pro rotates the group with ``.next()``, so the counter has
    # no reader in the emitted source and its increments are pure noise. This
    # only removes assignments whose name appears nowhere else -- a self-read
    # like ``base = base + n`` does not count as a use of ``base``.
    #
    # Before ``cse``, and to a fixpoint. Both matter, and a mix kernel showed
    # why: a pin is emitted where the scalar it protects is overwritten, which
    # for GroupedMatmulSwigluQuant is the ``group_start <<= group_end`` at the
    # foot of the *expert* loop -- one block out from the tile loop whose index
    # the pinned expressions mention. Every one of those pins was dead. Sweeping
    # after ``cse`` deleted the pin lines but left behind the definitions ``cse``
    # had already hoisted out of them: dead, and each one naming ``gmsq_tile``
    # where PyPTO Pro has scoped that loop variable away. Not a gap and not a
    # wrong number -- bisheng refused the kernel outright with "use of
    # undeclared identifier". One pass is not enough either, because a dead pin
    # can be the only reader of the pin before it.
    while True:
        dropped = False
        for name in sorted(sc.materialised):
            word = re.compile(rf"\b{re.escape(name)}\b")
            assign = re.compile(rf"^\s*{re.escape(name)} = ")
            mine = [i for i, line in enumerate(body) if assign.match(line)]
            if not mine:
                continue
            elsewhere = any(word.search(line) for i, line in enumerate(body)
                            if i not in mine)
            if not elsewhere:
                for i in reversed(mine):
                    del body[i]
                dropped = True
        if not dropped:
            break

    body = check_names_in_scope(cse(body, prefix="_k"), "_k", out_name)

    var_params = [(n, v.dtype.name) for n, v in kern._last_bound_args.items()
                  if v.__class__.__name__ == "Var"]
    # A trace-time dim of 1 is structural (the kernel indexes row 0); anything else
    # is a placeholder for the real runtime extent.
    def dims(shape):
        return ", ".join("1" if d == 1 else "pl.DYNAMIC" for d in shape)

    # A pin is emitted where the scalar it protects is overwritten, and the
    # readers it protects are read wherever they were going to be read. Those
    # two points are the same block in every case seen so far, but nothing in
    # ``Scalars`` can prove it -- so check, once the dead ones are gone.
    check_names_in_scope(body, "_pin", out_name)
    check_loop_vars_in_scope(body, out_name)

    # A flat GM the 2-D plan claimed is declared [-1, pitch] by the host, so
    # its parameter carries two dynamic axes regardless of the traced rank.
    def _layout_arg(name):
        _l = gm_layout.get(name)
        return f", pl.{_l}" if _l and _l != "ND" else ""

    params = [f"{n}: pl.Tensor[[{'pl.DYNAMIC, pl.DYNAMIC' if n in gm_flat2d else dims(s)}], {DT_MAP[d]}{_layout_arg(n)}]"
              for n, s, d in gm_params]
    params += [f"{n}: {DT_MAP[d]}" for n, d in var_params]

    # A tile that does not fit is *not* a gap. A gap says the transpiler has no
    # mapping for something; this says the mapping is fine and the tile is too
    # big, which the caller fixes by shrinking it rather than by writing code.
    # The byte count comes back as a return value so each caller can react:
    # genpkg re-fits, the target raises with the framework reservation spelled
    # out. Reporting it as a gap conflated the two and masked the better error.

    # Explicit sync means every handshake is in the body, so auto_mutex must
    # be off or pypto would add its own on top of the translated ones.
    _emitters = (list(sync.values()) if isinstance(sync, dict)
                 else ([sync] if sync is not None else []))
    # ... unless the emitters are in ``events_only`` mode. There the kernel
    # keeps auto_mutex for tile-group rotation and only the events it declared
    # itself are translated, so both mechanisms have to be on at once --
    # SparseFlashAttention's dense schedules guard a lag-1 L1 slot that
    # rotation cannot see, while still needing rotation for everything else.
    _explicit = bool(_emitters) and not all(_em.events_only for _em in _emitters)
    auto_mutex = ("False" if (_explicit if auto_mutex is None
                              else not auto_mutex) else "True")
    _decls = [line for _em in _emitters for line in _em.declarations()]
    tables = ("\n".join(_decls) + "\n\n") if _decls else ""
    # Every on-chip space except UB is spent here and never checked again:
    # ``emit()`` re-fits the UB total against ``resources()``, but an L1 or L0
    # group that runs past its bank simply gets an address the hardware does
    # not have, and the first move through it faults the card (507015) with
    # nothing in the transpiled source to read it off. Report it as a gap, the
    # way an unmapped opcode is reported, so the failure lands at build time.
    from ... import globvars as _gv

    for _sp, _cap in (("L1", _gv.l1_cap), ("L0A", _gv.l0a_cap),
                      ("L0B", _gv.l0b_cap), ("L0C", _gv.l0c_cap),
                      ("BT", _gv.bt_cap)):
        _used = space_addr.get(_sp, 0)
        _limit = int(_cap) * 1024
        if _used > _limit:
            gaps.append(f"kernel:{_sp} needs {_used} B but the core has "
                        f"{_limit} B")

    sections, current = [], None
    for line in body:
        if line.startswith(SECTION_MARK):
            current = []
            sections.append((line[len(SECTION_MARK):], current))
        elif current is not None:
            current.append(line)
    text = ""
    for name, lines in sections:
        # A section with nothing in it is still a ``with`` block, and an empty
        # one does not parse. It also should not happen -- say so rather than
        # emitting something that silently does nothing.
        if not lines:
            if name == "cube" and grid_only_cube:
                # PyPTO Pro decides mix-versus-vector-only from the sections a
                # module declares (``_parse_and_codegen_targets``), and the
                # decision moves the vector grid under the kernel's feet: a
                # vector-only module launched [None, N] runs N executors with
                # ``get_subblock_num() == 1``, while a mix one runs 2N with
                # ``get_subblock_num() == 2``. A kernel that partitions by
                # ``GetCubeIdx``/``GetSubBlockIdx`` is written against the
                # second, so the cube section has to exist even when the cube
                # has nothing to do -- otherwise every AIV believes it is
                # subblock 0 of its own block and half the work is never
                # claimed. Board-probed 2026-08-16: this body is enough to get
                # 64 vector executors out of ``[None, 32]``.
                lines = ["        _mix_grid = pl.get_block_idx()"]
            else:
                gaps.append(f"kernel:{name} section is empty")
                lines = ["        pass"]
        text += f"    with pl.section_{name}():\n" + "\n".join(lines) + "\n"
    return (tables
            + f"@pl.jit(auto_mutex={auto_mutex})\n"
            + f"def {out_name}({', '.join(params)}):\n"
            + "\n".join(decls) + "\n"
            + text), [n for n, _, _ in gm_params], \
           [n for n, _ in var_params], ub_addr


HEADER = ("import pypto_pro.language as pl\n"
          "from pypto_pro.language import Vf as vf  # noqa: N813\n"
          "\n"
          "# The runner's older PyPTO build leaves gaps in its DT_* pybind\n"
          "# coverage: some constants (DT_BF16 among them) arrive as bare ints\n"
          "# that VF-layer kwarg checks reject (\"expected ir::DataType, but got\n"
          "# int\"), while others on the same build are real DataType objects\n"
          "# (add_rms_norm_dynamic_quant exercised FP16/FP32/INT8/INT16/UINT32\n"
          "# there). Rebuild the broken ones from the enum value AT MODULE\n"
          "# SCOPE -- the VF parser inlines helper calls and rejects\n"
          "# isinstance, so the fixups must be plain names by the time a\n"
          "# decorated body mentions them. A healthy build passes through.\n"
          "_DTT = type(pl.DT_FP32)\n"
          "def _dt_fix(v):\n"
          "    return v if isinstance(v, _DTT) else _DTT(v)\n"
          + "".join(f"_PL_{n} = _dt_fix(pl.DT_{n})\n"
                    for n in ("BF16", "FP16", "FP32", "INT8", "INT16",
                              "INT32", "INT64", "UINT8", "UINT16",
                              "UINT32", "UINT64")))

# VF-layer dtype kwargs reference the precomputed names; TileType keeps the
# plain spelling (the board parses kernel-layer tiles fine).
# Scalar dtypes that a bare Python literal cannot carry. ``int`` and ``float``
# are what PyPTO Pro already infers from ``0`` and ``0.0``; everything here has
# to be seeded through ``pl.const`` or the value arrives 32 bits wide and, for
# the unsigned ones, arithmetically signed.
WIDE_SCALAR_DT = {"int8_t": "pl.DT_INT8", "uint8_t": "pl.DT_UINT8",
                  "int16_t": "pl.DT_INT16", "uint16_t": "pl.DT_UINT16",
                  "uint32_t": "pl.DT_UINT32",
                  "int64_t": "pl.DT_INT64", "uint64_t": "pl.DT_UINT64"}

DT_FIXED = {f"pl.DT_{n}": f"_PL_{n}"
            for n in ("BF16", "FP16", "FP32", "INT8", "INT16", "INT32",
                      "INT64", "UINT8", "UINT16", "UINT32", "UINT64")}


def dt_vf(spelled):
    """The board-safe spelling of a DT constant in VF-kwarg position."""
    return DT_FIXED.get(spelled, spelled)


def transpile(kern, micros, out_name, sync="auto", gm_row_pitch=None,
              gm_layout=None,
              nz_stage_bytes=NZ_STAGE_BYTES, chunked_publish=False,
              mutex_depth=None, hoist_invariant_scalars=False,
              merge_siblings=False, mutex_aliases=None):
    """Return (source, gaps, gm_arg_names, var_arg_names, ub_bytes).

    A ``@vf()`` becomes PyPTO Pro register code, one ``vf.*`` call per micro
    instruction. There used to be a second, Membase lowering that recognised
    pure elementwise maps and emitted tile ops instead; it was removed once its
    cost was measured. Keeping every intermediate in a UB tile makes a
    narrow-dtype kernel pay for scratch the register path never allocates --
    swi_glu fp16 needed six tile groups against three, forcing its tile from
    16384 elements down to 4096 to fit UB. Membase avoided the half-region
    bookkeeping narrow dtypes need, which is a real simplification, but not one
    worth a 4x tile.

    ``sync`` picks who synchronises:
      * ``"auto"``     — ``auto_mutex=True``; pypto locks tile-group buffers,
        and on top of that the kernel's *own* DEvent/SEvent handshakes are
        translated (``_declared_only``). Cross-core flags and pipe barriers
        stay on the main chain. A kernel that declares no events of its own
        gets an empty plan and emits nothing, so this costs the corpus
        nothing; a kernel that does -- SparseFlashAttention guards a lag-1 L1
        slot across task iterations -- keeps the edge rotation cannot see.
      * ``"explicit"`` — run ``insert_auto_sync`` and translate its events one
        for one. This is the path cube needs, since ``auto_mutex`` only guards
        tile-group rotation and never emits a cube/vector handshake.

    The explicit path re-derives the stream: ``insert_auto_sync`` runs per side,
    and the events it inserts are what gets translated. Only the vector side is
    emitted today.

    ``hoist_invariant_scalars`` names the loop-invariant scalars the kernel
    computed once instead of folding them into every use -- see
    ``plan_materialised_scalars``. Opt-in, because a folded expression is what
    the mmad and burst-count proofs read.
    """
    gaps = Gaps()
    # ``used_micros`` is a set, so its iteration order varies with the hash
    # seed and the same kernel emits its ``@pl.vector_function`` definitions in
    # a different order on every run. Nothing about the module depends on that
    # order -- every VF is defined before the kernel that calls it either way
    # -- but a submission that cannot be regenerated byte for byte cannot be
    # checked against the one that was validated. The AscendC target already
    # sorts by name for the same reason.
    trips = exact_trip_counters(kern, micros)
    # What dtype each UB storage was *declared* with. A VF operand may be a
    # ``reinterpret`` view of one, and the view is the dtype EasyASC computes
    # in while the declaration is the dtype PyPTO Pro infers from the tile;
    # ``vf.gather`` is where the two have to be reconciled.
    storage_dtype = {}
    for _inst in kern.instructions:
        if _inst.opname not in BUF_DECL_OPS + ("create_tensor",):
            continue
        _t = _inst.kwargs.get("val")
        if _t is None or not hasattr(_t, "dtype"):
            continue
        storage_dtype.setdefault(
            getattr(_t, "storage_key_name", None) or _t.name, _t.dtype.name)
    # Which VFs had their mask spill re-routed through a bridge scratch, and
    # in what dtype: filled while the VFs are emitted, read when the kernel
    # emits their call sites.
    mask_spill = {}
    # Same shape, for the register-to-register gather's UB slot.
    reg_spill = {}
    vf_src = "\n\n".join(
        transpile_micro(m, gaps, exact_trips=trips.get(m.func.__name__),
                        storage_dtype=storage_dtype, mask_spill=mask_spill,
                        reg_spill=reg_spill)
        for m in sorted(micros, key=lambda m: m.func.__name__))
    # Which half of the chip the kernel actually uses. EasyASC marks a kernel
    # ``mix`` whenever it *may* touch cube, and declares the cube scratch either
    # way, so the mode alone does not say: the instruction stream does.
    from ...lowering import has_cube_work as _has_cube, split_instructions as _split
    _cube, _vec = _split(kern.instructions, kernel_mode=kern.kernel_mode)
    cube_side = _has_cube(_cube)
    vec_side = bool(micros) or any(
        i.opname.startswith(("ub_to_", "gm_to_ub", "micro_", "vec_"))
        for i in _vec)
    side = "cube" if cube_side and not vec_side else "vector"

    def _emit_for(part, mode):
        """Run auto_sync over one side's stream and build its event emitter."""
        from ...lowering import insert_auto_sync
        from ...lowering.events import allocate_events
        from .sync import SyncEmitter

        synced = insert_auto_sync(part, mode=mode)
        emitter = SyncEmitter(
            allocate_events(synced), gaps,
            region_scoped=any(i.opname == "start_auto_sync" for i in synced))
        emitter.check_rotation(synced)
        return synced, emitter

    def _declared_only(part):
        """An emitter for the events the kernel declared, nothing else.

        Under ``auto_mutex`` PyPTO Pro owns the tile-group hazards, so the only
        handshakes left to translate are the ones the kernel wrote by hand --
        an ``SEvent`` guarding a buffer across loop iterations is the case
        ``auto_mutex`` cannot see. A kernel that declares none gets an empty
        plan and emits nothing, which is why this costs the rest of the corpus
        no change at all.
        """
        from ...lowering.events import allocate_events
        from .sync import SyncEmitter

        emitter = SyncEmitter(
            allocate_events(part), gaps, events_only=True,
            region_scoped=any(i.opname == "start_auto_sync" for i in part))
        # A rotating DEvent slot is normally indexed by the enclosing loop
        # variable, which is right only while every iteration posts and waits
        # once. ``check_rotation`` finds the events where it is not -- a set
        # and a wait under different branch guards -- and switches those to
        # counters the emitted code increments itself. Skipping it does not
        # mis-number anything visibly: it hands out an id the other side is
        # not waiting on, and the core sits there until the 507014 aicore
        # timeout. Every SparseFlashAttention case hung this way.
        emitter.check_rotation(part)
        return emitter

    stream, sync_emitter, side_streams = None, None, None
    relocated = ()
    # ``"events"`` names what ``"auto"`` already does here: PyPTO Pro keeps the
    # tile-group hazards and the kernel's own handshakes are translated on top
    # of them. Kept as a spelling because a binding names it
    # (sparse_flash_attention's).
    if sync == "events":
        sync = "auto"
    keep_auto_mutex = sync == "auto"
    if sync not in ("auto", "explicit"):
        raise ValueError(
            f"sync must be 'auto', 'events' or 'explicit', got {sync!r}")

    # Ops that only mean anything on the mix grid: they name the AIC block and
    # which of its two AIVs is speaking.
    grid_only_cube = False
    if not cube_side and vec_side and any(
            i.opname in ("GetCubeIdx", "GetCubeNum", "GetSubBlockIdx")
            for i in _vec):
        grid_only_cube = True
        side_streams = [
            ("cube", []),
            ("vector", list(kern.instructions if stream is None else stream)),
        ]
    if cube_side and vec_side:
        # A mix kernel. PyPTO Pro declares the tile groups once and puts the two
        # sections side by side under them, so both streams are emitted over one
        # allocator -- the UB group the Cube drains L0C into is the same group
        # the vector section reads, which is the whole point of the split.
        # ``auto_mutex`` does not reach across the two, so the kernel's own
        # ``cube_ready`` / ``wait_cube`` flags are what orders them.
        if sync == "explicit":
            # The two sections run on different cores, so their intra-core
            # hazards are two independent problems and their flag ids come from
            # two pools. The cross-core mutexes ride the CROSSCORE table and
            # need no allocation at all.
            # Before the emitters: a handle one side declared and the other
            # uses has to exist in both streams, and the event plans should be
            # allocated over the streams that will actually be emitted.
            _cube, _vec = carry_shared_get_bufs(kern.instructions, _cube, _vec)
            _cs, _ce = _emit_for(_cube, "cube")
            _vs, _ve = _emit_for(_vec, "vec")
            sync_emitter = {"cube": _ce, "vector": _ve}
            side_streams = [("cube", _cs), ("vector", _vs)]
        else:
            # A cube-side L1 *window* fill has no cube-side lowering, so it is
            # handed to the vector section and the cube's half becomes a
            # rendezvous. The rewrite is on the split streams, which is why it
            # runs before the emitters are built from them. The explicit path
            # re-derives both streams through ``insert_auto_sync`` and would
            # see the rendezvous as ordinary traffic, so it keeps the fill as
            # a gap rather than relocating it.
            _cube, _vec, relocated = relocate_window_fills(
                kern.instructions, _cube, _vec)
            _cube, _vec = carry_shared_get_bufs(
                kern.instructions, _cube, _vec)
            side_streams = [("cube", _cube), ("vector", _vec)]
            sync_emitter = {"cube": _declared_only(_cube),
                            "vector": _declared_only(_vec)}
    elif sync == "explicit":
        stream, sync_emitter = _emit_for(
            _cube if side == "cube" else _vec,
            "cube" if side == "cube" else "vec")
    else:
        # The vector-only path hands ``transpile_kernel`` the kernel's own
        # stream, not the split half. ``split_instructions`` keeps a
        # declaration only on the side that uses it, so a GM tensor the kernel
        # declares and never reads -- ``cross_entropy_loss``'s ``valid`` on the
        # sum reduction -- would silently leave the signature, and the host
        # wrapper's argument list with it.
        stream = _cube if side == "cube" else None
        sync_emitter = _declared_only(
            stream if stream is not None else kern.instructions)
    kern_src, gm_names, var_names, ub_bytes = transpile_kernel(
        kern, out_name, gaps, instructions=stream, sync=sync_emitter, side=side,
        side_streams=side_streams, gm_row_pitch=gm_row_pitch,
        gm_layout=gm_layout, auto_mutex=keep_auto_mutex, grid_only_cube=grid_only_cube,
        mask_spill=mask_spill, reg_spill=reg_spill,
        nz_stage_bytes=nz_stage_bytes,
        relocated=relocated, chunked_publish=chunked_publish,
        merge_siblings=merge_siblings,
        mutex_depth=mutex_depth,
        hoist_invariant_scalars=hoist_invariant_scalars,
        mutex_aliases=mutex_aliases,
        relocate_events=free_crosscore_events(kern.instructions))
    src = HEADER + ("\n" + vf_src + "\n" if vf_src.strip() else "") + "\n\n" + kern_src
    return src, gaps, gm_names, var_names, ub_bytes
