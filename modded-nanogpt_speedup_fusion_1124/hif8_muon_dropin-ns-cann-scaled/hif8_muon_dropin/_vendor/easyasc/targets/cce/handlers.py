"""Handler dialect for the CCE target (plan D2).

The AscendC handler table is the base; this module builds the per-translation
table the CCE emitter passes to ``translate`` via ``handlers_factory``:

  * REUSED ops emit text that is already CCE-valid because tensorutils_cce.h
    provides same-name/same-shape counterparts (GlobalTensor, GM2UBPAD,
    CeilDiv, event ``.set()``/``.wait()`` calls, ...) -- the AscendC handler
    runs untouched.
  * OVERRIDDEN ops need different text: local-tensor creation bakes in a
    static address (D4) and the compile-time TPosition (batch 5), event
    creation bakes in static flag ids (D3), and the three declaration ops
    whose AscendC text names an explicit LocalTensor<T>/Tensor<T> type switch
    to ``auto`` (the position now lives in the type, so the spelled-out
    default-position form would no longer bind).
  * Everything else raises ``CceUnsupportedOp`` loudly, batch by batch the set
    shrinks. Silently dropping an instruction is forbidden (fidelity red line).

The factory receives the instruction list of the side being translated, so the
static event-id plan and the address allocator are scoped per cube/vec stream,
exactly like the run-time TPipe and AllocEventID state they replace.

Address modes (plan D4): a position whose tensors all have compile-time-int
shapes keeps the batch-1 static hex addresses.  A position that sees a
Var-sized dim, or a creation inside a loop (TPipe's run-time bump advances per
iteration there -- a baked address would not), degrades to a run-time cursor:
``uint64_t _cce_cur_<POS> = 0;`` before its first allocation, then the same
bump AscendC's TPipe performs, spelled out.  Static-mode overflow is checked
at emission; cursor-mode overflow cannot be (board A/B is the backstop).
"""

from __future__ import annotations

import re
from typing import Dict, List

from ...lowering.events import EVENT_DEPTH, allocate_events
from ...utils.positions import Position
from ...utils.Tensor import Tensor
from ..ascendc.asc_handlers import build_handlers
from ..ascendc.asc_handlers.common import Handler
from ..ascendc.asc_utils import dtype_to_cpp, value_to_cpp
from .addralloc import CceAddressAllocator

_INT_LITERAL_RE = re.compile(r"^\s*\(?\s*(\d+)\s*\)?\s*$")

# `LocalTensor<half> x = ...` / `Tensor<float> x = ...` declarations from
# reused handler text: the left-hand type spells the default (UB) position, so
# under position-typed tensors it must become `auto` (get_buf on an L0A DBuff
# returns Tensor<half, TPosition::A2>).  GlobalTensor declarations stay.
_LOCAL_DECL_RE = re.compile(r"^(?:LocalTensor|Tensor)<[^>]*>\s+")


class CceUnsupportedOp(NotImplementedError):
    """An instruction the CCE target does not emit yet (or by design)."""


# Ops whose AscendC emission is already valid CCE given tensorutils_cce.h.
# Grows batch by batch; keep sorted within groups.
REUSED_OPS = (
    # scalars, control flow, plain C
    "create_var", "create_varlist",
    "var_add", "var_sub", "var_mul", "var_div", "var_mod", "var_assign",
    "var_and", "var_or", "var_xor", "var_shl", "var_shr", "var_inv",
    "scalar_sqrt", "scalar_abs",
    "CeilDiv", "Min", "Max",
    "Align8", "Align16", "Align32", "Align64", "Align128", "Align256",
    "GetCubeNum", "GetCubeIdx", "GetVecNum", "GetVecIdx", "GetSubBlockIdx",
    "start_loop", "end_loop", "break_loop", "continue_loop",
    "start_if", "start_elif", "start_else", "end_if",
    # GM tensors: GlobalTensor<T> is a same-name thin class in the cce header
    "create_gm_tensor", "slice_gm_tensor", "reshape_gm_tensor",
    "split_workspace",
    # scalar load/store goes through same-name GetValue/SetValue methods
    "GetValueFrom", "SetValueTo",
    # explicit sync already in bare-intrinsic spelling; event method calls are
    # backend-neutral (`ev.set();`), only the declarations differ
    "barrier", "setflag", "waitflag",
    "event_set", "event_wait", "event_setall", "event_release",
    # cross-core macros (same-name shims, C310 double-set/double-wait semantics)
    "cube_ready", "vec_ready", "wait_cube", "wait_vec",
    "allcube_ready", "allvec_ready", "intracore_allvec_ready",
    "allcube_wait", "allvec_wait", "intracore_allvec_wait",
    # datamoves with same-name shims (batches 1-2)
    "gm_to_ub_pad", "ub_to_gm_pad",
    "ub_to_ub", "ub_to_l1", "ub_to_l1_nd2nz", "ub_to_l1_nz",
    "gm_to_l1", "gm_to_l1_pad", "gm_to_l1_nd2nz", "gm_to_l1_dn2nz",
    "gm_to_l1_mx_scale_nd2nz",
    "transdata5hd",
    "gm_to_ub_nd_dma",
    # atomic store configuration (batch 3)
    "atomic_add", "atomic_max", "atomic_min", "set_atomic_type", "atomic_end",
    # misc SPR / cache maintenance (batch 9 closing sweep): SetHF32Mode and
    # DataCacheCleanAndInvalid are same-name cce shims; the sim_* pair emits
    # nothing in either dialect (simulator-only ops).
    "set_hf32", "clean_dcache", "sim_print", "sim_dump_tensor",
    # vector-mask SPR (batch 3)
    "set_mask", "reset_mask", "set_mask_count", "set_mask_normal",
    "set_mask_counter", "set_mask_by_count",
    # sort family (batch 3; topk_radix stays a gap -- TopK<> high-level lib, R12)
    "sort32", "mergesort4", "mergesort_2seq",
    # cube family (batch 5): the a5 dispatch inside these handlers only ever
    # names shims tensorutils_cce.h implements (L0NZ2NZ/L0NZ2ZN, the MX pair,
    # L12L0A_IMG2COL, L1_TO_BT, MMAD*, L0C2*, InitConstValue)
    "l1_to_l0", "l1_to_l0_img2col", "l1_to_l0_mx", "l1_to_bt",
    "mmad", "mmad_mx",
    "l0c_to_gm_nz2nd", "l0c_to_gm_nz2nz", "l0c_to_gm_nz2dn",
    "l0c_to_l1", "l0c_to_ub",
    "set_constant_to_l1",
    # micro (@vf) family (batch 6): the emitted text is MicroAPI::* calls plus
    # the bare-pointer micro invocation, and the CCE dialect provides MicroAPI
    # by including CANN's reg_compute interface headers (pure __simd_callee__
    # intrinsic wrappers, no framework runtime) in micro-kernel units.
    "call_micro", "micro_slice_tensor", "micro_ub_cursor", "start_micro_loop",
    # SIMT (@simt) family (batch 8): the emitted text is the Simt::VF_CALL
    # bare-pointer launch, and the CCE dialect provides the Simt:: surface
    # as a bare shim on the compiler's SIMT layer (tensorutils_cce.h,
    # __CCE_SIMT_KERNEL__ region).
    "call_simt",
    "create_reg", "create_maskreg", "create_reglist", "create_unalignreg",
    "micro_print_reg", "micro_ub2reg", "micro_reg2ub", "micro_reg_reinterpret",
    "micro_ub2regcont", "micro_ub2reginterleave", "micro_reg2ubcont",
    "micro_reg2ubinterleave",
    "micro_ub2reg_unalign_pre", "micro_ub2reg_unalign",
    "micro_reg2ub_unalign", "micro_reg2ub_unalign_post",
    "micro_vexp", "micro_vabs", "micro_vrelu", "micro_vsqrt", "micro_vln",
    "micro_vlog", "micro_vlog2", "micro_vlog10", "micro_vneg", "micro_vnot",
    "micro_vcopy",
    "micro_vmax", "micro_vmin", "micro_vadd", "micro_vsub", "micro_vmul",
    "micro_vdiv", "micro_vand", "micro_vor", "micro_vxor", "micro_vprelu",
    "micro_vmaxs", "micro_vmins", "micro_vadds", "micro_vmuls", "micro_vlrelu",
    "micro_shiftls", "micro_shiftrs", "micro_shiftl", "micro_shiftr",
    "micro_vaxpy",
    "micro_vcadd", "micro_vcmax", "micro_vcmin", "micro_vcgadd", "micro_vcgmax",
    "micro_vcgmin", "micro_vcpadd",
    "micro_vdup", "micro_dinterleave", "micro_interleave", "micro_pack",
    "micro_histograms", "micro_cast", "micro_abssub", "micro_expsub",
    "micro_muldstadd", "micro_muladddst", "micro_mulscast", "micro_arange",
    "micro_datacopygather", "micro_gatherb", "micro_ub_to_mask",
    "micro_mask_to_ub", "micro_datacopyscatter", "micro_gather",
    "micro_gathermask", "micro_squeeze", "micro_unsqueeze", "micro_clear_spr",
    "micro_compare", "micro_compares", "micro_select",
    "micro_maskmov", "micro_maskand", "micro_maskor", "micro_maskxor",
    "micro_masknot", "micro_maskinterl", "micro_maskdeinterl", "micro_masksel",
    "micro_movemaskspr", "micro_updatemask", "micro_maskpack",
    "micro_maskunpack", "micro_vf_barrier",
    # neutral / pass-through
    "inline", "reset_cache", "start_auto_sync", "end_auto_sync",
)

# Ops whose reused text opens with an explicit LocalTensor<T>/Tensor<T>
# declaration that must become `auto` under position-typed tensors.
_AUTO_DECL_OPS = ("get_buf", "slice_tensor", "reinterpret")

# Keyed by PositionType.name (position objects are not hashable).
_POSITION_SPACE = {
    "UB": "__ubuf__",
    "L1": "__cbuf__",
    "L0A": "__ca__",
    "L0B": "__cb__",
    "L0C": "__cc__",
}

# TPosition template argument per position; UB stays implicit so batch-1
# spellings (`Tensor<float> x(...)`) do not change.
_POSITION_TPOS = {
    "UB": "",
    "L1": ", TPosition::A1",
    "L0A": ", TPosition::A2",
    "L0B": ", TPosition::B2",
    "L0C": ", TPosition::CO1",
    "BT": ", TPosition::C2",
}

_CREATE_OPS = ("create_tensor", "create_dbuf", "create_tbuf", "create_qbuf")


def _static_numel_or_none(shape, expr_map):
    """The tensor's element count iff every dim folds to an int literal."""
    total = 1
    for dim in shape:
        expr = value_to_cpp(dim, expr_map)
        match = _INT_LITERAL_RE.match(expr)
        if match is None:
            return None
        total *= int(match.group(1))
    return total


def _numel_cpp(shape, expr_map) -> str:
    return " * ".join(f"({value_to_cpp(dim, expr_map)})" for dim in shape)


def _bytes_cpp(numel_expr: str, dtype) -> str:
    size = float(getattr(dtype, "size", 0))
    if size >= 1.0:
        return f"({numel_expr}) * {int(size)}"
    # sub-byte dtypes (int4 / fp4x2) pack two elements per byte
    return f"(({numel_expr}) + 1) / 2"


def _shape_is_python_static(shape) -> bool:
    return isinstance(shape, (list, tuple)) and all(isinstance(d, int) for d in shape)


def _scan_dynamic_positions(instructions) -> set:
    """Positions that must use a run-time cursor instead of baked addresses.

    Two triggers: a shape that is not a plain python-int list (Var-sized dims),
    or any creation inside a loop body -- TPipe's run-time bump advances every
    iteration there, so baking one address would change semantics.
    """
    dynamic = set()
    loop_depth = 0
    for inst in instructions:
        op = getattr(inst, "opname", None)
        if op == "start_loop":
            loop_depth += 1
        elif op == "end_loop":
            loop_depth = max(0, loop_depth - 1)
        elif op in _CREATE_OPS:
            val = inst.kwargs.get("val", None)
            shape = inst.kwargs.get("shape", None)
            if shape is None:
                shape = getattr(val, "shape", None)
            pos = getattr(getattr(val, "position", None), "name", None)
            if pos is None:
                continue
            if loop_depth > 0 or not _shape_is_python_static(shape):
                dynamic.add(pos)
    return dynamic


class _CursorState:
    """Per-stream run-time cursor bookkeeping for dynamic positions."""

    def __init__(self, dynamic_positions: set):
        self.dynamic = dynamic_positions
        self.declared: set = set()

    def is_dynamic(self, pos_name: str) -> bool:
        return pos_name in self.dynamic

    def cursor(self, pos_name: str, helper) -> str:
        name = f"_cce_cur_{pos_name.lower()}"
        if pos_name not in self.declared:
            helper(f"uint64_t {name} = 0;")
            self.declared.add(pos_name)
        return name


def _tensor_decl(val, pos_name: str, addr_text: str) -> str:
    dtype = dtype_to_cpp(val.dtype)
    tpos = _POSITION_TPOS[pos_name]
    if pos_name == "BT":
        ctor = f"(uint64_t)({addr_text})"
    else:
        space = _POSITION_SPACE[pos_name]
        ctor = f"({space} {dtype}*){addr_text}"
    return f"Tensor<{dtype}{tpos}> {val.name}({ctor});"


def _resolve_shape(inst, val, opname: str):
    shape = inst.kwargs.get("shape", None)
    if shape is None:
        shape = getattr(val, "shape", None)
    if not isinstance(shape, (list, tuple)):
        raise TypeError(f"{opname} requires shape list/tuple, got: {type(shape)}")
    return shape


def _check_position(val, opname: str) -> str:
    pos_name = getattr(val.position, "name", str(val.position))
    if pos_name not in _POSITION_TPOS:
        raise CceUnsupportedOp(
            f"cce target: {opname} {val.name!r} at unsupported position {val.position}")
    return pos_name


def _dtype_bytes(val, opname: str) -> float:
    dtype_size = getattr(val.dtype, "size", None)
    if not isinstance(dtype_size, (int, float)):
        raise TypeError(f"{opname}: dtype {val.dtype} has no byte size")
    return float(dtype_size)


def _make_handle_create_tensor(alloc: CceAddressAllocator, cursors: _CursorState) -> Handler:
    def handle(inst, helper, expr_map) -> None:
        val = inst.kwargs.get("val", None)
        if not isinstance(val, Tensor):
            raise TypeError(f"create_tensor requires Tensor type, current type: {type(val)}")
        shape = _resolve_shape(inst, val, "create_tensor")
        pos_name = _check_position(val, "create_tensor")
        dtype_size = _dtype_bytes(val, "create_tensor")
        if cursors.is_dynamic(pos_name):
            cur = cursors.cursor(pos_name, helper)
            helper(_tensor_decl(val, pos_name, cur))
            bytes_expr = _bytes_cpp(_numel_cpp(shape, expr_map), val.dtype)
            align = alloc.alignment(val.position)
            helper(f"{cur} += (({bytes_expr}) + {align - 1}) / {align} * {align};")
            return
        numel = _static_numel_or_none(shape, expr_map)
        if numel is None:
            raise CceUnsupportedOp(
                f"cce target: tensor {val.name!r} has a runtime-sized dim but its "
                f"position {pos_name} was pre-scanned as static (emitter bug)")
        nbytes = int(numel * dtype_size)
        addr = alloc.allocate(val.position, nbytes, val.name)
        helper(_tensor_decl(val, pos_name, f"0x{addr:X}"))

    return handle


_BUF_LANES = {"DBuff": 2, "TBuff": 3, "QBuff": 4}


def _make_handle_create_buf(kind: str, alloc: CceAddressAllocator,
                            cursors: _CursorState) -> Handler:
    lanes = _BUF_LANES[kind]

    def handle(inst, helper, expr_map) -> None:
        val = inst.kwargs.get("val", None)
        if val is None or type(val).__name__ != kind:
            raise TypeError(f"create_{kind.lower()} requires {kind}, got: {type(val)}")
        shape = _resolve_shape(inst, val, f"create_{kind.lower()}")
        pos_name = _check_position(val, f"create_{kind.lower()}")
        dtype_size = _dtype_bytes(val, f"create_{kind.lower()}")
        dtype = dtype_to_cpp(val.dtype)
        tpos = _POSITION_TPOS[pos_name]

        def ctor(addr_text: str) -> str:
            if pos_name == "BT":
                return f"(uint64_t)({addr_text})"
            return f"({_POSITION_SPACE[pos_name]} {dtype}*){addr_text}"

        if cursors.is_dynamic(pos_name):
            cur = cursors.cursor(pos_name, helper)
            bytes_expr = _bytes_cpp(_numel_cpp(shape, expr_map), val.dtype)
            align = alloc.alignment(val.position)
            lane_exprs = []
            for i in range(lanes):
                lane_var = f"_cce_{val.name}_lane{i}"
                helper(f"uint64_t {lane_var} = {cur};")
                helper(f"{cur} += (({bytes_expr}) + {align - 1}) / {align} * {align};")
                lane_exprs.append(ctor(lane_var))
            helper(f"{kind}<{dtype}{tpos}> {val.name}({', '.join(lane_exprs)});")
            return
        numel = _static_numel_or_none(shape, expr_map)
        if numel is None:
            raise CceUnsupportedOp(
                f"cce target: buffer {val.name!r} has a runtime-sized dim but its "
                f"position {pos_name} was pre-scanned as static (emitter bug)")
        nbytes = int(numel * dtype_size)
        # N independent InitBuffer calls in the AscendC original -> N separate
        # (individually aligned) allocations here.
        addrs = [alloc.allocate(val.position, nbytes, f"{val.name}[{i}]") for i in range(lanes)]
        args = ", ".join(ctor(f"0x{a:X}") for a in addrs)
        helper(f"{kind}<{dtype}{tpos}> {val.name}({args});")

    return handle


def _make_event_creator(kind: str, plan) -> Handler:
    depth = EVENT_DEPTH[kind]

    def handle(inst, helper, expr_map) -> None:
        val = inst.kwargs.get("val", None)
        if val is None or type(val).__name__ != kind:
            raise TypeError(f"create_{kind.lower()} requires {kind}, got: {type(val)}")
        preset = bool(getattr(val, "preset", False))
        ids = plan.ids.get(val.name)
        if ids is None:
            # Never set/waited in this stream. Without preset the object is
            # completely inert, so any legal id will do; with preset the
            # constructor would arm real flags -- refuse instead of guessing.
            if preset:
                raise CceUnsupportedOp(
                    f"cce target: preset event {val.name!r} is created but never "
                    "used; refusing to assign it a flag id blindly")
            ids = tuple([0] * depth)
        id_args = ", ".join(str(i) for i in ids)
        preset_cpp = "true" if preset else "false"
        helper(
            f"{kind}<PIPE_{val.src_pipe}, PIPE_{val.dst_pipe}, {id_args}, {preset_cpp}> {val.name};")

    return handle


def _make_auto_decl(base_handler: Handler) -> Handler:
    """Rewrite the first LocalTensor<T>/Tensor<T> declarator to `auto`."""

    def handle(inst, helper, expr_map) -> None:
        lines: List[str] = []
        base_handler(inst, lines.append, expr_map)
        for line in lines:
            helper(_LOCAL_DECL_RE.sub("auto ", line, count=1))

    return handle


def _make_unsupported(opname: str) -> Handler:
    def handle(inst, helper, expr_map) -> None:
        raise CceUnsupportedOp(
            f"cce target does not support instruction {opname!r} yet "
            "(see agent/references/cce-target/plan.md)")

    return handle


def cce_handlers_factory(instructions: List) -> Dict[str, Handler]:
    """Build the handler table for one (cube or vec) instruction stream."""
    from ..base import get as get_target

    limits = get_target("cce").resources()
    alloc = CceAddressAllocator(limits)
    cursors = _CursorState(_scan_dynamic_positions(instructions))
    plan = allocate_events(instructions)

    base = build_handlers()
    handlers: Dict[str, Handler] = {}
    for opname, handler in base.items():
        if opname in REUSED_OPS:
            handlers[opname] = handler
        elif opname in _AUTO_DECL_OPS:
            handlers[opname] = _make_auto_decl(handler)
        else:
            handlers[opname] = _make_unsupported(opname)

    handlers["create_tensor"] = _make_handle_create_tensor(alloc, cursors)
    handlers["create_dbuf"] = _make_handle_create_buf("DBuff", alloc, cursors)
    handlers["create_tbuf"] = _make_handle_create_buf("TBuff", alloc, cursors)
    handlers["create_qbuf"] = _make_handle_create_buf("QBuff", alloc, cursors)
    handlers["create_sevent"] = _make_event_creator("SEvent", plan)
    handlers["create_devent"] = _make_event_creator("DEvent", plan)
    handlers["create_tevent"] = _make_event_creator("TEvent", plan)
    handlers["create_qevent"] = _make_event_creator("QEvent", plan)
    return handlers
