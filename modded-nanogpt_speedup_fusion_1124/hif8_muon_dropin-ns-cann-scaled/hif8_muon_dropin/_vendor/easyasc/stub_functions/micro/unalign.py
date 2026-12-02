"""Unaligned contiguous UB <-> register moves (``LoadUnAlign`` / ``StoreUnAlign``).

The aligned family (``ub_to_reg_normal`` and friends) requires every UB address
to sit on a 32-byte boundary. This family lifts that: it reads or writes a
contiguous run starting at ANY byte offset, by keeping the 32-byte remainder in
a dedicated shift register (``UnalignReg``) between calls.

Two consequences follow from the hardware and both are enforced here rather than
left to a board build:

* a store chain publishes only up to the last 32-byte boundary it crossed; the
  bytes past it stay in the register until ``reg_to_ub_unalign_post`` flushes
  them. Dropping the flush silently loses the tail.
* on dav_c310 every instruction in the family is post-update only. The API
  carries a ``PostMode`` because ``PostLiteral`` is a device-wide concept, but
  ``PostMode.NORMAL`` is rejected at trace time -- see ``_require_post_update``.
"""

from typing import Optional, Union

from ... import globvars
from ...utils.instruction import Instruction
from ...utils.naming import assert_codegen_safe_identifier
from ...utils.positions import Position
from ...utils.postmode import PostMode, PostModeType
from ...utils.reg import Reg, UnalignReg
from ...utils.Tensor import Tensor
from ...utils.var import Var
from .microutils import dtype_size, require_micro

# One vector register is 256 bytes on dav_c310, and that is the post-update stride
# ceiling this family enforces. It is what CANN's own b64 path clamps to
# (`one_repeat_num = VECTOR_REG_WIDTH / sizeof(T)`, remainder split into a second
# issue), and it is comfortably inside what the hardware tolerates.
#
# Board-measured on a 950PR, int32 chains with one cursor each: strides of 65, 66
# and 72 elements (260/264/288 bytes) still walk correctly, while 80, 100 and 128
# (320/400/512 bytes) advance by `stride % 64` elements instead and return
# scrambled lanes -- i.e. the address increment wraps once the step leaves the
# 288-byte window one issue can see (a 256-byte register plus the 32-byte block
# the shift register holds). The 256-byte limit sits below that cliff and matches
# CANN, so the grey band between them is refused rather than relied on.
VL_BYTES = 256


def _require_ub_tensor(value, label: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{label} must be Tensor type, current type: {type(value)}")
    if value.position is not Position.UB:
        raise ValueError(f"{label} must be at UB position, current position: {value.position}")
    return value


def _require_reg(value, label: str) -> Reg:
    if not isinstance(value, Reg):
        raise TypeError(f"{label} must be Reg type, current type: {type(value)}")
    if value.reg_num != 1:
        raise ValueError(
            f"{label} must be a single register (reg_num=1), got: {value.reg_num}. "
            "The unaligned family has no two-register form on this device; move the "
            "halves separately."
        )
    return value


def _require_unalign_reg(value, label: str, role: str) -> UnalignReg:
    if not isinstance(value, UnalignReg):
        raise TypeError(f"{label} must be UnalignReg type, current type: {type(value)}")
    if value.role != role:
        raise ValueError(
            f"{label} was created for the {value.role!r} side but is used on the "
            f"{role!r} side; use unalign_reg_for_{role}() for this chain"
        )
    return value


def _require_dtype(opname: str, dtype) -> None:
    size = dtype_size(dtype)
    if size not in (1, 2, 4, 8):
        raise ValueError(
            f"{opname} only supports b8/b16/b32/b64 element widths, got {dtype} "
            f"({size} bytes)"
        )


def _require_post_update(opname: str, post_mode: PostModeType) -> None:
    """Reject ``PostMode.NORMAL``: dav_c310 does not implement it for this family.

    The API doc lists a POST_MODE_NORMAL column for ``StoreUnAlign``/
    ``StoreUnAlignPost``, but the compiler's intrinsic macros assert otherwise --
    ``__VF_VSTUS`` and ``__VF_VSTAS_POST`` both fail with "The last argument can
    only be 'POST_UPDATE'", and ``LoadUnAlign`` carries the same assert one layer
    up in AscendC. Verified on a 950PR: a NORM store does not build at all. Refuse
    it while tracing so the DSL and simulator match the device instead of letting
    the failure surface only at board build time (same policy as
    ``reject_64bit_dtype``).
    """
    if not isinstance(post_mode, PostModeType):
        raise TypeError(f"{opname} post_mode must be PostModeType, got: {type(post_mode)}")
    if post_mode != PostMode.UPDATE:
        raise ValueError(
            f"{opname} only supports PostMode.UPDATE on this device; "
            f"got {post_mode}. The hardware intrinsic asserts "
            '"The last argument can only be POST_UPDATE".'
        )


def _require_stride(opname: str, stride: Union[int, Var], dtype) -> None:
    limit = VL_BYTES // dtype_size(dtype)
    if isinstance(stride, Var):
        return
    if isinstance(stride, bool) or not isinstance(stride, int):
        raise TypeError(f"{opname} stride must be int or Var, got: {type(stride)}")
    if stride < 0:
        raise ValueError(f"{opname} stride must not be negative, got: {stride}")
    if stride > limit:
        raise ValueError(
            f"{opname} stride must not exceed one vector register "
            f"({limit} elements for {dtype}), got: {stride}. Past that the address "
            f"increment wraps and the chain silently reads the wrong lanes "
            f"(board-measured: it advances by stride % {limit} instead); "
            "issue several calls instead."
        )


def _require_cursor(value: Tensor, label: str, opname: str) -> Tensor:
    if not getattr(value, "_is_ub_cursor", False):
        raise ValueError(
            f"{opname} advances {label} in place, so {label} must be a cursor built "
            f"with ub_cursor(...); got the plain view {value.name!r}. A plain view is "
            "folded into an address expression by codegen and has nowhere to keep the "
            "advanced position."
        )
    return value


def ub_cursor(view: Tensor, name: str = "") -> Tensor:
    """Materialise ``view`` as a named, mutable UB pointer.

    A sliced view such as ``tile[0, 3:]`` is normally folded into the address
    expression of whatever consumes it, which leaves no storage for a post-update
    to write back into. ``ub_cursor`` pins it to its own ``__ubuf__ T*`` variable
    so the unaligned family can advance it, and gives it a stable name the PyPTO
    Pro bridge can render identically at every use (which is what makes that
    backend fold the chain onto one pointer too).

    The cursor is a Tensor: it keeps the dtype, position, shape and buffer
    identity of ``view``, so footprint checks and ``auto_sync`` keys are unchanged.
    """
    micro = require_micro()
    _require_ub_tensor(view, "ub_cursor view")
    if not isinstance(name, str):
        raise TypeError(f"name must be str, got: {type(name)}")
    assert_codegen_safe_identifier(name, "ub_cursor")
    idx = globvars.tmp_idx
    globvars.tmp_idx += 1
    if name == "":
        name = f"_cursor_{idx}"

    out = object.__new__(Tensor)
    out.__dict__ = dict(view.__dict__)
    out.name = name
    out.idx = idx
    out._is_ub_cursor = True
    micro._register_reg_name(name, "ub_cursor")
    micro.instructions.append(Instruction("micro_ub_cursor", src=view, out=out))
    return out


def unalign_reg_for_load(name: str = "") -> UnalignReg:
    """Allocate the shift register that carries one unaligned LOAD chain."""
    require_micro()
    return UnalignReg("load", name)


def unalign_reg_for_store(name: str = "") -> UnalignReg:
    """Allocate the shift register that carries one unaligned STORE chain."""
    require_micro()
    return UnalignReg("store", name)


def ub_to_reg_unalign_pre(ureg: UnalignReg, src: Tensor) -> None:
    """``LoadUnAlignPre``: prime ``ureg`` from the aligned block holding ``src``.

    One prime covers a whole strided chain -- board-verified for strides up to a
    full register. Re-issue it whenever the chain restarts at an address the
    previous chain did not walk to.
    """
    micro = require_micro()
    _require_unalign_reg(ureg, "ub_to_reg_unalign_pre ureg", "load")
    _require_ub_tensor(src, "ub_to_reg_unalign_pre src")
    _require_dtype("ub_to_reg_unalign_pre", src.dtype)
    micro.instructions.append(Instruction("micro_ub2reg_unalign_pre", ureg=ureg, src=src))


def ub_to_reg_unalign(
    dst: Reg,
    ureg: UnalignReg,
    src: Tensor,
    stride: Optional[Union[int, Var]] = None,
    post_mode: Optional[PostModeType] = None,
) -> None:
    """``LoadUnAlign``: read one register's worth of elements starting at ``src``.

    ``stride is None`` selects the form that leaves ``src`` alone (the AscendC
    overload without a ``postMode`` template argument -- passing ``post_mode``
    there is an error because there is no such parameter to set). Giving a
    ``stride`` selects the post-update form: it moves the same register-width run
    and then advances ``src`` by ``stride`` elements, so ``src`` must be a cursor.
    """
    micro = require_micro()
    _require_reg(dst, "ub_to_reg_unalign dst")
    _require_unalign_reg(ureg, "ub_to_reg_unalign ureg", "load")
    _require_ub_tensor(src, "ub_to_reg_unalign src")
    if dst.dtype != src.dtype:
        raise ValueError("dst/src data types must match")
    _require_dtype("ub_to_reg_unalign", dst.dtype)

    if stride is None:
        if post_mode is not None:
            raise ValueError(
                "ub_to_reg_unalign without a stride maps to the LoadUnAlign overload "
                "that has no postMode template argument; drop post_mode, or pass a "
                "stride to select the post-update form"
            )
        micro.instructions.append(
            Instruction("micro_ub2reg_unalign", dst=dst, ureg=ureg, src=src)
        )
        return

    if post_mode is None:
        post_mode = PostMode.UPDATE
    _require_post_update("ub_to_reg_unalign", post_mode)
    _require_stride("ub_to_reg_unalign", stride, dst.dtype)
    _require_cursor(src, "src", "ub_to_reg_unalign")
    micro.instructions.append(
        Instruction(
            "micro_ub2reg_unalign", dst=dst, ureg=ureg, src=src,
            stride=stride, post_mode=post_mode,
        )
    )


def reg_to_ub_unalign(
    dst: Tensor,
    src: Reg,
    ureg: UnalignReg,
    count: Union[int, Var],
    post_mode: PostModeType = PostMode.UPDATE,
) -> None:
    """``StoreUnAlign``: write ``count`` elements of ``src`` starting at ``dst``.

    Only the bytes up to the last 32-byte boundary reach UB; the remainder waits
    in ``ureg`` for the next call in the chain, or for
    ``reg_to_ub_unalign_post``. ``dst`` advances by ``count`` elements, so it must
    be a cursor.
    """
    micro = require_micro()
    _require_ub_tensor(dst, "reg_to_ub_unalign dst")
    _require_reg(src, "reg_to_ub_unalign src")
    _require_unalign_reg(ureg, "reg_to_ub_unalign ureg", "store")
    if dst.dtype != src.dtype:
        raise ValueError("dst/src data types must match")
    _require_dtype("reg_to_ub_unalign", src.dtype)
    _require_post_update("reg_to_ub_unalign", post_mode)
    _require_stride("reg_to_ub_unalign", count, src.dtype)
    _require_cursor(dst, "dst", "reg_to_ub_unalign")
    micro.instructions.append(
        Instruction(
            "micro_reg2ub_unalign", dst=dst, src=src, ureg=ureg,
            count=count, post_mode=post_mode,
        )
    )


def reg_to_ub_unalign_post(
    dst: Tensor,
    ureg: UnalignReg,
    stride: Union[int, Var] = 0,
    post_mode: PostModeType = PostMode.UPDATE,
) -> None:
    """``StoreUnAlignPost``: flush the bytes still held in ``ureg``.

    Every ``reg_to_ub_unalign`` chain ends here. Without it the trailing bytes --
    everything past the last 32-byte boundary the chain crossed -- are never
    written, which on a board is a silently truncated output.
    """
    micro = require_micro()
    _require_ub_tensor(dst, "reg_to_ub_unalign_post dst")
    _require_unalign_reg(ureg, "reg_to_ub_unalign_post ureg", "store")
    _require_dtype("reg_to_ub_unalign_post", dst.dtype)
    _require_post_update("reg_to_ub_unalign_post", post_mode)
    _require_stride("reg_to_ub_unalign_post", stride, dst.dtype)
    _require_cursor(dst, "dst", "reg_to_ub_unalign_post")
    micro.instructions.append(
        Instruction(
            "micro_reg2ub_unalign_post", dst=dst, ureg=ureg,
            stride=stride, post_mode=post_mode,
        )
    )


def ub_to_reg_unalign_once(dst: Reg, src: Tensor, ureg: Optional[UnalignReg] = None) -> None:
    """One unaligned read, with no chain state left behind (AscendC ``Load``).

    Prime plus a single non-advancing ``LoadUnAlign``. Prefer this whenever the
    kernel reads one run rather than walking one: it cannot be mispaired.
    """
    require_micro()
    if ureg is None:
        ureg = unalign_reg_for_load()
    ub_to_reg_unalign_pre(ureg, src)
    ub_to_reg_unalign(dst, ureg, src)


def reg_to_ub_unalign_once(
    dst: Tensor,
    src: Reg,
    count: Union[int, Var],
    ureg: Optional[UnalignReg] = None,
) -> None:
    """One unaligned write of ``count`` elements, flushed (AscendC ``Store``).

    Store plus the mandatory post, so the tail cannot be forgotten. ``dst`` is
    advanced by ``count`` and must be a cursor, exactly as in the chained form.
    """
    require_micro()
    if ureg is None:
        ureg = unalign_reg_for_store()
    reg_to_ub_unalign(dst, src, ureg, count)
    reg_to_ub_unalign_post(dst, ureg, 0)
