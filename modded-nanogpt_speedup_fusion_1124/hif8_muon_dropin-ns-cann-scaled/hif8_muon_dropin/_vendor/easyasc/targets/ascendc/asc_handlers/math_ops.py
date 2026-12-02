from .common import Var, dtype_to_cpp, format_binop, value_to_cpp
from ....utils.datatype import DataTypeValue, Datatype, is_integer_dtype


def handle_get_cube_num(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"GetCubeNum requires Var type, current type: {type(out)}")
    helper(f"{out.name} = GetBlockNum();")


def handle_get_cube_idx(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"GetCubeIdx requires Var type, current type: {type(out)}")
    helper(f"{out.name} = get_block_idx();")


def handle_get_vec_num(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"GetVecNum requires Var type, current type: {type(out)}")
    if getattr(helper, "kernel_mode", "mix") == "vec":
        helper(f"{out.name} = GetBlockNum();")
    else:
        helper(f"{out.name} = GetBlockNum() * 2;")


def handle_get_vec_idx(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"GetVecIdx requires Var type, current type: {type(out)}")
    # GetBlockIdx() already carries the sub-block on the vector side, so this
    # must stay unconditional; see the GetVecIdx note in
    # asc_utils.assignment_expr before adding a kernel_mode branch here.
    helper(f"{out.name} = GetBlockIdx();")


def handle_get_sub_block_idx(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"GetSubBlockIdx requires Var type, current type: {type(out)}")
    helper(f"{out.name} = get_subblockid();")


def handle_ceil_div(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"CeilDiv requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    helper(f"{out.name} = CeilDiv({a}, {b});")


def handle_min(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"Min requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    helper(f"{out.name} = Min({a}, {b});")


def handle_max(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"Max requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    helper(f"{out.name} = Max({a}, {b});")


def _handle_align(inst, helper, expr_map, func_name: str, label: str) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"{label}requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    helper(f"{out.name} = {func_name}({a});")


def handle_align16(inst, helper, expr_map) -> None:
    _handle_align(inst, helper, expr_map, "Align16B", "Align16")


def handle_align8(inst, helper, expr_map) -> None:
    _handle_align(inst, helper, expr_map, "Align8B", "Align8")


def handle_align32(inst, helper, expr_map) -> None:
    _handle_align(inst, helper, expr_map, "Align32B", "Align32")


def handle_align64(inst, helper, expr_map) -> None:
    _handle_align(inst, helper, expr_map, "Align64B", "Align64")


def handle_align128(inst, helper, expr_map) -> None:
    _handle_align(inst, helper, expr_map, "Align128B", "Align128")


def handle_align256(inst, helper, expr_map) -> None:
    _handle_align(inst, helper, expr_map, "Align256B", "Align256")


def handle_scalar_sqrt(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"scalar_sqrt requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    helper(f"{out.name} = sqrt({a});")


def handle_scalar_abs(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"scalar_abs requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    helper(f"{out.name} = abs({a});")


def _rhs_with_float_cast_for_float_left(inst, b_expr: str) -> str:
    # Float-result op (LHS is a float Var): make an integer-Var RHS's widening to
    # float explicit. A float-literal RHS already carries an `f` suffix, a
    # float-Var RHS is already float, and an int *literal* promotes cleanly on its
    # own (`vf + 2`), so only an int Var needs the documenting cast.
    left = inst.kwargs.get("a", None)
    right = inst.kwargs.get("b", None)
    left_is_float = isinstance(left, Var) and left.dtype is Datatype.float
    right_is_int_var = isinstance(right, Var) and right.dtype is Datatype.int
    if left_is_float and right_is_int_var:
        return f"(float) {b_expr}"
    return b_expr


def _rhs_with_float_cast_for_float_division(inst, b_expr: str) -> str:
    out = inst.kwargs.get("out", None)
    right = inst.kwargs.get("b", None)
    float_result = isinstance(out, Var) and out.dtype is Datatype.float
    right_is_int_var = isinstance(right, Var) and is_integer_dtype(right.dtype)
    if float_result and right_is_int_var:
        return f"(float) {b_expr}"
    return b_expr


def handle_mul(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"var_mul requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    b = _rhs_with_float_cast_for_float_left(inst, b)
    helper(f"{out.name} = {format_binop('*', a, b)};")


def handle_div(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"var_div requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    b = _rhs_with_float_cast_for_float_division(inst, b)
    helper(f"{out.name} = {format_binop('/', a, b)};")


def handle_add(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"var_add requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    b = _rhs_with_float_cast_for_float_left(inst, b)
    helper(f"{out.name} = {format_binop('+', a, b)};")


def handle_sub(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"var_sub requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    b = _rhs_with_float_cast_for_float_left(inst, b)
    helper(f"{out.name} = {format_binop('-', a, b)};")


def handle_mod(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"var_mod requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    helper(f"{out.name} = {format_binop('%', a, b)};")


def handle_assign(inst, helper, expr_map) -> None:
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"var_assign requires Var out type, current type: {type(out)}")
    if not isinstance(out.dtype, DataTypeValue):
        raise TypeError(f"var_assign requires destination Var dtype, got: {type(out.dtype)}")
    src = inst.kwargs.get("src", None)
    if not isinstance(src, (Var, int, float)):
        raise TypeError(f"var_assign requires Var/int/float src type, current type: {type(src)}")
    out_expr = value_to_cpp(out, expr_map)
    src_expr = value_to_cpp(src, expr_map)
    dtype = dtype_to_cpp(out.dtype)
    helper(f"{out_expr} = ({dtype}) {src_expr};")


_BITOP_C = {"var_and": "&", "var_or": "|", "var_xor": "^",
            "var_shl": "<<", "var_shr": ">>"}


def handle_bitop(inst, helper, expr_map) -> None:
    """``out = a <op> b`` for the integer scalar bit family.

    Nothing casts here on purpose. Each operand carries its own declared C
    type, so ``&``/``|``/``^`` promote the way the traced dtype already says
    they will, and ``>>`` is arithmetic or logical according to whether the
    left operand was declared signed -- which is the rule the DSL side picked
    the result dtype under.
    """
    out = inst.kwargs.get("out", None)
    if not isinstance(out, Var):
        raise TypeError(f"{inst.opname} requires Var type, current type: {type(out)}")
    a = value_to_cpp(inst.kwargs.get("a", None), expr_map)
    if inst.opname == "var_inv":
        helper(f"{out.name} = (~({a}));")
        return
    b = value_to_cpp(inst.kwargs.get("b", None), expr_map)
    helper(f"{out.name} = {format_binop(_BITOP_C[inst.opname], a, b)};")
