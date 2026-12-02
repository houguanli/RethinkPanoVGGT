import inspect
import json
import os
import platform
import shlex
import shutil
import sys
import tarfile
from typing import Any, Dict, List, Optional, Set, Tuple, Union, TYPE_CHECKING

from ..utils.instruction import Instruction
from ..utils.Tensor import GMTensor, GMTensorList, DBuff
from ..utils.var import Var
from ..utils.mutex import CvMutex, VcMutex
from ..utils.naming import assert_codegen_safe_identifier
from ..utils.datatype import Datatype
from ..utils.positions import Position
from ..utils.capacity import SIMT_UB_CAP_KB, kernel_uses_simt
from ..device_profile import (
    compile_unit_for,
    core_num_for,
    debug_chipset_for,
    is_a5_family,
    is_c220_family,
    npu_arch_for,
    vec_num_for,
)
from ..targets.ascendc.asc_utils import float_to_cpp_literal
from .. import globvars

if TYPE_CHECKING:
    from ..micro.micromodule import MicroModule
    from ..simt.simtmodule import SimtModule


def _comment_reset_cache_lines_for_codegen(code: str) -> str:
    if not code:
        return code
    marker = "// END: Auto inserted buffers/events/GMTensors"
    out_lines = []
    in_auto_inserted_prefix = True
    for line in code.splitlines():
        stripped = line.strip()
        if in_auto_inserted_prefix and stripped in ("pipe_ptr->Reset();", "OccupyMMTE1Events();"):
            indent = line[: len(line) - len(line.lstrip())]
            out_lines.append(f"{indent}// {stripped}")
        else:
            out_lines.append(line)
        if stripped == marker:
            in_auto_inserted_prefix = False
    out = "\n".join(out_lines)
    if code.endswith("\n"):
        out += "\n"
    return out


def validate_case_insensitive_kernel_param_names(sig: inspect.Signature, kernel_name: str) -> None:
    seen_lower: Dict[str, str] = {}
    collisions: Dict[str, List[str]] = {}
    for name in sig.parameters.keys():
        lowered = name.lower()
        previous = seen_lower.get(lowered, None)
        if previous is None:
            seen_lower[lowered] = name
            continue
        entries = collisions.setdefault(lowered, [previous])
        if name not in entries:
            entries.append(name)
    if not collisions:
        return

    groups: List[str] = []
    for lowered, names in sorted(collisions.items()):
        rendered = ", ".join(f"`{name}`" for name in names)
        groups.append(f"{rendered} -> `{lowered}`")
    raise ValueError(
        f"Kernel parameter names for `{kernel_name}` must be unique under `name.lower()`. "
        f"Conflicting parameters: {'; '.join(groups)}. "
        "Rename one of the parameters so no two names differ only by case."
    )


def _bt_slot_elements() -> int:
    """Return the fp32/int32 element capacity of one depth-2 BT slot."""
    cap_kb = getattr(globvars, "bt_cap", None)
    if isinstance(cap_kb, bool) or not isinstance(cap_kb, (int, float)):
        raise ValueError(f"bt_cap must be a numeric KB capacity, got: {cap_kb!r}")
    total_bytes_float = float(cap_kb) * 1024.0
    if not total_bytes_float.is_integer():
        raise ValueError(f"bt_cap must resolve to a whole number of bytes, got: {cap_kb!r} KB")
    total_bytes = int(total_bytes_float)
    bytes_per_depth = 2 * Datatype.float.size
    if total_bytes <= 0 or total_bytes % bytes_per_depth != 0:
        raise ValueError(
            "BT capacity must be positive and divisible by two fp32/int32 slots, "
            f"got: {total_bytes} bytes"
        )
    return total_bytes // bytes_per_depth


def _parse_version_component(value: str) -> Optional[int]:
    digits = []
    for char in value.strip():
        if char.isdigit():
            digits.append(char)
            continue
        break
    if not digits:
        return None
    return int("".join(digits))


def _parse_cann_major_minor(text: str) -> Optional[Tuple[int, int]]:
    for raw_line in text.splitlines():
        key, sep, value = raw_line.strip().partition("=")
        if not sep or key.strip().lower() != "version":
            continue
        parts = value.strip().strip('"').split(".")
        if len(parts) < 2:
            return None
        major = _parse_version_component(parts[0])
        minor = _parse_version_component(parts[1])
        if major is None or minor is None:
            return None
        return major, minor
    return None


def _cann_version_ge(cann_path: str, minimum: Tuple[int, int]) -> bool:
    candidates = [
        os.path.join(cann_path, "version.cfg"),
        os.path.join(cann_path, "compiler", "version.info"),
        os.path.join(cann_path, "opp", "version.info"),
    ]
    for candidate in candidates:
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                version = _parse_cann_major_minor(f.read())
        except OSError:
            continue
        if version is not None:
            return version >= minimum
    return False


def _custom_op_archive_name(device_type: Any, cann_path: str) -> str:
    # The archive family, not the device series: `a3` is not a `b*` name but its
    # DeviceProfile("a3", "a2", ...) puts it in the same custom-op archive as
    # b1-b4, so `is_b_series` silently handed it the A5 archive.
    if is_c220_family(device_type):
        if _cann_version_ge(cann_path, (9, 0)):
            return "CustomOp_a2_cann9.tar.gz"
        return "CustomOp_a2.tar.gz"
    return "CustomOp.tar.gz"


class KernelBase:
    """Kernel base class that stores name, function, and emitted instructions."""
    _VALID_VECTOR_MODES = ("repeat", "count")
    _VALID_KERNEL_MODES = ("mix", "vec", "cube")

    def __init__(self, name: str, func, vector_mode: str = "repeat", kernel_mode: str = "mix",
                 block_dim: Optional[str] = None, entry_barrier: bool = True):
        if vector_mode not in self._VALID_VECTOR_MODES:
            raise ValueError(
                f"vector_mode must be one of {self._VALID_VECTOR_MODES}, got {vector_mode!r}"
            )
        if kernel_mode not in self._VALID_KERNEL_MODES:
            raise ValueError(
                f"kernel_mode must be one of {self._VALID_KERNEL_MODES}, got {kernel_mode!r}"
            )
        if block_dim is not None and not isinstance(block_dim, str):
            raise TypeError(f"block_dim must be a C++ expression string, got: {type(block_dim)}")
        self.name = name
        self.func = func
        self.vector_mode = vector_mode
        self.kernel_mode = kernel_mode
        # Optional C++ expression for the tiling function's SetBlockDim. It may
        # reference ``coreNum`` and any scalar Var argument of the kernel, whose
        # attributes are read before the call when this is set. ``None`` keeps
        # the default full-grid launch and the generated file byte-identical.
        self.block_dim = block_dim
        # The entry ``PipeBarrier<PIPE_ALL>()`` orders ``GET_TILING_DATA``
        # against the body. On a CANN whose ``GET_TILING_DATA`` expands to a
        # compile-time array there is nothing to order, and the barrier is pure
        # launch cost -- board-measured at 0.10-0.28 us. Set this False only for
        # a kernel whose first body access is proved independent of the tiling
        # read; the default keeps the generated file byte-identical.
        self.entry_barrier = entry_barrier
        self.instructions: List[Instruction] = []
        self.crosscore_mutex: List[Union[CvMutex, VcMutex]] = []
        self.workspace_shapes: List[Dict[str, Any]] = []
        self.used_micros: Set["MicroModule"] = set()
        self.used_simts: Set["SimtModule"] = set()
        self._last_bound_args = {}
        self._last_output_gmtensors = set()
        self._last_output_gmtensors_ordered: List[GMTensor] = []
        self._last_output_gmtensor_lists = set()
        self._last_output_gmtensor_lists_ordered: List[GMTensorList] = []
        self._last_output_tensorlikes_ordered: List[Any] = []
        self._var_name_counts = {}
        self._pending_count_per_rep_reset = False

    def __call__(self, *args, **kwargs):
        def _collect_outputs(value, tensor_set, tensor_ordered, list_set, list_ordered, ordered):
            if isinstance(value, GMTensor):
                tensor_set.add(value)
                tensor_ordered.append(value)
                ordered.append(value)
                return
            if isinstance(value, GMTensorList):
                list_set.add(value)
                list_ordered.append(value)
                ordered.append(value)
                return
            if isinstance(value, (list, tuple, set)):
                for item in value:
                    _collect_outputs(item, tensor_set, tensor_ordered, list_set, list_ordered, ordered)
                return
            if isinstance(value, dict):
                for item in value.values():
                    _collect_outputs(item, tensor_set, tensor_ordered, list_set, list_ordered, ordered)
                return

        sig = inspect.signature(self.func)
        validate_case_insensitive_kernel_param_names(sig, self.func.__name__)
        bound = sig.bind_partial(*args, **kwargs)
        self._last_bound_args = dict(bound.arguments)
        self._last_output_gmtensors = set()
        self._last_output_gmtensors_ordered = []
        self._last_output_gmtensor_lists = set()
        self._last_output_gmtensor_lists_ordered = []
        self._last_output_tensorlikes_ordered = []
        self.workspace_shapes = []
        self.used_micros = set()
        self.used_simts = set()
        self.crosscore_mutex = []
        self.instructions = []
        self._reinterpret_name_counts = {}
        self._var_name_counts = {}
        self._pending_count_per_rep_reset = False
        self.vector_mode = "repeat"
        for param_name, value in bound.arguments.items():
            if isinstance(value, (GMTensor, GMTensorList, Var)):
                assert_codegen_safe_identifier(param_name, "kernel argument")
                if isinstance(value, GMTensorList):
                    value._bind_name(param_name)
                else:
                    value.name = param_name
            else:
                raise TypeError(
                    f"kernel arguments must be GMTensor, GMTensorList, or Var, "
                    f"current {param_name} type: {type(value)}"
                )
        globvars.active_kernel = self
        globvars.tmp_idx = 0
        try:
            for value in bound.arguments.values():
                if isinstance(value, GMTensor):
                    self.instructions.append(
                        Instruction("create_gm_tensor", val=value)
                    )
                elif isinstance(value, GMTensorList):
                    self.instructions.append(
                        Instruction("create_gm_tensor_list", val=value)
                    )
            self._l0a = DBuff(Datatype.half, [128, 128], position=Position.L0A, name='_l0a')
            self._l0b = DBuff(Datatype.half, [128, 128], position=Position.L0B, name='_l0b')
            self._l0acnt = Var(0, name='_l0acnt')
            self._l0bcnt = Var(0, name='_l0bcnt')
            # `bt_cap` is the TOTAL depth-2 BT capacity, so each DBuff slot owns
            # half of it: A2/A3 0.5 KB -> 2 x 256 B (64 fp32), A5/A5PR 4 KB ->
            # 2 x 2 KB (512 fp32). Hardcoding the A2 figure sized slot 1 at
            # 256 B on A5 too and gave a cube kernel an eighth of its bias table;
            # hardcoding the A5 figure put A2's slot 1 at offset 2 KB, outside
            # BT, and faulted on HW (verified 2026-06-12). Derive it instead.
            self._btbuf = DBuff(
                Datatype.float, [1, _bt_slot_elements()], position=Position.BT, name='_btbuf'
            )
            self._btbufcnt = Var(0, name='_btbufcnt')
            self.instructions.append(
                Instruction("reset_cache")
            )
            self.instructions.append(
                Instruction("inline", code="// END: Auto inserted buffers/events/GMTensors")
            )
            self.instructions.append(
                Instruction("inline", code="// ----- User's codes start from here -----")
            )
            res = self.func(*args, **kwargs)
            outputs = set()
            outputs_ordered: List[GMTensor] = []
            output_lists = set()
            output_lists_ordered: List[GMTensorList] = []
            output_tensorlikes_ordered: List[Any] = []
            _collect_outputs(
                res,
                outputs,
                outputs_ordered,
                output_lists,
                output_lists_ordered,
                output_tensorlikes_ordered,
            )
            if not outputs and not output_lists:
                # kernel must return at least one GM tensor-like output parameter.
                tensorlike_params = [
                    name for name, val in self._last_bound_args.items()
                    if isinstance(val, (GMTensor, GMTensorList))
                ]
                if tensorlike_params:
                    raise ValueError(
                        f"@{self.name} returned no GMTensor/GMTensorList outputs "
                        f"(got {type(res).__name__}). "
                        f"Kernel has {len(tensorlike_params)} GM tensor-like parameter(s): "
                        f"{', '.join(tensorlike_params)}. "
                        f"Add 'return out1, out2, ...' to export output data."
                    )
            self._last_output_gmtensors = outputs
            self._last_output_gmtensors_ordered = outputs_ordered
            self._last_output_gmtensor_lists = output_lists
            self._last_output_gmtensor_lists_ordered = output_lists_ordered
            self._last_output_tensorlikes_ordered = output_tensorlikes_ordered
            head_instructions = []
            tail_instructions = []
            for mutex in self.crosscore_mutex:
                if not isinstance(mutex, (CvMutex, VcMutex)):
                    raise TypeError(
                        f"crosscore_mutex elements must be CvMutex or VcMutex, got: {type(mutex)}"
                    )
                if isinstance(mutex, CvMutex):
                    for _ in range(mutex.depth):
                        head_instructions.append(
                            Instruction("vec_ready", flag_id=mutex.flag_id, pipe=mutex.dst_end_pipe)
                        )
                        tail_instructions.append(
                            Instruction("wait_vec", flag_id=mutex.flag_id, pipe=mutex.src_start_pipe)
                        )
                else:
                    for _ in range(mutex.depth):
                        head_instructions.append(
                            Instruction("cube_ready", flag_id=mutex.flag_id, pipe=mutex.dst_end_pipe)
                        )
                        tail_instructions.append(
                            Instruction("wait_cube", flag_id=mutex.flag_id, pipe=mutex.src_start_pipe)
                        )
            if head_instructions:
                self.instructions[:0] = head_instructions
            if tail_instructions:
                self.instructions.extend(tail_instructions)
            return res
        finally:
            globvars.tmp_idx = 0
            globvars.active_micro = None
            globvars.active_kernel = None
            

    def print_instructions(self):
        print(f"Kernel {self.name}:")
        if not self.instructions:
            print("  (no instructions)")
            return
        for idx, inst in enumerate(self.instructions):
            print(f"  [{idx}] {inst!r}")

    def _external_var_names(self) -> List[str]:
        return [
            name for name, value in self._last_bound_args.items()
            if isinstance(value, Var)
        ]

    def _validate_codegen_kernel_mode(self) -> None:
        if self.kernel_mode == "mix":
            return
        from ..lowering import split_instructions

        split_instructions(self.instructions, kernel_mode=self.kernel_mode)

    def dump_asc(self, path: str) -> None:
        from ..targets.ascendc.asc import translate_split
        self._validate_codegen_kernel_mode()
        cube_code, vec_code = translate_split(
            self.instructions,
            self.name,
            external_var_names=self._external_var_names(),
            kernel_mode=self.kernel_mode,
        )
        cube_code = _comment_reset_cache_lines_for_codegen(cube_code)
        vec_code = _comment_reset_cache_lines_for_codegen(vec_code)
        with open(f"{path}_cube.h", "w") as f:
            f.write(cube_code)
        with open(f"{path}_vec.h", "w") as f:
            f.write(vec_code)

    def _collect_entry_params(self, debug_entry: bool = False) -> dict:
        """Signature material shared by every backend's kernel entry.

        Walks the bound arguments and the instruction stream once and returns
        the parameter/argument spellings that ``dump_kernel`` (AscendC) and the
        CCE emitter both need. Pure analysis - no backend text is decided here
        except the ``GM_ADDR``/ctype parameter spellings, which the backends
        share by design.
        """
        from ..targets.ascendc.asc_utils import dtype_to_cpp

        sig = inspect.signature(self.func)
        param_names = list(sig.parameters.keys())

        gmtensors = {}
        gmtensor_lists = {}
        vars_by_name = {}

        def _collect_var(value):
            if isinstance(value, Var):
                vars_by_name.setdefault(value.name, value)
                return
            if isinstance(value, GMTensor):
                _collect_var(value.shape)
                return
            if isinstance(value, GMTensorList):
                _collect_var(value.item_shape)
                _collect_var(value.length)
                for item in value.items:
                    _collect_var(item)
                return
            if isinstance(value, (list, tuple)):
                for item in value:
                    _collect_var(item)
                return
            if isinstance(value, dict):
                for item in value.values():
                    _collect_var(item)

        for inst in self.instructions:
            if inst.opname == "create_gm_tensor":
                val = inst.kwargs.get("val", None)
                if isinstance(val, GMTensor):
                    gmtensors[val.name] = val
            if inst.opname == "create_gm_tensor_list":
                val = inst.kwargs.get("val", None)
                if isinstance(val, GMTensorList):
                    gmtensor_lists[val.name] = val
            for value in inst.kwargs.values():
                _collect_var(value)

        gmtensor_params = []
        gmtensor_args = []
        var_params = []
        var_args = []
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, (GMTensor, GMTensorList)) or name in gmtensors or name in gmtensor_lists:
                gmtensor_params.append(f"GM_ADDR {name}_")
                gmtensor_args.append(name)
            else:
                dtype = None
                if isinstance(bound_val, Var):
                    dtype = bound_val.dtype
                elif name in vars_by_name:
                    dtype = vars_by_name[name].dtype
                var_params.append(f"{dtype_to_cpp(dtype)} {name}")
                var_args.append(name)

        cpp_params = [
            f"GM_ADDR {name}" for name in param_names
            if isinstance(self._last_bound_args.get(name, None), (GMTensor, GMTensorList))
            or name in gmtensors
            or name in gmtensor_lists
        ]
        cpp_params.append("GM_ADDR workspace")
        if debug_entry:
            cpp_params.extend(var_params)
        else:
            cpp_params.append("GM_ADDR tiling")
        tiling_vars = []
        if not debug_entry:
            for name in param_names:
                bound_val = self._last_bound_args.get(name, None)
                if isinstance(bound_val, (GMTensor, GMTensorList)) or name in gmtensors or name in gmtensor_lists:
                    continue
                dtype = None
                if isinstance(bound_val, Var):
                    dtype = bound_val.dtype
                elif name in vars_by_name:
                    dtype = vars_by_name[name].dtype
                tiling_vars.append(f"    {dtype_to_cpp(dtype)} {name} = tiling_data.{name};\n")

        return {
            "gmtensor_lists": gmtensor_lists,
            "gmtensor_params": gmtensor_params,
            "gmtensor_args": gmtensor_args,
            "var_params": var_params,
            "var_args": var_args,
            "param_list": ", ".join(gmtensor_params + ["GM_ADDR workspace"] + var_params),
            "arg_list": ", ".join(gmtensor_args + ["workspace"] + var_args),
            "cpp_param_list": ", ".join(cpp_params),
            "tiling_vars": tiling_vars,
        }

    def dump_kernel(self, path: str, debug_entry: bool = False) -> None:
        from ..targets.ascendc.asc import translate_split
        self._validate_codegen_kernel_mode()

        cube_code, vec_code = translate_split(
            self.instructions,
            self.name,
            external_var_names=self._external_var_names(),
            kernel_mode=self.kernel_mode,
        )
        cube_code = _comment_reset_cache_lines_for_codegen(cube_code)
        vec_code = _comment_reset_cache_lines_for_codegen(vec_code)
        cube_code += '\n// Auto generated code. Readability is not guaranteed.'
        vec_code += '\n// Auto generated code. Readability is not guaranteed.'

        entry = self._collect_entry_params(debug_entry)
        gmtensor_lists = entry["gmtensor_lists"]
        param_list = entry["param_list"]
        arg_list = entry["arg_list"]

        def _wrap(code: str, suffix: str) -> str:
            header = '#pragma once\n#include "tensorutils.h"\n'
            if gmtensor_lists:
                header += '#include "interface/kernel_operator_list_tensor_intf.h"\n'
            # `used_micros` / `used_simts` are sets of objects, so iterating them
            # raw orders the includes by id(): the generated header differs run
            # to run and two builds of identical sources produce different
            # archive checksums. Emit them in name order.
            for i in sorted(self.used_micros, key=lambda m: m.name):
                header += f'#include "{i.name}.h"\n'
            if suffix == "vec":
                for i in sorted(self.used_simts, key=lambda m: m.name):
                    header += f'#include "{i.name}.h"\n'
            header += '\n'
            fn_name = f"{self.name}_{suffix}"
            body = code.strip("\n")
            if body:
                body = "\n".join(f"    {line}" if line else "" for line in body.splitlines())
                return (
                    f"{header}__aicore__ inline void {fn_name}({param_list}) {{\n"
                    f"    TPipe pipe;\n"
                    f"    TPipe* pipe_ptr = GetTPipePtr();\n"
                    f"    int _offset = 0;\n"
                    f"{body}\n"
                    f"}}\n"
                )
            return (
                f"{header}__aicore__ inline void {fn_name}({param_list}) {{\n"
                f"    TPipe pipe;\n"
                f"    TPipe* pipe_ptr = GetTPipePtr();\n"
                f"    int _offset = 0;\n"
                f"}}\n"
            )

        active_modes = {
            "mix": {"cube", "vec"},
            "cube": {"cube"},
            "vec": {"vec"},
        }[self.kernel_mode]
        with open(f"{path}_cube.h", "w") as f:
            if "cube" in active_modes:
                f.write(_wrap(cube_code, "cube"))
            else:
                f.write("// cube side omitted for kernel mode 'vec'\n")
        with open(f"{path}_vec.h", "w") as f:
            if "vec" in active_modes:
                f.write(_wrap(vec_code, "vec"))
            else:
                f.write("// vec side omitted for kernel mode 'cube'\n")
        cpp_param_list = entry["cpp_param_list"]
        tiling_vars = entry["tiling_vars"]
        cpp_lines = [
            '#include "kernel_operator.h"',
            '#include "lib/matmul_intf.h"',
            '#include "tensorutils.h"',
        ]
        if "cube" in active_modes:
            cpp_lines.append(f'#include "{path}_cube.h"')
        if "vec" in active_modes:
            cpp_lines.append(f'#include "{path}_vec.h"')
        cpp_lines.extend([
            "",
            "",
            f'extern "C" __global__ __aicore__ void {path}({cpp_param_list}) {{',
            f"    KERNEL_TASK_TYPE_DEFAULT({self._resolve_kernel_task_type_literal(self.kernel_mode)});",
        ])
        # CANN hands the entry one combined system-plus-user workspace. Registering
        # the system region is the *operator's* job, not the runtime's -- CANN's own
        # built-in AscendC operators all call `SetSysWorkspace(workspace)` in their
        # entry. `GetUserWorkspace`, which `split_workspace` emits, ignores the
        # pointer it is handed and returns that registered base plus
        # `RESERVED_WORKSPACE`; without the registration it reads an unset address.
        # Board-verified on b3 (2026-08-18, `dav-2201`): the identical probe writes
        # a pattern through `split_workspace` and reads it back as all zeros without
        # this line and bit-exactly with it.
        if self.workspace_shapes:
            cpp_lines.append("    AscendC::SetSysWorkspaceForce(workspace);")
        cpp_body = "\n".join(cpp_lines) + "\n"
        if not debug_entry:
            cpp_body += "    GET_TILING_DATA(tiling_data, tiling);\n"
        if self.entry_barrier:
            cpp_body += "    PipeBarrier<PIPE_ALL>();\n"
        cpp_body += "".join(tiling_vars)
        if self.kernel_mode in ("mix", "cube"):
            cpp_body += (
                f"    if ASCEND_IS_AIC{{\n"
                f"        {self.name}_cube({arg_list});\n"
                f"    }}\n"
            )
        if self.kernel_mode in ("mix", "vec"):
            cpp_body += (
                f"    if ASCEND_IS_AIV{{\n"
                f"        {self.name}_vec({arg_list});\n"
                f"    }}\n"
            )
        cpp_body += "\n}\n"
        with open(f"{path}.cpp", "w") as f:
            f.write(cpp_body)

    @staticmethod
    def _resolve_kernel_task_type_literal(kernel_mode: str) -> str:
        mapping = {
            "mix": "KERNEL_TYPE_MIX_AIC_1_2",
            "vec": "KERNEL_TYPE_AIV_ONLY",
            "cube": "KERNEL_TYPE_AIC_ONLY",
        }
        try:
            return mapping[kernel_mode]
        except KeyError as exc:
            raise ValueError("Unsupported kernel_mode for kernel task type: " + str(kernel_mode)) from exc

    @staticmethod
    def _resolve_op_host_block_dim(device_type: object, kernel_mode: str = "mix") -> int:
        lowered = str(device_type).lower()
        try:
            if kernel_mode == "vec":
                return vec_num_for(lowered)
            return core_num_for(lowered)
        except ValueError as exc:
            raise ValueError("Unsupported device_type for op_host block dim: " + lowered) from exc

    @staticmethod
    def _resolve_debug_chipset(device_type: object) -> str:
        lowered = str(device_type).lower()
        try:
            return debug_chipset_for(lowered)
        except ValueError as exc:
            raise ValueError("Unsupported device_type for debug scripts: " + lowered) from exc

    @staticmethod
    def _resolve_workspace_helper_value(opname: str, device_type: object, kernel_mode: str = "mix") -> str:
        lowered = str(device_type).lower()
        if opname == "GetVecNum" and kernel_mode == "vec":
            return str(KernelBase._resolve_op_host_block_dim(lowered, kernel_mode="vec"))
        try:
            mapping = {
                "GetCubeNum": str(core_num_for(lowered)),
                "GetVecNum": str(vec_num_for(lowered)),
            }
        except ValueError as exc:
            raise ValueError("Unsupported device_type for workspace helper value: " + lowered) from exc
        if opname not in mapping:
            raise ValueError("Unsupported workspace helper opname: " + opname)
        return mapping[opname]

    @staticmethod
    def _format_workspace_literal(value: Union[bool, int, float]) -> str:
        if isinstance(value, bool):
            return str(int(value))
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    @staticmethod
    def _format_var_decl_literal(var: Var) -> str:
        if var.dtype is Datatype.float:
            return float_to_cpp_literal(float(var.value))
        return str(var.value)

    @staticmethod
    def _workspace_expr_has_top_level_op(expr: str) -> bool:
        depth = 0
        for idx, ch in enumerate(expr):
            if ch == "(":
                depth += 1
                continue
            if ch == ")":
                depth -= 1
                continue
            if depth == 0 and ch in "+-*/%":
                if ch in "+-" and idx == 0:
                    continue
                return True
        return False

    @classmethod
    def _wrap_workspace_expr(cls, expr: str) -> str:
        text = expr.strip()
        if cls._workspace_expr_has_top_level_op(text):
            return f"({text})"
        return text

    @classmethod
    def _format_workspace_binop(cls, op: str, left: str, right: str) -> str:
        return f"{cls._wrap_workspace_expr(left)}{op}{cls._wrap_workspace_expr(right)}"

    @classmethod
    def _workspace_value_to_expr(
        cls,
        value: Any,
        expr_map: Dict[str, str],
        param_names: Set[str],
        op_defined_names: Set[str],
    ) -> str:
        if isinstance(value, (bool, int, float)):
            return cls._format_workspace_literal(value)
        if isinstance(value, Var):
            if value.name in expr_map:
                return expr_map[value.name]
            if value.name in param_names:
                return value.name
            if value.name in op_defined_names:
                raise ValueError(
                    "workspace size expression references an unsupported op-backed Var: "
                    + value.name
                )
            if isinstance(value.value, (bool, int, float)):
                return cls._format_workspace_literal(value.value)
            raise ValueError(f"workspace size expression contains an unbound Var: {value.name!r}")
        raise TypeError(f"workspace size expression expects bool/int/float/Var, got: {type(value)}")

    def _build_workspace_expr_state(self, param_names: Set[str]) -> Tuple[Dict[str, str], Set[str]]:
        device_type = getattr(globvars, "device_type", "")
        expr_map: Dict[str, str] = {}
        op_defined_names: Set[str] = set()
        for inst in self.instructions:
            out = inst.kwargs.get("out", None)
            if isinstance(out, Var):
                op_defined_names.add(out.name)

        def try_value_expr(value: Any) -> Optional[str]:
            try:
                return self._workspace_value_to_expr(value, expr_map, param_names, op_defined_names)
            except (ValueError, TypeError):
                return None

        def value_expr(value: Any) -> str:
            return self._workspace_value_to_expr(value, expr_map, param_names, op_defined_names)

        def assign(out: Any, expr: str) -> None:
            if isinstance(out, Var):
                expr_map[out.name] = expr

        def try_assign_binop(out: Any, op: str, a: Any, b: Any) -> None:
            lhs = try_value_expr(a)
            rhs = try_value_expr(b)
            if lhs is not None and rhs is not None:
                assign(out, self._format_workspace_binop(op, lhs, rhs))

        def try_assign_call(out: Any, func: str, *args: Any) -> None:
            resolved = [try_value_expr(a) for a in args]
            if all(r is not None for r in resolved):
                assign(out, f"{func}({', '.join(resolved)})")

        for inst in self.instructions:
            opname = inst.opname
            out = inst.kwargs.get("out", None)

            if opname == "create_var":
                val = inst.kwargs.get("val", None)
                if (
                    isinstance(val, Var)
                    and val.name not in param_names
                    and val.name not in op_defined_names
                    and isinstance(val.value, (bool, int, float))
                ):
                    expr_map[val.name] = self._format_workspace_literal(val.value)
                continue

            if opname in ("GetCubeNum", "GetVecNum"):
                assign(out, self._resolve_workspace_helper_value(opname, device_type, self.kernel_mode))
                continue
            if opname == "var_assign":
                src_expr = try_value_expr(inst.kwargs.get("src", None))
                if src_expr is not None:
                    assign(out, src_expr)
                continue
            if opname == "var_mul":
                try_assign_binop(out, "*", inst.kwargs.get("a", None), inst.kwargs.get("b", None))
                continue
            if opname == "var_div":
                lhs = try_value_expr(inst.kwargs.get("a", None))
                rhs = try_value_expr(inst.kwargs.get("b", None))
                if lhs is not None and rhs is not None:
                    if isinstance(out, Var) and out.dtype is Datatype.int:
                        assign(out, f"IDiv({lhs}, {rhs})")
                    else:
                        assign(out, self._format_workspace_binop("/", lhs, rhs))
                continue
            if opname == "var_add":
                try_assign_binop(out, "+", inst.kwargs.get("a", None), inst.kwargs.get("b", None))
                continue
            if opname == "var_sub":
                try_assign_binop(out, "-", inst.kwargs.get("a", None), inst.kwargs.get("b", None))
                continue
            if opname == "var_mod":
                try_assign_call(out, "IMod", inst.kwargs.get("a", None), inst.kwargs.get("b", None))
                continue
            if opname == "CeilDiv":
                try_assign_call(out, "CeilDiv", inst.kwargs.get("a", None), inst.kwargs.get("b", None))
                continue
            if opname == "Min":
                try_assign_call(out, "Min", inst.kwargs.get("a", None), inst.kwargs.get("b", None))
                continue
            if opname == "Max":
                try_assign_call(out, "Max", inst.kwargs.get("a", None), inst.kwargs.get("b", None))
                continue
            if opname == "Align8":
                try_assign_call(out, "Align8B", inst.kwargs.get("a", None))
                continue
            if opname == "Align16":
                try_assign_call(out, "Align16B", inst.kwargs.get("a", None))
                continue
            if opname == "Align32":
                try_assign_call(out, "Align32B", inst.kwargs.get("a", None))
                continue
            if opname == "Align64":
                try_assign_call(out, "Align64B", inst.kwargs.get("a", None))
                continue
            if opname == "Align128":
                try_assign_call(out, "Align128B", inst.kwargs.get("a", None))
                continue
            if opname == "Align256":
                try_assign_call(out, "Align256B", inst.kwargs.get("a", None))
                continue
        return expr_map, op_defined_names

    def generate_op_host(self) -> None:
        sig = inspect.signature(self.func)
        if not self._last_bound_args:
            raise RuntimeError("generate_op_host requires calling kernel first to bind arguments")
        self._validate_codegen_kernel_mode()

        def _to_camel(name: str) -> str:
            parts = [p for p in name.split("_") if p]
            if not parts:
                return name
            return "".join(p[:1].upper() + p[1:] for p in parts)

        def _dtype_to_ge(dtype) -> str:
            name = getattr(dtype, "name", None)
            mapping = {
                "half": "ge::DT_FLOAT16",
                "float": "ge::DT_FLOAT",
                "float8_e4m3_t": "ge::DT_FLOAT8_E4M3FN",
                "float8_e5m2_t": "ge::DT_FLOAT8_E5M2",
                "bfloat16_t": "ge::DT_BF16",
                "int": "ge::DT_INT32",
                "int32_t": "ge::DT_INT32",
                "int64_t": "ge::DT_INT64",
                "uint32_t": "ge::DT_UINT32",
                "uint64_t": "ge::DT_UINT64",
                "int8_t": "ge::DT_INT8",
                "uint8_t": "ge::DT_UINT8",
                "int16_t": "ge::DT_INT16",
                "uint16_t": "ge::DT_UINT16",
            }
            return mapping.get(name, "ge::DT_FLOAT16")   # type: ignore

        def _attr_method(dtype) -> str:
            if dtype is Datatype.int:
                return "Int(0)"
            return "Float(0)"

        def _tiling_scalar_cpp_type(dtype) -> str:
            if dtype is Datatype.int:
                return "int32_t"
            return "float"

        param_names = list(sig.parameters.keys())
        var_names = []
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, Var):
                var_names.append(name)
        workspace_expr_map, workspace_op_defined_names = self._build_workspace_expr_state(set(var_names))

        def _workspace_size_expr() -> str:
            if not self.workspace_shapes:
                return "0"

            def _storage_cpp_type(dtype) -> str:
                name = getattr(dtype, "name", None)
                mapping = {
                    "half": "uint16_t",
                    "float": "float",
                    "int": "int32_t",
                    "int8_t": "int8_t",
                    "uint8_t": "uint8_t",
                    "int16_t": "int16_t",
                    "uint16_t": "uint16_t",
                    "uint32_t": "uint32_t",
                    "uint64_t": "uint64_t",
                    "int64_t": "int64_t",
                    "float8_e4m3_t": "uint8_t",
                    "float8_e5m2_t": "uint8_t",
                    "hifloat8_t": "uint8_t",
                    "bfloat16_t": "uint16_t",
                }
                if name not in mapping:
                    raise ValueError(f"Unsupported dtype for workspace size expression: {name}")
                return mapping[name]

            def _dim_expr(dim) -> str:
                if isinstance(dim, int):
                    return str(dim)
                if isinstance(dim, Var):
                    return self._workspace_value_to_expr(
                        dim,
                        workspace_expr_map,
                        set(var_names),
                        workspace_op_defined_names,
                    )
                raise TypeError(f"workspace_shape elements must be int or Var, got: {type(dim)}")

            def _shape_expr(shape) -> str:
                if not isinstance(shape, (list, tuple)):
                    raise TypeError(f"workspace_shape must be list or tuple, got: {type(shape)}")
                factors = []
                for dim in shape:
                    if isinstance(dim, int) and dim == 1:
                        continue
                    factors.append(_dim_expr(dim))
                if not factors:
                    return "1"
                if len(factors) == 1:
                    return factors[0]
                return "(" + " * ".join(factors) + ")"

            terms = []
            for entry in self.workspace_shapes:
                if not isinstance(entry, dict):
                    raise TypeError(f"workspace entry must be dict, got: {type(entry)}")
                shape = entry.get("shape", None)
                dtype = entry.get("dtype", None)
                if shape is None:
                    raise ValueError("workspace entry missing shape")
                if dtype is None:
                    raise ValueError("workspace entry missing dtype")
                shape_expr = _shape_expr(shape)
                storage_cpp_type = _storage_cpp_type(dtype)
                terms.append(f"{shape_expr} * sizeof({storage_cpp_type})")
            if len(terms) == 1:
                return terms[0]
            return " + ".join(terms)

        workspace_size_expr = _workspace_size_expr()

        op_name = _to_camel(self.name)
        tiling_name = f"{op_name}TilingData"
        device_type = getattr(globvars, "device_type", "")
        block_dim = self._resolve_op_host_block_dim(device_type, self.kernel_mode)
        # Ask the platform for the block dimension instead of baking in the
        # profile's core count: the same archive runs on both a 28-AIC 950PR and
        # a 32-AIC 950, and a literal that overshoots costs a whole extra wave.
        core_num_method = (
            "GetCoreNumAiv" if self.kernel_mode == "vec" else "GetCoreNumAic"
        )
        # A pure cube kernel runs on AIC, which owns no UB, so the runtime caps
        # its dynamic shared memory at 0 B.  Asking for any SIMT UB there makes
        # rtsLaunchKernelWithHostArgs fail with 107000 ("invalid value") and the
        # aclnn call return 361001, with the kernel never launching.
        dyn_ubuf_size = None
        if is_a5_family(device_type) and self.kernel_mode != "cube":
            dyn_ubuf_size = SIMT_UB_CAP_KB * 1024
        lines = [
            '#include "register/tilingdata_base.h"',
            "",
            "namespace optiling {",
            f"BEGIN_TILING_DATA_DEF({tiling_name})",
        ]
        for var_name in var_names:
            bound_val = self._last_bound_args.get(var_name, None)
            dtype = bound_val.dtype if isinstance(bound_val, Var) else None
            lines.append(f"  TILING_DATA_FIELD_DEF({_tiling_scalar_cpp_type(dtype)}, {var_name});")
        lines.append("END_TILING_DATA_DEF;")
        lines.append("")
        lines.append(f"REGISTER_TILING_DATA_CLASS({op_name}, {tiling_name})")
        lines.append("}")
        content = "\n".join(lines) + "\n"

        with open(f"{self.name}_tiling.h", "w") as f:
            f.write(content)

        output_gmtensors = set()
        if isinstance(getattr(self, "_last_output_gmtensors", None), set):
            output_gmtensors = self._last_output_gmtensors
        output_gmtensor_lists = set()
        if isinstance(getattr(self, "_last_output_gmtensor_lists", None), set):
            output_gmtensor_lists = self._last_output_gmtensor_lists

        cpp_lines = [
            f'#include "{self.name}_tiling.h"',
            '#include "register/op_def_registry.h"',
            '#include "tiling/tiling_api.h"',
            "",
            "#define SET_ATTR_TO_TILING(name, dtype, idx) \\",
            "    const auto* name##_ptr = attrs->GetAttrPointer<dtype>(idx); \\",
            "    dtype name = *name##_ptr; \\",
            "    tiling.set_##name(name);",
            "#define GET_ATTR_BY_IDX(name, dtype, idx) \\",
            "    const auto* name##_ptr = attrs->GetAttrPointer<dtype>(idx); \\",
            "    dtype name = *name##_ptr;",
            "",
            "namespace optiling {",
            "static ge::graphStatus TilingFunc(gert::TilingContext* context)",
            "{",
            "    // set block size",
            "    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());",
            f"    uint32_t coreNum = ascendcPlatform.{core_num_method}();",
        ]
        attr_lines = []
        for idx, name in enumerate(var_names):
            bound_val = self._last_bound_args.get(name, None)
            dtype = bound_val.dtype if isinstance(bound_val, Var) else None
            attr_lines.append(
                f"    SET_ATTR_TO_TILING({name}, {_tiling_scalar_cpp_type(dtype)}, {idx});"
            )
        if self.block_dim is not None:
            # A size-dependent block dim has to see the scalar attributes, so
            # the tiling struct and its attribute reads move ahead of the
            # SetBlockDim call. Launching the full grid costs a fixed dispatch
            # per block, which dominates a small problem: on Ascend 950 a
            # 0.2 MB foreach kernel measured 4.02 us at 32 blocks and 2.63 us
            # at 8, while anything above ~3 MB wants every block it can get.
            cpp_lines.extend(["", f"    {tiling_name} tiling;",
                              "    auto attrs = context->GetAttrs();"])
            cpp_lines.extend(attr_lines)
            cpp_lines.append("")
            cpp_lines.append(f"    context->SetBlockDim({self.block_dim});")
            if dyn_ubuf_size is not None:
                cpp_lines.append(f"    context->SetDynUBufSize({dyn_ubuf_size});")
            cpp_lines.append("")
        else:
            cpp_lines.append("    context->SetBlockDim(coreNum);")
            if dyn_ubuf_size is not None:
                cpp_lines.append(f"    context->SetDynUBufSize({dyn_ubuf_size});")
            cpp_lines.extend([
                "",
                f"    {tiling_name} tiling;",
                "    auto attrs = context->GetAttrs();",
            ])
            cpp_lines.extend(attr_lines)
        cpp_lines.extend(
            [
                "    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());",
                "    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());",
                "",
                f"    size_t userWorkspaceSize = {workspace_size_expr};",
                "    size_t sysWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());",
                "    size_t *currentWorkspace = context->GetWorkspaceSizes(1);",
                "    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;",
                "    return ge::GRAPH_SUCCESS;",
                "}",
                "}",
                "",
                "namespace ge {",
            ]
        )

        cpp_lines.append("static ge::graphStatus InferShape(gert::InferShapeContext* context)")
        cpp_lines.append("{")
        cpp_lines.append("    auto attrs = context->GetAttrs();")
        for idx, name in enumerate(var_names):
            bound_val = self._last_bound_args.get(name, None)
            dtype = bound_val.dtype if isinstance(bound_val, Var) else None
            cpp_lines.append(f"    GET_ATTR_BY_IDX({name}, {_tiling_scalar_cpp_type(dtype)}, {idx});")
        output_idx = 0
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, GMTensor):
                if bound_val not in output_gmtensors:
                    continue
                shape = bound_val.shape
            elif isinstance(bound_val, GMTensorList):
                if bound_val not in output_gmtensor_lists:
                    continue
                shape = bound_val.item_shape
            else:
                continue
            cpp_lines.append(f"    gert::Shape* {name}_shape = context->GetOutputShape({output_idx});")
            for dim in shape:
                if isinstance(dim, Var):
                    cpp_lines.append(f"    {name}_shape->AppendDim({dim.name});")
                else:
                    cpp_lines.append(f"    {name}_shape->AppendDim({dim});")
            output_idx += 1
        cpp_lines.append("    return GRAPH_SUCCESS;")
        cpp_lines.append("}")

        cpp_lines.append("")
        cpp_lines.append("static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)")
        cpp_lines.append("{")
        output_idx = 0
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, GMTensor):
                if bound_val not in output_gmtensors:
                    continue
            elif isinstance(bound_val, GMTensorList):
                if bound_val not in output_gmtensor_lists:
                    continue
            else:
                continue
            ge_dt = _dtype_to_ge(bound_val.dtype)
            cpp_lines.append(f"    context->SetOutputDataType({output_idx}, {ge_dt});")
            output_idx += 1
        cpp_lines.append("    return GRAPH_SUCCESS;")
        cpp_lines.append("}")
        cpp_lines.append("}")

        cpp_lines.extend(
            [
                "",
                "namespace ops {",
                f"class {op_name} : public OpDef {{",
                "public:",
                f"    explicit {op_name}(const char* name) : OpDef(name)",
                "    {",
            ]
        )

        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, GMTensorList):
                ge_dt = _dtype_to_ge(bound_val.dtype)
                op_def_method = "Output" if bound_val in output_gmtensor_lists else "Input"
                cpp_lines.extend(
                    [
                        f'        this->{op_def_method}("{name}")',
                        "            .ParamType(DYNAMIC)",
                        f"            .DataType({{{ge_dt}}})",
                        "            .Format({ge::FORMAT_ND})",
                        "            .UnknownShapeFormat({ge::FORMAT_ND});",
                    ]
                )
                continue
            if not isinstance(bound_val, GMTensor):
                continue
            ge_dt = _dtype_to_ge(bound_val.dtype)
            if bound_val in output_gmtensors:
                cpp_lines.extend(
                    [
                        f'        this->Output("{name}")',
                        "            .ParamType(REQUIRED)",
                        f"            .DataType({{{ge_dt}}})",
                        "            .Format({ge::FORMAT_ND})",
                        "            .UnknownShapeFormat({ge::FORMAT_ND});",
                    ]
                )
            else:
                cpp_lines.extend(
                    [
                        f'        this->Input("{name}")',
                        "            .ParamType(REQUIRED)",
                        f"            .DataType({{{ge_dt}}})",
                        "            .Format({ge::FORMAT_ND})",
                        "            .UnknownShapeFormat({ge::FORMAT_ND});",
                    ]
                )

        for name in var_names:
            bound_val = self._last_bound_args.get(name, None)
            dtype = bound_val.dtype if isinstance(bound_val, Var) else None
            attr_method = _attr_method(dtype)
            cpp_lines.extend(
                [
                    f'        this->Attr("{name}")',
                    "            .AttrType(REQUIRED)",
                    f"            .{attr_method};",
                ]
            )

        cpp_lines.extend(
            [
                "        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);",
                "",
                "        this->AICore().SetTiling(optiling::TilingFunc);",
                "        OpAICoreConfig aicoreConfig;",
                '        this->AICore().AddConfig('
                f'"{compile_unit_for(globvars.device_type)}", aicoreConfig);',
            ]
        )
        cpp_lines.extend(
            [
                "    }",
                "};",
                "",
                f"OP_ADD({op_name});",
                "}",
                "",
            ]
        )
        with open(f"{self.name}.cpp", "w") as f:
            f.write("\n".join(cpp_lines))

    def generate_op_project(self, path: str, cann_path: str) -> None:
        if not isinstance(path, str):
            raise TypeError(f"path must be str, got: {type(path)}")
        if not isinstance(cann_path, str):
            raise TypeError(f"cann_path must be str, got: {type(cann_path)}")
        resources_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "resources"))
        device_type = getattr(globvars, "device_type", "")
        tar_name = _custom_op_archive_name(device_type, cann_path)
        tar_path = os.path.join(resources_dir, tar_name)
        if not os.path.isfile(tar_path):
            raise FileNotFoundError(f"CustomOp archive not found: {tar_path}")
        preset_template = os.path.join(resources_dir, "CMakePresets.json")
        if not os.path.isfile(preset_template):
            raise FileNotFoundError(f"CMakePresets.json template not found: {preset_template}")
        dst = os.path.abspath(path)
        build_sh = os.path.join(dst, "build.sh")
        if os.path.exists(dst):
            if not os.path.isdir(dst):
                raise FileExistsError(f"Target path already exists and is not a directory: {dst}")
            # Non-empty but missing template files (e.g. partial delete): re-extract from archive.
            if os.path.isfile(build_sh):
                return
            if os.listdir(dst):
                shutil.rmtree(dst)
        os.makedirs(dst, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(dst)
        with open(preset_template, "r", encoding="utf-8") as f:
            preset_data = json.load(f)
        updated = False
        device_type = getattr(globvars, "device_type", "")
        try:
            compute_unit = compile_unit_for(device_type)
        except ValueError:
            compute_unit = None
        for preset in preset_data.get("configurePresets", []):
            cache_vars = preset.get("cacheVariables", {})
            asc_var = cache_vars.get("ASCEND_CANN_PACKAGE_PATH", None)
            if isinstance(asc_var, dict):
                asc_var["value"] = cann_path
                updated = True
            if compute_unit is not None:
                compute_var = cache_vars.get("ASCEND_COMPUTE_UNIT", None)
                if isinstance(compute_var, dict):
                    compute_var["value"] = compute_unit
        if not updated:
            raise ValueError("ASCEND_CANN_PACKAGE_PATH config not found")
        preset_out = os.path.join(dst, "CMakePresets.json")
        with open(preset_out, "w", encoding="utf-8") as f:
            json.dump(preset_data, f, indent=4)
            f.write("\n")

    @staticmethod
    def _resolve_custom_opp_path(custom_op_path: str) -> str:
        # normalized_path = custom_op_path.rstrip("/")
        # if normalized_path.endswith("/opp"):
        #     return normalized_path
        # if normalized_path == "":
        #     return "/opp"
        # return f"{normalized_path}/opp"
        return custom_op_path

    def run_sim(self, trace: Optional[str] = None) -> None:
        from dataclasses import replace

        from ..simulator import build_simulator, SimulatorConfig
        from ..simulator.trace import dump_chrome_trace

        program = self.build_simulator_program()
        config = self.resolve_simulator_config()
        if config is None:
            config = SimulatorConfig(trace_enabled=trace is not None)
        if trace is not None and not config.trace_enabled:
            config = replace(config, trace_enabled=True)
        bound_gmtensors = self._iter_bound_gmtensors()
        sim = build_simulator(config)
        try:
            sim._prepare(program)
            # Output buffers keep the store's 0xFF poison so that a lane the
            # kernel forgets to write shows up as NaN instead of as whatever
            # the caller happened to pass in.  A kernel that genuinely updates
            # its output in place reads the caller's data on hardware, so it
            # opts back in with ``_simulator_seed_outputs = True``.
            seed_outputs = bool(getattr(self, "_simulator_seed_outputs", False))
            output_gmtensors = set() if seed_outputs else self._sim_output_gmtensors()
            for gm_tensor in bound_gmtensors:
                if gm_tensor in output_gmtensors:
                    continue
                self._copy_gmtensor_data_into_sim(gm_tensor, sim.memory_store)
            sim._launch()
            sim._wait(program)
            sim._collect_failures()
            for gm_tensor in bound_gmtensors:
                self._copy_sim_tensor_back(gm_tensor, sim.memory_store)
            if trace is not None:
                dump_chrome_trace(trace, program.name, sim.collect_trace_events())
        finally:
            sim.shutdown()

    def _analyze_usage_for_simulator(self) -> None:
        from ..lowering import (analyze_usage, eliminate_duplicated_event_creation,
                                insert_auto_sync, split_instructions)
        instructions = getattr(self, "instructions", None)
        if not instructions:
            return

        uses_simt = kernel_uses_simt(self, instructions)
        cube_insts, vec_insts = split_instructions(instructions)
        cube_insts = eliminate_duplicated_event_creation(insert_auto_sync(cube_insts, mode="cube"))
        analyze_usage(cube_insts, f"{self.name}_cube" if self.name else None, uses_simt=uses_simt)
        vec_insts = eliminate_duplicated_event_creation(insert_auto_sync(vec_insts, mode="vec"))
        analyze_usage(vec_insts, f"{self.name}_vec" if self.name else None, uses_simt=uses_simt)

    def build_simulator_program(self):
        from ..simulator import build_kernel_program, KernelProgram

        builder = getattr(self, "_simulator_program_builder", None)
        if callable(builder):
            program = builder()
            if isinstance(program, KernelProgram):
                return program
        program = getattr(self, "_simulator_program", None)
        if isinstance(program, KernelProgram):
            return program
        self._analyze_usage_for_simulator()
        return build_kernel_program(self)

    def _has_control_flow_instructions(self) -> bool:
        _CF_OPNAMES = frozenset([
            "start_loop", "start_micro_loop", "end_loop", "break_loop", "continue_loop",
            "start_if", "start_elif", "start_else", "end_if",
            "enter_vec_scope", "end_vec_scope", "enter_cube_scope", "end_cube_scope",
            "GetCubeNum", "GetCubeIdx", "GetVecNum", "GetVecIdx", "GetSubBlockIdx",
            "create_varlist", "GetValueFrom", "SetValueTo",
            "call_micro",
            "call_simt",
            "cube_ready", "vec_ready", "wait_cube", "wait_vec",
            "allcube_ready", "allcube_wait", "allvec_ready", "allvec_wait",
            "intracore_allvec_ready", "intracore_allvec_wait",
        ])
        instructions = getattr(self, "instructions", None)
        if not instructions:
            return False
        for inst in instructions:
            opname = getattr(inst, "opname", "")
            if opname in _CF_OPNAMES:
                return True
        return False

    def resolve_simulator_config(self):
        from ..simulator import SimulatorConfig

        builder = getattr(self, "_simulator_config_builder", None)
        if callable(builder):
            config = builder()
            if config is None or isinstance(config, SimulatorConfig):
                return config
            raise TypeError(
                "kernel._simulator_config_builder must return SimulatorConfig or None"
            )
        config = getattr(self, "_simulator_config", None)
        if config is None or isinstance(config, SimulatorConfig):
            return config
        raise TypeError("kernel._simulator_config must be SimulatorConfig or None")

    def _iter_bound_gmtensors(self) -> List[GMTensor]:
        out: List[GMTensor] = []
        for value in self._last_bound_args.values():
            if isinstance(value, GMTensor):
                out.append(value)
            elif isinstance(value, GMTensorList):
                out.extend(value.items)
        return out

    def _sim_output_gmtensors(self) -> set:
        outputs = set()
        direct = getattr(self, "_last_output_gmtensors", None)
        if isinstance(direct, (set, frozenset)):
            outputs.update(direct)
        tensor_lists = getattr(self, "_last_output_gmtensor_lists", None)
        if isinstance(tensor_lists, (set, frozenset)):
            for tensor_list in tensor_lists:
                outputs.update(getattr(tensor_list, "items", []) or [])
        return outputs

    @staticmethod
    def _copy_gmtensor_data_into_sim(gm_tensor: GMTensor, store) -> None:
        import torch

        if gm_tensor.data is None:
            return
        name = getattr(gm_tensor, "name", None)
        if not isinstance(name, str) or name == "":
            return
        if not store.contains(name):
            return
        runtime_tensor = store.tensor(name)
        src = gm_tensor.data.detach().clone().contiguous().view(-1)
        dst = runtime_tensor.reshape(-1)
        dst.copy_(src.to(dtype=runtime_tensor.dtype, device=runtime_tensor.device))

    @staticmethod
    def _copy_sim_tensor_back(gm_tensor: GMTensor, store) -> None:
        import torch

        name = getattr(gm_tensor, "name", None)
        if not isinstance(name, str) or name == "":
            return
        if not store.contains(name):
            return
        runtime_tensor = store.tensor(name)
        gm_tensor.data = runtime_tensor.detach().clone().contiguous().view(-1)

    def _emit_kernel_sources(self, output_dir: str, debug_entry: bool = False,
                             target: Optional[str] = None) -> None:
        """Write this kernel's sources through the selected code-generation target.

        ``target`` defaults to ``globvars.target`` ("ascendc"). The backend is a
        property of the build, not of the kernel, so the same traced kernel can
        be emitted by more than one target.
        """
        if not isinstance(output_dir, str):
            raise TypeError(f"output_dir must be str, got: {type(output_dir)}")
        from ..targets import base as _targets

        _targets.get(target).emit_to_dir(self, output_dir, debug_entry=debug_entry)

    _SYSTEM_WORKSPACE_EXPR = "16 * 1024 * 1024"

    def _resolve_dyn_ubuf_size(self) -> int:
        """Bytes of dynamic UB a direct launch must ask the runtime for, 0 if none.

        Only a SIMT body needs this. AscendC's own static UB allocation is unaffected
        by the launch attribute - a direct-launched vec kernel reaches all 256 KB with
        the attribute absent - but SIMT addresses UB through the dynamic window, whose
        default is 8 KB. A SIMT kernel declaring more than that faults at launch.
        """
        from ..utils.capacity import SIMT_UB_CAP_KB, kernel_uses_simt

        device_type = getattr(globvars, "device_type", "")
        if not is_a5_family(device_type) or self.kernel_mode == "cube":
            return 0
        if not kernel_uses_simt(self):
            return 0
        return SIMT_UB_CAP_KB * 1024

    def generate_direct_launch(self, out_dir: str = "") -> Dict[str, Any]:
        """Emit the sources a direct ``<<<>>>`` kernel launch needs, and describe them.

        The direct-launch build skips the whole aclnn stack: no op_host, no tiling
        struct, no operator package to install. It reuses the *debug* kernel entry -
        the one whose scalars are real function parameters instead of fields read out
        of a GM tiling buffer - and wraps it in an ``extern "C"`` launcher that a host
        compiler can call. What comes back is the descriptor
        :class:`~easyasc.directlaunch.DirectLaunchManager` needs to write the plugin
        and the build: it is metadata about this kernel, not build policy.
        """
        if not isinstance(out_dir, str):
            raise TypeError(f"out_dir must be str, got: {type(out_dir)}")
        if not self._last_bound_args:
            raise RuntimeError("generate_direct_launch requires calling kernel first to bind arguments")
        self._validate_codegen_kernel_mode()

        sig = inspect.signature(self.func)
        param_names = list(sig.parameters.keys())

        tensor_params: List[str] = []
        scalar_params: List[Tuple[str, str]] = []
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, GMTensor):
                tensor_params.append(name)
            elif isinstance(bound_val, Var):
                if bound_val.dtype is Datatype.int:
                    scalar_params.append((name, "int"))
                elif bound_val.dtype is Datatype.float:
                    scalar_params.append((name, "float"))
                else:
                    raise ValueError(f"Var only supports int or float dtype, current: {bound_val.dtype}")
            elif isinstance(bound_val, GMTensorList):
                raise NotImplementedError(
                    "generate_direct_launch does not support GMTensorList arguments; "
                    "a list tensor reaches the kernel through an aclnn-built descriptor. "
                    "Use the aclnn path (TorchApiManager) for this kernel."
                )
            else:
                raise TypeError(
                    f"kernel arguments must be GMTensor or Var, "
                    f"current {name} type: {type(bound_val)}"
                )
        if not tensor_params:
            raise ValueError(f"kernel {self.name} requires at least one GMTensor argument")

        # One directory per kernel: several kernels share a manager's out_dir, and two
        # of them may well use micro modules of the same name but different bodies.
        source_dir = os.path.abspath(os.path.join(out_dir or self.name, "direct_launch", self.name))
        self._emit_kernel_sources(source_dir, debug_entry=True)

        resources_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "resources"))
        tensorutils_src = os.path.join(resources_dir, "tensorutils.h")
        if not os.path.isfile(tensorutils_src):
            raise FileNotFoundError(f"tensorutils.h not found: {tensorutils_src}")
        shutil.copy2(tensorutils_src, os.path.join(source_dir, "tensorutils.h"))

        launch_symbol = f"easyasc_launch_{self.name}"
        launch_params = (
            [f"void *{name}" for name in tensor_params]
            + ["void *workspace"]
            + [f"{ctype} {name}" for name, ctype in scalar_params]
            + ["uint32_t blockDim", "void *stream"]
        )
        launch_arg_names = tensor_params + ["workspace"] + [name for name, _ in scalar_params]
        launch_args = (
            [f"(GM_ADDR){name}" for name in tensor_params]
            + ["(GM_ADDR)workspace"]
            + [name for name, _ in scalar_params]
        )
        dyn_ubuf_bytes = self._resolve_dyn_ubuf_size()
        header = [
            "// Generated by EasyASC. The kernel definition is pulled into this",
            "// translation unit on purpose: a launch is lowered against the device binary",
            "// that the defining TU registers, so the launcher cannot be compiled apart",
            "// from it.",
            f'#include "{self.name}.cpp"',
            "",
        ]
        if dyn_ubuf_bytes:
            # `kernel<<<blockDim, l2ctrl, stream>>>` is the whole launch config the ASC
            # dialect exposes, and bisheng passes 0 for the dynamic UB size behind it -
            # a SIMT body then sees an 8 KB UB window and a kernel that declares more
            # faults at launch. There is no compile flag for it, so a SIMT kernel goes
            # through the runtime call directly, where the size is a launch attribute.
            # This is the same size the generated op_host asks for via SetDynUBufSize.
            body = [
                'extern "C" void ' + launch_symbol + "(" + ", ".join(launch_params) + ")",
                "{",
                "    void *args[] = {" + ", ".join(f"&{name}" for name in launch_arg_names) + "};",
                "    aclrtLaunchKernelAttr attr;",
                "    attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;",
                f"    attr.value.dynUBufSize = {dyn_ubuf_bytes}U;",
                "    aclrtLaunchKernelCfg cfg;",
                "    cfg.attrs = &attr;",
                "    cfg.numAttrs = 1;",
                f"    aclrtLaunchKernelWithArgsArray((void *){self.name}, blockDim, stream, &cfg, args);",
                "}",
            ]
            header.insert(4, "#include \"acl/acl_rt.h\"")
        else:
            body = [
                'extern "C" void ' + launch_symbol + "(" + ", ".join(launch_params) + ")",
                "{",
                f"    {self.name}<<<blockDim, nullptr, stream>>>({', '.join(launch_args)});",
                "}",
            ]
        launch_source = "\n".join(
            header + body + ["// Auto-generated code. Readability is not guaranteed", ""]
        )
        launch_path = os.path.join(source_dir, f"{self.name}_launch.cpp")
        with open(launch_path, "w", encoding="utf-8") as f:
            f.write(launch_source)

        device_type = getattr(globvars, "device_type", "")
        _, workspace_alloc_expr = self._workspace_alloc_exprs({name for name, _ in scalar_params})
        return {
            "name": self.name,
            "source_dir": source_dir,
            "kernel_source": launch_path,
            "launch_symbol": launch_symbol,
            "tensor_params": tensor_params,
            "scalar_params": scalar_params,
            "core_num": self._resolve_op_host_block_dim(device_type, self.kernel_mode),
            # Which engine `core_num` counts, so the direct-launch plugin can ask
            # the runtime for the same quantity instead of trusting the profile.
            "kernel_mode": self.kernel_mode,
            "block_dim_expr": self.block_dim if self.block_dim is not None else "coreNum",
            "workspace_alloc_expr": workspace_alloc_expr,
            "npu_arch": npu_arch_for(device_type),
            "dyn_ubuf_bytes": dyn_ubuf_bytes,
        }

    # Storage width of one workspace element. A workspace entry is a raw byte
    # region, so what matters is how wide the dtype is on GM, not how the kernel
    # reads it - the sub-byte and 8-bit float types all land on `uint8_t`.
    _WORKSPACE_STORAGE_CPP_TYPES = {
        "half": "uint16_t",
        "float": "float",
        "int": "int32_t",
        "int8_t": "int8_t",
        "uint8_t": "uint8_t",
        "int16_t": "int16_t",
        "uint16_t": "uint16_t",
        "uint32_t": "uint32_t",
        "uint64_t": "uint64_t",
        "int64_t": "int64_t",
        "float8_e4m3_t": "uint8_t",
        "float8_e5m2_t": "uint8_t",
        "hifloat8_t": "uint8_t",
        "bfloat16_t": "uint16_t",
    }

    def _workspace_alloc_exprs(self, var_name_set: Set[str]) -> Tuple[str, str]:
        """C++ text for (user workspace bytes, total bytes the caller must allocate).

        A launcher that allocates `workspace` itself - the debug `main.cpp` and the
        direct-launch plugin both do - has to reserve the AscendC library's system
        region ahead of the user area the same way the generated op_host does
        (`userWorkspaceSize + GetLibApiWorkSpaceSize()`). `split_workspace` hands out
        `GetUserWorkspace(workspace)`, i.e. it offsets past that region before
        writing, so an allocation sized to the user area alone runs off its own end.

        The headroom is unconditional. `GetUserWorkspace` ignores the pointer it
        is handed and returns the registered system base plus `RESERVED_WORKSPACE`,
        which is 16 MB on every `__NPU_ARCH__` EasyASC targets (2201 for the
        b-series / a3, 3510 for a5), and `split_workspace` emits that call on every
        device. A device-gated headroom would leave the launcher short by exactly
        that region.

        Both expressions are valid C++ in a scope where every name in
        `var_name_set` is an in-scope integer.
        """
        if not self.workspace_shapes:
            return "0", self._SYSTEM_WORKSPACE_EXPR

        expr_map, op_defined_names = self._build_workspace_expr_state(var_name_set)
        terms = []
        for entry in self.workspace_shapes:
            if not isinstance(entry, dict):
                raise TypeError(f"workspace entry must be dict, got: {type(entry)}")
            shape = entry.get("shape", None)
            dtype = entry.get("dtype", None)
            if not isinstance(shape, (list, tuple)):
                raise TypeError(f"workspace_shape must be list or tuple, got: {type(shape)}")
            if dtype is None:
                raise ValueError("workspace entry missing dtype")
            dtype_name = getattr(dtype, "name", None)
            if dtype_name not in self._WORKSPACE_STORAGE_CPP_TYPES:
                raise ValueError(f"Unsupported dtype for workspace size expression: {dtype_name}")
            storage_cpp_type = self._WORKSPACE_STORAGE_CPP_TYPES[dtype_name]
            factors = [
                self._workspace_value_to_expr(dim, expr_map, var_name_set, op_defined_names)
                for dim in shape
            ]
            factors = [factor for factor in factors if factor != "1"]
            if not factors:
                terms.append(f"sizeof({storage_cpp_type})")
            else:
                terms.append("*".join(factors) + f"*sizeof({storage_cpp_type})")
        user_expr = terms[0] if len(terms) == 1 else " + ".join(terms)
        return user_expr, self._SYSTEM_WORKSPACE_EXPR + " + " + user_expr

    def _generate_debug_main(self, output_dir: str, profile: bool = False) -> None:
        if not isinstance(output_dir, str):
            raise TypeError(f"output_dir must be str, got: {type(output_dir)}")
        if not isinstance(profile, bool):
            raise TypeError(f"profile must be bool, got: {type(profile)}")
        if not self._last_bound_args:
            raise RuntimeError("generate_debug requires calling kernel first to bind arguments")
        self._validate_codegen_kernel_mode()

        sig = inspect.signature(self.func)
        param_names = list(sig.parameters.keys())
        output_gmtensors = set()
        if isinstance(getattr(self, "_last_output_gmtensors", None), set):
            output_gmtensors = self._last_output_gmtensors

        var_params = []
        gmtensor_params = []
        gmtensor_list_params = []
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, Var):
                var_params.append((name, bound_val))
            elif isinstance(bound_val, GMTensor):
                gmtensor_params.append((name, bound_val))
            elif isinstance(bound_val, GMTensorList):
                gmtensor_list_params.append((name, bound_val))
            else:
                raise TypeError(
                    f"kernel arguments must be GMTensor, GMTensorList, or Var, "
                    f"current {name} type: {type(bound_val)}"
                )
        if gmtensor_list_params:
            raise NotImplementedError("generate_debug does not support GMTensorList yet; use generate()/OpExec instead")

        var_name_set = {name for name, _ in var_params}
        workspace_expr_map, workspace_op_defined_names = self._build_workspace_expr_state(var_name_set)
        output_names = {name for name, val in gmtensor_params if val in output_gmtensors}
        input_params = [(name, val) for name, val in gmtensor_params if name not in output_names]
        output_params = [(name, val) for name, val in gmtensor_params if name in output_names]
        input_list_params = list(gmtensor_list_params)

        def _var_cpp_type(var: Var) -> str:
            if var.dtype is Datatype.int:
                return "int"
            if var.dtype is Datatype.float:
                return "float"
            raise ValueError(f"Var only supports int or float dtype, current: {var.dtype}")

        def _storage_cpp_type(dtype) -> str:
            name = getattr(dtype, "name", None)
            mapping = {
                "half": "uint16_t",
                "float": "float",
                "int": "int32_t",
                "int8_t": "int8_t",
                "uint8_t": "uint8_t",
                "int16_t": "int16_t",
                "uint16_t": "uint16_t",
                "uint32_t": "uint32_t",
                "uint64_t": "uint64_t",
                "int64_t": "int64_t",
                "float8_e4m3_t": "uint8_t",
                "float8_e5m2_t": "uint8_t",
                "hifloat8_t": "uint8_t",
                "bfloat16_t": "uint16_t",
            }
            if name not in mapping:
                raise ValueError(f"Unsupported dtype for debug main.cpp: {name}")
            return mapping[name]

        def _dim_expr(dim) -> str:
            if isinstance(dim, bool):
                return str(int(dim))
            if isinstance(dim, int):
                return str(dim)
            if isinstance(dim, Var):
                if dim.name in var_name_set:
                    if dim.dtype is not Datatype.int:
                        raise ValueError(f"shape contains a non-int Var: {dim.name}")
                    return dim.name
                if isinstance(dim.value, bool):
                    return str(int(dim.value))
                if isinstance(dim.value, int):
                    return str(dim.value)
                raise ValueError(f"shape contains an unbound Var: {dim.name!r}")
            raise TypeError(f"shape elements must be int/bool/Var, got: {type(dim)}")

        def _product_expr(parts: List[str]) -> str:
            filtered = [part for part in parts if part != "1"]
            if not filtered:
                return "1"
            if len(filtered) == 1:
                return filtered[0]
            return "*".join(filtered)

        def _tensor_size_expr(gm_tensor: GMTensor) -> str:
            if not isinstance(gm_tensor.shape, (list, tuple)):
                raise TypeError(f"{gm_tensor.name} shape must be list/tuple, got: {type(gm_tensor.shape)}")
            elem_expr = _product_expr([_dim_expr(dim) for dim in gm_tensor.shape])
            storage_cpp_type = _storage_cpp_type(gm_tensor.dtype)
            if elem_expr == "1":
                return f"sizeof({storage_cpp_type})"
            return f"{elem_expr}*sizeof({storage_cpp_type})"

        workspace_size_expr, workspace_alloc_expr = self._workspace_alloc_exprs(var_name_set)
        block_dim = self._resolve_op_host_block_dim(getattr(globvars, "device_type", ""), self.kernel_mode)
        exec_args = [name for name, _ in gmtensor_params] + ["workspace"] + [name for name, _ in var_params]

        lines = [
            '#include "testmacros.h"',
            f'#include "aclrtlaunch_{self.name}.h"',
            "",
            "",
            "int32_t main(int32_t argc, char *argv[])",
            "{",
            f"    uint32_t blockDim = {block_dim};",
            "    ",
            "    // constants",
        ]

        for name, var in var_params:
            if var.value is None or not isinstance(var.value, (int, float)):
                raise ValueError(f"Var {name} value must be int or float, current: {type(var.value)}")
            lines.append(f"    {_var_cpp_type(var)} {name} = {self._format_var_decl_literal(var)};")
        lines.extend(
            [
                "    ",
                "    INIT_ACL();",
                "    ",
                "    // Define Tensors",
            ]
        )

        for name, val in gmtensor_params:
            lines.append(f"    DEFINE_VARIABLE({name}, {_tensor_size_expr(val)});")
        lines.append(f"    DEFINE_VARIABLE(workspace, {workspace_alloc_expr});")
        lines.extend(
            [
                "    ",
                "    // Copy input tensors",
            ]
        )

        for name, _ in input_params:
            lines.append(f"    COPY_VARIABLE({name});")

        run_args = ", ".join(exec_args)
        lines.extend(
            [
                "    ",
                "    // Run",
                f"    RUN_KERNEL({self.name}, {run_args});",
            ]
        )
        if profile:
            lines.extend(
                [
                    "    ",
                    "#ifndef NOSPEEDTEST",
                    f"    SPEED_TEST({self.name}, {run_args});",
                    "#endif",
                ]
            )

        lines.extend(
            [
                "    ",
                "    // Write Tensors",
                "    SYNC_STREAM();",
            ]
        )
        for name, _ in output_params:
            lines.append(f"    WRITE_VARIABLE({name});")
        if workspace_size_expr != "0":
            lines.append("    WRITE_VARIABLE(workspace);")

        lines.extend(
            [
                "    ",
                "    // End",
                "    END_ACL();",
                "    ",
                "    return 0;",
                "}",
                "// Auto-generated code. Readability is not guaranteed",
            ]
        )

        abs_output_dir = os.path.abspath(output_dir)
        os.makedirs(abs_output_dir, exist_ok=True)
        with open(os.path.join(abs_output_dir, "main.cpp"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _generate_debug_bashfiles(self, path: str, cannsim: bool = False) -> None:
        if not isinstance(path, str):
            raise TypeError(f"path must be str, got: {type(path)}")
        debug_workspace_path = os.path.abspath(os.path.join(path, "debug_workspace"))
        chipset = self._resolve_debug_chipset(getattr(globvars, "device_type", ""))
        # cannsim=True runs the CANN instruction simulator (`-r sim`) instead of real
        # NPU hardware (`-r npu`) -- convenient for validating on a sim-only host/VM.
        run_mode = "sim" if cannsim else "npu"

        script_dir = os.path.abspath(f"{path}_kernel_script")
        os.makedirs(script_dir, exist_ok=True)

        build_lines = [
            "#!/bin/bash",
            f"bash {debug_workspace_path}/build.sh -r {run_mode} -v {chipset}",
            "",
        ]
        with open(os.path.join(script_dir, "b.sh"), "w", encoding="utf-8") as f:
            f.write("\n".join(build_lines))

        run_lines = [
            "#!/bin/bash",
            f"bash {debug_workspace_path}/run.sh -r {run_mode} -v {chipset}",
            "",
        ]
        with open(os.path.join(script_dir, "r.sh"), "w", encoding="utf-8") as f:
            f.write("\n".join(run_lines))

    def generate(
        self,
        out_dir: str = "",
        cann_path: Optional[str] = None,
        custom_op_path: Optional[str] = None,
        profile: bool = False,
        cannsim: bool = False,
    ) -> None:
        if not isinstance(out_dir, str):
            raise TypeError(f"out_dir must be str, got: {type(out_dir)}")
        if out_dir == "":
            out_dir = self.name
        if not isinstance(profile, bool):
            raise TypeError(f"profile must be bool, got: {type(profile)}")
        if not isinstance(cannsim, bool):
            raise TypeError(f"cannsim must be bool, got: {type(cannsim)}")
        if cann_path is None:
            cann_path = os.getenv("ASCEND_HOME_PATH")
            if not cann_path:
                raise ValueError("cann_path is None and ASCEND_HOME_PATH is not set; please specify cann_path manually")
        if not isinstance(cann_path, str):
            raise TypeError(f"cann_path must be str, got: {type(cann_path)}")
        if custom_op_path is None:
            custom_op_path = cann_path
        if not isinstance(custom_op_path, str):
            raise TypeError(f"custom_op_path must be str, got: {type(custom_op_path)}")

        self.generate_op_project(out_dir, cann_path)

        abs_out_dir = os.path.abspath(out_dir)
        op_host_dir = os.path.join(abs_out_dir, "op_host")
        op_kernel_dir = os.path.join(abs_out_dir, "op_kernel")
        os.makedirs(op_host_dir, exist_ok=True)
        os.makedirs(op_kernel_dir, exist_ok=True)

        cwd = os.getcwd()
        try:
            os.chdir(op_host_dir)
            self.generate_op_host()
        finally:
            os.chdir(cwd)
        self._emit_kernel_sources(op_kernel_dir, debug_entry=False)

        resources_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "resources"))
        tensorutils_src = os.path.join(resources_dir, "tensorutils.h")
        if not os.path.isfile(tensorutils_src):
            raise FileNotFoundError(f"tensorutils.h not found: {tensorutils_src}")
        shutil.copy2(tensorutils_src, os.path.join(op_kernel_dir, "tensorutils.h"))
        self.generate_aclnn_test(
            f"{out_dir}_aclnn_test",
            cann_path=cann_path,
            custom_op_path=custom_op_path,
            profile=profile,
        )
        self.generate_bashfiles(
            out_dir,
            cann_path,
            custom_op_path=custom_op_path,
            profile=profile,
            cannsim=cannsim,
        )

    def generate_debug(
        self,
        out_dir: str = "",
        cann_path: Optional[str] = None,
        custom_op_path: Optional[str] = None,
        profile: bool = False,
        cannsim: bool = False,
    ) -> None:
        if not isinstance(out_dir, str):
            raise TypeError(f"out_dir must be str, got: {type(out_dir)}")
        if out_dir == "":
            out_dir = self.name
        if cann_path is not None and not isinstance(cann_path, str):
            raise TypeError(f"cann_path must be str or None, got: {type(cann_path)}")
        if custom_op_path is not None and not isinstance(custom_op_path, str):
            raise TypeError(f"custom_op_path must be str or None, got: {type(custom_op_path)}")
        if not isinstance(profile, bool):
            raise TypeError(f"profile must be bool, got: {type(profile)}")
        if not isinstance(cannsim, bool):
            raise TypeError(f"cannsim must be bool, got: {type(cannsim)}")

        abs_out_dir = os.path.abspath(out_dir)
        os.makedirs(abs_out_dir, exist_ok=True)
        debug_workspace = os.path.join(abs_out_dir, "debug_workspace")
        if os.path.exists(debug_workspace) and not os.path.isdir(debug_workspace):
            raise FileExistsError(f"debug workspace exists and is not a directory: {debug_workspace}")
        os.makedirs(debug_workspace, exist_ok=True)

        resources_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "resources"))
        debug_resources_dir = os.path.join(resources_dir, "debug")
        if not os.path.isdir(debug_resources_dir):
            raise FileNotFoundError(f"debug resources directory not found: {debug_resources_dir}")

        for filename in ("CMakeLists.txt", "build.sh", "run.sh", "data_utils.h", "testmacros.h"):
            src_path = os.path.join(debug_resources_dir, filename)
            if not os.path.isfile(src_path):
                raise FileNotFoundError(f"debug resource file not found: {src_path}")
            shutil.copy2(src_path, os.path.join(debug_workspace, filename))

        cmake_src = os.path.join(debug_resources_dir, "cmake")
        if not os.path.isdir(cmake_src):
            raise FileNotFoundError(f"debug cmake directory not found: {cmake_src}")
        shutil.copytree(cmake_src, os.path.join(debug_workspace, "cmake"), dirs_exist_ok=True)

        cmake_lists_path = os.path.join(debug_workspace, "CMakeLists.txt")
        with open(cmake_lists_path, "r", encoding="utf-8") as f:
            cmake_lists = f.read()
        cmake_lists = cmake_lists.replace("__KERNEL_NAME__", self.name)
        with open(cmake_lists_path, "w", encoding="utf-8") as f:
            f.write(cmake_lists)

        tensorutils_src = os.path.join(resources_dir, "tensorutils.h")
        if not os.path.isfile(tensorutils_src):
            raise FileNotFoundError(f"tensorutils.h not found: {tensorutils_src}")
        shutil.copy2(tensorutils_src, os.path.join(debug_workspace, "tensorutils.h"))

        self._emit_kernel_sources(debug_workspace, debug_entry=True)
        self._generate_debug_main(debug_workspace, profile=profile)
        self._generate_debug_bashfiles(out_dir, cannsim=cannsim)

    def generate_aclnn_test(
        self,
        path: str,
        cann_path: Optional[str] = None,
        custom_op_path: Optional[str] = None,
        profile: bool = False,
    ) -> None:
        if not isinstance(path, str):
            raise TypeError(f"path must be str, got: {type(path)}")
        if cann_path is None:
            cann_path = os.getenv("ASCEND_HOME_PATH")
            if not cann_path:
                raise ValueError("cann_path is None and ASCEND_HOME_PATH is not set; please specify cann_path manually")
        if not isinstance(cann_path, str):
            raise TypeError(f"cann_path must be str, got: {type(cann_path)}")
        if custom_op_path is None:
            custom_op_path = cann_path
        if not isinstance(custom_op_path, str):
            raise TypeError(f"custom_op_path must be str, got: {type(custom_op_path)}")
        if not isinstance(profile, bool):
            raise TypeError(f"profile must be bool, got: {type(profile)}")
        resolved_custom_op_path = self._resolve_custom_opp_path(custom_op_path)

        abs_path = os.path.abspath(path)
        os.makedirs(abs_path, exist_ok=True)
        os.makedirs(os.path.join(abs_path, "input"), exist_ok=True)
        os.makedirs(os.path.join(abs_path, "output"), exist_ok=True)
        resources_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "resources"))
        macros_src = os.path.join(resources_dir, "macros.h")
        if not os.path.isfile(macros_src):
            raise FileNotFoundError(f"macros.h not found: {macros_src}")
        shutil.copy2(macros_src, os.path.join(abs_path, "macros.h"))
        parse_prof_src = os.path.join(resources_dir, "parse_prof.py")
        if not os.path.isfile(parse_prof_src):
            raise FileNotFoundError(f"parse_prof.py not found: {parse_prof_src}")
        shutil.copy2(parse_prof_src, os.path.join(abs_path, "parse_prof.py"))
        setup_aclnn_src = os.path.join(resources_dir, "setup_aclnn.py")
        if not os.path.isfile(setup_aclnn_src):
            raise FileNotFoundError(f"setup_aclnn.py not found: {setup_aclnn_src}")
        with open(setup_aclnn_src, "r", encoding="utf-8") as f:
            setup_lines = f.readlines()
        cann_path_literal = repr(cann_path)
        custom_op_path_literal = repr(resolved_custom_op_path)
        replaced_cann_path = False
        replaced_custom_op_path = False
        for idx, line in enumerate(setup_lines):
            stripped = line.lstrip()
            if stripped.startswith("ascend_toolkit_install_path=") or stripped.startswith("ascend_toolkit_install_path ="):
                setup_lines[idx] = f"ascend_toolkit_install_path = {cann_path_literal}\n"
                replaced_cann_path = True
                continue
            if stripped.startswith("custom_op_path=") or stripped.startswith("custom_op_path ="):
                setup_lines[idx] = f"custom_op_path = {custom_op_path_literal}\n"
                replaced_custom_op_path = True
        if not replaced_cann_path:
            raise ValueError("ascend_toolkit_install_path config not found in setup_aclnn.py")
        if not replaced_custom_op_path:
            raise ValueError("custom_op_path config not found in setup_aclnn.py")
        machine = platform.machine().lower()
        if machine in ("x86_64", "amd64"):
            arch_tag = "x86_64"
        elif machine in ("aarch64", "arm64"):
            arch_tag = "aarch64"
        else:
            raise ValueError(f"Unknown system architecture: {machine}")
        arch_token = f"{arch_tag}-linux"
        setup_lines = [
            line.replace("aarch64-linux", arch_token).replace("x86_64-linux", arch_token)
            for line in setup_lines
        ]
        with open(os.path.join(abs_path, "setup_aclnn.py"), "w", encoding="utf-8") as f:
            f.writelines(setup_lines)
        tensorx_src = os.path.join(resources_dir, "tensorx.h")
        if not os.path.isfile(tensorx_src):
            raise FileNotFoundError(f"tensorx.h not found: {tensorx_src}")
        with open(tensorx_src, "r", encoding="utf-8") as f:
            tensorx_lines = f.readlines()
        include_replaced = False
        for idx, line in enumerate(tensorx_lines):
            if line.lstrip().startswith('#include "cust_op_list.h"'):
                tensorx_lines[idx] = f'#include "aclnn_{self.name}.h"\n'
                include_replaced = True
                break
        if not include_replaced:
            raise ValueError('Missing #include "cust_op_list.h" in tensorx.h')
        with open(os.path.join(abs_path, "tensorx.h"), "w", encoding="utf-8") as f:
            f.writelines(tensorx_lines)
        if not self._last_bound_args:
            raise RuntimeError("generate_aclnn_test requires calling kernel first to bind arguments")
        sig = inspect.signature(self.func)
        param_names = list(sig.parameters.keys())
        output_gmtensors = set()
        if isinstance(getattr(self, "_last_output_gmtensors", None), set):
            output_gmtensors = self._last_output_gmtensors
        output_gmtensor_lists = set()
        if isinstance(getattr(self, "_last_output_gmtensor_lists", None), set):
            output_gmtensor_lists = self._last_output_gmtensor_lists

        var_params = []
        gmtensor_params = []
        gmtensor_list_params = []
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, Var):
                var_params.append((name, bound_val))
            elif isinstance(bound_val, GMTensor):
                gmtensor_params.append((name, bound_val))
            elif isinstance(bound_val, GMTensorList):
                gmtensor_list_params.append((name, bound_val))
            else:
                raise TypeError(
                    f"kernel arguments must be GMTensor, GMTensorList, or Var, "
                    f"current {name} type: {type(bound_val)}"
                )

        gmtensor_values = {val for _, val in gmtensor_params}
        for out in output_gmtensors:
            if out not in gmtensor_values:
                raise ValueError("Output GMTensor must come from kernel arguments")
        gmtensor_list_values = {val for _, val in gmtensor_list_params}
        for out in output_gmtensor_lists:
            if out not in gmtensor_list_values:
                raise ValueError("Output GMTensorList must come from kernel arguments")

        var_name_set = {name for name, _ in var_params}

        def _to_camel(name: str) -> str:
            parts = [p for p in name.split("_") if p]
            if not parts:
                return name
            return "".join(p[:1].upper() + p[1:] for p in parts)

        def _var_decl(name: str, var: Var) -> str:
            if var.dtype is None or var.value is None:
                raise ValueError(f"Var {name} has no valid dtype or value")
            if var.dtype is Datatype.int:
                ctype = "int"
            elif var.dtype is Datatype.float:
                ctype = "float"
            else:
                raise ValueError(f"Var {name} only supports int or float dtype, current: {var.dtype}")
            if not isinstance(var.value, (int, float)):
                raise ValueError(f"Var {name} value must be int or float, current: {type(var.value)}")
            return f"    {ctype} {name} = {self._format_var_decl_literal(var)};"

        def _tensorx_type(dtype) -> str:
            name = getattr(dtype, "name", None)
            mapping = {
                "half": "FP16",
                "float": "FP32",
                "float8_e4m3_t": "E4M3",
                "float8_e5m2_t": "E5M2",
                "bfloat16_t": "BF16",
                "int": "INT32",
                "int8_t": "INT8",
                "int16_t": "INT16",
                "int64_t": "INT64",
                "uint8_t": "UINT8",
                "uint16_t": "UINT16",
                "uint32_t": "UINT32",
                "uint64_t": "UINT64",
            }
            if name in ("int4", "hif8", "bool"):
                raise ValueError(f"Unsupported dtype: {name}")
            if name not in mapping:
                raise ValueError(f"dtype mapping not found: {name}")
            return mapping[name]

        def _dim_expr(dim) -> str:
            if isinstance(dim, int):
                return str(dim)
            if isinstance(dim, Var):
                if dim.name in var_name_set:
                    if dim.dtype is not Datatype.int:
                        raise ValueError(f"shape contains a non-int Var: {dim.name}")
                    return dim.name
                if isinstance(dim.value, int):
                    return str(dim.value)
                raise ValueError(f"shape contains an unbound Var: {dim.name!r}")
            raise TypeError(f"shape elements must be int or Var, got: {type(dim)}")

        def _shape_expr(shape) -> str:
            if not isinstance(shape, (list, tuple)):
                raise TypeError(f"shape must be list or tuple, got: {type(shape)}")
            return ", ".join(_dim_expr(dim) for dim in shape)

        output_names = {name for name, val in gmtensor_params if val in output_gmtensors}
        input_params = [(name, val) for name, val in gmtensor_params if name not in output_names]
        output_params = [(name, val) for name, val in gmtensor_params if name in output_names]
        output_list_names = {
            name for name, val in gmtensor_list_params if val in output_gmtensor_lists
        }
        input_list_params = [
            (name, val) for name, val in gmtensor_list_params if name not in output_list_names
        ]
        output_list_params = [
            (name, val) for name, val in gmtensor_list_params if name in output_list_names
        ]

        profile_pre_lines = []
        profile_post_lines = []
        if profile:
            template_src = os.path.join(resources_dir, "test.cpp")
            if not os.path.isfile(template_src):
                raise FileNotFoundError(f"test.cpp template not found: {template_src}")
            with open(template_src, "r", encoding="utf-8") as f:
                legacy_lines = f.readlines()

            def _extract_comment_block(anchor: str) -> list:
                for i, line in enumerate(legacy_lines):
                    if anchor in line:
                        start = i
                        while start - 1 >= 0 and legacy_lines[start - 1].lstrip().startswith("//"):
                            start -= 1
                        end = i
                        while end + 1 < len(legacy_lines) and legacy_lines[end + 1].lstrip().startswith("//"):
                            end += 1
                        return [ln.rstrip("\n") for ln in legacy_lines[start : end + 1]]
                return []

            profile_pre_lines = _extract_comment_block("aclprofInit")
            profile_post_lines = _extract_comment_block("aclprofStop")
            if not profile_pre_lines or not profile_post_lines:
                raise ValueError("Profiling commented block not found in legacy/test.cpp")
            def _uncomment_line(line: str) -> str:
                prefix, sep, rest = line.partition("//")
                if sep == "":
                    return line
                return f"{prefix}{rest.lstrip()}"
            profile_pre_lines = [_uncomment_line(line) for line in profile_pre_lines]
            profile_post_lines = [_uncomment_line(line) for line in profile_post_lines]

        lines = [
            "#include <iostream>",
            "#include <cstdio>",
            "#include <cstring>",
            "#include <vector>",
            "#include <fstream>",
            "#include <sys/stat.h>",
            '#include "tensorx.h"',
            '#include "acl/acl.h"',
        ]
        if profile:
            lines.append('#include "acl/acl_prof.h"')
        lines.extend(
            [
                '#include "macros.h"',
                "",
                "",
                "int main(int argc, char **argv)",
                "{",
                "    int32_t deviceId = 0;",
                "    aclrtStream stream = nullptr;",
                "    auto ret = aclInit(nullptr);",
                "    ret = aclrtSetDevice(deviceId);",
                "    ret = aclrtCreateStream(&stream);",
            ]
        )
        if profile and profile_pre_lines:
            lines.extend(profile_pre_lines)
        lines.extend(
            [
                "    ",
            "    printf(\"--> Initializing tensors...\\n\");",
            ]
        )

        for name, var in var_params:
            lines.append(_var_decl(name, var))
        if var_params:
            lines.append("    ")

        for name, val in input_params:
            tensorx_type = _tensorx_type(val.dtype)
            shape_expr = _shape_expr(val.shape)
            lines.append(f"    TensorX<{tensorx_type}> {name}({{{shape_expr}}});")
            lines.append(f"    {name}.initAll();")
            lines.append(f"    {name}.fillHostWithBinFile(\"./input/input_{name}.bin\");")
            lines.append(f"    {name}.copyToDevice();")
        for name, val in input_list_params:
            tensorx_type = _tensorx_type(val.dtype)
            # A tensor list may be heterogeneous; item_shape is only the
            # trace-time prototype. Hoisting the shape out of this loop gave
            # every item item0's shape, so the aclnn test read the wrong
            # number of elements for every item after the first.
            for item_idx, item in enumerate(val.items):
                item_name = f"{name}_item{item_idx}"
                shape_expr = _shape_expr(item.shape)
                lines.append(f"    TensorX<{tensorx_type}> {item_name}({{{shape_expr}}});")
                lines.append(f"    {item_name}.initAll();")
                lines.append(f"    {item_name}.fillHostWithBinFile(\"./input/input_{item_name}.bin\");")
                lines.append(f"    {item_name}.copyToDevice();")
        if input_params or input_list_params:
            lines.append("    ")

        for name, val in output_params:
            tensorx_type = _tensorx_type(val.dtype)
            shape_expr = _shape_expr(val.shape)
            lines.append(f"    TensorX<{tensorx_type}> {name}({{{shape_expr}}});")
            lines.append(f"    {name}.initAll();")
        for name, val in output_list_params:
            tensorx_type = _tensorx_type(val.dtype)
            for item_idx, item in enumerate(val.items):
                item_name = f"{name}_item{item_idx}"
                shape_expr = _shape_expr(item.shape)
                lines.append(f"    TensorX<{tensorx_type}> {item_name}({{{shape_expr}}});")
                lines.append(f"    {item_name}.initAll();")
        if output_params or output_list_params:
            lines.append("    ")

        for name, _ in gmtensor_params:
            lines.append(f"    aclTensor* {name}_acl = {name}.toAclTensor();")
        for name, val in input_list_params + output_list_params:
            if not val.items:
                raise ValueError(f"GMTensorList {name} has no bound items for aclnn test generation")
            for item_idx, _item in enumerate(val.items):
                item_name = f"{name}_item{item_idx}"
                lines.append(f"    aclTensor* {item_name}_acl = {item_name}.toAclTensor();")
            item_acl_names = ", ".join(f"{name}_item{item_idx}_acl" for item_idx in range(len(val.items)))
            lines.append(f"    std::vector<const aclTensor*> {name}_acl_items = {{{item_acl_names}}};")
            lines.append(
                f"    aclTensorList* {name}_acl = "
                f"aclCreateTensorList({name}_acl_items.data(), {name}_acl_items.size());"
            )
        if gmtensor_params or input_list_params or output_list_params:
            lines.append("    ")

        op_name = _to_camel(self.name)
        lines.append("    printf(\"--> Running OP...\\n\");")
        lines.append("    PREPARE_OP();")
        exec_args = []
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, GMTensor) and bound_val not in output_gmtensors:
                exec_args.append(f"{name}_acl")
            if isinstance(bound_val, GMTensorList) and bound_val not in output_gmtensor_lists:
                exec_args.append(f"{name}_acl")
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, Var):
                exec_args.append(name)
        for name in param_names:
            bound_val = self._last_bound_args.get(name, None)
            if isinstance(bound_val, GMTensor) and bound_val in output_gmtensors:
                exec_args.append(f"{name}_acl")
            if isinstance(bound_val, GMTensorList) and bound_val in output_gmtensor_lists:
                exec_args.append(f"{name}_acl")
        args_str = ", ".join(exec_args)
        if profile:
            lines.append("    for (int i=0; i<100; ++i){")
            lines.append(f"        EXECOP(aclnn{op_name}, stream, {args_str});")
            lines.append("    }")
        lines.append(f"    EXECOP(aclnn{op_name}, stream, {args_str});")
        lines.append("    RELEASE_OP_WORKSPACE(stream);")
        lines.append("    ")
        lines.append("    printf(\"--> Saving output tensors...\\n\");")
        for name, _ in output_params:
            lines.append(f"    {name}.copyToHost();")
            lines.append(f"    {name}.saveHostToBinFile(\"output/output_{name}.bin\");")
        for name, val in output_list_params:
            for item_idx, _item in enumerate(val.items):
                item_name = f"{name}_item{item_idx}"
                lines.append(f"    {item_name}.copyToHost();")
                lines.append(f"    {item_name}.saveHostToBinFile(\"output/output_{item_name}.bin\");")
        if gmtensor_params or input_list_params or output_list_params:
            lines.append("    ")
        for name, val in input_list_params + output_list_params:
            lines.append(f"    aclDestroyTensorList({name}_acl);")
            for item_idx, _item in enumerate(val.items):
                lines.append(f"    aclDestroyTensor({name}_item{item_idx}_acl);")
        for name, _ in gmtensor_params:
            lines.append(f"    aclDestroyTensor({name}_acl);")
        if profile and profile_post_lines:
            lines.append("    ")
            lines.extend(profile_post_lines)
        lines.append("    ")
        lines.append("    aclrtDestroyStream(stream);")
        lines.append("    aclrtResetDevice(deviceId);")
        lines.append("    aclFinalize();")
        lines.append("}")

        with open(os.path.join(abs_path, "test.cpp"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def generate_bashfiles(
        self,
        path: str,
        cann_path: str,
        custom_op_path: Optional[str] = None,
        profile: bool = False,
        cannsim: bool = False,
    ) -> None:
        if not isinstance(path, str):
            raise TypeError(f"path must be str, got: {type(path)}")
        if not isinstance(cann_path, str):
            raise TypeError(f"cann_path must be str, got: {type(cann_path)}")
        if custom_op_path is None:
            custom_op_path = cann_path
        if not isinstance(custom_op_path, str):
            raise TypeError(f"custom_op_path must be str, got: {type(custom_op_path)}")
        if not isinstance(profile, bool):
            raise TypeError(f"profile must be bool, got: {type(profile)}")
        if not isinstance(cannsim, bool):
            raise TypeError(f"cannsim must be bool, got: {type(cannsim)}")
        abs_path = os.path.abspath(path)
        abs_test_path = os.path.abspath(f"{path}_aclnn_test")
        abs_custom_op_path = os.path.abspath(custom_op_path)
        resolved_custom_op_path = os.path.abspath(self._resolve_custom_opp_path(custom_op_path))
        script_dir = os.path.abspath(f"{path}_kernel_script")
        os.makedirs(script_dir, exist_ok=True)
        repo_root = script_dir
        vendor_lib_abs = os.path.join(resolved_custom_op_path, "vendors", "customize", "op_api", "lib")

        def _rel_to_repo(abs_target: str) -> str:
            ap = os.path.abspath(abs_target)
            try:
                rel = os.path.relpath(ap, repo_root)
            except ValueError:
                return ap
            rel = rel.replace("\\", "/")
            if rel.startswith("../") or rel == "..":
                return ap
            return rel

        def _bash_dir_ref(abs_target: str) -> str:
            seg = _rel_to_repo(abs_target)
            if isinstance(seg, str) and len(seg) > 0 and seg.startswith("/"):
                return '"' + seg + '"'
            if seg == ".":
                return '"${EASYASC_ROOT}"'
            return '"${EASYASC_ROOT}/' + seg + '"'

        def _export_ld_library_path_with_vendor(abs_target: str) -> str:
            seg = _rel_to_repo(abs_target)
            if isinstance(seg, str) and len(seg) > 0 and seg.startswith("/"):
                return f'export LD_LIBRARY_PATH="{seg}:${{LD_LIBRARY_PATH:-}}"'
            if seg == ".":
                return 'export LD_LIBRARY_PATH="${EASYASC_ROOT}:${LD_LIBRARY_PATH:-}"'
            return f'export LD_LIBRARY_PATH="${{EASYASC_ROOT}}/{seg}:${{LD_LIBRARY_PATH:-}}"'

        def _to_camel(name: str) -> str:
            parts = [part for part in name.split("_") if part]
            if not parts:
                return name
            return "".join(part[:1].upper() + part[1:] for part in parts)

        camel_name = _to_camel(self.name)
        chipset = self._resolve_debug_chipset(getattr(globvars, "device_type", ""))
        kernel_proj_dir = _bash_dir_ref(abs_path)
        aclnn_test_dir = _bash_dir_ref(abs_test_path)
        install_root_dir = _bash_dir_ref(abs_custom_op_path)
        ld_library_export = _export_ld_library_path_with_vendor(vendor_lib_abs)
        customize_bin_abs = os.path.join(abs_custom_op_path, "vendors", "customize", "bin")
        customize_bin_dir = _bash_dir_ref(customize_bin_abs)

        env_header = [
            "#!/bin/bash",
            'EASYASC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"',
            ': "${ASCEND_HOME_PATH:=/usr/local/Ascend/cann}"',
            ': "${ASCEND_CUSTOM_OPP_PATH:=}"',
            "export ASCEND_CUSTOM_OPP_PATH",
            # Default the build's python (CANN opc invokes it for the kernel-binary
            # compile) to the easyasc-running interpreter, which has numpy + the opc
            # deps. Otherwise build.sh's bare `python3` may resolve to a system python
            # without numpy: opc then fails ("No module named 'numpy'") and emits no
            # kernel binary -> empty binary/<soc>/ -> CPack "binary/config: No such
            # file" -> b.sh exits 127. An explicit env var still overrides this.
            f': "${{EASYASC_PYTHON_BIN:={shlex.quote(os.path.dirname(os.path.abspath(sys.executable)))}}}"',
            'if [ -n "${EASYASC_PYTHON_BIN:-}" ]; then',
            '  export PATH="${EASYASC_PYTHON_BIN}:${PATH}"',
            "fi",
            'if [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then',
            "  # shellcheck source=/dev/null",
            '  source "${ASCEND_HOME_PATH}/bin/setenv.bash"',
            "fi",
        ]

        script_lines = env_header + [
            f"cd {kernel_proj_dir}",
            "bash build.sh",
            "cd build_out",
            f"for f in custom_*.run; do bash ./$f --install-path={install_root_dir}; done",
            "",
        ]
        with open(os.path.join(script_dir, "b.sh"), "w", encoding="utf-8") as f:
            f.write("\n".join(script_lines))
        run_cmd = "./test_aclnnop"
        if cannsim:
            run_cmd = f"cannsim record ./test_aclnnop -s {chipset}"
        run_lines = env_header + [
            f"CUSTOMIZE_BIN={customize_bin_dir}",
            'if [ -f "${CUSTOMIZE_BIN}/setenv.bash" ]; then',
            "  # shellcheck source=/dev/null",
            '  source "${CUSTOMIZE_BIN}/setenv.bash"',
            "fi",
            'if [ -f "${CUSTOMIZE_BIN}/set_env.bash" ]; then',
            "  # shellcheck source=/dev/null",
            '  source "${CUSTOMIZE_BIN}/set_env.bash"',
            "fi",
            ld_library_export,
            f"cd {aclnn_test_dir}",
            "python setup_aclnn.py",
            run_cmd,
        ]
        if profile:
            run_lines.append(f"python parse_prof.py {camel_name}")
        run_lines.append("")
        with open(os.path.join(script_dir, "r.sh"), "w", encoding="utf-8") as f:
            f.write("\n".join(run_lines))
