"""File emission for the CCE target.

Produces the same artifact set as ``KernelBase.dump_kernel`` -- ``<name>.cpp``
plus ``<name>_cube.h`` / ``<name>_vec.h`` -- with the CCE dialect's framing:

  * headers include ``tensorutils_cce.h`` instead of ``tensorutils.h`` (and
    never ``kernel_operator.h`` / ``lib/matmul_intf.h``);
  * the per-side function prologue has no TPipe -- events carry static ids and
    local tensors carry emission-time addresses, so only ``_offset`` remains;
  * the entry keeps the AscendC shape (KERNEL_TASK_TYPE_DEFAULT,
    SetSysWorkspaceForce on a5 workspaces, GET_TILING_DATA when not a debug
    entry, optional PIPE_ALL barrier, per-core dispatch) -- every referenced name is
    provided by tensorutils_cce.h, verified on-board in batch 0.
"""

from __future__ import annotations

from ... import globvars
from ...device_profile import is_a5_family


def emit_kernel_files(kernel, path: str, debug_entry: bool = False) -> None:
    from ...kernelbase.kernelbase import _comment_reset_cache_lines_for_codegen
    from ..ascendc.asc import translate_split
    from .handlers import cce_handlers_factory

    kernel._validate_codegen_kernel_mode()
    cube_code, vec_code = translate_split(
        kernel.instructions,
        kernel.name,
        external_var_names=kernel._external_var_names(),
        kernel_mode=kernel.kernel_mode,
        handlers_factory=cce_handlers_factory,
    )
    cube_code = _comment_reset_cache_lines_for_codegen(cube_code)
    vec_code = _comment_reset_cache_lines_for_codegen(vec_code)
    cube_code += '\n// Auto generated code. Readability is not guaranteed.'
    vec_code += '\n// Auto generated code. Readability is not guaranteed.'

    entry = kernel._collect_entry_params(debug_entry)
    if entry["gmtensor_lists"]:
        raise NotImplementedError(
            "cce target does not support GMTensorList yet (plan appendix A.4)")
    param_list = entry["param_list"]
    arg_list = entry["arg_list"]

    # Micro (@vf) headers: same-name files next to the kernel, emitted through
    # the CCE dialect (cce support header + cce handlers). Every file of a
    # micro-carrying kernel defines __CCE_MICRO_KERNEL__ BEFORE the first
    # include of tensorutils_cce.h so the CANN reg_compute interface headers
    # come in first and the compatibility blocks yield (batch 6).
    micros = sorted(kernel.used_micros, key=lambda m: m.name)
    for micro in micros:
        micro.gen_code(f"{micro.name}.h", include_header="tensorutils_cce.h",
                       handlers_factory=cce_handlers_factory, micro_define=True)
    micro_define = "#define __CCE_MICRO_KERNEL__\n" if micros else ""

    # SIMT (@simt) headers: SimtModule.render() is already bare (a __simt_vf__
    # function on raw pointers, no include of its own), so gen_code needs no
    # dialect arguments. The Simt:: names its body and the VF_CALL invocation
    # reference come from tensorutils_cce.h's __CCE_SIMT_KERNEL__ region
    # (batch 8), so every file of a simt-carrying kernel defines the marker
    # before the first include.
    simts = sorted(kernel.used_simts, key=lambda m: m.name)
    for simt_mod in simts:
        simt_mod.gen_code(f"{simt_mod.name}.h")
    simt_define = "#define __CCE_SIMT_KERNEL__\n" if simts else ""
    defines = micro_define + simt_define

    def _wrap(code: str, suffix: str) -> str:
        header = f'#pragma once\n{defines}#include "tensorutils_cce.h"\n'
        for micro in micros:
            header += f'#include "{micro.name}.h"\n'
        for simt_mod in simts:
            header += f'#include "{simt_mod.name}.h"\n'
        header += "\n"
        fn_name = f"{kernel.name}_{suffix}"
        body = code.strip("\n")
        if body:
            body = "\n".join(f"    {line}" if line else "" for line in body.splitlines())
            body += "\n"
        return (
            f"{header}__aicore__ inline void {fn_name}({param_list}) {{\n"
            f"    int _offset = 0;\n"
            f"{body}"
            f"}}\n"
        )

    active_modes = {
        "mix": {"cube", "vec"},
        "cube": {"cube"},
        "vec": {"vec"},
    }[kernel.kernel_mode]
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

    cpp_lines = ([defines.rstrip("\n")] if defines else []) + ['#include "tensorutils_cce.h"']
    if "cube" in active_modes:
        cpp_lines.append(f'#include "{path}_cube.h"')
    if "vec" in active_modes:
        cpp_lines.append(f'#include "{path}_vec.h"')
    cpp_lines.extend([
        "",
        "",
        f'extern "C" __global__ __aicore__ void {path}({entry["cpp_param_list"]}) {{',
        f"    KERNEL_TASK_TYPE_DEFAULT({kernel._resolve_kernel_task_type_literal(kernel.kernel_mode)});",
    ])
    if kernel.workspace_shapes and is_a5_family(getattr(globvars, "device_type", "")):
        cpp_lines.append("    AscendC::SetSysWorkspaceForce(workspace);")
    cpp_body = "\n".join(cpp_lines) + "\n"
    if not debug_entry:
        cpp_body += "    GET_TILING_DATA(tiling_data, tiling);\n"
    if getattr(kernel, "entry_barrier", True):
        cpp_body += "    PipeBarrier<PIPE_ALL>();\n"
    cpp_body += "".join(entry["tiling_vars"])
    if kernel.kernel_mode in ("mix", "cube"):
        cpp_body += (
            f"    if ASCEND_IS_AIC{{\n"
            f"        {kernel.name}_cube({arg_list});\n"
            f"    }}\n"
        )
    if kernel.kernel_mode in ("mix", "vec"):
        cpp_body += (
            f"    if ASCEND_IS_AIV{{\n"
            f"        {kernel.name}_vec({arg_list});\n"
            f"    }}\n"
        )
    cpp_body += "\n}\n"
    with open(f"{path}.cpp", "w") as f:
        f.write(cpp_body)
