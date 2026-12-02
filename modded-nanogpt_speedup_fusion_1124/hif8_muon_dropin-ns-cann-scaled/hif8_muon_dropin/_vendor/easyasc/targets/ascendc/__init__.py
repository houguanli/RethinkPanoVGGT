"""The AscendC / CCE C++ target — EasyASC's original and default backend.

This package was ``easyasc.parser`` until the code-generation targets were split
apart; it never parsed anything, it emits C++. ``easyasc.parser`` still resolves
to these same module objects, see the shim there.
"""

from __future__ import annotations

import os

from ..base import ResourceLimits, register


class AscendCTarget:
    """Writes AscendC sources: one header per ``@vf`` / SIMT module, plus the kernel."""

    name = "ascendc"

    def resources(self) -> ResourceLimits:
        # AscendC gets the device's on-chip memory in full; nothing is held back
        # for a framework runtime the way PyPTO Pro holds back part of UB.
        from ... import globvars

        kb = 1024
        return ResourceLimits(
            ub=int(globvars.ub_cap * kb),
            l1=int(globvars.l1_cap * kb),
            l0a=int(globvars.l0a_cap * kb),
            l0b=int(globvars.l0b_cap * kb),
            l0c=int(globvars.l0c_cap * kb),
            bt=int(globvars.bt_cap * kb),
        )

    def emit_to_dir(self, kernel, output_dir: str, *, debug_entry: bool = False) -> None:
        """Write every source this kernel needs into ``output_dir``.

        The emitters write relative to the process working directory, so the
        chdir is part of the contract rather than an accident.
        """
        abs_output_dir = os.path.abspath(output_dir)
        os.makedirs(abs_output_dir, exist_ok=True)
        cwd = os.getcwd()
        try:
            os.chdir(abs_output_dir)
            for micro in kernel.used_micros:
                micro.gen_code(f"{micro.name}.h")
            for simt_mod in kernel.used_simts:
                simt_mod.gen_code(f"{simt_mod.name}.h")
            kernel.dump_kernel(kernel.name, debug_entry=debug_entry)
        finally:
            os.chdir(cwd)

    def emit(self, kernel, *, debug_entry: bool = False) -> dict:
        """Artifacts as {filename: text}, for callers that do not want a directory."""
        import tempfile

        out = {}
        with tempfile.TemporaryDirectory() as tmp:
            self.emit_to_dir(kernel, tmp, debug_entry=debug_entry)
            for name in sorted(os.listdir(tmp)):
                path = os.path.join(tmp, name)
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as fh:
                        out[name] = fh.read()
        return out


TARGET = register(AscendCTarget())
