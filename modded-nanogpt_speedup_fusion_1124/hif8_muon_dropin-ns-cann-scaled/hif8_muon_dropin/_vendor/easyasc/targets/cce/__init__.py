"""The CCE target -- bare-metal C++ emission for the a5 family.

Same instruction stream, same lowering/autosync/pruning as the AscendC target;
only the emitted product changes: address-space pointers instead of
LocalTensor/TPipe, compile-time event ids instead of AllocEventID, compiler
intrinsics instead of the AscendC API surface. Artifacts keep the AscendC
shape (``<name>.cpp`` + ``_cube.h``/``_vec.h``) and enter the same
ccec/bisheng build pipeline.

Switch with ``globvars.target = "cce"``. a5-only by design (plan R1): any
other device family raises.
"""

from __future__ import annotations

import os
import shutil

from ..base import ResourceLimits, register


class CceTarget:
    """Writes bare-CCE sources: the kernel .cpp plus one header per side."""

    name = "cce"

    def resources(self) -> ResourceLimits:
        # Same full-device budget as AscendC: CCE reserves nothing for a
        # framework runtime (there is none).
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

    def _check_supported(self, kernel) -> None:
        from ... import globvars
        from ...device_profile import is_a5_family

        device = getattr(globvars, "device_type", "")
        if not is_a5_family(device):
            raise NotImplementedError(
                f"cce target supports the a5 family only (950/950pr), got device_type={device!r}")

    def emit_to_dir(self, kernel, output_dir: str, *, debug_entry: bool = False) -> None:
        from .emit import emit_kernel_files

        self._check_supported(kernel)
        abs_output_dir = os.path.abspath(output_dir)
        os.makedirs(abs_output_dir, exist_ok=True)
        cwd = os.getcwd()
        try:
            os.chdir(abs_output_dir)
            emit_kernel_files(kernel, kernel.name, debug_entry=debug_entry)
        finally:
            os.chdir(cwd)
        # The generated sources include "tensorutils_cce.h"; ship it alongside
        # so any project directory (debug workspace, op_kernel) is complete.
        resources_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "resources"))
        src = os.path.join(resources_dir, "tensorutils_cce.h")
        if not os.path.isfile(src):
            raise FileNotFoundError(f"tensorutils_cce.h not found: {src}")
        shutil.copy2(src, os.path.join(abs_output_dir, "tensorutils_cce.h"))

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


TARGET = register(CceTarget())
