"""The PyPTO Pro target — EasyASC instruction stream to ``@pl.jit`` source.

PyPTO Pro is the low-level tile DSL for 950PR/950DT: SPMD plus SIMD over UB
tiles, the same layer AscendC occupies, so the mapping from EasyASC is
op-for-op rather than a re-compilation.

Two things differ enough to shape the backend:

  * **Artifact shape.** AscendC writes ``_cube.h`` / ``_vec.h`` plus a header
    per ``@vf``; PyPTO Pro writes one module whose cube and vector halves are
    ``section_*`` blocks, and whose VFs are either functions in that module or
    inlined away entirely.
  * **Usable UB.** The framework reserves 8 KB of the vector core's 256 KB for
    its runtime, so a tile that AscendC accepts can overflow here. That is a
    property of the framework, not the silicon, which is why the subtraction
    lives in ``resources()`` rather than in ``globvars``.

Coverage spans both halves. The vector side maps elementwise chains, control
flow, whole-register reductions, mask logic and both synchronisation models;
the cube side maps ``mmad`` with its L0A/L0B operand staging, L0C accumulation
and ``fixpipe`` writeback, down to expanding ``matmul(splitn=)`` into one mmad
per sub-column. ``transpiler.UNSUPPORTED`` is the whole of what does not
travel.

Two of the lowerings are rewrites rather than transliterations, because the
literal form measured several times the cost of the whole operator on the 950:
the ``update_mask`` counter drops its clamp where the call site proves the trip
count (``exact_trip_counters``), and a mask written only by mask logic stays in
its unsqueezed register form until the mask is used as a mask
(``plan_mask_deferrals``). Both are bit-exact; both fall back to the literal
form when the proof does not hold. ``transpile`` reports every unmapped opcode rather than
guessing, and raises outright for the handful the target genuinely cannot
express (SIMT, strided multi-dimensional DMA), because a dropped instruction
leaves source that compiles and computes the wrong thing.
"""

from __future__ import annotations

from ..base import ResourceLimits, register
from . import transpiler  # noqa: F401


class PyptoTarget:
    """Emits a single PyPTO Pro module per kernel."""

    name = "pypto"

    # The pypto runtime keeps part of UB for itself; the rest is the tile budget.
    # 950PR/950DT: 253952 B usable of 262144 B
    # (pypto platform_config/950PR_957x.ini: ub_size=253952).
    FRAMEWORK_UB_RESERVED = 8 * 1024

    def resources(self) -> ResourceLimits:
        from ... import globvars

        kb = 1024
        return ResourceLimits(
            ub=max(0, int(globvars.ub_cap * kb) - self.FRAMEWORK_UB_RESERVED),
            l1=int(globvars.l1_cap * kb),
            l0a=int(globvars.l0a_cap * kb),
            l0b=int(globvars.l0b_cap * kb),
            l0c=int(globvars.l0c_cap * kb),
            bt=int(globvars.bt_cap * kb),
        )

    def emit(self, kernel, *, debug_entry: bool = False) -> dict:
        """One ``<kernel>.py`` holding the ``@pl.jit`` function and its VFs."""
        source, gaps, _gm, _var, ub = transpiler.transpile(
            kernel, list(kernel.used_micros), f"{kernel.name}_pp")
        if gaps:
            raise NotImplementedError(
                f"{kernel.name}: no PyPTO Pro mapping for "
                + "; ".join(sorted(set(gaps)))
            )
        limit = self.resources().ub
        if ub > limit:
            raise ValueError(
                f"{kernel.name}: the PyPTO Pro lowering needs {ub} B of UB, but "
                f"only {limit} B are usable — the pypto runtime reserves "
                f"{self.FRAMEWORK_UB_RESERVED} B of the core's UB. The Membase "
                "lowering can need scratch tiles the register path did not, so a "
                "tile that is legal under AscendC may not be legal here."
            )
        return {f"{kernel.name}.py": source}

    def emit_to_dir(self, kernel, output_dir: str, *, debug_entry: bool = False) -> None:
        import os

        os.makedirs(os.path.abspath(output_dir), exist_ok=True)
        for name, text in self.emit(kernel, debug_entry=debug_entry).items():
            with open(os.path.join(output_dir, name), "w", encoding="utf-8") as fh:
                fh.write(text)


TARGET = register(PyptoTarget())
