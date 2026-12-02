"""The code-generation target interface and its registry.

A target turns one traced kernel into artifacts. The interface is deliberately
*artifact-shaped* rather than string-shaped, because the backends do not agree
on how many files a kernel is: AscendC emits a ``_cube.h`` and a ``_vec.h`` plus
one header per ``@vf``, while PyPTO Pro emits a single module whose cube and
vector halves are two ``section_*`` blocks and whose VFs are either inlined or
functions in that same module.

``emit`` is also not named ``emit_source`` on purpose. A backend is allowed to
hand back something it built rather than text it rendered — PyPTO Pro may
eventually construct an ``ir.Program`` directly instead of printing Python — and
only the value type changes, not the shape of the call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Protocol, runtime_checkable


@dataclass(frozen=True)
class ResourceLimits:
    """On-chip capacity a target can actually hand to a kernel, in bytes.

    This is *not* the device datasheet. The same silicon offers different
    budgets to different programming frameworks: AscendC gets the whole 256 KB
    of UB on a 950 vector core, while PyPTO Pro reserves part of it for its own
    runtime. Targets therefore derive these from ``globvars`` minus whatever
    their framework keeps, and say so in the subtraction rather than hard-coding
    the difference.
    """

    ub: int
    l1: int = 0
    l0a: int = 0
    l0b: int = 0
    l0c: int = 0
    bt: int = 0


@runtime_checkable
class Target(Protocol):
    """What ``KernelBase`` needs from a backend."""

    name: str

    def resources(self) -> ResourceLimits:
        ...

    def emit(self, kernel, *, debug_entry: bool = False) -> Dict[str, object]:
        """Artifacts for one traced kernel, keyed by relative filename."""
        ...


_REGISTRY: Dict[str, "Target"] = {}


def register(target: "Target") -> "Target":
    """Add a target under its ``name``; returns it so it can decorate a class."""
    name = getattr(target, "name", None)
    if not name:
        raise ValueError("target must carry a non-empty name")
    if name in _REGISTRY and _REGISTRY[name] is not target:
        raise ValueError(f"target {name!r} is already registered")
    _REGISTRY[name] = target
    return target


def get(name: str | None = None) -> "Target":
    """Resolve a target by name, defaulting to ``globvars.target``.

    Import is lazy so that registering a backend cannot pull the other one in.
    """
    from .. import globvars

    resolved = name or getattr(globvars, "target", "ascendc")
    if resolved not in _REGISTRY:
        if resolved == "ascendc":
            from . import ascendc as _ascendc          # noqa: F401  (registers on import)
        elif resolved == "pypto":
            from . import pypto as _pypto              # noqa: F401
        elif resolved == "cce":
            from . import cce as _cce                  # noqa: F401
    if resolved not in _REGISTRY:
        raise ValueError(
            f"unknown codegen target {resolved!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[resolved]


def available() -> list:
    return sorted(_REGISTRY)
