"""Compatibility shim: ``easyasc.parser`` moved to ``easyasc.targets.ascendc``.

The package was never a parser — it is the AscendC/CCE C++ emitter, and it is now
one target among several (see ``easyasc.targets``). Existing code, tests and
notebooks import ``easyasc.parser.asc`` and friends, so every old module path is
aliased onto the real module *object* here.

Aliasing in ``sys.modules`` rather than re-exporting names matters: it keeps the
two paths pointing at one object, so private names resolve and
``monkeypatch.setattr("easyasc.parser.asc.split_instructions", ...)`` still
patches what the emitter actually calls.

New code should import from ``easyasc.targets.ascendc``.
"""

import sys as _sys

from ..targets import ascendc as _ascendc
from ..targets.ascendc import (  # noqa: F401
    asc,
    asc_autosync,
    asc_buffer_view_liveness,
    asc_handlers,
    asc_pruning,
    asc_utils,
    helper,
)
from ..targets.ascendc.asc_handlers import (  # noqa: F401
    atomic,
    common,
    core,
    cube,
    events,
    flow,
    math_ops,
    misc,
    pipe_ops,
    reinterpret,
    vec_binary,
    vec_cast,
    vec_compare,
    vec_datamove,
    vec_dupbrcb,
    vec_gatherscatter,
    vec_group,
    vec_mask,
)

_ALIASES = {
    "": _ascendc,
    ".asc": asc,
    ".asc_autosync": asc_autosync,
    ".asc_buffer_view_liveness": asc_buffer_view_liveness,
    ".asc_pruning": asc_pruning,
    ".asc_utils": asc_utils,
    ".helper": helper,
    ".asc_handlers": asc_handlers,
}
for _suffix, _module in _ALIASES.items():
    if _suffix:
        _sys.modules[__name__ + _suffix] = _module

# asc_handlers submodules are imported by path in a few tests.
for _name in ("atomic", "common", "core", "cube", "events", "flow", "math_ops",
              "misc", "pipe_ops", "reinterpret", "vec_binary", "vec_cast",
              "vec_compare", "vec_datamove", "vec_dupbrcb", "vec_gatherscatter",
              "vec_group", "vec_mask"):
    _sys.modules[f"{__name__}.asc_handlers.{_name}"] = getattr(asc_handlers, _name, None) \
        or _sys.modules[f"easyasc.targets.ascendc.asc_handlers.{_name}"]

del _sys, _ALIASES, _suffix, _module, _name
