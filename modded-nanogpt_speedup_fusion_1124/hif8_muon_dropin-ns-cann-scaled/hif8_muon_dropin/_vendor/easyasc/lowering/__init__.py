"""Target-neutral passes over the EasyASC instruction stream.

Anything that is not a code-generation target — the simulator, ``KernelBase``,
a future PyPTO Pro backend — should reach for these passes *here*, not inside
``easyasc.targets.ascendc``. Before this module existed the simulator imported
``split_instructions`` and ``insert_auto_sync`` straight out of the C++ emitter,
which made the emitter load-bearing for code that never emits C++.

What belongs here: passes whose input and output are instruction streams or
analyses of them. What does not: anything that renders text.

Current state — the four passes below are canonical *by import path*, but they
are still re-exported from ``targets.ascendc`` rather than physically moved.
Two couplings have to be broken before the files can move, and both are real
work rather than a rename:

  * ``asc_utils.build_expr_state`` folds three-address code into expression
    strings, but bakes AscendC tokens into them (``"GetBlockNum()"`` and
    friends). ``insert_auto_sync`` uses it for analysis only, so the tokens are
    opaque to it — but a shared version has to take the token table as a
    parameter before a second target can use it.
  * ``asc_pruning`` parses *rendered* C++ blocks (``_parse_block``), so it is
    genuinely target-specific despite the neutral-sounding name, and
    ``asc_buffer_view_liveness`` inherits that coupling by importing from it.

Keeping the re-export means call sites can be written against the final layout
now, and the physical move later touches one file instead of every caller.

``events`` is the exception: it is new code and lives here outright, because
neither backend owned flag-id allocation before.
"""

from . import events  # noqa: F401
from ..targets.ascendc.asc import (  # noqa: F401
    analyze_usage,
    eliminate_duplicated_event_creation,
    split_instructions,
)
from ..targets.ascendc.asc_autosync import insert_auto_sync  # noqa: F401
from .events import Budget, EventBudgetExceeded, EventPlan, allocate_events  # noqa: F401


def has_cube_work(instructions) -> bool:
    """Does this stream contain anything that runs on a cube pipe?

    Not the same question as "is the cube side of ``split_instructions``
    empty". A ``mix`` kernel puts the shared preamble — buffer declarations,
    the auto-sync markers, ``inline`` comments — on *both* sides, so a purely
    vector kernel still gets a non-empty cube stream. Asking which opnames are
    cube stubs uses the same classification the splitter itself does.
    """
    from ..targets.ascendc.asc import _get_stub_opnames

    cube_ops, _vec_ops = _get_stub_opnames()
    return any(inst.opname in cube_ops for inst in instructions)


__all__ = [
    "Budget",
    "EventBudgetExceeded",
    "EventPlan",
    "allocate_events",
    "analyze_usage",
    "eliminate_duplicated_event_creation",
    "events",
    "has_cube_work",
    "insert_auto_sync",
    "split_instructions",
]
