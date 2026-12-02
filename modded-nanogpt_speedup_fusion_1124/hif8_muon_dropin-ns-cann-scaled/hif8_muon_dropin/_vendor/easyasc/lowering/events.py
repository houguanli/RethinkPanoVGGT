"""Numeric ids for synchronisation events, allocated by lifetime.

EasyASC identifies an event by *name* (``_tmp_devent_valid_ubin_0``) and lets the
AscendC C++ template pick the hardware flag behind it, so nothing in the front
end ever counts ids. That works right up to the point where a second backend
needs numbers: PyPTO Pro's ``sync_src`` / ``sync_dst`` take an ``event_id``
directly, as does ``set_cross_core`` / ``wait_cross_core``.

The id space is small and the ceilings are enforced in three different places,
none of them where a kernel author would look:

  * intra-core pipe flags: ``[0, 7]``, checked in pypto's CCE backend
    (``type_converter.cpp``: ``CHECK(event_id >= 0 && event_id <= 7)``) — a C++
    assertion, so overflowing it aborts compilation rather than raising
  * cross-core flags: ``[0, 16)``, checked in ``system_ops._MAX_EVENT_ID``
  * tile-group mutexes: ``[0, 31]``, checked in pypto's buffer parser

and AscendC checks none of them, because its templates hand out their own ids.
So this pass is not only what makes the PyPTO Pro translation possible — it is
also the first place either backend can say "this kernel wants more flags than
the hardware has" instead of failing somewhere unrecognisable.

Ids are allocated per *channel* — the ordered ``(set_pipe, wait_pipe)`` pair —
because that is how the hardware scopes them. pypto's own matmul tests reuse
``event_id=0`` for MTE2->MTE1, MTE1->M and M->FIX inside one kernel, which is
what confirms the namespace is per pair rather than global.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# An event's class fixes how many buffer slots it rotates through, and each slot
# needs its own flag: a DEvent guarding a double buffer holds two at once.
EVENT_DEPTH = {"SEvent": 1, "DEvent": 2, "TEvent": 3, "QEvent": 4}
CREATE_OPS = {
    "create_sevent": "SEvent",
    "create_devent": "DEvent",
    "create_tevent": "TEvent",
    "create_qevent": "QEvent",
}
USE_OPS = ("event_set", "event_wait", "event_setall", "event_release")
# The raw AscendC primitives, where the kernel spells the id itself instead of
# letting a template allocate one. They share the hardware's namespace with the
# events above, so what they use has to be taken off this pass's table.
FLAG_OPS = ("setflag", "waitflag")


@dataclass(frozen=True)
class Channel:
    """An ordered pipe pair. Flag ids are scoped to one of these."""

    set_pipe: str
    wait_pipe: str

    def __str__(self) -> str:
        return f"{self.set_pipe}->{self.wait_pipe}"


@dataclass(frozen=True)
class Budget:
    """How many ids each kind of synchronisation has, per scope."""

    intra_flag: int = 8      # pypto CCE type_converter.cpp: event_id in [0, 7]
    cross_flag: int = 16     # pypto system_ops._MAX_EVENT_ID
    mutex: int = 32          # pypto _buffer_parser._validate_mutex_ids


class EventBudgetExceeded(RuntimeError):
    """A channel needs more flags at once than the hardware provides."""


@dataclass
class EventInfo:
    name: str
    kind: str
    channel: Channel
    depth: int
    preset: bool
    first_use: int = -1
    last_use: int = -1

    @property
    def used(self) -> bool:
        return self.first_use >= 0


@dataclass
class EventPlan:
    """Numeric ids for every event that is actually used.

    ``ids[name]`` has ``depth`` entries — slot *i* of the buffer the event
    guards uses ``ids[name][i]``. Which slot a given ``set``/``wait`` refers to
    is the emitter's problem, not this pass's: here we only guarantee that the
    slots of one event never collide, and that two events whose live ranges
    overlap never share an id on the same channel.
    """

    ids: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    events: Dict[str, EventInfo] = field(default_factory=dict)
    peak: Dict[Channel, int] = field(default_factory=dict)
    unused: List[str] = field(default_factory=list)

    def channel_of(self, name: str) -> Channel:
        return self.events[name].channel

    def slots(self, name: str) -> Tuple[int, ...]:
        return self.ids[name]


def _pipe_name(pipe) -> str:
    return getattr(pipe, "name", None) or str(pipe)


def _loop_ranges(instructions: Sequence) -> List[Tuple[int, int]]:
    """``(start, end)`` index pairs for every loop in the stream."""
    ranges: List[Tuple[int, int]] = []
    stack: List[int] = []
    for index, inst in enumerate(instructions):
        if inst.opname in ("start_loop", "start_micro_loop"):
            stack.append(index)
        elif inst.opname == "end_loop" and stack:
            ranges.append((stack.pop(), index))
    return ranges


def _extend_over_presets(events: Dict[str, EventInfo], instructions: Sequence) -> None:
    """A preset event is live for the whole synchronised region.

    Its arming and its drain are not instructions -- the AscendC template does
    them in a constructor and a destructor, and the PyPTO Pro emitter puts them
    at ``start_auto_sync`` and ``end_auto_sync``. So the stream shows uses only
    where the buffer is handed over, and an event whose handovers all sit in an
    early loop looks dead well before its drain runs. Sharing an id with a
    later event then crosses their presets: each one's arming is available to
    the other's wait.
    """
    starts = [i for i, inst in enumerate(instructions)
              if inst.opname == "start_auto_sync"]
    ends = [i for i, inst in enumerate(instructions)
            if inst.opname == "end_auto_sync"]
    if not starts or not ends:
        return
    first, last = min(starts), max(ends)
    for info in events.values():
        if info.used and info.preset:
            info.first_use = min(info.first_use, first)
            info.last_use = max(info.last_use, last)


def _extend_over_loops(events: Dict[str, EventInfo], instructions: Sequence) -> None:
    """Widen each event's live range to any loop that uses it.

    A linear scan sees the stream once; the hardware runs a loop body many
    times. An event used only inside an inner loop looks dead the moment that
    loop's text ends, so an event first used *after* it -- but inside the same
    outer loop -- inherits its ids, and on the next outer iteration the two are
    live together on one flag. The AscendC side never has this problem: its
    ``DEvent`` objects live for the enclosing C++ scope and ``AllocEventID``
    keeps their ids for that long.

    So a use anywhere inside a loop makes the event live for the whole loop, and
    for every loop enclosing it. Strictly more ids, never fewer.
    """
    ranges = _loop_ranges(instructions)
    for info in events.values():
        if not info.used:
            continue
        changed = True
        while changed:                      # an extension can reach further out
            changed = False
            for start, end in ranges:
                if info.first_use > end or info.last_use < start:
                    continue                # no use of this event in this loop
                if info.first_use > start or info.last_use < end:
                    info.first_use = min(info.first_use, start)
                    info.last_use = max(info.last_use, end)
                    changed = True


def collect_events(instructions: Iterable) -> Dict[str, EventInfo]:
    """Read every event out of a stream and record where it is live."""
    instructions = list(instructions)
    events: Dict[str, EventInfo] = {}
    for index, inst in enumerate(instructions):
        op = inst.opname
        if op in CREATE_OPS:
            val = inst.kwargs.get("val")
            if val is None:
                continue
            name = val.name
            events[name] = EventInfo(
                name=name,
                kind=CREATE_OPS[op],
                channel=Channel(_pipe_name(val.src_pipe), _pipe_name(val.dst_pipe)),
                depth=EVENT_DEPTH[CREATE_OPS[op]],
                preset=bool(getattr(val, "preset", False)),
            )
        elif op in USE_OPS:
            event = inst.kwargs.get("event")
            info = events.get(getattr(event, "name", None))
            if info is None:
                continue
            if info.first_use < 0:
                info.first_use = index
            info.last_use = index
    _extend_over_presets(events, instructions)
    _extend_over_loops(events, instructions)
    return events


def reserved_flag_ids(instructions: Iterable) -> Dict[Channel, "set"]:
    """Flag ids a kernel spells for itself, per channel.

    ``setflag``/``waitflag`` are the same hardware flags ``AllocEventID`` hands
    out, so a kernel that writes both -- one region synchronised by hand, one
    by ``auto_sync`` -- has two id sources on one namespace. A hand-written id
    is owned for the whole kernel (nothing here can see where the author
    considers it dead), so it is reserved for the whole kernel.
    """
    reserved: Dict[Channel, set] = {}
    for inst in instructions:
        if inst.opname not in FLAG_OPS:
            continue
        kw = inst.kwargs
        value = kw.get("event_id")
        value = getattr(value, "value", value)
        if not isinstance(value, int):
            continue                       # a runtime id reserves nothing here
        channel = Channel(_pipe_name(kw.get("src")), _pipe_name(kw.get("dst")))
        reserved.setdefault(channel, set()).add(value)
    return reserved


def allocate_events(instructions: Iterable, budget: Budget = Budget()) -> EventPlan:
    """Assign flag ids to the events in an already-synchronised stream.

    A linear scan over instruction order: an id returns to its channel's pool
    once the event holding it is past its last use, so two events that are never
    live together share. ``collect_events`` has already widened every live range
    over the loops that use it, which is what makes "past its last use" mean the
    same thing to this scan as it does to the hardware.
    """
    instructions = list(instructions)
    events = collect_events(instructions)
    plan = EventPlan(events=events)

    live: Dict[Channel, List[Tuple[int, str]]] = {}   # channel -> [(last_use, name)]
    free: Dict[Channel, List[int]] = {}
    next_id: Dict[Channel, int] = {}
    reserved = reserved_flag_ids(instructions)

    ordered = sorted((e for e in events.values() if e.used),
                     key=lambda e: (e.first_use, e.name))
    plan.unused = sorted(name for name, e in events.items() if not e.used)

    for info in ordered:
        channel = info.channel
        pool = free.setdefault(channel, [])
        holders = live.setdefault(channel, [])

        # Reclaim ids from events that are done by the time this one starts.
        still_live = []
        for last_use, name in holders:
            if last_use < info.first_use:
                pool.extend(plan.ids[name])
            else:
                still_live.append((last_use, name))
        holders[:] = still_live
        pool.sort()

        assigned: List[int] = []
        for _ in range(info.depth):
            if pool:
                assigned.append(pool.pop(0))
            else:
                nid = next_id.get(channel, 0)
                while nid in reserved.get(channel, ()):
                    nid += 1               # the kernel already owns that flag
                next_id[channel] = nid + 1
                assigned.append(nid)
        assigned.sort()
        plan.ids[info.name] = tuple(assigned)
        holders.append((info.last_use, info.name))

        in_use = sum(events[name].depth for _, name in holders)
        plan.peak[channel] = max(plan.peak.get(channel, 0), in_use)

    # A reserved id is live for the whole kernel, so it counts against the
    # channel's ceiling even on a channel this pass allocated nothing on.
    for channel, ids in reserved.items():
        plan.peak[channel] = plan.peak.get(channel, 0) + len(ids)

    _check_budget(plan, budget)
    return plan


def _check_budget(plan: EventPlan, budget: Budget) -> None:
    for channel, peak in sorted(plan.peak.items(), key=lambda kv: str(kv[0])):
        if peak <= budget.intra_flag:
            continue
        offenders = sorted(
            name for name, ids in plan.ids.items()
            if plan.events[name].channel == channel
        )
        raise EventBudgetExceeded(
            f"pipe channel {channel} needs {peak} flags at once but the hardware "
            f"has {budget.intra_flag} (event ids 0-{budget.intra_flag - 1}). "
            f"Events on this channel: {', '.join(offenders)}. "
            "Reduce the buffer depth, or shorten a buffer's live range so two "
            "events stop overlapping."
        )


def describe(plan: EventPlan) -> str:
    """One line per event; handy in a failure message or a debug dump."""
    lines = []
    for name in sorted(plan.ids):
        info = plan.events[name]
        preset = " preset" if info.preset else ""
        lines.append(f"{name}: {info.kind} {info.channel} "
                     f"ids={list(plan.ids[name])}{preset}")
    for channel, peak in sorted(plan.peak.items(), key=lambda kv: str(kv[0])):
        lines.append(f"# peak {channel}: {peak}")
    for name in plan.unused:
        lines.append(f"# unused: {name}")
    return "\n".join(lines)
