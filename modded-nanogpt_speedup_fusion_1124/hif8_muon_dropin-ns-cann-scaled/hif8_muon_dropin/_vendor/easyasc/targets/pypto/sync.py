"""EasyASC synchronisation instructions -> PyPTO Pro ``pl.system`` calls.

The two models line up primitive for primitive, which is why the bridge
translates sync rather than regenerating it:

    SEvent/DEvent<PIPE_A, PIPE_B>.set()   ->  pl.system.sync_src(set_pipe=A, wait_pipe=B, event_id=)
                                 .wait()  ->  pl.system.sync_dst(...)
    setflag(A, B, id) = set_flag(A,B,id)  ->  pl.system.sync_src(set_pipe=A, wait_pipe=B, event_id=id)
    waitflag(A, B, id)= wait_flag(A,B,id) ->  pl.system.sync_dst(...)
    CvMutex.ready()  = CUBE_READY(f, p)   ->  pl.system.set_cross_core(pipe=p, event_id=f)
            .wait()  = WAIT_CUBE(f, p)    ->  pl.system.wait_cross_core(pipe=p, event_id=f)
            .free()  = VEC_READY(f, p)    ->  set_cross_core  (the other direction)
            .lock()  = WAIT_VEC(f, p)     ->  wait_cross_core
    ALLCUBE_READY / ALLVEC_WAIT           ->  sync_all / CrossCoreSyncMode.INTER_BLOCK
    pipe barrier                          ->  bar_v / bar_m / bar_mte1 / bar_mte2 / bar_mte3 / bar_fix

The calls translate one to one. What does *not* appear in the EasyASC
instruction stream is the flag id: ``e.set()`` carries no number, because the
AscendC template owns one. From ``easyasc/resources/tensorutils.h``:

    template <pipe_t p1, pipe_t p2, bool preset>
    class DEvent{
        DEvent(){
            id1 = pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
            id2 = pipe_ptr->AllocEventID<GetHardEventByPipe(p1, p2)>();
            if constexpr (preset){ setall(); }
        }
        ~DEvent(){ if constexpr (preset){ release(); } }
        void wait(){ if (wait_cnt%2==0) wait_flag(p1,p2,id1);
                     else               wait_flag(p1,p2,id2); wait_cnt++; }
        void set() { if (set_cnt %2==0) set_flag (p1,p2,id1);
                     else               set_flag (p1,p2,id2); set_cnt++;  }
        void setall(){ set(); set(); }
        void release(){ for (int i=wait_cnt; i<set_cnt; ++i) wait(); }
    };

Everything this module does beyond the 1:1 call mapping is reproducing that
template, because a second backend cannot inherit it:

**Allocation.** ``AllocEventID`` hands out ids per hard event type, which is
derived from the pipe pair, and returns them at destruction.
``easyasc.lowering.events`` reproduces that scoping and lifetime, and enforces
the ceilings nobody else checks — 8 per pipe channel, and the dynamic codegen
path casts to ``event_t`` with no range check at all.

**Rotation.** ``set``/``wait`` alternate on their own call counters. We index by
``loop_var % depth`` instead, which is equivalent as long as each iteration
performs exactly one set and one wait of that event — checked by
``check_rotation``, because a second set per iteration would advance the
template's counter twice and ours once. The two need not agree on *which* slot
they start from: set and wait share the expression, so the pairing holds either
way, and a preset arms every slot so the first wait always finds one set.

**Preset.** ``setall()`` is ``set()`` per slot, so a preset event needs one
``sync_src`` per slot before the loop. PyPTO Pro flags start clear; omitting
this does not compute a wrong answer, it hangs on the first wait.

**Release.** The destructor drains the sets nobody consumed — for a preset event
over a balanced loop that is exactly the presets, one per slot. This is not
just fidelity: the allocator reuses an id once its event is dead, so a flag left
set would let a later, unrelated wait fall straight through.

Probed on hardware (``tmp/pypto_pro/kernels/b07_eventid_probe.py``): the module
level id table survives to the CCE backend as a real array
(``const int64_t EV_VALID_IN_0[] = {0, 1}; ... EV_VALID_IN_0[i]``), so the
rotation is a runtime lookup rather than something the parser folded away.
"""

from __future__ import annotations

from typing import Dict, List, Optional

# EasyASC's cross-core ops carry (flag_id, pipe). Which side sets and which
# waits is fixed by the opcode, not by an argument.
CROSS_CORE_SET = {
    "cube_ready": "INTRA_BLOCK",
    "vec_ready": "INTRA_BLOCK",
    "allcube_ready": "INTER_BLOCK",
    "allvec_ready": "INTER_BLOCK",
    "intracore_allvec_ready": "INTER_SUBBLOCK",
}
CROSS_CORE_WAIT = {
    "wait_cube": "INTRA_BLOCK",
    "wait_vec": "INTRA_BLOCK",
    "allcube_wait": "INTER_BLOCK",
    "allvec_wait": "INTER_BLOCK",
}
# EasyASC emits one `barrier` carrying the pipe; PyPTO Pro has a call per pipe.
BARRIER_FOR_PIPE = {
    "V": "bar_v", "M": "bar_m", "MTE1": "bar_mte1", "MTE2": "bar_mte2",
    "MTE3": "bar_mte3", "FIX": "bar_fix", "ALL": "bar_all",
}

# Creation produces no code of its own: an event becomes an id table, which
# declarations() emits once at module level.
CREATE_OPS = {"create_sevent", "create_devent", "create_tevent", "create_qevent"}
# The four calls that *use* an already-declared DEvent/SEvent. ``events_used``
# scans for these to learn which events one instruction stream touches.
USE_OPS = {"event_set", "event_wait", "event_setall", "event_release"}
# The raw AscendC flag primitives. An SEvent is a template around exactly these
# two calls, so they translate to the same pair -- the only difference is that
# the id is the kernel's to spell rather than the allocator's to hand out.
# ``easyasc.lowering.events.reserved_flag_ids`` keeps the two off each other.
FLAG_OPS = {"setflag": "sync_src", "waitflag": "sync_dst"}
# What the kernel wrote by hand, as against what auto_sync inserted: the
# SEvent family and the raw flags alike. ``events_only`` keeps these and drops
# the rest, which is what a kernel running under ``auto_mutex`` needs.
# Barriers and the cross-core mutexes stay on the main chain, which knows two
# things this class does not -- EasyASC reuses one mutex flag id for both
# directions (two physical spaces in AscendC, one event space here) and a
# CvMutex arms ``depth`` presets, which the main chain caps at the depth the
# kernel declared.
EVENT_OPS = USE_OPS | CREATE_OPS | set(FLAG_OPS)
SYNC_OPS = (
    EVENT_OPS | {"barrier"} | set(CROSS_CORE_SET) | set(CROSS_CORE_WAIT)
)


def events_used(instructions) -> set:
    """Names of the DEvent/SEvent objects one instruction stream touches."""
    used = set()
    for inst in instructions:
        if inst.opname in USE_OPS:
            name = getattr(inst.kwargs.get("event"), "name", None)
            if name:
                used.add(name)
    return used


def _pipe(value) -> str:
    return f"pl.PipeType.{getattr(value, 'name', None) or value}"


def _table_name(event_name: str) -> str:
    """A readable module-level identifier for an event's id table."""
    stem = event_name
    for prefix in ("_tmp_sevent_", "_tmp_devent_", "_tmp_tevent_", "_tmp_qevent_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    return "_EV_" + "".join(c if c.isalnum() else "_" for c in stem).upper()


def _counter_names(event_name: str):
    """The two runtime call counters an explicitly-counted event needs."""
    stem = _table_name(event_name)[len("_EV_"):]
    return "_EVC_" + stem + "_SET", "_EVC_" + stem + "_WAIT"


class SyncEmitter:
    """Turns synchronisation instructions into PyPTO Pro source lines.

    Holds no state about the kernel beyond the event plan; the caller supplies
    the enclosing loop variable, because that is what a rotating slot indexes.
    """

    def __init__(self, plan, gaps: Optional[List[str]] = None,
                 region_scoped: bool = True, events_only: bool = False):
        self.plan = plan
        # Under ``auto_mutex`` the tile-group hazards are PyPTO Pro's job and
        # only the events the *kernel itself* declared still need translating.
        # Barriers and the cross-core mutexes stay on the main chain there,
        # which knows two things this class does not: EasyASC reuses one mutex
        # flag id for both directions (they are two physical spaces in AscendC,
        # one event space here) and a CvMutex arms ``depth`` presets, which the
        # main chain caps at the depth the kernel declared.
        #
        # This is also the mode a kernel needs when it keeps ``auto_mutex`` for
        # tile-group rotation and still places its own intra-core handshakes:
        # SparseFlashAttention's dense schedules guard a lag-1 L1 slot and a
        # re-typed UB view across task iterations, neither of which tile-group
        # rotation can see.
        self.events_only = events_only
        self.gaps = gaps if gaps is not None else []
        self.tables: Dict[str, str] = {
            name: _table_name(name) for name in sorted(plan.ids)
        }
        # Where the constructor's ``setall()`` and the destructor's
        # ``release()`` go. A kernel with an ``auto_sync`` region puts them at
        # its boundaries, which is where they have always been emitted. A
        # kernel that places every handshake itself may have no region at all
        # -- MoeFinalizeRouting declares six preset SEvents around a
        # hand-written MTE2/V/MTE3 pipeline and wraps none of it -- and then
        # the arming has nowhere to be. PyPTO Pro flags start clear, so the
        # first ``wait`` blocked on a flag nobody had set and the 950 reported
        # a vector-core timeout: not a wrong number, a hang.
        self.region_scoped = region_scoped
        self.armed: List[str] = []
        # Events whose slot index cannot be the loop variable because their
        # ``set`` and ``wait`` sit under different branch guards. Filled by
        # ``check_rotation``; see its docstring.
        self.counted: List[str] = []
        self.declared: List[str] = []

    # ------------------------------------------------------------ declarations
    def declarations(self) -> List[str]:
        """Module-level id tables, one per event that needs more than one flag.

        Depth-1 events are inlined at the use site instead; a one-element array
        would only make the generated code harder to read.
        """
        lines = []
        for name, table in self.tables.items():
            ids = self.plan.ids[name]
            if len(ids) > 1:
                info = self.plan.events[name]
                lines.append(f"{table} = {list(ids)}"
                             f"  # {info.kind} {info.channel}")
        return lines

    def counter_decls(self, names=None) -> List[str]:
        """Zero the call counters of every explicitly-counted event.

        ``check_rotation`` marks an event as counted when its ``set`` and its
        ``wait`` sit under different branch guards, which is what a software
        pipeline looks like: the wait belongs to the prologue-bearing stage and
        the set to the epilogue-bearing one, so neither runs on every trip. The
        loop variable then indexes two different call sequences and the pairing
        slips by one -- a hang, not a wrong number.

        The AscendC template never had this problem because ``set`` and ``wait``
        alternate on counters of their own, so this reproduces those counters
        literally. ``setall()`` leaves ``set_cnt == depth``, which is ``0``
        modulo depth, so both start at zero.
        """
        lines = []
        for name in self.counted:
            if names is not None and name not in names:
                continue
            if name in self.declared:
                continue
            self.declared.append(name)
            for cnt in _counter_names(name):
                lines.append(f"{cnt} = 0")
        return lines

    def presets(self, names=None) -> List[str]:
        """``sync_src`` for every slot of every preset event.

        The template's constructor calls ``setall()``, which is ``set()`` once
        per slot. A PyPTO Pro flag starts clear, so without this the first wait
        blocks on a flag nobody ever sets.

        ``names`` restricts the arming to the events one section actually uses.
        A mix kernel's two sections are two programs and the region markers ride
        both, so without it a cube-pipe event (MTE1->MTE2) is armed on the
        vector core too -- on a pipe that core does not have.
        """
        lines = []
        for name in sorted(self.plan.ids):
            if names is not None and name not in names:
                continue
            if self.plan.events[name].preset and name not in self.armed:
                lines.extend(self._presets_for(name))
        return lines

    def _presets_for(self, name: str) -> List[str]:
        info = self.plan.events[name]
        return [f"pl.system.sync_src(set_pipe={_pipe(info.channel.set_pipe)}, "
                f"wait_pipe={_pipe(info.channel.wait_pipe)}, event_id={slot_id})"
                f"  # preset {name}"
                for slot_id in self.plan.ids[name]]

    def _releases_for(self, name: str) -> List[str]:
        info = self.plan.events[name]
        return [f"pl.system.sync_dst(set_pipe={_pipe(info.channel.set_pipe)}, "
                f"wait_pipe={_pipe(info.channel.wait_pipe)}, event_id={slot_id})"
                f"  # drain {name}"
                for slot_id in self.plan.ids[name]]

    def releases(self, names=None) -> List[str]:
        """Drain the presets nobody consumed — the template's destructor.

        ``release()`` waits ``set_cnt - wait_cnt`` times; over a balanced loop
        that is exactly the presets, one per slot, so the slot ids are emitted
        literally rather than rotated. This matters beyond fidelity: the
        allocator reuses an id once its event dies, and a flag left set would
        let the next event on that id skip its first wait.

        ``names`` is the section filter ``presets`` documents.
        """
        lines = []
        for name in sorted(self.plan.ids):
            if names is not None and name not in names:
                continue
            if self.plan.events[name].preset:   # only preset events are drained
                lines.extend(self._releases_for(name))
        return lines

    def pending_drains(self) -> List[str]:
        """Drain the events this emitter armed at their declaration.

        One line per slot, at the end of the kernel body, because that is
        where the declared object dies. Balanced either way the branch went:
        a loop that ran leaves the last ``set`` unconsumed, a branch that
        never touched the event leaves the preset, and both are one token.
        A flag left set outlives the launch on that core.
        """
        lines = []
        for name in self.armed:
            lines.extend(self._releases_for(name))
        return lines

    def check_rotation(self, instructions) -> List[str]:
        """Verify the one-set-one-wait-per-iteration assumption behind ``% depth``.

        The template alternates on its own call counters; we alternate on the
        loop variable. Those agree only while each iteration does exactly one
        set and one wait of the event. Anything else is reported rather than
        silently mis-paired — the failure would be a hang or a lost buffer, not
        a wrong number, so it is not something a numeric check would catch.
        """
        gaps: List[str] = []
        frames: List[Dict[str, List]] = []
        guards: List[tuple] = []
        branch_id = 0
        for inst in instructions:
            op = inst.opname
            if op == "start_loop":
                frames.append({})
            elif op == "start_if":
                branch_id += 1
                guards.append((branch_id, 0))
            elif op in ("start_elif", "start_else"):
                if guards:
                    guards[-1] = (guards[-1][0], guards[-1][1] + 1)
            elif op == "end_if":
                if guards:
                    guards.pop()
            elif op == "end_loop":
                if not frames:
                    continue
                for name, (sets, waits, sg, wg) in sorted(frames.pop().items()):
                    if len(self.plan.ids.get(name, ())) < 2:
                        continue              # depth 1 never rotates
                    if (sets, waits) != (1, 1):
                        gaps.append(
                            f"sync:{name} rotates on the loop variable but the body "
                            f"has {sets} set(s) and {waits} wait(s); the AscendC "
                            "template would advance its own counter instead")
                    elif sg != wg and name not in self.counted:
                        self.counted.append(name)
            elif op in ("event_set", "event_wait") and frames:
                name = getattr(inst.kwargs.get("event"), "name", None)
                if name is None:
                    continue
                counts = frames[-1].setdefault(name, [0, 0, None, None])
                slot = 0 if op == "event_set" else 1
                counts[slot] += 1
                counts[2 + slot] = tuple(guards)
        self.gaps.extend(gaps)
        return gaps

    # --------------------------------------------------------------- use sites
    def _slot(self, name: str, loop_var: Optional[str], is_set: bool) -> str:
        ids = self.plan.ids[name]
        if len(ids) == 1:
            return str(ids[0])
        if name in self.counted:
            cnt = _counter_names(name)[0 if is_set else 1]
            return f"{self.tables[name]}[{cnt} % {len(ids)}]"
        if loop_var is None:
            self.gaps.append(
                f"sync:{name} rotates {len(ids)} slots but is used outside a loop")
            return str(ids[0])
        return f"{self.tables[name]}[{loop_var} % {len(ids)}]"

    def translate(self, inst, loop_var: Optional[str]) -> Optional[List[str]]:
        """Lines for one instruction, or ``None`` if it is not a sync op."""
        op = inst.opname
        if op not in SYNC_OPS:
            return None
        if self.events_only and op not in EVENT_OPS:
            return None
        kw = inst.kwargs

        if op in CREATE_OPS:
            # The id table stands in for the declaration itself. What the
            # declaration also does, for a preset event, is arm every slot --
            # so with no region to hang that on, it belongs here, which is
            # exactly where ``DEvent``'s constructor does it.
            if self.region_scoped:
                return []
            event = kw.get("event") or kw.get("val")
            name = getattr(event, "name", None)
            lines = self.counter_decls({name} if name else set())
            if (name in self.plan.ids and self.plan.events[name].preset
                    and name not in self.armed):
                self.armed.append(name)
                lines.extend(self._presets_for(name))
            return lines

        if op in ("event_set", "event_wait"):
            event = kw.get("event")
            name = getattr(event, "name", None)
            if name not in self.plan.ids:
                self.gaps.append(f"sync:{op} on unallocated event {name!r}")
                return []
            info = self.plan.events[name]
            call = "sync_src" if op == "event_set" else "sync_dst"
            is_set = op == "event_set"
            lines = [f"pl.system.{call}(set_pipe={_pipe(info.channel.set_pipe)}, "
                     f"wait_pipe={_pipe(info.channel.wait_pipe)}, "
                     f"event_id={self._slot(name, loop_var, is_set)})"]
            if name in self.counted:
                cnt = _counter_names(name)[0 if is_set else 1]
                lines.append(f"{cnt} = {cnt} + 1")
            return lines

        if op in ("event_setall", "event_release"):
            # The template spells both in terms of set/wait, so an explicit one
            # in the stream is the same emission as the implicit constructor and
            # destructor calls: setall arms every slot, release drains them.
            event = kw.get("event")
            name = getattr(event, "name", None)
            if name not in self.plan.ids:
                self.gaps.append(f"sync:{op} on unallocated event {name!r}")
                return []
            return self._presets_for(name) if op == "event_setall" \
                else self._releases_for(name)

        if op in CROSS_CORE_SET or op in CROSS_CORE_WAIT:
            mode = CROSS_CORE_SET.get(op) or CROSS_CORE_WAIT[op]
            call = "set_cross_core" if op in CROSS_CORE_SET else "wait_cross_core"
            flag = kw.get("flag_id", kw.get("id", 0))
            return [f"pl.system.{call}(pipe={_pipe(kw.get('pipe'))}, "
                    f"event_id={flag}, sync_mode=pl.CrossCoreSyncMode.{mode})"]

        if op in FLAG_OPS:
            event_id = kw.get("event_id")
            value = getattr(event_id, "value", event_id)
            if not isinstance(value, int):
                # PyPTO Pro takes a runtime Expr here, but this emitter has no
                # scalar renderer -- say so rather than emit a Var's repr.
                self.gaps.append(
                    f"sync:{op} with a runtime event id ({event_id!r})")
                return []
            return [f"pl.system.{FLAG_OPS[op]}(set_pipe={_pipe(kw.get('src'))}, "
                    f"wait_pipe={_pipe(kw.get('dst'))}, event_id={value})"]

        if op == "barrier":
            pipe = getattr(kw.get("pipe"), "name", None) or "ALL"
            fn = BARRIER_FOR_PIPE.get(pipe)
            if fn is None:
                self.gaps.append(f"sync:barrier on pipe {pipe}")
                return []
            return [f"pl.system.{fn}()"]

        return []                                   # unreachable; SYNC_OPS is closed
