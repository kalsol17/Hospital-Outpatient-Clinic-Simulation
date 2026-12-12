"""
From-scratch Three-Phase Activity Cycle Diagram (ACD) Simulation Engine
with Resource Shift Calendars and Common Random Numbers (CRN).

Reference: Choi & Kang (2013), Modeling and Simulation of Discrete-Event Systems, Ch. 6.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import numpy as np


MINUTES_PER_DAY = 24 * 60


@dataclass(frozen=True)
class ShiftWindow:
    """Daily shift window in minutes from midnight [start_min, end_min)."""

    start_min: int
    end_min: int

    def __post_init__(self) -> None:
        if not (0 <= self.start_min < self.end_min <= MINUTES_PER_DAY):
            raise ValueError(
                f"Invalid shift window [{self.start_min}, {self.end_min}); "
                "must satisfy 0 <= start < end <= 1440."
            )


@dataclass
class ShiftCalendar:
    """
    Defines recurring daily shifts (and optional operating days of week).
    day_of_week: 0=Mon .. 6=Sun. Defaults to Mon-Sat (0..5) or all days.
    """

    windows: List[ShiftWindow]
    active_days: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)  # Mon-Sat clinic schedule

    def is_active_day(self, day_idx: int) -> bool:
        return (day_idx % 7) in self.active_days

    def is_on_shift(self, t_min: float) -> bool:
        day_idx = int(t_min // MINUTES_PER_DAY)
        if not self.is_active_day(day_idx):
            return False
        tod = t_min % MINUTES_PER_DAY
        return any(w.start_min <= tod < w.end_min for w in self.windows)

    def daily_shift_minutes(self) -> int:
        """Return total scheduled minutes per active day across all shift windows."""
        return sum(w.end_min - w.start_min for w in self.windows)


@dataclass
class ResourceUnit:
    """A single resident entity (server) governed by a ShiftCalendar."""

    unit_id: str
    pool_name: str
    calendar: ShiftCalendar
    on_shift: bool = False
    busy: bool = False
    pending_off_shift: bool = False
    busy_since: Optional[float] = None
    on_shift_since: Optional[float] = None
    total_busy_time: float = 0.0
    total_on_shift_time: float = 0.0

    def start_shift(self, now: float) -> None:
        if not self.on_shift:
            self.on_shift = True
            self.pending_off_shift = False
            self.on_shift_since = now

    def end_shift(self, now: float) -> None:
        if not self.on_shift:
            return
        if self.busy:
            # Non-preemptive: complete current patient activity before going off shift
            self.pending_off_shift = True
        else:
            self._go_off_shift(now)

    def _go_off_shift(self, now: float) -> None:
        if self.on_shift_since is not None:
            self.total_on_shift_time += max(0.0, now - self.on_shift_since)
        self.on_shift = False
        self.pending_off_shift = False
        self.on_shift_since = None

    def acquire(self, now: float) -> None:
        self.busy = True
        self.busy_since = now

    def release(self, now: float) -> None:
        if self.busy and self.busy_since is not None:
            self.total_busy_time += max(0.0, now - self.busy_since)
        self.busy = False
        self.busy_since = None
        if self.pending_off_shift:
            self._go_off_shift(now)

    def finalize(self, horizon: float) -> None:
        if self.busy and self.busy_since is not None:
            self.total_busy_time += max(0.0, horizon - self.busy_since)
            self.busy_since = horizon
        if self.on_shift and self.on_shift_since is not None:
            self.total_on_shift_time += max(0.0, horizon - self.on_shift_since)
            self.on_shift_since = horizon


class ResourcePool:
    """Dead state holding resident resource units."""

    def __init__(self, name: str, units: List[ResourceUnit]) -> None:
        self.name = name
        self.units = units

    def acquire_idle(self, now: float) -> Optional[ResourceUnit]:
        for unit in self.units:
            if unit.on_shift and not unit.busy and not unit.pending_off_shift:
                unit.acquire(now)
                return unit
        return None

    def n_idle(self) -> int:
        return sum(
            1
            for u in self.units
            if u.on_shift and not u.busy and not u.pending_off_shift
        )

    def n_busy(self) -> int:
        return sum(1 for u in self.units if u.busy)

    def n_on_shift(self) -> int:
        return sum(1 for u in self.units if u.on_shift)

    def utilization(self, warmup: float = 0.0) -> float:
        # Note: if warmup > 0 is tracked via reset_stats(), totals reflect post-warmup
        total_on = sum(u.total_on_shift_time for u in self.units)
        total_busy = sum(u.total_busy_time for u in self.units)
        return (total_busy / total_on) if total_on > 0 else 0.0

    def reset_stats(self, now: float) -> None:
        for u in self.units:
            u.total_busy_time = 0.0
            u.total_on_shift_time = 0.0
            if u.busy:
                u.busy_since = now
            if u.on_shift:
                u.on_shift_since = now

    def summary(self) -> Dict[str, float]:
        """Return a snapshot of current resource pool counts and cumulative utilization."""
        return {
            "on_shift": float(self.n_on_shift()),
            "busy": float(self.n_busy()),
            "idle": float(self.n_idle()),
            "utilization": self.utilization(),
        }


class QueueNode:
    """Dead state (buffer/queue) holding waiting transient entities."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.items: Deque[Any] = deque()
        self.area_length: float = 0.0
        self.last_update: float = 0.0
        self.max_length: int = 0

    def _update_area(self, now: float) -> None:
        dt = now - self.last_update
        if dt > 0:
            self.area_length += len(self.items) * dt
            self.last_update = now

    def push(self, entity: Any, now: float) -> None:
        self._update_area(now)
        self.items.append(entity)
        if len(self.items) > self.max_length:
            self.max_length = len(self.items)

    def pop(self, now: float) -> Any:
        self._update_area(now)
        return self.items.popleft()

    def __len__(self) -> int:
        return len(self.items)

    def is_empty(self) -> bool:
        """Return True when no entities are currently waiting in this queue."""
        return len(self.items) == 0

    def reset_stats(self, now: float) -> None:
        self.area_length = 0.0
        self.last_update = now
        self.max_length = len(self.items)

    def avg_length(self, elapsed: float) -> float:
        return (self.area_length / elapsed) if elapsed > 0 else 0.0


@dataclass
class ConditionalActivity:
    """
    C-Event in Three-Phase ACD: starts whenever an entity is in `queue_name`,
    a resource unit is idle in `pool_name`, and `condition(engine)` holds.
    """

    name: str
    queue_name: str
    pool_name: str
    duration_fn: Callable[[Any, "ACDSimulator"], float]
    on_complete: Callable[[Any, "ACDSimulator"], None]
    condition: Optional[Callable[["ACDSimulator"], bool]] = None
    on_start: Optional[Callable[[Any, ResourceUnit, "ACDSimulator"], None]] = None
    priority: int = 0


@dataclass(order=True)
class ScheduledEvent:
    """Bound event (B-event) stored in the Future Event List (min-heap)."""

    time: float
    seq: int
    kind: str = field(compare=False)
    payload: Any = field(compare=False)


class CRNStreamManager:
    """Manages independent Common Random Number (CRN) numpy Generator streams."""

    def __init__(self, base_seed: int, stream_names: List[str]) -> None:
        root = np.random.SeedSequence(base_seed)
        children = root.spawn(len(stream_names))
        self.streams: Dict[str, np.random.Generator] = {
            name: np.random.default_rng(child)
            for name, child in zip(stream_names, children)
        }

    def get(self, name: str) -> np.random.Generator:
        if name not in self.streams:
            raise KeyError(f"Unknown RNG stream: {name}")
        return self.streams[name]


class ACDSimulator:
    """
    Three-Phase Activity Cycle Diagram (ACD) Discrete-Event Simulator.

    Phase A: Advance clock to earliest B-event(s).
    Phase B: Execute all bound events due at `clock`.
    Phase C: Scan conditional activities until no more can start.
    """

    def __init__(
        self,
        horizon_minutes: float,
        warmup_minutes: float,
        rng_manager: CRNStreamManager,
    ) -> None:
        if horizon_minutes <= 0:
            raise ValueError(f"horizon_minutes must be > 0, got {horizon_minutes}")
        if not (0 <= warmup_minutes <= horizon_minutes):
            raise ValueError(
                f"warmup_minutes ({warmup_minutes}) must lie in [0, horizon_minutes ({horizon_minutes})]"
            )
        self.horizon = horizon_minutes
        self.warmup = warmup_minutes
        self.rng = rng_manager
        self.clock: float = 0.0
        self._seq: int = 0
        self._fel: List[ScheduledEvent] = []

        self.queues: Dict[str, QueueNode] = {}
        self.pools: Dict[str, ResourcePool] = {}
        self.activities: List[ConditionalActivity] = []
        self.b_handlers: Dict[str, Callable[[Any], None]] = {}
        self.trace_snapshots: List[Dict[str, Any]] = []
        self._stats_reset_done: bool = False

    def add_queue(self, name: str) -> QueueNode:
        q = QueueNode(name)
        self.queues[name] = q
        return q

    def add_pool(self, name: str, units: List[ResourceUnit]) -> ResourcePool:
        pool = ResourcePool(name, units)
        self.pools[name] = pool
        return pool

    def add_activity(self, activity: ConditionalActivity) -> None:
        self.activities.append(activity)
        self.activities.sort(key=lambda a: a.priority)

    def register_b_handler(self, kind: str, handler: Callable[[Any], None]) -> None:
        self.b_handlers[kind] = handler

    def schedule(self, time: float, kind: str, payload: Any = None) -> None:
        if time <= self.horizon:
            self._seq += 1
            heapq.heappush(self._fel, ScheduledEvent(time, self._seq, kind, payload))

    def schedule_all_shifts(self) -> None:
        """Pre-schedule daily SHIFT_START and SHIFT_END bound events across horizon."""
        n_days = int(self.horizon // MINUTES_PER_DAY) + 1
        for pool in self.pools.values():
            for unit in pool.units:
                for day in range(n_days):
                    if not unit.calendar.is_active_day(day):
                        continue
                    day_start = day * MINUTES_PER_DAY
                    for win in unit.calendar.windows:
                        t_start = day_start + win.start_min
                        t_end = day_start + win.end_min
                        if t_start <= self.horizon:
                            self.schedule(t_start, "SHIFT_START", unit)
                        if t_end <= self.horizon:
                            self.schedule(t_end, "SHIFT_END", unit)

    def schedule_warmup_reset(self) -> None:
        if self.warmup > 0:
            self.schedule(self.warmup, "WARMUP_RESET", None)

    def _handle_builtin_b_event(self, ev: ScheduledEvent) -> bool:
        if ev.kind == "SHIFT_START":
            unit: ResourceUnit = ev.payload
            unit.start_shift(self.clock)
            return True
        if ev.kind == "SHIFT_END":
            unit = ev.payload
            unit.end_shift(self.clock)
            return True
        if ev.kind == "END_ACTIVITY":
            act, entity, unit = ev.payload
            unit.release(self.clock)
            act.on_complete(entity, self)
            return True
        if ev.kind == "WARMUP_RESET":
            for q in self.queues.values():
                q.reset_stats(self.clock)
            for p in self.pools.values():
                p.reset_stats(self.clock)
            self._stats_reset_done = True
            return True
        return False

    def _run_c_phase(self) -> None:
        """Repeatedly scan conditional activities until none can start."""
        started = True
        while started:
            started = False
            for act in self.activities:
                q = self.queues[act.queue_name]
                if len(q) == 0:
                    continue
                pool = self.pools[act.pool_name]
                if pool.n_idle() == 0:
                    continue
                if act.condition is not None and not act.condition(self):
                    continue
                unit = pool.acquire_idle(self.clock)
                if unit is None:
                    continue
                entity = q.pop(self.clock)
                if act.on_start is not None:
                    act.on_start(entity, unit, self)
                dur = max(0.05, float(act.duration_fn(entity, self)))
                # Allow activity to finish slightly past horizon if already started,
                # or cap event scheduling to horizon + 240 min so in-flight entities finish.
                self._seq += 1
                heapq.heappush(
                    self._fel,
                    ScheduledEvent(
                        self.clock + dur,
                        self._seq,
                        "END_ACTIVITY",
                        (act, entity, unit),
                    ),
                )
                started = True
                break  # Restart scan from highest priority

    def run(self, trace_interval_min: Optional[float] = None, trace_day: Optional[int] = None) -> None:
        """Execute the three-phase simulation loop."""
        self.schedule_all_shifts()
        self.schedule_warmup_reset()

        if trace_interval_min is not None and trace_day is not None:
            t_begin = trace_day * MINUTES_PER_DAY + 7 * 60
            t_stop = min(self.horizon, trace_day * MINUTES_PER_DAY + 19 * 60)
            t = t_begin
            while t <= t_stop:
                self.schedule(t, "TRACE_SNAPSHOT", None)
                t += trace_interval_min

        while self._fel:
            next_time = self._fel[0].time
            if next_time > self.horizon + 240.0:
                break
            # Phase A: Advance clock
            self.clock = next_time

            # Phase B: Execute all simultaneous bound events at `self.clock`
            while self._fel and self._fel[0].time == self.clock:
                ev = heapq.heappop(self._fel)
                if ev.kind == "TRACE_SNAPSHOT":
                    self._record_snapshot()
                elif not self._handle_builtin_b_event(ev):
                    handler = self.b_handlers.get(ev.kind)
                    if handler is None:
                        raise KeyError(f"No B-event handler for kind={ev.kind}")
                    handler(ev.payload)

            # Phase C: Scan conditional activities
            self._run_c_phase()

        # Finalize queue areas & resource utilization at horizon
        end_t = min(self.clock, self.horizon)
        for q in self.queues.values():
            q._update_area(end_t)
        for p in self.pools.values():
            for u in p.units:
                u.finalize(end_t)

    def _record_snapshot(self) -> None:
        snap: Dict[str, Any] = {
            "time_min": self.clock,
            "tod_min": self.clock % MINUTES_PER_DAY,
        }
        for qname, q in self.queues.items():
            key = qname if qname.startswith("q_") else f"q_{qname}"
            snap[key] = len(q)
        for pname, p in self.pools.items():
            snap[f"busy_{pname}"] = p.n_busy()
            snap[f"onshift_{pname}"] = p.n_on_shift()
        self.trace_snapshots.append(snap)
