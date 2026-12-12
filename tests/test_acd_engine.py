"""Unit tests for the Three-Phase ACD Simulation Engine and Shift Calendars."""

import pytest

from src.acd_engine import (
    ACDSimulator,
    CRNStreamManager,
    ConditionalActivity,
    MINUTES_PER_DAY,
    QueueNode,
    ResourcePool,
    ResourceUnit,
    ShiftCalendar,
    ShiftWindow,
)


def test_non_preemptive_shift_end():
    """A resource busy at shift end completes its current job before going off shift."""
    cal = ShiftCalendar([ShiftWindow(8 * 60, 9 * 60)], active_days=(0,))
    unit = ResourceUnit("doc_1", "doctor", cal)
    rng = CRNStreamManager(42, ["dur"])
    sim = ACDSimulator(horizon_minutes=MINUTES_PER_DAY, warmup_minutes=0.0, rng_manager=rng)
    sim.add_queue("q")
    sim.add_pool("doctor", [unit])

    completed = []
    sim.add_activity(
        ConditionalActivity(
            name="consult",
            queue_name="q",
            pool_name="doctor",
            duration_fn=lambda e, s: 25.0,
            on_complete=lambda e, s: completed.append((e, s.clock)),
        )
    )
    sim.register_b_handler("ARR", lambda p: sim.queues["q"].push(p, sim.clock))
    # Arrival at 08:50 -> finishes at 09:15 (past 09:00 shift end)
    sim.schedule(8 * 60 + 50, "ARR", "P1")
    # Second arrival at 09:05 -> must wait until next active shift (not served after 09:00)
    sim.schedule(9 * 60 + 5, "ARR", "P2")

    sim.run()
    assert len(completed) == 1
    assert completed[0] == ("P1", 8 * 60 + 75.0)
    assert len(sim.queues["q"]) == 1
    assert not unit.on_shift
    assert abs(unit.total_busy_time - 25.0) < 1e-9
    assert abs(unit.total_on_shift_time - 75.0) < 1e-9


def test_crn_streams_independent_and_deterministic():
    m1 = CRNStreamManager(123, ["a", "b"])
    m2 = CRNStreamManager(123, ["a", "b"])
    assert m1.get("a").random() == m2.get("a").random()
    assert m1.get("b").random() == m2.get("b").random()


def test_shift_duration_queue_empty_and_pool_summary():
    cal = ShiftCalendar([ShiftWindow(8 * 60, 12 * 60), ShiftWindow(12 * 60 + 30, 17 * 60)])
    assert cal.daily_shift_minutes() == 510

    q = QueueNode("q_test")
    assert q.is_empty()
    q.push("P1", 0.0)
    assert not q.is_empty()

    unit = ResourceUnit("u1", "reg", cal)
    pool = ResourcePool("reg", [unit])
    unit.start_shift(8 * 60)
    snap = pool.summary()
    assert snap["on_shift"] == 1.0
    assert snap["idle"] == 1.0
    assert snap["busy"] == 0.0


def test_simulator_horizon_and_warmup_validation():
    rng = CRNStreamManager(1, ["a"])
    with pytest.raises(ValueError):
        ACDSimulator(horizon_minutes=0.0, warmup_minutes=0.0, rng_manager=rng)
    with pytest.raises(ValueError):
        ACDSimulator(horizon_minutes=100.0, warmup_minutes=150.0, rng_manager=rng)
