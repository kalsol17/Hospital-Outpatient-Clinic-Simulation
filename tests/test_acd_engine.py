"""Unit tests for the Three-Phase ACD Simulation Engine and Shift Calendars."""

from src.acd_engine import (
    ACDSimulator,
    CRNStreamManager,
    ConditionalActivity,
    MINUTES_PER_DAY,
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
