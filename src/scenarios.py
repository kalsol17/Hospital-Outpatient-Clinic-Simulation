"""
Scenario definitions for Group 8: Hospital Outpatient Clinic.

Maps the Baseline + 5 scenarios from hxri/hospital_simulation (rebuilt from
scratch as an ACD with shifts) plus 1 original Group 8 scenario (S6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
from src.acd_engine import ShiftCalendar, ShiftWindow


def _hhmm(h: int, m: int = 0) -> int:
    return h * 60 + m


@dataclass(frozen=True)
class ScenarioConfig:
    code: str
    name: str
    short_label: str
    description: str
    source_tag: str
    # Process redesign flags
    direct_dressing_after_billing: bool = False
    separate_pharmacy_billing: bool = False
    ip_only_when_xray_quiet: bool = False
    ip_quiet_op_queue_threshold: int = 1
    fast_track_express_lane: bool = False
    fast_track_fraction: float = 0.25
    # Staffing & shift definitions
    doctor_shifts: List[ShiftCalendar] = field(default_factory=list)
    reg_counters: int = 1
    xray_machines: int = 1
    general_billing_counters: int = 1
    pharmacy_billing_counters: int = 0
    pharmacy_windows: int = 1
    dressing_bays: int = 1
    express_nurses: int = 0
    # Daily staffing cost proxy (USD/day) for decision & risk analysis
    daily_staffing_cost: float = 0.0

    def total_doctor_hours(self) -> float:
        """Return total scheduled physician hours per clinic day across doctor shifts."""
        return sum(cal.daily_shift_minutes() for cal in self.doctor_shifts) / 60.0


def build_scenarios() -> Dict[str, ScenarioConfig]:
    """Return ordered dictionary of all 7 experimental scenarios."""
    # Standard 08:00-17:00 shifts with staggered 30-min lunch
    full_day_lunch_a = ShiftCalendar([ShiftWindow(_hhmm(8), _hhmm(12)), ShiftWindow(_hhmm(12, 30), _hhmm(17))])
    full_day_lunch_b = ShiftCalendar([ShiftWindow(_hhmm(8), _hhmm(12, 30)), ShiftWindow(_hhmm(13), _hhmm(17))])

    # Split / staggered doctor shifts (hxri scenarios 4 & 5)
    morning_shift = ShiftCalendar([ShiftWindow(_hhmm(8), _hhmm(13))])          # 08:00-13:00 (5h)
    full_day_doc = ShiftCalendar([ShiftWindow(_hhmm(8), _hhmm(12, 30)), ShiftWindow(_hhmm(13), _hhmm(17))])  # 8.5h
    late_shift = ShiftCalendar([ShiftWindow(_hhmm(10), _hhmm(17))])            # 10:00-17:00 (7h)
    peak_express_shift = ShiftCalendar([ShiftWindow(_hhmm(8, 30), _hhmm(15, 30))])  # 7h express nurse

    scenarios = [
        ScenarioConfig(
            code="S0",
            name="S0: Baseline Clinic",
            short_label="S0 Baseline",
            description=(
                "Standard sequential flow (Reg -> Doctor -> [X-ray] -> Billing -> "
                "[Pharmacy] -> [Dressing]); unconstrained IP X-ray; 2 full-day doctors."
            ),
            source_tag="Baseline (hxri simulation_0)",
            doctor_shifts=[full_day_lunch_a, full_day_lunch_b],
            daily_staffing_cost=2 * 8.5 * 95 + (1 + 1 + 1 + 1 + 1) * 8.5 * 35,
        ),
        ScenarioConfig(
            code="S1",
            name="S1: Direct Dressing After Billing",
            short_label="S1 Direct Dress",
            description=(
                "Patients needing wound dressing route directly from Billing to Dressing "
                "prior to/bypassing main pharmacy congestion, cutting cross-queue blocking."
            ),
            source_tag="Repo Scenario 1 (hxri simulation_1)",
            direct_dressing_after_billing=True,
            doctor_shifts=[full_day_lunch_a, full_day_lunch_b],
            daily_staffing_cost=2 * 8.5 * 95 + 5 * 8.5 * 35,
        ),
        ScenarioConfig(
            code="S2",
            name="S2: Separate Pharmacy Billing",
            short_label="S2 Sep Pharm Bill",
            description=(
                "Adds a dedicated pharmacy billing counter so prescription-only payments "
                "do not compete with general consultation/X-ray billing."
            ),
            source_tag="Repo Scenario 2 (hxri simulation_2)",
            separate_pharmacy_billing=True,
            pharmacy_billing_counters=1,
            doctor_shifts=[full_day_lunch_a, full_day_lunch_b],
            daily_staffing_cost=2 * 8.5 * 95 + 6 * 8.5 * 35,
        ),
        ScenarioConfig(
            code="S3",
            name="S3: Inpatients Only When X-Ray Quiet",
            short_label="S3 IP Quiet X-Ray",
            description=(
                "ACD conditional gate holds inpatient (IP) X-ray requests unless the "
                "outpatient (OP) X-ray queue is empty and outside peak morning surge (09:30-11:30)."
            ),
            source_tag="Repo Scenario 3 (hxri simulation_3)",
            ip_only_when_xray_quiet=True,
            ip_quiet_op_queue_threshold=0,
            doctor_shifts=[full_day_lunch_a, full_day_lunch_b],
            daily_staffing_cost=2 * 8.5 * 95 + 5 * 8.5 * 35,
        ),
        ScenarioConfig(
            code="S4",
            name="S4: Split Doctor Shifts (8-1 & 8-5)",
            short_label="S4 Split Shifts",
            description=(
                "Doctor 1 works 08:00-13:00 (5h morning peak) and Doctor 2 works "
                "08:00-17:00 (8.5h); tests afternoon capacity vs. labor savings."
            ),
            source_tag="Repo Scenario 4 (hxri simulation_4)",
            doctor_shifts=[morning_shift, full_day_doc],
            daily_staffing_cost=(5.0 + 8.5) * 95 + 5 * 8.5 * 35,
        ),
        ScenarioConfig(
            code="S5",
            name="S5: Staggered Doctor Shifts (8-1 & 10-5)",
            short_label="S5 Staggered",
            description=(
                "Doctor 1 works 08:00-13:00 (5h) and Doctor 2 works 10:00-17:00 (7h), "
                "concentrating overlap on the 10:00-13:00 surge with 12 doctor-hours/day."
            ),
            source_tag="Repo Scenario 5 (hxri simulation_5)",
            doctor_shifts=[morning_shift, late_shift],
            daily_staffing_cost=(5.0 + 7.0) * 95 + 5 * 8.5 * 35,
        ),
        ScenarioConfig(
            code="S6",
            name="S6: Fast-Track Express + Peak Doctor Shifts & Separate Pharm Billing (Group 8 Original)",
            short_label="S6 Fast-Track+",
            description=(
                "Group 8 redesign: routes 25% low-acuity/refill outpatients via an Express "
                "Nurse lane (08:30-15:30) while using 12h staggered doctor shifts (8-1 & 10-5), "
                "separate pharmacy billing, direct dressing after billing, and quiet-window IP X-ray gating."
            ),
            source_tag="Group 8 Original Idea",
            direct_dressing_after_billing=True,
            separate_pharmacy_billing=True,
            pharmacy_billing_counters=1,
            ip_only_when_xray_quiet=True,
            ip_quiet_op_queue_threshold=0,
            fast_track_express_lane=True,
            fast_track_fraction=0.25,
            doctor_shifts=[morning_shift, late_shift],
            express_nurses=1,
            daily_staffing_cost=(5.0 + 7.0) * 95 + 7.0 * 48 + 6 * 8.5 * 35,
        ),
    ]
    return {s.code: s for s in scenarios}


def get_scenario(code: str) -> ScenarioConfig:
    """Look up a scenario configuration by code (e.g., 'S0'..'S6'), raising KeyError if unknown."""
    scenarios = build_scenarios()
    normalized = code.strip().upper()
    if normalized not in scenarios:
        valid = ", ".join(scenarios.keys())
        raise KeyError(f"Unknown scenario code '{code}'. Valid options: {valid}")
    return scenarios[normalized]
