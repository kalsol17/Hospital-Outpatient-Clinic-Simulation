"""
Hospital Outpatient Clinic Activity Cycle Diagram (ACD) Model.

Implements transient entities (Outpatient, Inpatient), resident resource pools
with ShiftCalendars, and conditional/bound activities across:
registration, doctor, express_nurse (S6), xray_scan, billing, pharm_billing (S2),
pharmacy, and dressing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.acd_engine import (
    ACDSimulator,
    CRNStreamManager,
    ConditionalActivity,
    MINUTES_PER_DAY,
    ResourceUnit,
    ShiftCalendar,
    ShiftWindow,
)
from src.input_modeling import FitResult, sample_fitted_variate
from src.scenarios import ScenarioConfig


STREAM_NAMES = [
    "op_arrivals",
    "ip_arrivals",
    "routing",
    "registration",
    "doctor",
    "express",
    "xray_scan",
    "billing",
    "pharm_billing",
    "pharmacy",
    "dressing",
]


@dataclass
class PatientEntity:
    patient_id: int
    patient_type: str  # "OP" or "IP"
    arrival_time: float
    is_fast_track: bool = False
    needs_xray: bool = False
    needs_pharmacy: bool = False
    needs_dressing: bool = False
    # Per-service timestamps and durations
    queue_enter_time: float = 0.0
    wait_times: Dict[str, float] = field(default_factory=dict)
    service_times: Dict[str, float] = field(default_factory=dict)
    visits: List[str] = field(default_factory=list)
    departure_time: Optional[float] = None

    def total_wait_time(self) -> float:
        """Return total queuing wait time (minutes) across all visited stations."""
        return float(sum(self.wait_times.values()))

    def total_service_time(self) -> float:
        """Return total active processing time (minutes) across all visited stations."""
        return float(sum(self.service_times.values()))


def _make_standard_calendars(
    n_units: int, open_hour: int = 8, close_hour: int = 17, close_min: int = 0
) -> List[ShiftCalendar]:
    cals: List[ShiftCalendar] = []
    for i in range(n_units):
        # Stagger 30-min lunch if multiple units; single unit takes quick 12:30-13:00 break
        if open_hour <= 12 and close_hour >= 14:
            if i % 2 == 0:
                wins = [ShiftWindow(open_hour * 60, 12 * 60 + 30), ShiftWindow(13 * 60, close_hour * 60 + close_min)]
            else:
                wins = [ShiftWindow(open_hour * 60, 12 * 60), ShiftWindow(12 * 60 + 30, close_hour * 60 + close_min)]
        else:
            wins = [ShiftWindow(open_hour * 60, close_hour * 60 + close_min)]
        cals.append(ShiftCalendar(wins))
    return cals


def _sample_nhpp_arrivals_for_day(
    day_idx: int,
    hourly_rates: Dict[int, float],
    rng: np.random.Generator,
) -> List[float]:
    """Generate sorted arrival times (in simulation minutes) for one active clinic day."""
    arrivals: List[float] = []
    day_offset = day_idx * MINUTES_PER_DAY
    for hr, rate in hourly_rates.items():
        if rate <= 0:
            continue
        k = int(rng.poisson(rate))
        if k > 0:
            offsets = rng.uniform(0.0, 60.0, size=k)
            for off in offsets:
                arrivals.append(day_offset + hr * 60.0 + float(off))
    arrivals.sort()
    return arrivals


class OutpatientClinicACD:
    """Encapsulates one simulation run of the Hospital Outpatient Clinic ACD."""

    def __init__(
        self,
        scenario: ScenarioConfig,
        fitted_services: Dict[str, FitResult],
        op_hourly_rates: Dict[int, float],
        ip_hourly_rates: Dict[int, float],
        sim_days: int = 180,
        warmup_days: int = 14,
        seed: int = 1001,
        routing_probs: Optional[Dict[str, float]] = None,
        empirical_samples: Optional[Dict[str, np.ndarray]] = None,
        sampling_mode: str = "fitted",
    ) -> None:
        if sim_days <= 0:
            raise ValueError(f"sim_days must be >= 1, got {sim_days}")
        if not (0 <= warmup_days < sim_days):
            raise ValueError(f"warmup_days ({warmup_days}) must lie in [0, sim_days ({sim_days}))")
        if sampling_mode not in {"fitted", "empirical"}:
            raise ValueError(f"sampling_mode must be 'fitted' or 'empirical', got '{sampling_mode}'")
        self.scenario = scenario
        self.fitted = fitted_services
        self.op_rates = op_hourly_rates
        self.ip_rates = ip_hourly_rates
        self.sim_days = sim_days
        self.warmup_days = warmup_days
        self.seed = seed
        self.routing_probs = routing_probs or {"xray": 0.34, "pharmacy": 0.72, "dressing": 0.24}
        self.empirical_samples = empirical_samples
        self.sampling_mode = sampling_mode

        self.horizon = sim_days * MINUTES_PER_DAY
        self.warmup = warmup_days * MINUTES_PER_DAY
        self.rng_mgr = CRNStreamManager(seed, STREAM_NAMES)
        self.sim = ACDSimulator(self.horizon, self.warmup, self.rng_mgr)

        self.completed_op: List[PatientEntity] = []
        self.completed_ip: List[PatientEntity] = []
        self._patient_seq = 0

        self._build_acd()

    def _build_acd(self) -> None:
        sc = self.scenario
        s = self.sim

        # 1. Dead States: Queues
        for qn in [
            "q_reg",
            "q_doctor",
            "q_express",
            "q_xray_op",
            "q_xray_ip",
            "q_billing",
            "q_pharm_billing",
            "q_pharmacy",
            "q_dressing",
        ]:
            s.add_queue(qn)

        # 2. Dead States: Resource Pools with ShiftCalendars
        def make_pool(name: str, calendars: List[ShiftCalendar]) -> None:
            units = [ResourceUnit(f"{name}_{i+1}", name, cal) for i, cal in enumerate(calendars)]
            s.add_pool(name, units)

        active_arr_hrs = [hr for hr, r in self.op_rates.items() if r > 0] + [hr for hr, r in self.ip_rates.items() if r > 0]
        open_hr = min([8] + active_arr_hrs) if active_arr_hrs else 8
        close_hr = max([17] + [h + 1 for h in active_arr_hrs]) if active_arr_hrs else 17
        close_hr = min(23, close_hr)

        make_pool("registration", _make_standard_calendars(sc.reg_counters, open_hour=open_hr, close_hour=close_hr))
        make_pool("doctor", sc.doctor_shifts)
        make_pool("xray_scan", _make_standard_calendars(sc.xray_machines, open_hour=open_hr, close_hour=close_hr))
        make_pool("billing", _make_standard_calendars(sc.general_billing_counters, open_hour=open_hr, close_hour=close_hr))
        make_pool("pharm_billing", _make_standard_calendars(sc.pharmacy_billing_counters, open_hour=open_hr, close_hour=close_hr))
        make_pool("pharmacy", _make_standard_calendars(sc.pharmacy_windows, open_hour=open_hr, close_hour=close_hr, close_min=30 if close_hr < 23 else 59))
        make_pool("dressing", _make_standard_calendars(sc.dressing_bays, open_hour=open_hr, close_hour=close_hr))
        express_cals = [
            ShiftCalendar([ShiftWindow(8 * 60 + 30, 15 * 60 + 30)])
            for _ in range(sc.express_nurses)
        ]
        make_pool("express_nurse", express_cals)

        # 3. Helper to push entity to queue & timestamp wait start
        def enqueue(q_name: str, ent: PatientEntity) -> None:
            ent.queue_enter_time = s.clock
            s.queues[q_name].push(ent, s.clock)

        def record_start(svc_key: str):
            def _on_start(ent: PatientEntity, unit: ResourceUnit, sim_ref: ACDSimulator) -> None:
                wait = max(0.0, sim_ref.clock - ent.queue_enter_time)
                ent.wait_times[svc_key] = ent.wait_times.get(svc_key, 0.0) + wait
                ent.visits.append(svc_key)
            return _on_start

        def sample_duration(svc_key: str, stream_name: str, scale_factor: float = 1.0):
            def _dur(ent: PatientEntity, sim_ref: ACDSimulator) -> float:
                fit_key_map = {"express_nurse": "doctor", "pharm_billing": "billing"}
                fit_key = fit_key_map.get(svc_key, svc_key)
                rng_stream = sim_ref.rng.get(stream_name)
                if (
                    self.sampling_mode == "empirical"
                    and self.empirical_samples is not None
                    and len(self.empirical_samples.get(fit_key, [])) > 0
                ):
                    arr = self.empirical_samples[fit_key]
                    base_val = float(arr[int(rng_stream.integers(0, len(arr)))])
                else:
                    base_val = sample_fitted_variate(self.fitted[fit_key], rng_stream)
                val = base_val * scale_factor
                # In S2, separate pharmacy billing removes Rx pricing overhead from general billing
                if svc_key == "billing" and sc.separate_pharmacy_billing:
                    val *= 0.72
                ent.service_times[svc_key] = ent.service_times.get(svc_key, 0.0) + val
                return val
            return _dur

        def finish_patient(ent: PatientEntity) -> None:
            ent.departure_time = s.clock
            if ent.arrival_time >= self.warmup:
                if ent.patient_type == "OP":
                    self.completed_op.append(ent)
                else:
                    self.completed_ip.append(ent)

        # 4. Routing Callbacks (Active -> Next Dead State)
        def after_reg(ent: PatientEntity, _: ACDSimulator) -> None:
            if sc.fast_track_express_lane and ent.is_fast_track and sc.express_nurses > 0:
                enqueue("q_express", ent)
            else:
                enqueue("q_doctor", ent)

        def after_doctor(ent: PatientEntity, _: ACDSimulator) -> None:
            if ent.needs_xray:
                enqueue("q_xray_op", ent)
            else:
                enqueue("q_billing", ent)

        def after_express(ent: PatientEntity, _: ACDSimulator) -> None:
            # Fast-track patients already screened as non-X-ray low acuity -> billing
            enqueue("q_billing", ent)

        def after_xray_op(ent: PatientEntity, _: ACDSimulator) -> None:
            enqueue("q_billing", ent)

        def after_xray_ip(ent: PatientEntity, _: ACDSimulator) -> None:
            finish_patient(ent)

        def after_billing(ent: PatientEntity, _: ACDSimulator) -> None:
            if sc.direct_dressing_after_billing:
                # S1 & S6: Dressing occurs immediately after billing before pharmacy
                if ent.needs_dressing:
                    enqueue("q_dressing", ent)
                elif sc.separate_pharmacy_billing and ent.needs_pharmacy:
                    enqueue("q_pharm_billing", ent)
                elif ent.needs_pharmacy:
                    enqueue("q_pharmacy", ent)
                else:
                    finish_patient(ent)
            else:
                if sc.separate_pharmacy_billing and ent.needs_pharmacy:
                    enqueue("q_pharm_billing", ent)
                elif ent.needs_pharmacy:
                    enqueue("q_pharmacy", ent)
                elif ent.needs_dressing:
                    enqueue("q_dressing", ent)
                else:
                    finish_patient(ent)

        def after_pharm_billing(ent: PatientEntity, _: ACDSimulator) -> None:
            enqueue("q_pharmacy", ent)

        def after_pharmacy(ent: PatientEntity, _: ACDSimulator) -> None:
            if not sc.direct_dressing_after_billing and ent.needs_dressing:
                enqueue("q_dressing", ent)
            else:
                finish_patient(ent)

        def after_dressing(ent: PatientEntity, _: ACDSimulator) -> None:
            if sc.direct_dressing_after_billing and ent.needs_pharmacy:
                if sc.separate_pharmacy_billing:
                    enqueue("q_pharm_billing", ent)
                else:
                    enqueue("q_pharmacy", ent)
            else:
                finish_patient(ent)

        # 5. Conditional Activities (C-Events in priority order)
        s.add_activity(ConditionalActivity(
            name="Act_Registration",
            queue_name="q_reg",
            pool_name="registration",
            duration_fn=sample_duration("registration", "registration"),
            on_start=record_start("registration"),
            on_complete=after_reg,
            priority=1,
        ))
        s.add_activity(ConditionalActivity(
            name="Act_Express_Consult",
            queue_name="q_express",
            pool_name="express_nurse",
            duration_fn=sample_duration("express_nurse", "express", scale_factor=0.58),
            on_start=record_start("express_nurse"),
            on_complete=after_express,
            priority=2,
        ))
        s.add_activity(ConditionalActivity(
            name="Act_Doctor_Consult",
            queue_name="q_doctor",
            pool_name="doctor",
            duration_fn=sample_duration("doctor", "doctor"),
            on_start=record_start("doctor"),
            on_complete=after_doctor,
            priority=3,
        ))
        # OP vs IP X-ray scheduling:
        # In baseline/standard scenarios, OP and IP share FCFS priority by arrival time;
        # In S3/S6 (ip_only_when_xray_quiet=True), OP has strict priority and IP only runs
        # when OP X-ray queue is empty and clinic is outside the peak morning surge (09:30-11:30).
        def op_xray_can_start(sim_ref: ACDSimulator) -> bool:
            if sc.ip_only_when_xray_quiet:
                return True
            q_op = sim_ref.queues["q_xray_op"]
            q_ip = sim_ref.queues["q_xray_ip"]
            if len(q_ip) == 0:
                return True
            return q_op.items[0].queue_enter_time <= q_ip.items[0].queue_enter_time

        def ip_xray_can_start(sim_ref: ACDSimulator) -> bool:
            q_op = sim_ref.queues["q_xray_op"]
            if sc.ip_only_when_xray_quiet:
                tod = sim_ref.clock % MINUTES_PER_DAY
                in_peak_surge = (9 * 60 + 30) <= tod < (11 * 60 + 30)
                return (len(q_op) <= sc.ip_quiet_op_queue_threshold) and (not in_peak_surge)
            q_ip = sim_ref.queues["q_xray_ip"]
            if len(q_op) == 0:
                return True
            return q_ip.items[0].queue_enter_time < q_op.items[0].queue_enter_time

        s.add_activity(ConditionalActivity(
            name="Act_XRay_OP",
            queue_name="q_xray_op",
            pool_name="xray_scan",
            duration_fn=sample_duration("xray_scan", "xray_scan"),
            on_start=record_start("xray_scan"),
            on_complete=after_xray_op,
            condition=op_xray_can_start,
            priority=4,
        ))
        s.add_activity(ConditionalActivity(
            name="Act_XRay_IP",
            queue_name="q_xray_ip",
            pool_name="xray_scan",
            duration_fn=sample_duration("xray_scan", "xray_scan"),
            on_start=record_start("xray_scan"),
            on_complete=after_xray_ip,
            condition=ip_xray_can_start,
            priority=5,
        ))
        s.add_activity(ConditionalActivity(
            name="Act_Billing",
            queue_name="q_billing",
            pool_name="billing",
            duration_fn=sample_duration("billing", "billing"),
            on_start=record_start("billing"),
            on_complete=after_billing,
            priority=6,
        ))
        s.add_activity(ConditionalActivity(
            name="Act_Pharm_Billing",
            queue_name="q_pharm_billing",
            pool_name="pharm_billing",
            duration_fn=sample_duration("pharm_billing", "pharm_billing", scale_factor=0.45),
            on_start=record_start("pharm_billing"),
            on_complete=after_pharm_billing,
            priority=7,
        ))
        s.add_activity(ConditionalActivity(
            name="Act_Pharmacy",
            queue_name="q_pharmacy",
            pool_name="pharmacy",
            duration_fn=sample_duration("pharmacy", "pharmacy"),
            on_start=record_start("pharmacy"),
            on_complete=after_pharmacy,
            priority=8,
        ))
        s.add_activity(ConditionalActivity(
            name="Act_Dressing",
            queue_name="q_dressing",
            pool_name="dressing",
            duration_fn=sample_duration("dressing", "dressing"),
            on_start=record_start("dressing"),
            on_complete=after_dressing,
            priority=9,
        ))

        # 6. Arrival B-Events
        p_xray = float(self.routing_probs.get("xray", 0.34))
        p_pharm = float(self.routing_probs.get("pharmacy", 0.72))
        p_dress = float(self.routing_probs.get("dressing", 0.24))

        def handle_op_arrival(_: object) -> None:
            self._patient_seq += 1
            r_rng = s.rng.get("routing")
            is_ft = bool(sc.fast_track_express_lane and (r_rng.random() < sc.fast_track_fraction))
            needs_xray = False if is_ft else bool(r_rng.random() < p_xray)
            needs_pharm = bool(r_rng.random() < min(0.95, p_pharm * (1.15 if is_ft else 1.0)))
            needs_dress = bool(r_rng.random() < min(0.95, p_dress * (1.35 if is_ft else 1.0)))
            ent = PatientEntity(
                patient_id=self._patient_seq,
                patient_type="OP",
                arrival_time=s.clock,
                is_fast_track=is_ft,
                needs_xray=needs_xray,
                needs_pharmacy=needs_pharm,
                needs_dressing=needs_dress,
            )
            enqueue("q_reg", ent)

        def handle_ip_arrival(_: object) -> None:
            self._patient_seq += 1
            ent = PatientEntity(
                patient_id=self._patient_seq,
                patient_type="IP",
                arrival_time=s.clock,
                needs_xray=True,
            )
            enqueue("q_xray_ip", ent)

        s.register_b_handler("OP_ARRIVAL", handle_op_arrival)
        s.register_b_handler("IP_ARRIVAL", handle_ip_arrival)

        # Pre-schedule NHPP arrivals using dedicated CRN streams for all active clinic days
        op_rng = s.rng.get("op_arrivals")
        ip_rng = s.rng.get("ip_arrivals")
        for day in range(self.sim_days):
            if (day % 7) not in (0, 1, 2, 3, 4, 5):  # Mon-Sat
                continue
            for t in _sample_nhpp_arrivals_for_day(day, self.op_rates, op_rng):
                s.schedule(t, "OP_ARRIVAL", None)
            for t in _sample_nhpp_arrivals_for_day(day, self.ip_rates, ip_rng):
                s.schedule(t, "IP_ARRIVAL", None)

    def run(self, trace_day: Optional[int] = None, trace_interval_min: Optional[float] = None) -> Dict[str, object]:
        self.sim.run(trace_interval_min=trace_interval_min, trace_day=trace_day)
        return self.collect_metrics()

    def collect_metrics(self) -> Dict[str, object]:
        ops = self.completed_op
        ips = self.completed_ip

        services = [
            "registration",
            "doctor",
            "express_nurse",
            "xray_scan",
            "billing",
            "pharm_billing",
            "pharmacy",
            "dressing",
        ]

        wait_per_service: Dict[str, float] = {}
        proc_per_service: Dict[str, float] = {}
        visits_per_service: Dict[str, int] = {}

        for svc in services:
            waits = [p.wait_times[svc] for p in ops if svc in p.wait_times]
            procs = [p.service_times[svc] for p in ops if svc in p.service_times]
            if svc == "xray_scan":
                # Also compute IP waits separately, while OP wait is primary outpatient KPI
                pass
            wait_per_service[svc] = float(np.mean(waits)) if waits else 0.0
            proc_per_service[svc] = float(np.mean(procs)) if procs else 0.0
            visits_per_service[svc] = len(procs)

        total_waits = [p.total_wait_time() for p in ops]
        total_procs = [p.total_service_time() for p in ops]
        los_list = [
            (p.departure_time - p.arrival_time)
            for p in ops
            if p.departure_time is not None
        ]
        ip_xray_waits = [p.wait_times["xray_scan"] for p in ips if "xray_scan" in p.wait_times]

        utilizations = {
            pname: round(pool.utilization(), 4)
            for pname, pool in self.sim.pools.items()
        }

        return {
            "scenario": self.scenario.code,
            "seed": self.seed,
            "n_op_completed": len(ops),
            "n_ip_completed": len(ips),
            "mean_total_wait_op": float(np.mean(total_waits)) if total_waits else 0.0,
            "p90_total_wait_op": float(np.percentile(total_waits, 90)) if total_waits else 0.0,
            "mean_proc_time_op": float(np.mean(total_procs)) if total_procs else 0.0,
            "mean_los_op": float(np.mean(los_list)) if los_list else 0.0,
            "mean_xray_wait_ip": float(np.mean(ip_xray_waits)) if ip_xray_waits else 0.0,
            "wait_per_service": wait_per_service,
            "proc_per_service": proc_per_service,
            "visits_per_service": visits_per_service,
            "utilizations": utilizations,
            "trace_snapshots": self.sim.trace_snapshots,
        }
