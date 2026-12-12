"""Verification and scenario behavior tests for the Hospital Outpatient Clinic ACD model."""

import pytest

from src.clinic_model import OutpatientClinicACD, PatientEntity
from src.input_modeling import FitResult
from src.scenarios import build_scenarios, get_scenario


def _dummy_fitted():
    return {
        "registration": FitResult("registration", "expon", (0.0, 4.0), 0.01, 0.9, 1.0, 0.9, 0.2, 100.0, 100, 4.0, 4.0),
        "doctor": FitResult("doctor", "expon", (0.0, 10.0), 0.01, 0.9, 1.0, 0.9, 0.2, 100.0, 100, 10.0, 10.0),
        "xray_scan": FitResult("xray_scan", "expon", (0.0, 11.0), 0.01, 0.9, 1.0, 0.9, 0.2, 100.0, 100, 11.0, 11.0),
        "billing": FitResult("billing", "expon", (0.0, 6.0), 0.01, 0.9, 1.0, 0.9, 0.2, 100.0, 100, 6.0, 6.0),
        "pharmacy": FitResult("pharmacy", "expon", (0.0, 8.0), 0.01, 0.9, 1.0, 0.9, 0.2, 100.0, 100, 8.0, 8.0),
        "dressing": FitResult("dressing", "expon", (0.0, 9.0), 0.01, 0.9, 1.0, 0.9, 0.2, 100.0, 100, 9.0, 9.0),
    }


def test_all_seven_scenarios_run_and_conserve_entities():
    fitted = _dummy_fitted()
    op_rates = {h: 4.5 for h in range(8, 17)}
    ip_rates = {h: 1.5 for h in range(8, 17)}
    scenarios = build_scenarios()
    assert len(scenarios) == 7

    for code, sc in scenarios.items():
        model = OutpatientClinicACD(sc, fitted, op_rates, ip_rates, sim_days=14, warmup_days=0, seed=99)
        res = model.run()
        in_q = sum(len(q) for q in model.sim.queues.values())
        busy = sum(p.n_busy() for p in model.sim.pools.values())
        assert res["n_op_completed"] + res["n_ip_completed"] + in_q + busy == model._patient_seq, f"Conservation failed for {code}"
        assert res["n_op_completed"] > 200
        if code == "S6":
            assert res["visits_per_service"]["express_nurse"] > 0
        if code == "S2":
            assert res["visits_per_service"]["pharm_billing"] > 0


def test_scenario_lookup_doctor_hours_and_entity_helpers():
    s0 = get_scenario("s0")
    assert s0.code == "S0"
    assert abs(s0.total_doctor_hours() - 17.0) < 1e-9
    assert abs(get_scenario("S5").total_doctor_hours() - 12.0) < 1e-9

    with pytest.raises(KeyError):
        get_scenario("S99")

    ent = PatientEntity(
        patient_id=1,
        patient_type="OP",
        arrival_time=480.0,
        wait_times={"registration": 1.5, "doctor": 8.0},
        service_times={"registration": 4.0, "doctor": 10.5},
    )
    assert abs(ent.total_wait_time() - 9.5) < 1e-9
    assert abs(ent.total_service_time() - 14.5) < 1e-9


def test_model_rejects_invalid_sampling_mode_or_days():
    fitted = _dummy_fitted()
    s0 = get_scenario("S0")
    with pytest.raises(ValueError):
        OutpatientClinicACD(s0, fitted, {8: 2.0}, {8: 1.0}, sim_days=0, warmup_days=0)
    with pytest.raises(ValueError):
        OutpatientClinicACD(s0, fitted, {8: 2.0}, {8: 1.0}, sim_days=10, warmup_days=2, sampling_mode="invalid")
