"""Unit tests for Ch. 3 input modeling and Ch. 8 statistical output analysis."""

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.input_modeling import (
    FitResult,
    estimate_routing_probs,
    fit_all_services,
    generate_observational_dataset,
    load_and_validate_input_csv,
    sample_fitted_variate,
    validate_arrival_rates,
)
from src.output_analysis import best_scenario_by_wait, ci_95, required_replications
from src.pipeline import execute_simulation_pipeline
from src.validation import format_verification_summary
from scipy import stats


def test_load_and_validate_custom_csv_and_routing():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "custom.csv"
        rows = []
        for i in range(12):
            rows.append({
                "obs_day": f"2026-10-0{(i % 2) + 1}",
                "arrival_time": f"{8 + (i % 8):02d}:15",
                "registration_min": 4.0 + (i % 3) * 0.5,
                "doctor_min": 10.0 + (i % 4),
                "xray_scan_min": 11.0 if i < 6 else np.nan,
                "billing_min": 6.5 + (i % 3) * 0.4,
                "pharmacy_min": 8.0 if i < 9 else np.nan,
                "dressing_min": 9.0 if i < 6 else np.nan,
            })
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        loaded = load_and_validate_input_csv(csv_path)
        assert set(loaded["obs_day"].unique()) == {1, 2}
        assert (loaded["patient_type"] == "OP").all()
        probs = estimate_routing_probs(loaded)
        assert abs(probs["xray"] - 0.5) < 1e-9
        assert abs(probs["pharmacy"] - 0.75) < 1e-9

        bad_csv = Path(tmp) / "bad.csv"
        pd.DataFrame({"registration_min": [1.0, 2.0]}).to_csv(bad_csv, index=False)
        with pytest.raises(ValueError):
            load_and_validate_input_csv(bad_csv)


def test_cp1252_csv_with_en_dash_loads_cleanly():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "win1252.csv"
        lines = ["obs_day,patient_type,arrival_hour,registration_min,doctor_min,xray_scan_min,billing_min,pharmacy_min,dressing_min"]
        for i in range(6):
            lines.append(f"Day\u2013{i % 2 + 1},OP,{9 + i % 4},{3.5+i*0.2},{10+i},{11+i},{6+i*0.3},{8+i},{9+i}")
        csv_path.write_bytes("\n".join(lines).encode("cp1252"))
        df = load_and_validate_input_csv(csv_path)
        assert len(df) == 6
        assert set(df["obs_day"].unique()) == {1, 2}


def test_flexible_column_headers_and_empirical_fidelity_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        csv_path = tmp_root / "clinic_excel.csv"
        rng = np.random.default_rng(123)
        n = 40
        pd.DataFrame({
            "Day": [1 + (i // 20) for i in range(n)],
            "Hour": [9 + (i % 6) for i in range(n)],
            "Registration (min)": rng.uniform(2.0, 5.0, size=n),
            "Doctor Consult": rng.uniform(8.0, 15.0, size=n),
            "X-Ray\u2013Scan (min)": rng.uniform(7.0, 14.0, size=n),
            "Billing Time": rng.uniform(4.0, 9.0, size=n),
            "Pharmacy (min)": rng.uniform(5.0, 12.0, size=n),
            "Dressing": rng.uniform(6.0, 13.0, size=n),
        }).to_csv(csv_path, index=False, encoding="cp1252")

        loaded = load_and_validate_input_csv(csv_path)
        res = execute_simulation_pipeline(
            raw_df=loaded,
            project_root=tmp_root,
            n_replications=3,
            sim_days=30,
            warmup_days=2,
            scenario_codes=["S0", "S2"],
            sampling_mode="empirical",
        )
        val_df = res["val_df"]
        # Simulated S0 service times must stay tightly calibrated to the user's real CSV inputs
        svc_rows = val_df[val_df["metric"].str.contains("Time")]
        assert (svc_rows["rel_error_pct"] < 5.0).all()


def test_pipeline_runs_on_user_dataframe_in_temp_root():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        raw_df = generate_observational_dataset(tmp_root / "obs.csv", n_days=4, seed=42)
        res = execute_simulation_pipeline(
            raw_df=raw_df,
            project_root=tmp_root,
            n_replications=2,
            sim_days=20,
            warmup_days=2,
            scenario_codes=["S0", "S6"],
        )
        assert set(res["summary_df"]["scenario"]) == {"S0", "S6"}
        assert (tmp_root / "outputs" / "tables" / "scenario_comparison.csv").exists()
        assert (tmp_root / "outputs" / "figures" / "fig6_scenario_wait_comparison.png").exists()


def test_fast_variate_generation_matches_scipy_means():
    rng = np.random.default_rng(777)
    specs = [
        ("expon", (0.0, 5.0)),
        ("erlang", (3.0, 0.0, 4.0)),
        ("weibull_min", (1.85, 0.0, 12.8)),
        ("lognorm", (0.42, 0.0, 4.2)),
        ("triang", (0.35, 4.5, 14.0)),
    ]
    for dist_name, params in specs:
        fit = FitResult("svc", dist_name, params, 0.01, 0.9, 1.0, 0.9, 0.1, 100.0, 100, 5.0, 2.0)
        draws = [sample_fitted_variate(fit, rng) for _ in range(4000)]
        theo_mean = float(getattr(stats, dist_name).mean(*params))
        assert abs(np.mean(draws) - theo_mean) / theo_mean < 0.05, f"Mean mismatch for {dist_name}"


def test_input_fitting_goodness_of_fit():
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "obs.csv"
        df = generate_observational_dataset(csv_path, n_days=10, seed=1234)
        fitted, op_rates, ip_rates = fit_all_services(df)
        assert set(fitted.keys()) == {"registration", "doctor", "xray_scan", "billing", "pharmacy", "dressing"}
        for svc, res in fitted.items():
            assert res.ks_pvalue > 0.01, f"{svc} KS p-value too low: {res.ks_pvalue}"
            assert res.sample_size > 50
        assert sum(op_rates.values()) > 40.0
        assert sum(ip_rates.values()) > 10.0


def test_ci95_and_replications_formula():
    vals = np.array([10.0, 12.0, 11.0, 9.0, 13.0, 10.5, 11.5, 10.0, 12.0, 11.0])
    mean, std, hw, rel = ci_95(vals)
    assert abs(mean - 11.0) < 1e-9
    assert hw > 0.0
    assert rel == hw / mean
    n_req = required_replications(vals, target_rel_precision=0.05)
    assert n_req >= 2
    with pytest.raises(ValueError):
        required_replications(vals, target_rel_precision=0.0)


def test_arrival_rate_validation_summary_and_best_scenario_helpers():
    cleaned = validate_arrival_rates({8: 5, 9: 8.5})
    assert cleaned == {8: 5.0, 9: 8.5}
    with pytest.raises(ValueError):
        validate_arrival_rates({25: 1.0})
    with pytest.raises(ValueError):
        validate_arrival_rates({8: -0.5})

    fit = FitResult("doctor", "weibull_min", (1.85, 0.0, 12.8), 0.02, 0.75, 2.0, 0.6, 0.3, 120.4, 50, 11.4, 6.2)
    assert "doctor: weibull_min" in fit.summary_line()

    summary_df = pd.DataFrame([
        {"scenario": "S0", "mean_wait_min": 134.1},
        {"scenario": "S2", "mean_wait_min": 107.2},
    ])
    best = best_scenario_by_wait(summary_df)
    assert best["scenario"] == "S2"

    ver_df = pd.DataFrame([{"check": "Conservation", "observed": "ok", "passed": True}])
    assert "[PASS] Conservation: ok" in format_verification_summary(ver_df)
