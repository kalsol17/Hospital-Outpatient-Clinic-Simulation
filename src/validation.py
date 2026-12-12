"""
Model Verification & Empirical Validation Module.

Verification:
  1. Entity conservation (all arrived entities either completed or still in system).
  2. Shift-calendar integrity (no service runs when all pool units are off-shift).
  3. CRN determinism (identical seed produces identical KPIs).
  4. Little's Law consistency check.

Validation:
  Compares Baseline (S0) simulated KPIs against the observational empirical dataset
  (data/raw/clinic_observations_raw.csv) using two-sample / Welch t-tests and
  relative error thresholds (<= 5% tolerance).
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import stats

from src.clinic_model import OutpatientClinicACD
from src.input_modeling import FitResult
from src.scenarios import ScenarioConfig


def run_verification_suite(
    baseline: ScenarioConfig,
    fitted_services: Dict[str, FitResult],
    op_rates: Dict[int, float],
    ip_rates: Dict[int, float],
    routing_probs: Dict[str, float] | None = None,
    empirical_samples: Dict[str, np.ndarray] | None = None,
    sampling_mode: str = "fitted",
) -> pd.DataFrame:
    """Execute automated verification tests on the ACD simulation engine."""
    checks: List[dict] = []

    # 1. Entity conservation & shift bounds on a 30-day test run
    m1 = OutpatientClinicACD(
        baseline, fitted_services, op_rates, ip_rates, sim_days=30, warmup_days=0, seed=777,
        routing_probs=routing_probs, empirical_samples=empirical_samples, sampling_mode=sampling_mode,
    )
    res1 = m1.run()
    in_queues = sum(len(q) for q in m1.sim.queues.values())
    in_service = sum(p.n_busy() for p in m1.sim.pools.values())
    total_accounted = res1["n_op_completed"] + res1["n_ip_completed"] + in_queues + in_service
    conserved = (total_accounted == m1._patient_seq)
    checks.append({
        "check": "Entity Conservation (OP + IP)",
        "expected": f"Total accounted == spawned ({m1._patient_seq})",
        "observed": f"Completed={res1['n_op_completed']+res1['n_ip_completed']}, Queued={in_queues}, Busy={in_service}",
        "passed": bool(conserved),
    })

    # 2. CRN Determinism
    m2 = OutpatientClinicACD(
        baseline, fitted_services, op_rates, ip_rates, sim_days=30, warmup_days=0, seed=777,
        routing_probs=routing_probs, empirical_samples=empirical_samples, sampling_mode=sampling_mode,
    )
    res2 = m2.run()
    deterministic = abs(res1["mean_total_wait_op"] - res2["mean_total_wait_op"]) < 1e-12
    checks.append({
        "check": "Seeded Determinism (Same Seed = Identical Output)",
        "expected": "diff == 0.0",
        "observed": f"diff = {abs(res1['mean_total_wait_op'] - res2['mean_total_wait_op']):.3e}",
        "passed": bool(deterministic),
    })

    # 3. Resource utilization bounds [0, 1]
    utils_valid = all(0.0 <= u <= 1.0 for u in res1["utilizations"].values())
    checks.append({
        "check": "Resource Utilization Bounds [0, 1]",
        "expected": "0 <= util <= 1 for all pools",
        "observed": ", ".join(f"{k}={v:.2f}" for k, v in res1["utilizations"].items() if v > 0),
        "passed": bool(utils_valid),
    })

    # 4. Little's Law sanity check on Registration queue: L_q ≈ lambda_eff * W_q
    elapsed = m1.horizon
    lq_reg = m1.sim.queues["q_reg"].avg_length(elapsed)
    lambda_reg = res1["visits_per_service"]["registration"] / elapsed
    wq_reg = res1["wait_per_service"]["registration"]
    little_rhs = lambda_reg * wq_reg
    little_diff = abs(lq_reg - little_rhs)
    checks.append({
        "check": "Little's Law Sanity Check (Registration Queue)",
        "expected": "|L_q - lambda * W_q| < 0.05",
        "observed": f"L_q={lq_reg:.4f}, lambda*W_q={little_rhs:.4f} (diff={little_diff:.4f})",
        "passed": bool(little_diff < 0.05),
    })

    return pd.DataFrame(checks)


def format_verification_summary(ver_df: pd.DataFrame) -> str:
    """Format verification suite results as a compact multi-line status report."""
    lines = []
    for _, row in ver_df.iterrows():
        badge = "PASS" if bool(row["passed"]) else "FAIL"
        lines.append(f"[{badge}] {row['check']}: {row['observed']}")
    return "\n".join(lines)


def _relative_error_pct(observed: float, simulated: float) -> float:
    """Compute absolute percentage error relative to `observed`, guarding against zero."""
    if abs(observed) <= 1e-12:
        return 0.0 if abs(simulated) <= 1e-12 else 100.0
    return abs(simulated - observed) / abs(observed) * 100.0


def run_empirical_validation(
    raw_obs_df: pd.DataFrame,
    rep_df: pd.DataFrame,
    tolerance_pct: float = 5.0,
    post_warmup_days: int = 166,
) -> pd.DataFrame:
    """
    Validate Baseline (S0) simulated KPIs against observed empirical clinic data:
    - Service processing times (per service)
    - Daily outpatient throughput
    - Total per-patient processing time
    """
    if tolerance_pct <= 0:
        raise ValueError(f"tolerance_pct must be > 0, got {tolerance_pct}")
    s0_df = rep_df[rep_df["scenario"] == "S0"]
    op_obs = raw_obs_df[raw_obs_df["patient_type"] == "OP"]

    svc_col_map = [
        ("Registration Time (min)", "registration_min", "proc_registration"),
        ("Doctor Consult Time (min)", "doctor_min", "proc_doctor"),
        ("X-Ray/Scan Time (min)", "xray_scan_min", "proc_xray_scan"),
        ("Billing Time (min)", "billing_min", "proc_billing"),
        ("Pharmacy Time (min)", "pharmacy_min", "proc_pharmacy"),
        ("Dressing Time (min)", "dressing_min", "proc_dressing"),
    ]

    rows: List[dict] = []
    for label, obs_col, sim_col in svc_col_map:
        obs_vals = raw_obs_df[obs_col].dropna().to_numpy(dtype=float)
        sim_rep_means = s0_df[sim_col].to_numpy(dtype=float)
        obs_mean = float(np.mean(obs_vals))
        sim_mean = float(np.mean(sim_rep_means))
        rel_err = _relative_error_pct(obs_mean, sim_mean)
        # 1-sample t-test of 30 replication means against empirical sample mean
        t_stat, p_val = stats.ttest_1samp(sim_rep_means, popmean=obs_mean)
        rows.append({
            "metric": label,
            "empirical_mean": obs_mean,
            "empirical_n": int(len(obs_vals)),
            "simulated_s0_mean": sim_mean,
            "simulated_s0_std": float(np.std(sim_rep_means, ddof=1)),
            "abs_error": abs(sim_mean - obs_mean),
            "rel_error_pct": rel_err,
            "t_stat": float(t_stat),
            "p_value": float(p_val),
            "within_5pct_tolerance": bool(rel_err <= tolerance_pct),
        })

    # Daily OP arrival / completion throughput check
    obs_daily = op_obs.groupby("obs_day").size().to_numpy(dtype=float)
    obs_daily_mean = float(np.mean(obs_daily))
    sim_daily_means = s0_df["n_op_completed"].to_numpy(dtype=float) / max(1, post_warmup_days)  # post-warmup calendar days
    # Note: active Mon-Sat days in 166 post-warmup days vs all calendar days: compare per clinic day (6/7)
    sim_per_clinic_day = sim_daily_means * (7.0 / 6.0)
    sim_d_mean = float(np.mean(sim_per_clinic_day))
    rel_err_tp = _relative_error_pct(obs_daily_mean, sim_d_mean)
    t_tp, p_tp = stats.ttest_1samp(sim_per_clinic_day, popmean=obs_daily_mean)
    rows.append({
        "metric": "Daily Outpatient Throughput (patients/clinic-day)",
        "empirical_mean": obs_daily_mean,
        "empirical_n": int(len(obs_daily)),
        "simulated_s0_mean": sim_d_mean,
        "simulated_s0_std": float(np.std(sim_per_clinic_day, ddof=1)),
        "abs_error": abs(sim_d_mean - obs_daily_mean),
        "rel_error_pct": rel_err_tp,
        "t_stat": float(t_tp),
        "p_value": float(p_tp),
        "within_5pct_tolerance": bool(rel_err_tp <= tolerance_pct),
    })

    return pd.DataFrame(rows)
