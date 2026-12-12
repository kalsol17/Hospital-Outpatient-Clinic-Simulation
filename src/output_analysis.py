"""
Chapter 8: Output Analysis, Confidence Intervals, Paired t-Tests,
Warm-up Detection, Replication Sizing, and Staffing Optimization.

Follows Choi & Kang (2013), Ch. 8 & Group 6 Toolkit specification.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.acd_engine import MINUTES_PER_DAY
from src.clinic_model import OutpatientClinicACD
from src.input_modeling import FitResult
from src.scenarios import ScenarioConfig


def ci_95(values: List[float] | np.ndarray) -> Tuple[float, float, float, float]:
    """Return (mean, std, half_width, relative_half_width) using Student-t 95% CI."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, 0.0, 0.0
    std = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    hw = t_crit * std / math.sqrt(n)
    rel = (hw / abs(mean)) if abs(mean) > 1e-9 else 0.0
    return mean, std, hw, rel


def required_replications(values: List[float] | np.ndarray, target_rel_precision: float = 0.05) -> int:
    """Estimate replications needed so 95% CI half-width <= target_rel_precision * mean."""
    if target_rel_precision <= 0:
        raise ValueError(f"target_rel_precision must be > 0, got {target_rel_precision}")
    arr = np.asarray(values, dtype=float)
    n0 = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if mean <= 1e-9 or std <= 1e-9:
        return n0
    h_target = target_rel_precision * mean
    t_crit = float(stats.t.ppf(0.975, df=max(1, n0 - 1)))
    n_req = math.ceil((t_crit * std / h_target) ** 2)
    return max(2, int(n_req))


def run_warmup_study(
    baseline: ScenarioConfig,
    fitted_services: Dict[str, FitResult],
    op_rates: Dict[int, float],
    ip_rates: Dict[int, float],
    n_replications: int = 10,
    n_days: int = 60,
    base_seed: int = 5000,
    routing_probs: Dict[str, float] | None = None,
    empirical_samples: Dict[str, np.ndarray] | None = None,
    sampling_mode: str = "fitted",
) -> pd.DataFrame:
    """Compute Welch-style daily average outpatient wait time across replications."""
    daily_waits: Dict[int, List[float]] = {d: [] for d in range(n_days)}
    for r in range(n_replications):
        model = OutpatientClinicACD(
            scenario=baseline,
            fitted_services=fitted_services,
            op_hourly_rates=op_rates,
            ip_hourly_rates=ip_rates,
            sim_days=n_days,
            warmup_days=0,
            seed=base_seed + r,
            routing_probs=routing_probs,
            empirical_samples=empirical_samples,
            sampling_mode=sampling_mode,
        )
        model.run()
        for ent in model.completed_op:
            day = int(ent.arrival_time // MINUTES_PER_DAY)
            if 0 <= day < n_days:
                daily_waits[day].append(ent.total_wait_time())

    rows = []
    for d in range(n_days):
        vals = daily_waits[d]
        rows.append({
            "day": d + 1,
            "mean_wait_min": float(np.mean(vals)) if vals else np.nan,
            "n_patients": len(vals),
        })
    df = pd.DataFrame(rows).dropna()
    df["rolling_5d_wait"] = df["mean_wait_min"].rolling(window=5, min_periods=1).mean()
    return df


def _run_single_rep_task(
    task: Tuple[
        ScenarioConfig,
        Dict[str, FitResult],
        Dict[int, float],
        Dict[int, float],
        int,
        int,
        int,
        int,
        Dict[str, float] | None,
        Dict[str, np.ndarray] | None,
        str,
    ]
) -> Tuple[str, int, dict]:
    sc, fitted_services, op_rates, ip_rates, sim_days, warmup_days, rep, seed, routing_probs, emp_samples, sampling_mode = task
    trace_day = min(45, max(warmup_days, sim_days // 2)) if rep == 0 else None
    trace_int = 15.0 if rep == 0 else None
    model = OutpatientClinicACD(
        scenario=sc,
        fitted_services=fitted_services,
        op_hourly_rates=op_rates,
        ip_hourly_rates=ip_rates,
        sim_days=sim_days,
        warmup_days=warmup_days,
        seed=seed,
        routing_probs=routing_probs,
        empirical_samples=emp_samples,
        sampling_mode=sampling_mode,
    )
    res = model.run(trace_day=trace_day, trace_interval_min=trace_int)
    return sc.code, rep, res


def run_scenario_replications(
    scenarios: Dict[str, ScenarioConfig],
    fitted_services: Dict[str, FitResult],
    op_rates: Dict[int, float],
    ip_rates: Dict[int, float],
    n_replications: int = 30,
    sim_days: int = 180,
    warmup_days: int = 14,
    base_seed: int = 1000,
    routing_probs: Dict[str, float] | None = None,
    empirical_samples: Dict[str, np.ndarray] | None = None,
    sampling_mode: str = "fitted",
) -> Tuple[pd.DataFrame, Dict[str, List[dict]]]:
    """
    Execute CRN-paired replications over `sim_days` for every scenario in parallel.
    Returns (replication_df, raw_results_by_scenario).
    """
    tasks = []
    for code, sc in scenarios.items():
        for rep in range(n_replications):
            tasks.append((
                sc,
                fitted_services,
                op_rates,
                ip_rates,
                sim_days,
                warmup_days,
                rep,
                base_seed + rep,
                routing_probs,
                empirical_samples,
                sampling_mode,
            ))

    max_workers = max(1, min(os.cpu_count() or 4, 8))
    results_map: Dict[Tuple[str, int], dict] = {}
    if max_workers > 1 and len(tasks) >= 4:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for code, rep, res in ex.map(_run_single_rep_task, tasks):
                results_map[(code, rep)] = res
    else:
        for t in tasks:
            code, rep, res = _run_single_rep_task(t)
            results_map[(code, rep)] = res

    records: List[dict] = []
    raw_by_scenario: Dict[str, List[dict]] = {code: [] for code in scenarios}

    for code, sc in scenarios.items():
        for rep in range(n_replications):
            seed = base_seed + rep
            res = results_map[(code, rep)]
            raw_by_scenario[code].append(res)

            rec = {
                "scenario": code,
                "scenario_name": sc.name,
                "short_label": sc.short_label,
                "rep": rep + 1,
                "seed": seed,
                "daily_staffing_cost": sc.daily_staffing_cost,
                "n_op_completed": res["n_op_completed"],
                "n_ip_completed": res["n_ip_completed"],
                "mean_total_wait_op": res["mean_total_wait_op"],
                "p90_total_wait_op": res["p90_total_wait_op"],
                "mean_proc_time_op": res["mean_proc_time_op"],
                "mean_los_op": res["mean_los_op"],
                "mean_xray_wait_ip": res["mean_xray_wait_ip"],
            }
            for svc, val in res["wait_per_service"].items():
                rec[f"wait_{svc}"] = val
            for svc, val in res["proc_per_service"].items():
                rec[f"proc_{svc}"] = val
            for svc, val in res["visits_per_service"].items():
                rec[f"visits_{svc}"] = val
            for pool, val in res["utilizations"].items():
                rec[f"util_{pool}"] = val
            records.append(rec)

    return pd.DataFrame(records), raw_by_scenario


def summarize_scenarios(rep_df: pd.DataFrame, scenarios: Dict[str, ScenarioConfig]) -> pd.DataFrame:
    """Build KPI summary table with 95% confidence intervals and paired t-tests vs S0."""
    s0_waits = rep_df[rep_df["scenario"] == "S0"].sort_values("rep")["mean_total_wait_op"].to_numpy()

    rows = []
    for code, sc in scenarios.items():
        sub = rep_df[rep_df["scenario"] == code].sort_values("rep")
        w_m, w_sd, w_hw, w_rel = ci_95(sub["mean_total_wait_op"])
        los_m, _, los_hw, _ = ci_95(sub["mean_los_op"])
        p90_m, _, p90_hw, _ = ci_95(sub["p90_total_wait_op"])
        proc_m, _, proc_hw, _ = ci_95(sub["mean_proc_time_op"])
        doc_w_m, _, doc_w_hw, _ = ci_95(sub["wait_doctor"])
        xray_w_m, _, xray_w_hw, _ = ci_95(sub["wait_xray_scan"])
        bill_w_m, _, bill_w_hw, _ = ci_95(sub["wait_billing"])
        doc_u_m, _, _, _ = ci_95(sub["util_doctor"])
        xray_u_m, _, _, _ = ci_95(sub["util_xray_scan"])

        if code == "S0":
            diff_wait = 0.0
            t_stat, p_val = 0.0, 1.0
            pct_change = 0.0
        else:
            w_arr = sub["mean_total_wait_op"].to_numpy()
            diff = w_arr - s0_waits
            diff_wait = float(np.mean(diff))
            pct_change = (diff_wait / float(np.mean(s0_waits))) * 100.0
            t_stat, p_val = stats.ttest_rel(w_arr, s0_waits)

        rows.append({
            "scenario": code,
            "short_label": sc.short_label,
            "source_tag": sc.source_tag,
            "daily_cost_usd": sc.daily_staffing_cost,
            "mean_op_completed": float(sub["n_op_completed"].mean()),
            "mean_wait_min": w_m,
            "wait_ci95_hw": w_hw,
            "wait_rel_precision": w_rel,
            "req_replications_5pct": required_replications(sub["mean_total_wait_op"], 0.05),
            "p90_wait_min": p90_m,
            "p90_wait_ci95_hw": p90_hw,
            "mean_proc_min": proc_m,
            "mean_los_min": los_m,
            "los_ci95_hw": los_hw,
            "wait_doctor_min": doc_w_m,
            "wait_xray_min": xray_w_m,
            "wait_billing_min": bill_w_m,
            "util_doctor_pct": doc_u_m * 100.0,
            "util_xray_pct": xray_u_m * 100.0,
            "diff_vs_s0_min": diff_wait,
            "pct_change_vs_s0": pct_change,
            "paired_t_stat": float(t_stat),
            "paired_p_value": float(p_val),
        })
    return pd.DataFrame(rows)


def best_scenario_by_wait(summary_df: pd.DataFrame) -> pd.Series:
    """Return the scenario summary row with the lowest mean outpatient wait time."""
    if summary_df.empty:
        raise ValueError("Cannot select best scenario from an empty summary DataFrame.")
    return summary_df.loc[summary_df["mean_wait_min"].idxmin()]


def service_kpi_table(rep_df: pd.DataFrame, scenarios: Dict[str, ScenarioConfig]) -> pd.DataFrame:
    """Detailed per-service KPI table (wait, processing time, visits) with 95% CIs."""
    services = ["registration", "doctor", "express_nurse", "xray_scan", "billing", "pharm_billing", "pharmacy", "dressing"]
    rows = []
    for code in scenarios:
        sub = rep_df[rep_df["scenario"] == code]
        for svc in services:
            visits_m = float(sub[f"visits_{svc}"].mean())
            if visits_m < 1.0:
                continue
            w_m, _, w_hw, _ = ci_95(sub[f"wait_{svc}"])
            p_m, _, p_hw, _ = ci_95(sub[f"proc_{svc}"])
            rows.append({
                "scenario": code,
                "service": svc,
                "mean_visits_6mo": visits_m,
                "mean_wait_min": w_m,
                "wait_ci95_hw": w_hw,
                "mean_proc_min": p_m,
                "proc_ci95_hw": p_hw,
            })
    return pd.DataFrame(rows)


def fit_response_surface(rep_df: pd.DataFrame) -> Dict[str, object]:
    """
    Ch. 8 Regression / Response-Surface analysis linking operational levers
    (doctor hours, express lane, direct dressing, sep billing, quiet xray, cost)
    to mean outpatient waiting time across all simulated replications.
    """
    if rep_df.empty or rep_df["scenario"].nunique() < 2:
        raise ValueError("Response-surface regression requires replication data for at least 2 scenarios.")
    # Map scenario features onto replication dataframe
    feature_map = {
        "S0": (17.0, 0, 0, 0, 0),
        "S1": (17.0, 0, 1, 0, 0),
        "S2": (17.0, 0, 0, 1, 0),
        "S3": (17.0, 0, 0, 0, 1),
        "S4": (13.5, 0, 0, 0, 0),
        "S5": (12.0, 0, 0, 0, 0),
        "S6": (12.0, 1, 1, 1, 1),
    }
    df = rep_df.copy()
    feats = df["scenario"].map(feature_map)
    df["doctor_hours"] = [f[0] for f in feats]
    df["has_express"] = [f[1] for f in feats]
    df["has_direct_dress"] = [f[2] for f in feats]
    df["has_sep_bill"] = [f[3] for f in feats]
    df["has_quiet_xray"] = [f[4] for f in feats]

    X = df[["doctor_hours", "has_express", "has_direct_dress", "has_sep_bill", "has_quiet_xray"]]
    X = sm.add_constant(X)
    y = df["mean_total_wait_op"]
    model = sm.OLS(y, X).fit()

    return {
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "params": {k: float(v) for k, v in model.params.items()},
        "pvalues": {k: float(v) for k, v in model.pvalues.items()},
        "summary_text": str(model.summary()),
    }
