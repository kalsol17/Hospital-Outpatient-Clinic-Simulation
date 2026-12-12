"""
Shared end-to-end simulation pipeline orchestrator used by both `run_all.py` (CLI)
and `dashboard.py` (interactive user CSV upload & simulation).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd

from src.input_modeling import (
    estimate_routing_probs,
    extract_empirical_samples,
    fit_all_services,
    save_fitted_parameters,
)
from src.output_analysis import (
    fit_response_surface,
    run_scenario_replications,
    run_warmup_study,
    service_kpi_table,
    summarize_scenarios,
)
from src.scenarios import build_scenarios
from src.validation import run_empirical_validation, run_verification_suite
from src.visualization import (
    plot_acd_diagram,
    plot_arrival_and_shifts,
    plot_input_fitting,
    plot_scenario_waits,
    plot_timeseries_and_pareto,
    plot_utilization_heatmap,
    plot_validation,
    plot_warmup_curve,
)


def execute_simulation_pipeline(
    raw_df: pd.DataFrame,
    project_root: Path,
    n_replications: int = 30,
    sim_days: int = 180,
    warmup_days: int = 14,
    scenario_codes: Optional[List[str]] = None,
    sampling_mode: str = "fitted",
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, object]:
    """
    Fit inputs from `raw_df`, verify, run warm-up + scenario replications,
    validate against empirical observations, and write all tables & figures.
    """
    if n_replications < 1:
        raise ValueError(f"n_replications must be >= 1, got {n_replications}")
    if sim_days < 1:
        raise ValueError(f"sim_days must be >= 1, got {sim_days}")
    if not (0 <= warmup_days < sim_days):
        raise ValueError(f"warmup_days ({warmup_days}) must lie in [0, sim_days ({sim_days}))")
    if sampling_mode not in {"fitted", "empirical"}:
        raise ValueError(f"sampling_mode must be 'fitted' or 'empirical', got '{sampling_mode}'")

    def _notify(msg: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(msg, frac)

    fitted_json = project_root / "data" / "processed" / "fitted_parameters.json"
    tables_dir = project_root / "outputs" / "tables"
    figs_dir = project_root / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    _notify("Fitting Ch. 3 service distributions & hourly arrival rates...", 0.10)
    fitted, op_rates, ip_rates = fit_all_services(raw_df)
    routing_probs = estimate_routing_probs(raw_df)
    empirical_samples = extract_empirical_samples(raw_df)
    save_fitted_parameters(fitted, op_rates, ip_rates, fitted_json, routing_probs=routing_probs)

    fit_table = [
        {
            "service": f.service,
            "best_dist": f.best_dist,
            "params": str(tuple(round(p, 4) for p in f.params)),
            "n": f.sample_size,
            "mean_min": round(f.sample_mean, 3),
            "std_min": round(f.sample_std, 3),
            "ks_stat": round(f.ks_stat, 4),
            "ks_pvalue": round(f.ks_pvalue, 4),
            "chi2_stat": round(f.chi2_stat, 4),
            "chi2_pvalue": round(f.chi2_pvalue, 4),
            "ad_stat": round(f.ad_stat, 4),
            "aic": round(f.aic, 2),
        }
        for f in fitted.values()
    ]
    fit_df = pd.DataFrame(fit_table)
    fit_df.to_csv(tables_dir / "input_fitting_gof.csv", index=False)

    all_scenarios = build_scenarios()
    if scenario_codes:
        normalized_codes = [c.strip().upper() for c in scenario_codes]
        unknown = [c for c in normalized_codes if c not in all_scenarios]
        if unknown:
            raise ValueError(f"Unknown scenario code(s): {unknown}. Valid: {list(all_scenarios.keys())}")
        chosen = list(dict.fromkeys(["S0"] + normalized_codes))
        scenarios = {k: all_scenarios[k] for k in chosen}
    else:
        scenarios = all_scenarios

    _notify("Running automated ACD verification suite...", 0.22)
    ver_df = run_verification_suite(
        scenarios["S0"], fitted, op_rates, ip_rates,
        routing_probs=routing_probs, empirical_samples=empirical_samples, sampling_mode=sampling_mode,
    )
    ver_df.to_csv(tables_dir / "verification_checks.csv", index=False)
    if not ver_df["passed"].all():
        raise RuntimeError(f"Verification checks failed:\n{ver_df}")

    _notify("Running Welch warm-up detection study...", 0.35)
    warmup_study_days = min(60, max(20, sim_days))
    warmup_df = run_warmup_study(
        scenarios["S0"], fitted, op_rates, ip_rates,
        n_replications=min(10, max(4, n_replications)),
        n_days=warmup_study_days,
        routing_probs=routing_probs,
        empirical_samples=empirical_samples,
        sampling_mode=sampling_mode,
    )
    warmup_df.to_csv(tables_dir / "warmup_trajectory.csv", index=False)

    _notify(f"Simulating {len(scenarios)} scenarios × {n_replications} replications × {sim_days} days...", 0.50)
    rep_df, raw_by_sc = run_scenario_replications(
        scenarios=scenarios,
        fitted_services=fitted,
        op_rates=op_rates,
        ip_rates=ip_rates,
        n_replications=n_replications,
        sim_days=sim_days,
        warmup_days=warmup_days,
        base_seed=1000,
        routing_probs=routing_probs,
        empirical_samples=empirical_samples,
        sampling_mode=sampling_mode,
    )
    rep_df.to_csv(tables_dir / "all_replications.csv", index=False)

    _notify("Computing 95% CIs, paired t-tests, validation, and regression...", 0.80)
    summary_df = summarize_scenarios(rep_df, scenarios)
    summary_df.to_csv(tables_dir / "scenario_comparison.csv", index=False)

    svc_df = service_kpi_table(rep_df, scenarios)
    svc_df.to_csv(tables_dir / "service_kpis_ci95.csv", index=False)

    val_df = run_empirical_validation(
        raw_df, rep_df, tolerance_pct=5.0, post_warmup_days=max(1, sim_days - warmup_days)
    )
    val_df.to_csv(tables_dir / "validation_real_vs_sim.csv", index=False)

    if len(scenarios) >= 2:
        reg_res = fit_response_surface(rep_df)
        (tables_dir / "response_surface_regression.json").write_text(
            json.dumps({k: v for k, v in reg_res.items() if k != "summary_text"}, indent=2),
            encoding="utf-8",
        )
        (tables_dir / "response_surface_summary.txt").write_text(reg_res["summary_text"], encoding="utf-8")

    trace_rows = []
    for code, reps in raw_by_sc.items():
        for snap in reps[0]["trace_snapshots"]:
            trace_rows.append({"scenario": code, **snap})
    pd.DataFrame(trace_rows).to_csv(tables_dir / "day45_traces.csv", index=False)

    _notify("Generating 8 figures...", 0.90)
    plot_acd_diagram(figs_dir / "fig1_acd_architecture.png")
    plot_input_fitting(raw_df, fitted, figs_dir / "fig2_input_fitting_gof.png")
    plot_arrival_and_shifts(op_rates, ip_rates, figs_dir / "fig3_arrival_and_shifts.png")
    plot_warmup_curve(warmup_df, warmup_days, figs_dir / "fig4_warmup_analysis.png")
    plot_validation(val_df, figs_dir / "fig5_validation_real_vs_sim.png")
    plot_scenario_waits(summary_df, figs_dir / "fig6_scenario_wait_comparison.png")
    plot_utilization_heatmap(rep_df, figs_dir / "fig7_resource_utilization.png")
    plot_timeseries_and_pareto(raw_by_sc, summary_df, figs_dir / "fig8_intraday_timeseries_and_pareto.png")

    _notify("Simulation complete!", 1.0)
    return {
        "summary_df": summary_df,
        "fit_df": fit_df,
        "val_df": val_df,
        "ver_df": ver_df,
        "routing_probs": routing_probs,
    }
