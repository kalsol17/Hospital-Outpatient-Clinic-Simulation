"""
Interactive Streamlit Dashboard & Live ACD Clinic Simulation / Replay.

Run with:
    python -m streamlit run dashboard.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.input_modeling import (
    estimate_routing_probs,
    load_and_validate_input_csv,
)
from src.output_analysis import best_scenario_by_wait
from src.pipeline import execute_simulation_pipeline
from src.scenarios import build_scenarios

st.set_page_config(
    page_title="Hospital Outpatient Clinic ACD Simulator",
    page_icon="🏥",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
DEFAULT_RAW = ROOT / "data" / "raw" / "clinic_observations_raw.csv"

st.title("🏥 Hospital Outpatient Clinic — ACD Simulation Dashboard")
st.caption(
    "Activity Cycle Diagram (ACD) with Shift Calendars | Input Fitting, Validation & Scenario Analysis | "
    "Rebuilt from scratch in Python (Choi & Kang Ch. 6)"
)

scenarios = build_scenarios()

# Sidebar: User Input File Upload & Live Simulation Runner
with st.sidebar:
    st.header("📂 Upload & Simulate Input CSV")
    uploaded_file = st.file_uploader(
        "Upload clinic observations CSV",
        type=["csv"],
        help=(
            "Required columns: registration_min, doctor_min, xray_scan_min, "
            "billing_min, pharmacy_min, dressing_min, and arrival_hour (or arrival_min_of_day / arrival_time)."
        ),
    )

    if DEFAULT_RAW.exists():
        st.download_button(
            label="⬇ Download Sample Input CSV",
            data=DEFAULT_RAW.read_bytes(),
            file_name="clinic_observations_sample.csv",
            mime="text/csv",
        )

    active_df = None
    input_source_label = "Built-in benchmark dataset"
    if uploaded_file is not None:
        try:
            active_df = load_and_validate_input_csv(uploaded_file)
            input_source_label = f"Uploaded: `{uploaded_file.name}`"
            r_probs = estimate_routing_probs(active_df)
            n_days_obs = int(active_df["obs_day"].nunique())
            n_op = int((active_df["patient_type"] == "OP").sum())
            n_ip = int((active_df["patient_type"] == "IP").sum())
            st.success(
                f"Valid CSV loaded: **{len(active_df)} rows** across **{n_days_obs} day(s)** "
                f"({n_op} OP, {n_ip} IP).\n\n"
                f"Estimated routing: X-Ray `{r_probs['xray']:.1%}`, "
                f"Pharmacy `{r_probs['pharmacy']:.1%}`, Dressing `{r_probs['dressing']:.1%}`."
            )
            with st.expander("Preview uploaded rows"):
                st.dataframe(active_df.head(10), use_container_width=True)
        except Exception as exc:
            st.error(f"Invalid CSV file: {exc}")
            active_df = None
    elif DEFAULT_RAW.exists():
        active_df = load_and_validate_input_csv(DEFAULT_RAW)

    st.divider()
    st.subheader("⚙️ Simulation Settings")
    sampling_label = st.radio(
        "Value generation from input data",
        ["Fitted Distributions (Ch. 3)", "Empirical Bootstrap (Exact Input Rows)"],
        index=0,
    )
    sampling_mode = "fitted" if sampling_label.startswith("Fitted") else "empirical"
    sim_days = st.slider("Simulated days (180 = 6 months)", min_value=30, max_value=180, value=180, step=30)
    n_reps = st.slider("CRN Replications", min_value=5, max_value=30, value=10 if uploaded_file is not None else 30, step=5)
    warmup_days = st.slider("Warm-up truncation (days)", min_value=0, max_value=30, value=14, step=2)
    selected_scenarios = st.multiselect(
        "Scenarios to run (S0 always included)",
        list(scenarios.keys()),
        default=list(scenarios.keys()),
    )

    run_clicked = st.button("🚀 Fit & Simulate Input File", type="primary", use_container_width=True)
    if run_clicked:
        if active_df is None:
            st.error("Please provide a valid CSV file first.")
        else:
            if uploaded_file is not None:
                user_save = ROOT / "data" / "raw" / "user_uploaded_input.csv"
                user_save.parent.mkdir(parents=True, exist_ok=True)
                active_df.to_csv(user_save, index=False)

            prog_bar = st.progress(0.0, text="Starting simulation pipeline...")

            def _ui_cb(msg: str, frac: float) -> None:
                prog_bar.progress(min(1.0, max(0.0, frac)), text=msg)

            execute_simulation_pipeline(
                raw_df=active_df,
                project_root=ROOT,
                n_replications=n_reps,
                sim_days=sim_days,
                warmup_days=warmup_days,
                scenario_codes=selected_scenarios,
                sampling_mode=sampling_mode,
                progress_cb=_ui_cb,
            )
            st.session_state["last_input_label"] = f"{input_source_label} (`{sampling_mode}` mode)"
            st.success("Simulation complete! Dashboard updated.")
            st.rerun()

if "last_input_label" in st.session_state:
    st.info(f"Active simulation results source: {st.session_state['last_input_label']}")

if not (TABLES / "scenario_comparison.csv").exists():
    st.warning(
        "Simulation outputs not found yet. Upload a CSV in the sidebar and click **Fit & Simulate Input File**, "
        "or run `python run_all.py`."
    )
    st.stop()

summary_df = pd.read_csv(TABLES / "scenario_comparison.csv")
svc_df = pd.read_csv(TABLES / "service_kpis_ci95.csv")
val_df = pd.read_csv(TABLES / "validation_real_vs_sim.csv")
ver_df = pd.read_csv(TABLES / "verification_checks.csv")
fit_df = pd.read_csv(TABLES / "input_fitting_gof.csv")
traces_df = pd.read_csv(TABLES / "day45_traces.csv")

tab_overview, tab_acd, tab_val, tab_anim, tab_data = st.tabs([
    "📊 Scenario Comparison",
    "🔄 ACD & Shift Model",
    "✅ Input Modeling & Validation",
    "🎬 Live Intraday Replay",
    "📋 Service-Level KPIs",
])

with tab_overview:
    st.subheader("Executive Decision Matrix (95% CIs, CRN Paired t-Tests)")
    best_row = best_scenario_by_wait(summary_df)
    s0_matches = summary_df[summary_df["scenario"] == "S0"]
    s0_row = s0_matches.iloc[0] if not s0_matches.empty else summary_df.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline (S0) Mean Wait", f"{s0_row['mean_wait_min']:.1f} min", f"±{s0_row['wait_ci95_hw']:.2f}m (95% CI)")
    c2.metric(
        f"Best Wait ({best_row['scenario']})",
        f"{best_row['mean_wait_min']:.1f} min",
        f"{best_row['pct_change_vs_s0']:.1f}% vs S0",
        delta_color="inverse",
    )
    c3.metric(
        "Best Staffing Cost Delta",
        f"${best_row['daily_cost_usd']:.0f}/day",
        f"${best_row['daily_cost_usd'] - s0_row['daily_cost_usd']:+.0f}/day vs S0",
        delta_color="inverse",
    )
    c4.metric("Baseline Doctor Utilization", f"{s0_row['util_doctor_pct']:.1f}%", f"{best_row['scenario']}: {best_row['util_doctor_pct']:.1f}%")

    st.dataframe(summary_df.round(3), use_container_width=True)
    st.download_button(
        "⬇ Download Scenario Results CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="scenario_comparison.csv",
        mime="text/csv",
    )
    col_a, col_b = st.columns(2)
    col_a.image((FIGS / "fig6_scenario_wait_comparison.png").read_bytes(), use_container_width=True)
    col_b.image((FIGS / "fig8_intraday_timeseries_and_pareto.png").read_bytes(), use_container_width=True)

with tab_acd:
    st.subheader("Conceptual Model: Activity Cycle Diagram (ACD) with Resource Shift Calendars")
    st.image((FIGS / "fig1_acd_architecture.png").read_bytes(), use_container_width=True)
    st.image((FIGS / "fig7_resource_utilization.png").read_bytes(), use_container_width=True)

    sel_code = st.selectbox("Inspect Scenario Definition", list(scenarios.keys()), format_func=lambda k: scenarios[k].name)
    sc = scenarios[sel_code]
    st.info(
        f"**Source:** {sc.source_tag} | **Scheduled Doctor Hours:** {sc.total_doctor_hours():.1f} hrs/day | "
        f"**Daily Cost Proxy:** ${sc.daily_staffing_cost:,.1f}/day\n\n{sc.description}"
    )

with tab_val:
    st.subheader("Chapter 3 Input Modeling & Empirical Validation")
    st.markdown("**Automated Verification Suite**")
    st.dataframe(ver_df, use_container_width=True)

    st.markdown("**Ch. 3 Distribution Fitting & Goodness-of-Fit**")
    st.dataframe(fit_df, use_container_width=True)
    st.image((FIGS / "fig2_input_fitting_gof.png").read_bytes(), use_container_width=True)

    st.markdown("**Baseline (S0) Validation vs. Observational Data (5% Tolerance)**")
    st.dataframe(val_df.round(4), use_container_width=True)
    c_v1, c_v2 = st.columns(2)
    c_v1.image((FIGS / "fig5_validation_real_vs_sim.png").read_bytes(), use_container_width=True)
    c_v2.image((FIGS / "fig4_warmup_analysis.png").read_bytes(), use_container_width=True)

with tab_anim:
    st.subheader("Intraday Clinic Replay (15-min Intervals)")
    avail_trace_scenarios = [c for c in scenarios.keys() if c in traces_df["scenario"].unique()]
    if not avail_trace_scenarios:
        st.info("No trace snapshots available for the current run.")
    else:
        anim_sc = st.selectbox(
            "Select Scenario to Replay",
            avail_trace_scenarios,
            index=len(avail_trace_scenarios) - 1,
            key="anim_sc",
        )
        sc_trace = traces_df[traces_df["scenario"] == anim_sc].reset_index(drop=True)

        if st.button("▶ Play Intraday Clinic Animation"):
            placeholder = st.empty()
            for idx, row in sc_trace.iterrows():
                tod = float(row["tod_min"])
                hh, mm = int(tod // 60), int(tod % 60)
                with placeholder.container():
                    st.markdown(f"### 🕒 Clinic Clock: **{hh:02d}:{mm:02d}** (`{scenarios[anim_sc].short_label}`)")
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Reg Queue", int(row["q_reg"]), f"Busy: {int(row['busy_registration'])}/{int(row['onshift_registration'])}")
                    m2.metric("Doctor Queue", int(row["q_doctor"]), f"Busy: {int(row['busy_doctor'])}/{int(row['onshift_doctor'])}")
                    m3.metric("X-Ray Queue (OP/IP)", f"{int(row['q_xray_op'])} / {int(row['q_xray_ip'])}", f"Busy: {int(row['busy_xray_scan'])}/{int(row['onshift_xray_scan'])}")
                    m4.metric("Billing Queue", int(row["q_billing"]), f"Busy: {int(row['busy_billing'])}/{int(row['onshift_billing'])}")
                    m5.metric("Pharmacy / Dress", f"{int(row['q_pharmacy'])} / {int(row['q_dressing'])}", f"Express Q: {int(row.get('q_express', 0))}")
                    st.progress(min(1.0, (idx + 1) / len(sc_trace)))
                time.sleep(0.12)
        else:
            st.line_chart(
                sc_trace.assign(hour=sc_trace["tod_min"] / 60.0).set_index("hour")[["q_doctor", "q_xray_op", "q_billing", "q_pharmacy"]]
            )

with tab_data:
    st.subheader("Per-Service KPIs (Wait Time, Processing Time, Visits)")
    avail_svc_scenarios = list(svc_df["scenario"].unique())
    sc_filter = st.multiselect("Filter Scenarios", avail_svc_scenarios, default=avail_svc_scenarios)
    filtered_svc_df = svc_df[svc_df["scenario"].isin(sc_filter)]
    st.dataframe(filtered_svc_df.round(3), use_container_width=True)
    st.download_button(
        "⬇ Download Filtered Service KPIs CSV",
        data=filtered_svc_df.to_csv(index=False).encode("utf-8"),
        file_name="service_kpis_filtered.csv",
        mime="text/csv",
    )
