"""
Publication-quality visualization suite (8+ plots) for Group 8 report and dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.input_modeling import FitResult


plt.rcParams.update({
    "figure.dpi": 140,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


def plot_acd_diagram(output_path: Path) -> None:
    """Plot clean Activity Cycle Diagram (ACD) with Dead States, Active States, and Shift Pools."""
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    def draw_queue(x: float, y: float, label: str, color: str = "#EBF5FB", edge: str = "#2874A6") -> None:
        circ = patches.Circle((x, y), 0.48, facecolor=color, edgecolor=edge, linewidth=1.8)
        ax.add_patch(circ)
        ax.text(x, y, label, ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1B4F72")

    def draw_pool(x: float, y: float, label: str) -> None:
        c1 = patches.Circle((x, y), 0.46, facecolor="#FEF9E7", edgecolor="#B7950B", linewidth=1.6)
        c2 = patches.Circle((x, y), 0.39, facecolor="none", edgecolor="#B7950B", linewidth=1.0, linestyle="--")
        ax.add_patch(c1)
        ax.add_patch(c2)
        ax.text(x, y, label, ha="center", va="center", fontsize=7.5, color="#7D6608")

    def draw_act(x: float, y: float, label: str, color: str = "#FDEDEC", edge: str = "#B03A2E") -> None:
        rect = patches.FancyBboxPatch(
            (x - 0.65, y - 0.34), 1.30, 0.68,
            boxstyle="round,pad=0.06", facecolor=color, edgecolor=edge, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(x, y, label, ha="center", va="center", fontsize=8.2, fontweight="bold", color="#78281F")

    def arrow(x1: float, y1: float, x2: float, y2: float, lbl: str = "", style: str = "-", color: str = "#2C3E50", rad: float = 0.0) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.4, color=color, linestyle=style,
                            connectionstyle=f"arc3,rad={rad}", shrinkA=4, shrinkB=4)
        )
        if lbl:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + (0.18 if rad == 0 else 0.35 * np.sign(rad))
            ax.text(mx, my, lbl, fontsize=7.5, ha="center", va="center", color=color,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    # Main OP horizontal spine
    draw_queue(1.0, 5.2, "q_reg")
    draw_act(2.7, 5.2, "Act_Reg")
    draw_queue(4.4, 5.2, "q_doc")
    draw_act(6.1, 5.2, "Act_Doc")
    draw_queue(7.8, 3.6, "q_xray_op")
    draw_act(9.5, 3.6, "Act_XRay\n(OP)")
    draw_queue(7.8, 5.2, "q_bill")
    draw_act(9.5, 5.2, "Act_Bill")
    draw_queue(11.3, 5.2, "q_pharm")
    draw_act(12.9, 5.2, "Act_Pharm")
    draw_queue(11.3, 3.3, "q_dress")
    draw_act(12.9, 3.3, "Act_Dress")

    # S6 Fast-track + S2 Pharm Billing
    draw_queue(4.4, 6.6, "q_exp\n(S6)", color="#E8F8F5", edge="#117864")
    draw_act(6.1, 6.6, "Act_Exp\n(S6)", color="#E8F8F5", edge="#117864")
    draw_queue(11.3, 6.6, "q_pbill\n(S2)", color="#F4ECF7", edge="#7D3C98")
    draw_act(12.9, 6.6, "Act_PBill\n(S2)", color="#F4ECF7", edge="#7D3C98")

    # Inpatient X-ray branch
    draw_queue(7.8, 1.8, "q_xray_ip\n(S3 Guard)")
    draw_act(9.5, 1.8, "Act_XRay\n(IP)")

    # Resource pools (with shift calendars)
    draw_pool(2.7, 3.8, "Reg\n08-17")
    draw_pool(6.1, 3.8, "Doctors\nShift Cal")
    draw_pool(9.5, 2.7, "X-Ray\n08-17")
    draw_pool(9.5, 6.5, "Billing\n08-17")
    draw_pool(12.9, 4.25, "Pharm/\nDress")

    # Flow arrows
    arrow(0.15, 5.2, 0.52, 5.2, "OP")
    arrow(1.48, 5.2, 2.02, 5.2)
    arrow(3.38, 5.2, 3.92, 5.2, "75%/All")
    arrow(3.2, 5.55, 3.92, 6.45, "S6:25%", style="--", color="#117864")
    arrow(4.88, 6.6, 5.42, 6.6, style="--", color="#117864")
    arrow(6.78, 6.5, 7.55, 5.6, style="--", color="#117864")
    arrow(4.88, 5.2, 5.42, 5.2)
    arrow(6.78, 5.2, 7.32, 5.2, "0.66")
    arrow(6.5, 4.82, 7.45, 3.95, "0.34")
    arrow(8.28, 3.6, 8.82, 3.6)
    arrow(9.2, 3.98, 8.1, 4.85)
    arrow(8.28, 5.2, 8.82, 5.2)
    arrow(10.18, 5.2, 10.82, 5.2, "Rx")
    arrow(10.1, 5.5, 10.85, 6.45, "S2", style="--", color="#7D3C98")
    arrow(11.78, 6.6, 12.22, 6.6, style="--", color="#7D3C98")
    arrow(12.7, 6.22, 11.65, 5.55, style="--", color="#7D3C98")
    arrow(11.78, 5.2, 12.22, 5.2)
    arrow(10.0, 4.82, 10.9, 3.6, "S1/S6", style="--", color="#B03A2E")
    arrow(12.5, 4.82, 11.65, 3.65, "Dress")
    arrow(11.78, 3.3, 12.22, 3.3)
    arrow(8.28, 1.8, 8.82, 1.8, "Quiet?")
    arrow(6.7, 1.8, 7.32, 1.8, "IP")

    # Resource links
    for rx, ry, ax_x, ax_y in [(2.7, 4.26, 2.7, 4.84), (6.1, 4.26, 6.1, 4.84),
                               (9.5, 3.16, 9.5, 3.24), (9.5, 2.24, 9.5, 2.16),
                               (9.5, 6.04, 9.5, 5.56)]:
        ax.plot([rx, ax_x], [ry, ax_y], linestyle=":", color="#B7950B", linewidth=1.6)

    ax.set_title("Group 8: Hospital Outpatient Clinic — Activity Cycle Diagram (ACD) with Shift Calendars",
                 fontsize=13, fontweight="bold", pad=10)
    ax.text(7.0, 0.45,
            "Legend:  Circles = Dead States (Queues)  |  Double Circles = Resident Resource Pools (Shift Calendars)  |  "
            "Rectangles = Active States (Activities)  |  Dashed = Scenario Variants (S1, S2, S3, S6)",
            ha="center", fontsize=8.8, color="#34495E",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F8F9F9", ec="#D5D8DC"))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_input_fitting(raw_df: pd.DataFrame, fitted: Dict[str, FitResult], output_path: Path) -> None:
    """6-panel empirical histogram vs. fitted Ch. 3 distribution PDF."""
    col_map = {
        "registration": ("registration_min", "Registration"),
        "doctor": ("doctor_min", "Doctor Consult"),
        "xray_scan": ("xray_scan_min", "X-Ray / Scan"),
        "billing": ("billing_min", "Billing"),
        "pharmacy": ("pharmacy_min", "Pharmacy"),
        "dressing": ("dressing_min", "Dressing"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (svc, (col, title)) in zip(axes.flat, col_map.items()):
        vals = raw_df[col].dropna().to_numpy(dtype=float)
        fit = fitted[svc]
        ax.hist(vals, bins=24, density=True, alpha=0.55, color="#3498DB", edgecolor="white", label="Observed")
        x = np.linspace(max(0.1, vals.min()), vals.max(), 250)
        dist = getattr(stats, fit.best_dist)
        ax.plot(x, dist.pdf(x, *fit.params), color="#C0392B", lw=2.0,
                label=f"{fit.best_dist} (KS p={fit.ks_pvalue:.2f})")
        ax.set_title(f"{title} (n={fit.sample_size}, mean={fit.sample_mean:.2f}m)")
        ax.set_xlabel("Duration (min)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.suptitle("Chapter 3 Input Modeling: Empirical Histograms vs. Fitted Distributions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_arrival_and_shifts(op_rates: Dict[int, float], ip_rates: Dict[int, float], output_path: Path) -> None:
    """Plot hourly NHPP arrival rates overlaid with doctor shift profiles."""
    hours = sorted(op_rates.keys()) if op_rates else list(range(8, 17))
    op_vals = [op_rates.get(h, 0.0) for h in hours]
    ip_vals = [ip_rates.get(h, 0.0) for h in hours]

    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(hours))
    w = 0.36
    ax1.bar(x - w / 2, op_vals, width=w, color="#2E86C1", label="Outpatient Arrival Rate (OP/hr)")
    ax1.bar(x + w / 2, ip_vals, width=w, color="#E67E22", label="Inpatient X-Ray Rate (IP/hr)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{h:02d}:00" for h in hours])
    ax1.set_ylabel("Arrivals per Hour")
    ax1.set_xlabel("Hour of Day")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    s0_docs = [2 if (8 <= h <= 16 and h != 12) else (1.5 if h == 12 else 0) for h in hours]
    s4_docs = [2 if (8 <= h < 12) else (1.5 if h == 12 else (1 if 13 <= h <= 16 else 0)) for h in hours]
    s5_docs = [1 if (8 <= h <= 9 or 13 <= h <= 16) else (2 if 10 <= h <= 12 else 0) for h in hours]
    ax2.step(x, s0_docs, where="mid", color="#27AE60", lw=2.0, label="S0 Doctors (17h/day)")
    ax2.step(x, s4_docs, where="mid", color="#8E44AD", lw=2.0, ls="--", label="S4 Split (8-1, 8-5)")
    ax2.step(x, s5_docs, where="mid", color="#C0392B", lw=2.0, ls=":", label="S5 Staggered (8-1, 10-5)")
    ax2.set_ylabel("Active Doctors on Shift")
    ax2.set_ylim(0, 2.8)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5, ncol=2)
    ax1.set_title("Time-Varying Clinic Arrival Profile vs. Doctor Shift Calendars")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_warmup_curve(warmup_df: pd.DataFrame, warmup_days: int, output_path: Path) -> None:
    """Welch warm-up trajectory plot across days 1..60."""
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.plot(warmup_df["day"], warmup_df["mean_wait_min"], alpha=0.45, color="#5DADE2", label="Daily Mean Wait (10 reps)")
    ax.plot(warmup_df["day"], warmup_df["rolling_5d_wait"], color="#1B4F72", lw=2.2, label="5-Day Moving Average")
    ax.axvline(warmup_days, color="#C0392B", ls="--", lw=1.8, label=f"Warm-up Truncation = Day {warmup_days}")
    ax.set_xlabel("Simulated Day")
    ax.set_ylabel("Mean Outpatient Wait Time (min)")
    ax.set_title("Chapter 8 Warm-up Detection (Welch Daily Moving Average)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_validation(val_df: pd.DataFrame, output_path: Path) -> None:
    """Empirical vs. Baseline (S0) simulated KPIs validation chart."""
    svc_df = val_df[val_df["metric"].str.contains("Time")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.8, 1.0]})

    x = np.arange(len(svc_df))
    w = 0.35
    ax1.bar(x - w / 2, svc_df["empirical_mean"], width=w, color="#2E86C1", label="Empirical Observation")
    ax1.bar(x + w / 2, svc_df["simulated_s0_mean"], width=w, color="#27AE60",
            yerr=1.96 * svc_df["simulated_s0_std"], capsize=3, label="Simulated S0 (30 reps)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace(" Time (min)", "") for m in svc_df["metric"]], rotation=20, ha="right")
    ax1.set_ylabel("Mean Duration (min)")
    ax1.set_title("Validation: Service Times (Real vs. Simulated S0)")
    ax1.legend()

    ax2.barh(val_df["metric"].str.replace(" (min)", "").str.replace(" (patients/clinic-day)", ""),
             val_df["rel_error_pct"], color="#52BE80")
    ax2.axvline(5.0, color="#C0392B", ls="--", lw=1.6, label="5% Tolerance Threshold")
    ax2.set_xlabel("Absolute Relative Error (%)")
    ax2.set_title("Relative Validation Error (%)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_scenario_waits(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Compare total wait time (95% CI) and bottleneck conditional waits across S0-S6."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    x = np.arange(len(summary_df))
    colors = ["#5D6D7E" if c == "S0" else ("#117864" if c == "S6" else "#2E86C1") for c in summary_df["scenario"]]
    bars = ax1.bar(x, summary_df["mean_wait_min"], yerr=summary_df["wait_ci95_hw"], capsize=4, color=colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(summary_df["short_label"], rotation=22, ha="right")
    ax1.set_ylabel("Mean Total Wait per Outpatient (min)")
    ax1.set_title("Total Outpatient Wait Time by Scenario (95% CI, n=30)")
    ax1.set_ylim(0, summary_df["mean_wait_min"].max() * 1.15)
    for b, val, hw in zip(bars, summary_df["mean_wait_min"], summary_df["wait_ci95_hw"]):
        ax1.text(b.get_x() + b.get_width() / 2, val + hw + 3.0, f"{val:.1f}m", ha="center", va="bottom", fontsize=8.5)

    # Grouped bottleneck waits (mean wait among patients visiting each station)
    w = 0.26
    ax2.bar(x - w, summary_df["wait_doctor_min"], width=w, label="Doctor Wait", color="#E74C3C")
    ax2.bar(x, summary_df["wait_xray_min"], width=w, label="X-Ray Wait (OP)", color="#F39C12")
    ax2.bar(x + w, summary_df["wait_billing_min"], width=w, label="Billing Wait", color="#8E44AD")
    ax2.set_xticks(x)
    ax2.set_xticklabels(summary_df["short_label"], rotation=22, ha="right")
    ax2.set_ylabel("Mean Conditional Wait per Visit (min)")
    ax2.set_title("Bottleneck Wait-Time Decomposition by Station")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_utilization_heatmap(rep_df: pd.DataFrame, output_path: Path) -> None:
    """Shift-aware resource utilization (%) across all 7 scenarios."""
    pools = ["registration", "doctor", "xray_scan", "billing", "pharmacy", "dressing"]
    grouped = rep_df.groupby("scenario")[[f"util_{p}" for p in pools]].mean() * 100.0
    ordered = [c for c in ["S0", "S1", "S2", "S3", "S4", "S5", "S6"] if c in grouped.index]
    grouped = grouped.loc[ordered]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(grouped.values, cmap="YlOrRd", aspect="auto", vmin=15, vmax=95)
    ax.set_xticks(np.arange(len(pools)))
    ax.set_xticklabels(["Registration", "Doctor", "X-Ray/Scan", "Billing", "Pharmacy", "Dressing"])
    ax.set_yticks(np.arange(len(grouped.index)))
    ax.set_yticklabels(grouped.index)

    for i in range(len(grouped.index)):
        for j in range(len(pools)):
            val = grouped.values[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    color="white" if val > 65 else "black", fontsize=9, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Shift-Aware Utilization (%)")
    ax.set_title("Resource Utilization Across Scenarios (Shift-Adjusted On-Shift Hours)")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_timeseries_and_pareto(
    raw_by_scenario: Dict[str, List[dict]],
    summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Left: Intraday queue time series (S0 vs S6). Right: Daily cost vs. wait Pareto frontier."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    codes = list(raw_by_scenario.keys())
    c_base = "S0" if "S0" in raw_by_scenario else codes[0]
    c_alt = "S6" if "S6" in raw_by_scenario else codes[-1]
    t0 = pd.DataFrame(raw_by_scenario[c_base][0]["trace_snapshots"])
    t6 = pd.DataFrame(raw_by_scenario[c_alt][0]["trace_snapshots"])
    if not t0.empty and not t6.empty:
        hrs0 = t0["tod_min"] / 60.0
        hrs6 = t6["tod_min"] / 60.0

        ax1.plot(hrs0, t0["q_doctor"], label=f"{c_base} Doctor Queue", color="#C0392B", lw=2.0)
        ax1.plot(hrs6, t6["q_doctor"], label=f"{c_alt} Doctor Queue", color="#117864", lw=2.0)
        ax1.plot(hrs0, t0["q_billing"], label=f"{c_base} Billing Queue", color="#E67E22", ls="--", lw=1.6)
        ax1.plot(hrs6, t6["q_billing"], label=f"{c_alt} Billing Queue", color="#2980B9", ls="--", lw=1.6)
        ax1.set_xlabel("Time of Day (Hour)")
        ax1.set_ylabel("Queue Length (Patients)")
        ax1.set_title(f"Intraday Queue Dynamics ({c_base} vs. {c_alt})")
        ax1.legend(fontsize=8.5)

    # Cost vs Wait Trade-off
    for _, row in summary_df.iterrows():
        c = "#117864" if row["scenario"] == "S6" else ("#C0392B" if row["scenario"] == "S0" else "#2E86C1")
        ax2.scatter(row["daily_cost_usd"], row["mean_wait_min"], s=110, color=c, zorder=4)
        ax2.annotate(row["scenario"], (row["daily_cost_usd"], row["mean_wait_min"]),
                     textcoords="offset points", xytext=(6, 4), fontsize=9, fontweight="bold")
    ax2.set_xlabel("Daily Staffing Cost Proxy (USD/day)")
    ax2.set_ylabel("Mean Outpatient Wait Time (min)")
    ax2.set_title("Decision Trade-Off: Staffing Cost vs. Patient Wait")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
