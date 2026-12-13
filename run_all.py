"""
One-Command Reproducible Pipeline for the Hospital Outpatient Clinic (ACD with Shifts).

Usage:
    python run_all.py
    python run_all.py --input path/to/your_clinic_data.csv
    python run_all.py --input my_data.csv --reps 30 --days 180 --warmup 14
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.input_modeling import (
    generate_observational_dataset,
    load_and_validate_input_csv,
)
from src.pipeline import execute_simulation_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hospital Outpatient Clinic DES pipeline.")
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Optional path to a user-provided clinic observations CSV file.",
    )
    parser.add_argument("--reps", type=int, default=30, help="Number of CRN replications per scenario (default: 30)")
    parser.add_argument("--days", type=int, default=180, help="Simulated days per replication (default: 180 = 6 months)")
    parser.add_argument("--warmup", type=int, default=14, help="Warm-up truncation days (default: 14)")
    parser.add_argument(
        "--seed",
        type=int,
        default=202608,
        help="Random seed for reproducibility (default: 202608).",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=["fitted", "empirical"],
        default="fitted",
        help="Service-time generator: 'fitted' (Ch. 3 best distribution) or 'empirical' (bootstrap from input CSV).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional scenario codes to run (e.g. --scenarios S0 S2 S6; S0 is always included).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Suppress progress bar output (useful for logging).",
    )
    args = parser.parse_args()

    # --- VALIDATION GUARDS ---
    if args.reps < 1:
        parser.error("--reps must be >= 1")
    if args.reps > 1000:
        parser.error("--reps must be <= 1000 to prevent excessive runtimes")
    if args.days < 1:
        parser.error("--days must be >= 1")
    if not (0 <= args.warmup < args.days):
        parser.error("--warmup must satisfy 0 <= warmup < days")

    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    default_csv = root / "data" / "raw" / "clinic_observations_raw.csv"

    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            parser.error(f"Input file not found: {input_path}")
        print(f"[0/7] Loading & validating user input file: {input_path} ...")
        raw_df = load_and_validate_input_csv(input_path)
    else:
        print("[0/7] Generating default non-personal observational dataset (14 clinic days)...")
        raw_df = generate_observational_dataset(default_csv, n_days=14, seed=args.seed)

    def _cli_progress(msg: str, frac: float) -> None:
        if not args.no_progress:
            print(f"  [{int(frac * 100):3d}%] {msg}")

    results = execute_simulation_pipeline(
        raw_df=raw_df,
        project_root=root,
        n_replications=args.reps,
        sim_days=args.days,
        warmup_days=args.warmup,
        scenario_codes=args.scenarios,
        sampling_mode=args.sampling_mode,
        progress_cb=_cli_progress,
    )
    summary_df = results["summary_df"]
    elapsed = time.perf_counter() - t0
    print(f"\nPipeline complete in {elapsed:.2f}s. Results saved under outputs/tables/ and outputs/figures/.")
    print("\n=== Scenario Summary (95% CI & Paired t-test vs. S0) ===")
    cols = ["scenario", "mean_wait_min", "wait_ci95_hw", "pct_change_vs_s0", "paired_p_value", "util_doctor_pct", "daily_cost_usd"]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()