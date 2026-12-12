# Hospital Outpatient Clinic — Discrete-Event Simulation (ACD with Shifts)

**Methodology:** From-scratch Three-Phase Activity Cycle Diagram (ACD) with Resource Shift Calendars (*Choi & Kang, Modeling and Simulation of Discrete-Event Systems, Wiley 2013, Ch. 3, 6, 8*)  
**Reference System:** Hospital outpatient clinic workflow and scenarios inspired by [`hxri/hospital_simulation`](https://github.com/hxri/hospital_simulation) — **rebuilt completely from scratch** using the ACD formalism (zero source code copied).

---

## 1. Quickstart (Windows PowerShell / Terminal)

Run all commands from the project root (`c:\Users\Kaleab\Desktop\simulation pr`):

### First-Time Setup
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Run the Full Simulation Pipeline (One-Command Reproduction)
Rebuilds the observational dataset (or loads your own CSV via `--input`), fits Ch. 3 input distributions, verifies and validates the model, executes **7 scenarios × 30 replications × 180 simulated days (6 months)** in parallel, computes Ch. 8 statistics, and generates all tables and 8 figures:
```powershell
# Default benchmark run
.\.venv\Scripts\python.exe -u run_all.py

# Simulate your own clinic observations CSV file
.\.venv\Scripts\python.exe -u run_all.py --input path\to\your_clinic_data.csv
```
*(Optional faster test run with fewer replications/days or specific scenarios:)*
```powershell
.\.venv\Scripts\python.exe -u run_all.py --input path\to\your_clinic_data.csv --reps 5 --days 60 --scenarios S0 S2 S6
```

### Launch the Interactive Streamlit Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```
Then open **`http://localhost:8501`** in your browser (press `Ctrl+C` in the terminal to stop).

### Run Automated Verification & Unit Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

> **Note:** Calling `.\.venv\Scripts\python.exe` directly avoids Windows Store `python.exe` alias conflicts. If you prefer activating the environment first, run `.\.venv\Scripts\Activate.ps1`.

---

## 2. How the Project Works (Architecture & Pipeline)

### 2.1 Core Three-Phase ACD Engine (`src/acd_engine.py`)
The simulation engine (`ACDSimulator`) implements the **Three-Phase Executive** without any external DES library:
* **Phase A (Clock Advance):** Advances `clock` to the earliest event timestamp in the `heapq` Future Event List (`_fel`).
* **Phase B (Bound Events):** Executes all events due at `clock`, including `OP_ARRIVAL`, `IP_ARRIVAL`, `END_ACTIVITY`, `SHIFT_START`, `SHIFT_END`, `WARMUP_RESET`, and `TRACE_SNAPSHOT`.
* **Phase C (Conditional Activities):** Repeatedly scans `ConditionalActivity` nodes in priority order whenever an entity is waiting in a `QueueNode`, a `ResourceUnit` is idle and on shift in its `ResourcePool`, and any optional guard `condition(sim)` evaluates to `True`.
* **Non-Preemptive Shift Calendars (`ShiftCalendar` & `ShiftWindow`):** Each resource unit follows daily shift windows (Mon–Sat, `08:00–17:00` with staggered 30-min lunch breaks, or custom doctor shift schedules). If `SHIFT_END` triggers while a resource is `BUSY`, `pending_off_shift = True` allows the unit to finish its current patient before going `OFF_SHIFT`. Utilization is computed as `total_busy_time / total_on_shift_time` so overnight closures do not dilute utilization.
* **Common Random Numbers (`CRNStreamManager`):** Spawns 11 independent `numpy.random.Generator` streams via `SeedSequence` (`op_arrivals`, `ip_arrivals`, `routing`, `registration`, `doctor`, `express`, `xray_scan`, `billing`, `pharm_billing`, `pharmacy`, `dressing`) so scenarios share identical arrival and service streams for variance reduction.

### 2.2 Clinic Model & Types of Scenarios (`src/clinic_model.py`, `src/scenarios.py`)
* **Entities:**
  * **Outpatients (`OP`):** Arrive via a time-varying Non-Homogeneous Poisson Process (`08:00–17:00`, ~53 OP/day, peaking `09:00–11:30`). Standard route: `Registration -> Doctor -> [34% X-Ray/Scan] -> Billing -> [72% Pharmacy] -> [24% Dressing] -> Exit`.
  * **Inpatients (`IP`):** Arrive from wards (~16.7 IP/day) and share the `xray_scan` unit before returning to their ward.

#### Scenario Categories (Types)
The 7 simulated configurations in [src/scenarios.py](file:///c:/Users/Kaleab/Desktop/simulation%20pr/src/scenarios.py) span **5 distinct scenario types**:
1. **Baseline Benchmark (`S0`):** Standard sequential clinic workflow with 2 full-day physicians (`08:00–17:00` staggered lunch) and shared FCFS X-ray scheduling.
2. **Process & Queue-Splitting Redesign (`S1`, `S2`):** Alters routing sequence (`S1`: direct dressing after billing) or adds a dedicated counter (`S2`: separate pharmacy billing) without changing doctor shift hours.
3. **Conditional Resource-Gating / Priority Control (`S3`):** Uses an ACD guard condition to protect outpatient X-ray flow by admitting inpatient (`IP`) imaging only when the OP X-ray queue is empty and outside the `09:30–11:30` morning surge.
4. **Workforce Shift-Calendar Redesign (`S4`, `S5`):** Reduces and reshapes physician shift windows (`S4`: `08:00–13:00` & `08:00–17:00`; `S5`: `08:00–13:00` & `10:00–17:00`) to evaluate labor-cost savings vs. congestion risk.
5. **Integrated Fast-Track Redesign (`S6` — Custom Scenario):** Combines a 25% low-acuity Express Nurse lane (`08:30–15:30`), 12h staggered doctor shifts, separate pharmacy billing, direct dressing after billing, and quiet-window IP X-ray gating.

*(Note: Compared with `Sakib2405/Hospital-patient-flow-simulation`, which defines 3 ER/ward demand-shock scenario types—`normal`, `peak` [~2× arrival rates], and `pandemic` [surge + reduced staff]—and lacks its `hospital_sim/` package directory, this project implements the full 5 outpatient scenarios from `hxri/hospital_simulation` plus the custom `S6` fast-track redesign.)*

| Code | Scenario | Scenario Type | Source Basis | Operational & Shift Design |
| :--- | :--- | :--- | :--- | :--- |
| **S0** | Baseline Clinic | Baseline | `hxri simulation_0` | Sequential flow; 2 full-day doctors (`08:00–17:00`, staggered 30-min lunch); FCFS OP/IP X-ray |
| **S1** | Direct Dressing After Billing | Process Redesign | `hxri simulation_1` | Patients needing dressing route directly from Billing to Dressing before Pharmacy |
| **S2** | Separate Pharmacy Billing | Queue Splitting | `hxri simulation_2` | Adds a dedicated `pharm_billing` counter so Rx pricing does not block general billing |
| **S3** | Inpatients Only When X-Ray Quiet | Conditional Gating | `hxri simulation_3` | Priority OP X-ray + ACD conditional guard holding IP X-rays unless `q_xray_op` is empty (`<= 0`) and outside peak surge (`09:30–11:30`) |
| **S4** | Split Doctor Shifts | Shift Scheduling | `hxri simulation_4` | Doctor 1: `08:00–13:00` (5h); Doctor 2: `08:00–17:00` (8.5h) — 13.5 doctor-hrs/day |
| **S5** | Staggered Doctor Shifts | Shift Scheduling | `hxri simulation_5` | Doctor 1: `08:00–13:00` (5h); Doctor 2: `10:00–17:00` (7h) — 12.0 doctor-hrs/day |
| **S6** | Fast-Track Express + Peak Doctor Shifts & Separate Pharm Billing | Integrated Custom | **Group 8 Original** | Routes 25% low-acuity/refill OP via an Express Nurse (`08:30–15:30`), combines 12h staggered doctor shifts, separate pharmacy billing, direct dressing after billing, and quiet-window IP X-ray gating |

### 2.3 Input Modeling (`src/input_modeling.py`)
1. Generates a non-personal 14-day observational dataset (`data/raw/clinic_observations_raw.csv`, 738 OP + 236 IP timing logs).
2. Fits five candidate families (`expon`, `erlang`, `weibull_min`, `lognorm`, `triang`) to each of the 6 clinic stations, selecting the best distribution by **AIC** and evaluating **Kolmogorov–Smirnov (KS)**, **Chi-Square ($\chi^2$)**, and **Anderson–Darling ($A^2$)** goodness-of-fit tests (all 6 services pass KS with $p \in [0.24, 0.89]$).
3. Estimates hourly OP and IP arrival rates (`08:00–17:00`) and saves parameters to `data/processed/fitted_parameters.json`.
4. Samples variates using native `numpy.random.Generator` calls (`sample_fitted_variate`) for fast execution.

### 2.4 Verification & Empirical Validation (`src/validation.py`)
* **Automated Verification Suite (`outputs/tables/verification_checks.csv`):**
  1. Entity conservation (`completed + queued + busy == spawned`)
  2. Seeded determinism (`diff == 0.0` for identical seeds)
  3. Shift-aware resource utilization bounds (`0 <= util <= 1`)
  4. Little's Law sanity check on Registration (`|L_q - lambda * W_q| < 0.05`; observed `0.0000`)
* **Empirical Validation (`outputs/tables/validation_real_vs_sim.csv`):** Compares 30 post-warmup `S0` replications against observational empirical means across all 6 service times and daily OP throughput (all 7 metrics within **5% tolerance**; max relative error **1.03%**).

### 2.5 Output Analysis & Visualization (`src/output_analysis.py`, `src/visualization.py`)
* **Warm-up Detection:** Runs 10 replications × 60 days (`run_warmup_study`) and applies a 5-day rolling Welch trajectory to select a **14-day warm-up truncation**.
* **Parallel Experimentation:** Runs all **7 scenarios × 30 CRN replications × 180 days** in parallel via `ProcessPoolExecutor` (~107s total runtime, ~7,523 post-warmup outpatients per replication).
* **Statistical Inference:** Computes Student-*t* **95% confidence intervals**, CRN **paired *t*-tests** vs. `S0`, required replications for 5% relative precision (`n* = 7–11 <= 30`), and an OLS **response-surface regression** (`statsmodels`, $R^2 = 0.9182$).
* **8 Generated Plots (`outputs/figures/`):**
  1. `fig1_acd_architecture.png` — Activity Cycle Diagram with Dead States, Active States, and Shift Pools
  2. `fig2_input_fitting_gof.png` — 6-panel observed histograms vs. fitted PDFs and KS *p*-values
  3. `fig3_arrival_and_shifts.png` — Hourly OP/IP arrival rates vs. `S0`/`S4`/`S5` doctor shift counts
  4. `fig4_warmup_analysis.png` — Welch daily waiting-time warm-up curve and Day-14 cutoff
  5. `fig5_validation_real_vs_sim.png` — Real vs. Baseline `S0` service durations and relative error (%)
  6. `fig6_scenario_wait_comparison.png` — Total OP wait (95% CI) and grouped station bottleneck decomposition
  7. `fig7_resource_utilization.png` — Shift-adjusted utilization heatmap across `S0`–`S6`
  8. `fig8_intraday_timeseries_and_pareto.png` — Day-45 intraday queue trace (`S0` vs. `S6`) and daily staffing cost vs. wait trade-off

---

## 3. What the Dashboard (`dashboard.py`) Does

The Streamlit web application lets you **upload and simulate your own input CSV file** directly from the sidebar, and inspects all generated CSVs and PNGs across **5 interactive tabs**:

* **Sidebar (`📂 Upload & Simulate Input CSV`):**
  * Upload any clinic observations CSV (`st.file_uploader`) or download a sample template CSV (`⬇ Download Sample Input CSV`).
  * Automatically validates required columns (`registration_min`, `doctor_min`, `xray_scan_min`, `billing_min`, `pharmacy_min`, `dressing_min`, plus `arrival_hour` / `arrival_min_of_day` / `arrival_time`), previews rows, and estimates empirical routing probabilities.
  * Configure `Simulated days` (30–180), `CRN Replications` (5–30), `Warm-up truncation`, and scenarios to run (`S0`–`S6`), then click **`🚀 Fit & Simulate Input File`** to fit distributions, run the ACD simulator, regenerate all tables and 8 plots, and refresh every tab live.

1. **`📊 Scenario Comparison` (Executive Decision Matrix)**
   * Displays 4 top-level metric cards: Baseline (`S0`) mean wait with 95% CI, best-performing wait scenario with % reduction vs. `S0`, staffing cost delta (`$/day`), and baseline vs. best doctor utilization.
   * Renders the full sortable `scenario_comparison.csv` table (mean wait, P90 wait, LOS, bottleneck waits, utilization, cost, % change, and paired *t*-test *p*-values).
   * Displays `fig6_scenario_wait_comparison.png` and `fig8_intraday_timeseries_and_pareto.png` side by side.
2. **`🔄 ACD & Shift Model`**
   * Displays the formal ACD diagram (`fig1_acd_architecture.png`) and shift-adjusted resource utilization heatmap (`fig7_resource_utilization.png`).
   * Provides an interactive **Inspect Scenario Definition** dropdown (`S0`–`S6`) showing each variant's provenance tag, scheduled daily doctor hours, daily cost proxy, and operational/shift rules.
3. **`✅ Input Modeling & Validation`**
   * Shows the automated verification pass/fail table (`verification_checks.csv`).
   * Displays Ch. 3 fitted parameters and KS/$\chi^2$/Anderson–Darling statistics (`input_fitting_gof.csv`) alongside the 6-panel fit chart (`fig2_input_fitting_gof.png`).
   * Shows the Baseline `S0` vs. empirical validation table (`validation_real_vs_sim.csv`) alongside `fig5_validation_real_vs_sim.png` and `fig4_warmup_analysis.png`.
4. **`🎬 Live Intraday Replay`**
   * Lets you pick any scenario (`S0`–`S6`) and replay **Day 45** at 15-minute intervals (`07:00–19:00`) using `day45_traces.csv`.
   * Before playback, displays an intraday line chart of `q_doctor`, `q_xray_op`, `q_billing`, and `q_pharmacy`.
   * Clicking **`▶ Play Day-45 Clinic Animation`** animates live clinic clock time, per-station queue lengths (`Reg`, `Doctor`, `X-Ray OP/IP`, `Billing`, `Pharmacy/Dressing`, `Express`), and `Busy / On-Shift` resource counts step by step with a progress bar.
5. **`📋 Service-Level KPIs`**
   * Provides a multi-select scenario filter over `service_kpis_ci95.csv` to inspect exact 6-month visit counts, mean wait times ± 95% CI, and mean processing times ± 95% CI for every clinic station, with a CSV download button (`⬇ Download Filtered Service KPIs CSV`).

*(A project-local `.streamlit/config.toml` is included so Streamlit runs headless on port `8501` without usage-stats prompts.)*

---

## 4. Key Experimental Results (`outputs/tables/scenario_comparison.csv`)

| Scenario | Mean OP Wait (min) ± 95% CI | P90 Wait (min) | Doctor Util (%) | Daily Cost (USD) | $\Delta$ Wait vs. `S0` | Paired *p*-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0 Baseline** | 134.09 ± 3.57 | 168.4 | 58.4% | \$3,102.5 | — | — |
| **S1 Direct Dress** | 129.43 ± 3.65 | 163.5 | 58.4% | \$3,102.5 | **-3.47%** | $5.10\times 10^{-10}$ |
| **S2 Sep Pharm Bill** | **107.21 ± 3.24** | 134.6 | 58.4% | \$3,400.0 | **-20.05%** | $1.34\times 10^{-20}$ |
| **S3 IP Quiet X-Ray** | **110.82 ± 2.91** | **131.6** | 58.4% | **\$3,102.5** | **-17.35%** | $6.18\times 10^{-17}$ |
| **S4 Split Shifts** | 178.03 ± 4.52 | 594.4 | 73.7% | \$2,770.0 | +32.77% | $2.24\times 10^{-25}$ |
| **S5 Staggered** | 211.98 ± 5.52 | 890.0 | 83.2% | \$2,627.5 | +58.09% | $3.28\times 10^{-31}$ |
| **S6 Fast-Track+ (G8)** | 122.55 ± 2.86 | 135.7 | 62.7% | \$3,261.0 | **-8.60%** | $1.10\times 10^{-8}$ |

---

## 5. Project Structure

```
├── README.md                              # Project guide, architecture, and dashboard docs
├── requirements.txt                       # Python 3.10+ dependencies
├── run_all.py                             # One-command pipeline (data -> fit -> sim -> stats -> plots)
├── dashboard.py                           # Interactive 5-tab Streamlit dashboard + Day-45 animation
├── .streamlit/config.toml                 # Headless & telemetry-free Streamlit config
├── data/
│   ├── LICENSES.md                        # Data provenance, licenses, and zero-PII compliance
│   ├── raw/clinic_observations_raw.csv    # 14-day observational timing dataset (non-personal)
│   └── processed/fitted_parameters.json   # Fitted Ch. 3 distributions and hourly arrival rates
├── docs/
│   ├── acd_diagram.dot                    # Graphviz DOT source for the clinic ACD
│   ├── project_report.md                  # Complete 9-section technical report + validation chapter
│   ├── group6_feedback_template.md        # Week 8 Group 6 Customer Usefulness Rating form
│   └── peer_evaluation_template.md        # Team roles, peer evaluation, and contribution log
├── src/
│   ├── __init__.py
│   ├── acd_engine.py                      # Three-Phase ACD simulator, ShiftCalendar, CRNStreamManager
│   ├── input_modeling.py                  # Ch. 3 distribution fitting, GoF tests, NHPP arrivals
│   ├── scenarios.py                       # ScenarioConfig definitions for S0-S6
│   ├── clinic_model.py                    # Outpatient/Inpatient ACD entities, routing, and KPIs
│   ├── validation.py                      # Verification checks and empirical validation vs. S0
│   ├── output_analysis.py                 # Warm-up, parallel replications, CIs, paired t-tests, OLS
│   └── visualization.py                   # Generates all 8 Matplotlib figures
├── outputs/
│   ├── tables/                            # Generated CSV/JSON/TXT tables and regression summaries
│   └── figures/                           # Generated PNG figures (fig1..fig8)
└── tests/
    ├── test_acd_engine.py                 # Shift non-preemption & CRN determinism tests
    ├── test_clinic_model.py               # 7-scenario entity conservation & routing tests
    └── test_statistics.py                 # Variate accuracy, GoF, CI, and replication sizing tests
```

---

## 6. Ethics & Integrity
* **Zero Personal Data:** No private or personal patient records are used (`data/LICENSES.md`).
* **Clean-Room Implementation:** Built completely from scratch as a Three-Phase ACD in Python; `hxri/hospital_simulation` is cited strictly as the conceptual/scenario reference.
