# Group 8 Project Report: Discrete-Event Simulation of a Hospital Outpatient Clinic Using an Activity Cycle Diagram (ACD) with Shift Calendars

**Course:** Modeling and Simulation of Discrete-Event Systems (Choi & Kang, Wiley 2013)  
**Group:** Group 8 — Hospital Outpatient Clinic  
**Formalism:** Three-Phase Activity Cycle Diagram (ACD) with Resource Shift Calendars (Ch. 6)  
**Reproducibility:** Run `python run_all.py` to regenerate all datasets, tables, statistical tests, and figures.

---

## 1. System Description, Boundaries, Entities, Resources, and KPIs

### 1.1 Real-World System & Decision Context
Hospital outpatient clinics experience pronounced time-varying demand and cross-departmental congestion across registration, physician consultation, shared diagnostic imaging (X-ray/scan), billing, pharmacy dispensing, and wound dressing. The primary operational decision addressed by this study is **how process redesign and physician shift scheduling jointly affect outpatient waiting time, length of stay (LOS), resource utilization, and daily staffing cost**.

The system structure and baseline scenario set are anchored in the open-source discrete-event study **`hxri/hospital_simulation`** (GitHub). In strict compliance with project integrity rules, no simulation code was copied from that repository; instead, the clinic was **rebuilt from scratch in Python** using the **Three-Phase Activity Cycle Diagram (ACD)** methodology with explicit **Shift Calendars** (*Choi & Kang, Ch. 6*).

### 1.2 System Boundaries
* **Included within boundary:** Outpatient arrivals (`08:00–17:00`, Monday–Saturday), Inpatient (IP) diagnostic imaging arrivals competing for the shared X-ray/scan unit, queues and service stations (`registration`, `doctor`, `express_nurse`, `xray_scan`, `billing`, `pharm_billing`, `pharmacy`, `dressing`), and non-preemptive shift schedules.
* **Excluded from boundary:** Inpatient ward beds/nursing outside the X-ray/scan encounter, emergency trauma resuscitations, laboratory blood-draw sub-queues, and overnight/Sunday clinic closures.

### 1.3 Entities & Resident Resources
* **Transient Entities:**
  * **Outpatients (`OP`):** Arrive via a non-homogeneous Poisson process (NHPP) across operating hours `08:00–17:00` (~53 OP/day). Probabilistic routing attributes (`needs_xray`, `needs_pharmacy`, `needs_dressing`, `is_fast_track`) are assigned upon arrival.
  * **Inpatients (`IP`):** Arrive from hospital wards (~16.7 IP/day) strictly for shared `xray_scan` imaging before returning to their ward.
* **Resident Entities (Resources with Shift Calendars):**
  * `registration` (1 clerk, `08:00–17:00` with 30-min lunch `12:30–13:00`)
  * `doctor` (2 physicians; shift schedules vary across Baseline `S0`, Split `S4`, and Staggered `S5`/`S6`)
  * `express_nurse` (0 in `S0–S5`; 1 nurse `08:30–15:30` in `S6`)
  * `xray_scan` (1 shared imaging unit, `08:00–17:00` with lunch)
  * `billing` (1 general billing clerk, `08:00–17:00` with lunch)
  * `pharm_billing` (0 in `S0, S1, S3–S5`; 1 dedicated clerk `08:00–17:00` in `S2` & `S6`)
  * `pharmacy` (1 pharmacist, `08:00–17:30` with lunch)
  * `dressing` (1 nurse/bay, `08:00–17:00` with lunch)

### 1.4 Performance Measures (KPIs)
1. **Wait time per service** (minutes in queue before activity start) and **total outpatient wait time** (mean and P90).
2. **Processing time per patient** and **total outpatient Length of Stay (LOS)**.
3. **Visits per service** over the 6-month post-warmup horizon.
4. **Shift-adjusted resource utilization** (`busy_time / scheduled_on_shift_time`) and **daily staffing cost proxy (USD/day)**.

---

## 2. Data Source, Provenance, and Data-Quality Notes

* **Data Provenance (`data/LICENSES.md`):** In accordance with the project data rule, **zero personal or private patient records** are used. An observational timing dataset (`data/raw/clinic_observations_raw.csv`, 14 clinic days, 738 OP records and 236 IP X-ray records) was synthesized using realistic clinic benchmarks aligned with the `hxri/hospital_simulation` workflow structure.
* **Missing / Assumed Elements:**
  * Inter-station walking times (typically <1 min inside an outpatient wing) are folded into station processing durations.
  * Because `hxri/hospital_simulation` does not publish patient-level raw EHR timestamps, exact hourly arrival profiles (`~53 OP/day`, peaking `09:00–11:30` at `8.0–9.0 OP/hr`) and hourly unit labor proxies (`$95/hr` physician, `$48/hr` express nurse, `$35/hr` support staff) are explicitly documented assumptions.
  * When a resource's shift ends while serving a patient, service finishes **non-preemptively** before the unit transitions `OFF_SHIFT`.

---

## 3. Input Modeling (Chapter 3)

Using `src/input_modeling.py`, five continuous candidate families (`expon`, `erlang`, `weibull_min`, `lognorm`, `triang`) were fitted via maximum likelihood / method-of-moments to each observed service duration column and ranked by **Akaike Information Criterion (AIC)** alongside **Kolmogorov–Smirnov (KS)**, **Chi-Square ($\chi^2$)**, and **Anderson–Darling ($A^2$)** goodness-of-fit tests.

| Service | Best Distribution | Fitted Parameters | $n$ | Mean (min) | Std (min) | KS Stat | KS $p$-value | $\chi^2$ $p$-value | $A^2$ Stat |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `registration` | `lognorm` | `(0.4126, 0.0, 4.1455)` | 738 | 4.507 | 1.875 | 0.0250 | 0.7343 | 0.8094 | 0.4218 |
| `doctor` | `weibull_min` | `(1.9943, 0.0, 12.9674)` | 738 | 11.491 | 6.030 | 0.0370 | 0.2567 | 0.0120 | 0.7633 |
| `xray_scan` | `erlang` | `(3.0, 0.0, 3.9011)` | 520 | 11.703 | 7.536 | 0.0437 | 0.2671 | 0.1948 | 1.6920 |
| `billing` | `lognorm` | `(0.4056, 0.0, 7.2077)` | 738 | 7.840 | 3.458 | 0.0377 | 0.2396 | 0.1079 | 0.4345 |
| `pharmacy` | `erlang` | `(2.0, 0.0, 4.8096)` | 543 | 9.619 | 7.012 | 0.0247 | 0.8851 | 0.2735 | 0.5900 |
| `dressing` | `triang` | `(0.2659, 5.0306, 13.1233)` | 183 | 10.457 | 2.814 | 0.0567 | 0.5788 | 0.4473 | 0.4626 |

All six fitted service distributions pass KS goodness-of-fit comfortably ($p \in [0.2396, 0.8851]$; see `outputs/figures/fig2_input_fitting_gof.png`). Time-varying arrivals are modeled as piecewise-constant NHPP rates estimated directly from the 14-day observation log (`outputs/figures/fig3_arrival_and_shifts.png`).

---

## 4. Conceptual Model: Activity Cycle Diagram (ACD) with Shifts

In the Choi & Kang (Ch. 6) ACD formalism (`docs/acd_diagram.dot`, `outputs/figures/fig1_acd_architecture.png`), every transient and resident entity alternates strictly between **Dead States** (queues/idle resource pools) and **Active States** (timed activities):

* **Dead States (Queues):** `q_reg`, `q_doctor`, `q_express` (S6), `q_xray_op`, `q_xray_ip`, `q_billing`, `q_pharm_billing` (S2/S6), `q_pharmacy`, `q_dressing`.
* **Resident Dead States (Shift-Scheduled Pools):** Each `ResourceUnit` carries a `ShiftCalendar` generating `SHIFT_START` and `SHIFT_END` bound events. A unit can enter an Active State only when `on_shift == True` and `busy == False`.
* **Conditional Guard Logic:**
  * In `S0, S1, S2, S4, S5`, `Act_XRay_OP` and `Act_XRay_IP` compete in FCFS order based on queue entry timestamp.
  * In `S3` and `S6` (`ip_only_when_xray_quiet = True`), `Act_XRay_OP` receives strict priority and `Act_XRay_IP` is gated by the conditional rule: `len(q_xray_op) == 0` AND clock outside the morning peak surge (`09:30–11:30`).

---

## 5. Python Implementation (From-Scratch Modular Architecture)

The simulator is implemented in Python 3.15 (`src/`) with zero external simulation framework dependencies:
* `src/acd_engine.py`: Generic **Three-Phase Executive** (`ACDSimulator`) using a `heapq` Future Event List for **Phase A** (clock advance) and **Phase B** (`ARRIVAL`, `END_ACTIVITY`, `SHIFT_START`, `SHIFT_END`, `WARMUP_RESET`), followed by **Phase C** priority scans across `ConditionalActivity` nodes. Supports **Common Random Numbers (CRN)** via `numpy.random.SeedSequence` (`CRNStreamManager`) spawning 11 independent RNG streams.
* `src/clinic_model.py` & `src/scenarios.py`: Encodes the clinic routing graph and all 7 experimental configurations (`S0`–`S6`).
* `tests/`: 6 automated unit & verification tests (`pytest -v`, 6/6 passing) verifying non-preemptive shift-end completion, CRN determinism, fast variate distribution means, goodness-of-fit, CI/replication sizing, and 7-scenario entity conservation.

---

## 6. Verification & Empirical Validation Chapter

### 6.1 Model Verification
All four automated verification checks in `outputs/tables/verification_checks.csv` passed (`True`):

| Verification Check | Criterion | Observed Output | Status |
| :--- | :--- | :--- | :---: |
| Entity Conservation (OP + IP) | `completed + queued + busy == spawned` | `1875 + 5 + 0 == 1880` | **PASS** |
| Seeded Determinism (CRN) | Same seed diff `== 0.0` | `0.000e+00` | **PASS** |
| Shift-Aware Utilization Bounds | `0 <= util <= 1` for all pools | `reg=0.47, doc=0.59, xray=0.85, bill=0.81, pharm=0.68, dress=0.24` | **PASS** |
| Little's Law (Registration Queue) | `|L_q - lambda * W_q| < 0.05` | `L_q = 0.1801`, `lambda * W_q = 0.1801` (`diff = 0.0000`) | **PASS** |

### 6.2 Validation Against Observational Data
Comparing 30 post-warmup 6-month Baseline (`S0`) replications against the empirical dataset (`outputs/tables/validation_real_vs_sim.csv`, `outputs/figures/fig5_validation_real_vs_sim.png`):

| Metric | Empirical Mean ($n$) | Simulated `S0` Mean ± SD | Rel. Error (%) | Within 5% Tolerance |
| :--- | :---: | :---: | :---: | :---: |
| Registration Time (min) | 4.507 (738) | 4.512 ± 0.021 | 0.11% | **Yes** |
| Doctor Consult Time (min) | 11.491 (738) | 11.489 ± 0.067 | 0.02% | **Yes** |
| X-Ray/Scan Time (min) | 11.703 (520) | 11.716 ± 0.153 | 0.11% | **Yes** |
| Billing Time (min) | 7.840 (738) | 7.818 ± 0.036 | 0.27% | **Yes** |
| Pharmacy Time (min) | 9.619 (543) | 9.622 ± 0.098 | 0.02% | **Yes** |
| Dressing Time (min) | 10.457 (183) | 10.564 ± 0.069 | 1.03% | **Yes** |
| Daily OP Throughput (pts/day) | 52.714 (14) | 52.870 ± 0.554 | 0.30% | **Yes** |

Every validated metric falls well within the 5% tolerance threshold (maximum relative error **1.03%**).

---

## 7. Experimental Design (7 Scenarios, 6 Months, 30 Replications)

* **Horizon & Warm-up:** Each run simulates **180 days (6 months)** with a **14-day warm-up truncation** selected via a Welch 10-replication × 60-day moving average (`outputs/figures/fig4_warmup_analysis.png`), yielding ~**7,523 completed outpatients per replication**.
* **Precision & Replications:** Using **30 CRN replications** per scenario (`seeds 1000..1029`), relative 95% CI half-width on total outpatient wait is **2.3%–3.0%** across all scenarios (exceeding the 5% precision target, which required only `n* = 7–11` replications).

---

## 8. Statistical Output Analysis (Chapter 8)

### 8.1 Scenario Comparison (95% CIs & CRN Paired *t*-Tests vs. Baseline `S0`)

| Scenario | Mean Total Wait (min) ± 95% CI | P90 Wait (min) | Mean LOS (min) | Doctor Wait (min) | X-Ray Wait (min) | Billing Wait (min) | Doctor Util (%) | Daily Cost ($) | $\Delta$ Wait vs `S0` (%) | Paired $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0 Baseline** | 134.09 ± 3.57 | 168.4 | 171.3 | 11.1 | 109.1 | 55.0 | 58.4% | \$3,102.5 | — | — |
| **S1 Direct Dress** | 129.43 ± 3.65 | 163.5 | 166.7 | 11.1 | 109.1 | 55.0 | 58.4% | \$3,102.5 | **-3.47%** | $5.1\times 10^{-10}$ |
| **S2 Sep Pharm Bill** | **107.21 ± 3.24** | 134.6 | 144.8 | 11.1 | 109.1 | **21.3** | 58.4% | \$3,400.0 | **-20.05%** | $1.3\times 10^{-20}$ |
| **S3 IP Quiet X-Ray** | **110.82 ± 2.91** | **131.6** | 148.0 | 11.1 | **35.1** | 55.5 | 58.4% | **\$3,102.5** | **-17.35%** | $6.2\times 10^{-17}$ |
| **S4 Split Shifts** | 178.03 ± 4.52 | 594.4 | 215.3 | 62.6 | 105.9 | 50.6 | 73.7% | \$2,770.0 | +32.77% | $2.2\times 10^{-25}$ |
| **S5 Staggered** | 211.98 ± 5.52 | 890.0 | 249.2 | 80.7 | 116.8 | 59.4 | 83.2% | \$2,627.5 | +58.09% | $3.3\times 10^{-31}$ |
| **S6 Fast-Track+ (G8)** | 122.55 ± 2.86 | 135.7 | 158.7 | 27.9 | **32.3** | **18.8** | 62.7% | \$3,261.0 | **-8.60%** | $1.1\times 10^{-8}$ |

### 8.2 OLS Response-Surface Regression
Regressing mean outpatient waiting time across all 210 replications (`outputs/tables/response_surface_regression.json`, **$R^2 = 0.9182$**, Adjusted $R^2 = 0.9162$):
$$\widehat{W}_{\text{total}} = 387.81 - 15.04\,\text{DoctorHours} - 35.97\,\text{ExpressLane} - 2.64\,\text{DirectDress} - 24.87\,\text{SepPharmBill} - 21.25\,\text{QuietXRay}$$
All structural levers except `DirectDress` ($p = 0.337$ in aggregate OLS, though significant at $-4.66$ min in paired `S1` vs `S0`) are highly statistically significant ($p < 3\times 10^{-6}$).

---

## 9. Recommendation, Cost/Risk Trade-Off, and Limitations

### 9.1 Operational Recommendation
1. **Zero-Cost Immediate Win (`S3` + `S1`):** Scheduling inpatient X-rays strictly during outpatient quiet windows (`S3`) cuts outpatient X-ray wait from **109.1 min to 35.1 min** and total OP wait by **17.35%** (`134.1 -> 110.8 min`, $p = 6.2\times 10^{-17}$) with **\$0 additional daily staffing cost**.
2. **Do Not Cut Doctor Shifts Without Relief (`S4` & `S5`):** Reducing doctor coverage from 17h to 13.5h (`S4`) or 12h (`S5`) saves \$332.5–\$475/day in labor but spikes P90 waiting time to **594–890 min** (severe afternoon/end-of-day queue spillovers).
3. **Recommended Integrated Design (`S6` or `S3 + S2`):**
   * If keeping 2 full-day doctors (`\$3,400/day` combined with `S3 + S2`), clinic bottlenecks at both X-ray and billing are eliminated simultaneously.
   * If doctor hours are constrained to **12 doctor-hours/day**, **Group 8's `S6` Fast-Track Express redesign** offsets the entire 5-hour physician reduction—cutting total wait by **42.2% vs. `S5`** (`212.0 -> 122.6 min`) and **8.6% below Baseline `S0`** (`134.1 -> 122.6 min`, $p = 1.1\times 10^{-8}$) at **\$3,261/day** (\$139/day cheaper than `S2`).

### 9.2 Limitations & Risks
* **Inpatient Delay Risk in `S3`/`S6`:** Holding inpatient X-rays outside `09:30–11:30` increases inpatient imaging wait; urgent/STAT inpatient orders must carry an emergency override flag in practice.
* **Synthetic Parameter Basis:** Service parameters were calibrated to benchmark clinic assumptions rather than direct EHR timestamps; real-world deployment requires re-fitting with Group 6's toolkit on 2–4 weeks of local time-motion logs.
* **Fast-Track Triage Accuracy:** `S6` assumes registration nurses can reliably identify 25% low-acuity non-X-ray patients; mis-triaged patients requiring later physician escalation would erode express-lane gains.
