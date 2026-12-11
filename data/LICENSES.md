# Data Sources, Provenance, and Licenses

## Ethical & Privacy Compliance
- **Zero Personal Data:** No private or personal patient records, identifiers, or clinical notes are used anywhere in this repository.
- All observational datasets in `data/raw/` are non-personal synthetic/benchmark timing records calibrated to published outpatient clinic parameters and the open reference study (`hxri/hospital_simulation`), as permitted by the project guidelines (Slide 14–15).

## Reference Sources & Licenses
1. **Open Reference Repository:** `hxri/hospital_simulation` (GitHub: https://github.com/hxri/hospital_simulation)
   - Used strictly as a conceptual/parameter reference for baseline outpatient clinic stations (`registration`, `doctor`, `X-ray/scan`, `billing`, `pharmacy`, `dressing`), shift hours, and the 5 operational scenarios.
   - **Clean-room ACD Implementation:** In accordance with project integrity requirements, no source code was copied from `hxri/hospital_simulation`; the entire model is rebuilt from scratch in Python using the Activity Cycle Diagram (ACD) three-phase formalism (Choi & Kang, *Modeling and Simulation of Discrete-Event Systems*, Wiley 2013, Ch. 6).
2. **Generated Raw Timing Dataset (`data/raw/clinic_observations_raw.csv`):**
   - Non-personal service-duration and arrival-timestamp logs generated using documented clinic timing benchmarks (realistic lognormal/gamma/exponential/triangular clinic durations across 14 observational days).
   - License for project-generated data and code: **MIT License** (open-source).
