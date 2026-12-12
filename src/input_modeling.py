"""
Chapter 3: Input Modeling, Empirical Observation Dataset Generation,
Distribution Fitting, Goodness-of-Fit Testing, and Time-Varying Arrival Estimation.

Follows Choi & Kang (2013), Ch. 3 & Group 6 Toolkit specification.
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


CANDIDATE_DISTS = ("expon", "erlang", "weibull_min", "lognorm", "triang")

# Published / benchmark clinic parameters calibrated to outpatient hospital flow
# (used to synthesize non-personal observational logs when clinic access is unavailable)
REFERENCE_CLINIC_SPEC: Dict[str, dict] = {
    "registration": {
        "dist": "lognorm",
        "params": {"s": 0.42, "loc": 0.0, "scale": 4.2},  # mean ~ 4.58 min
        "description": "Patient check-in, demographics & card verification",
    },
    "doctor": {
        "dist": "weibull_min",
        "params": {"c": 1.85, "loc": 0.0, "scale": 12.8},  # mean ~ 11.4 min
        "description": "Outpatient consultation with attending physician",
    },
    "xray_scan": {
        "dist": "erlang",
        "params": {"a": 3, "loc": 0.0, "scale": 3.7},  # mean = 11.1 min (~82% util)
        "description": "Diagnostic X-ray / imaging scan",
    },
    "billing": {
        "dist": "lognorm",
        "params": {"s": 0.38, "loc": 0.0, "scale": 7.2},  # mean ~ 7.74 min (consult + Rx pricing)
        "description": "Cashier / insurance & prescription billing settlement",
    },
    "pharmacy": {
        "dist": "erlang",
        "params": {"a": 2, "loc": 0.0, "scale": 4.8},  # mean = 9.6 min
        "description": "Prescription verification and dispensing",
    },
    "dressing": {
        "dist": "triang",
        "params": {"c": 0.35, "loc": 4.5, "scale": 14.0},  # [4.5, 9.4, 18.5], mean ~ 10.8 min
        "description": "Wound care, injection, or outpatient dressing",
    },
}

# Hourly outpatient arrival rates (patients/hour) from 08:00 to 17:00 (~53 OP/day)
# Morning surge 09:00-12:00, post-lunch wave 13:00-16:00
HOURLY_OP_RATES: Dict[int, float] = {
    8: 5.0,
    9: 8.0,
    10: 9.0,
    11: 7.5,
    12: 4.5,
    13: 5.5,
    14: 6.0,
    15: 4.5,
    16: 3.0,
}

# Inpatient X-ray/scan hourly demand (patients/hour) 08:00-17:00 (~16.7 IP/day)
HOURLY_IP_RATES: Dict[int, float] = {
    8: 1.5,
    9: 2.2,
    10: 2.5,
    11: 2.0,
    12: 1.5,
    13: 2.0,
    14: 2.2,
    15: 1.8,
    16: 1.0,
}


@dataclass
class FitResult:
    service: str
    best_dist: str
    params: Tuple[float, ...]
    ks_stat: float
    ks_pvalue: float
    chi2_stat: float
    chi2_pvalue: float
    ad_stat: float
    aic: float
    sample_size: int
    sample_mean: float
    sample_std: float

    def summary_line(self) -> str:
        """Return a concise one-line summary of the fitted distribution and GoF metrics."""
        return (
            f"{self.service}: {self.best_dist} (n={self.sample_size}, "
            f"mean={self.sample_mean:.2f}m, KS p={self.ks_pvalue:.3f}, AIC={self.aic:.1f})"
        )


def generate_observational_dataset(
    output_csv: Path,
    n_days: int = 14,
    seed: int = 202608,
) -> pd.DataFrame:
    """
    Generate a clean, non-personal observational dataset of clinic timings
    and arrival counts over `n_days` operating days for input modeling.
    """
    if n_days <= 0:
        raise ValueError(f"n_days must be >= 1, got {n_days}")
    rng = np.random.default_rng(seed)
    rows: List[dict] = []

    patient_counter = 0
    for day in range(n_days):
        # Generate OP arrivals via thinning / piecewise Poisson
        for hour, rate_per_hr in HOURLY_OP_RATES.items():
            n_arr = int(rng.poisson(rate_per_hr))
            arr_offsets = np.sort(rng.uniform(0.0, 60.0, size=n_arr))
            for off in arr_offsets:
                patient_counter += 1
                arr_min = hour * 60.0 + float(off)

                # Determine services visited in this observation
                needs_xray = rng.random() < 0.34
                needs_pharm = rng.random() < 0.72
                needs_dress = rng.random() < 0.24

                def draw(svc: str) -> float:
                    spec = REFERENCE_CLINIC_SPEC[svc]
                    dist_obj = getattr(stats, spec["dist"])
                    val = float(dist_obj.rvs(**spec["params"], random_state=rng))
                    return round(max(0.5, val), 2)

                rows.append(
                    {
                        "obs_day": day + 1,
                        "patient_type": "OP",
                        "arrival_hour": hour,
                        "arrival_min_of_day": round(arr_min, 2),
                        "registration_min": draw("registration"),
                        "doctor_min": draw("doctor"),
                        "xray_scan_min": draw("xray_scan") if needs_xray else np.nan,
                        "billing_min": draw("billing"),
                        "pharmacy_min": draw("pharmacy") if needs_pharm else np.nan,
                        "dressing_min": draw("dressing") if needs_dress else np.nan,
                    }
                )

        # Generate IP X-ray arrivals
        for hour, ip_rate in HOURLY_IP_RATES.items():
            n_ip = int(rng.poisson(ip_rate))
            arr_offsets = np.sort(rng.uniform(0.0, 60.0, size=n_ip))
            for off in arr_offsets:
                patient_counter += 1
                arr_min = hour * 60.0 + float(off)
                spec = REFERENCE_CLINIC_SPEC["xray_scan"]
                xray_t = float(stats.erlang.rvs(**spec["params"], random_state=rng))
                rows.append(
                    {
                        "obs_day": day + 1,
                        "patient_type": "IP",
                        "arrival_hour": hour,
                        "arrival_min_of_day": round(arr_min, 2),
                        "registration_min": np.nan,
                        "doctor_min": np.nan,
                        "xray_scan_min": round(max(1.0, xray_t), 2),
                        "billing_min": np.nan,
                        "pharmacy_min": np.nan,
                        "dressing_min": np.nan,
                    }
                )

    df = pd.DataFrame(rows).sort_values(["obs_day", "arrival_min_of_day"]).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def _fit_single_dist(data: np.ndarray, dist_name: str) -> Tuple[Tuple[float, ...], float, float, float, float, float, float]:
    """Fit a SciPy distribution with loc fixed at 0 for positive service times (except triang)."""
    dist = getattr(stats, dist_name)
    if dist_name == "erlang":
        # Fit gamma, round shape a to integer >= 1 for Erlang
        a_fit, _, scale_fit = stats.gamma.fit(data, floc=0.0)
        a_int = max(1, int(round(a_fit)))
        scale_erl = float(np.mean(data) / a_int)
        params: Tuple[float, ...] = (float(a_int), 0.0, scale_erl)
    elif dist_name == "triang":
        params = tuple(float(p) for p in dist.fit(data))
    else:
        params = tuple(float(p) for p in dist.fit(data, floc=0.0))

    # KS test
    ks_stat, ks_p = stats.kstest(data, dist_name, args=params)

    # Chi-square test using decile bins
    n_bins = min(10, max(5, int(np.sqrt(len(data)) // 2)))
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(data, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate edges if ties exist
    edges = np.unique(edges)
    if len(edges) >= 4:
        obs_counts, _ = np.histogram(data, bins=edges)
        cdf_vals = dist.cdf(edges, *params)
        exp_probs = np.diff(cdf_vals)
        exp_probs = np.clip(exp_probs, 1e-9, None)
        exp_probs = exp_probs / exp_probs.sum()
        exp_counts = exp_probs * len(data)
        ddof = max(0, min(len(params) - 1, len(obs_counts) - 2))
        chi2_stat, chi2_p = stats.chisquare(obs_counts, f_exp=exp_counts, ddof=ddof)
    else:
        chi2_stat, chi2_p = 0.0, 1.0

    # Anderson-Darling-like EDF quadratic distance (A^2) for general continuous dist
    u = np.sort(np.clip(dist.cdf(data, *params), 1e-12, 1.0 - 1e-12))
    n = len(u)
    idx = np.arange(1, n + 1)
    ad_stat = float(-n - np.mean((2 * idx - 1) * (np.log(u) + np.log(1.0 - u[::-1]))))

    # AIC = 2k - 2 logL
    pdf_vals = np.clip(dist.pdf(data, *params), 1e-300, None)
    loglik = float(np.sum(np.log(pdf_vals)))
    k = len(params) if dist_name == "triang" else len(params) - 1
    aic = float(2 * k - 2 * loglik)

    return params, float(ks_stat), float(ks_p), float(chi2_stat), float(chi2_p), ad_stat, aic


def fit_all_services(df: pd.DataFrame) -> Tuple[Dict[str, FitResult], Dict[int, float], Dict[int, float]]:
    """
    Fit candidate distributions to each clinic service column and estimate
    hourly arrival rates (NHPP piecewise-constant rates).
    """
    col_map = {
        "registration": "registration_min",
        "doctor": "doctor_min",
        "xray_scan": "xray_scan_min",
        "billing": "billing_min",
        "pharmacy": "pharmacy_min",
        "dressing": "dressing_min",
    }

    fit_results: Dict[str, FitResult] = {}
    for svc, col in col_map.items():
        vals = df[col].dropna().to_numpy(dtype=float)
        best_res = None
        best_aic = float("inf")
        fallback_res = None
        fallback_aic = float("inf")
        emp_mean = float(np.mean(vals))
        for dist_name in CANDIDATE_DISTS:
            try:
                params, ks_s, ks_p, c2_s, c2_p, ad_s, aic = _fit_single_dist(vals, dist_name)
                if not np.isfinite(aic):
                    continue
                cand = FitResult(
                    service=svc,
                    best_dist=dist_name,
                    params=params,
                    ks_stat=ks_s,
                    ks_pvalue=ks_p,
                    chi2_stat=c2_s,
                    chi2_pvalue=c2_p,
                    ad_stat=ad_s,
                    aic=aic,
                    sample_size=int(len(vals)),
                    sample_mean=emp_mean,
                    sample_std=float(np.std(vals, ddof=1)),
                )
                if aic < fallback_aic:
                    fallback_aic = aic
                    fallback_res = cand
                theo_mean = float(getattr(stats, dist_name).mean(*params))
                if np.isfinite(theo_mean) and theo_mean > 0 and abs(theo_mean - emp_mean) / max(emp_mean, 1e-6) <= 0.25:
                    if aic < best_aic:
                        best_aic = aic
                        best_res = cand
            except Exception:
                continue
        if best_res is None:
            best_res = fallback_res
        if best_res is None:
            raise RuntimeError(f"Failed to fit any candidate distribution for {svc}")
        fit_results[svc] = best_res

    # Estimate hourly arrival rates from observed data
    n_days = int(df["obs_day"].nunique())
    if n_days <= 0:
        raise ValueError("Input dataframe must contain at least one observation day.")
    op_df = df[df["patient_type"] == "OP"]
    ip_df = df[df["patient_type"] == "IP"]

    est_op_rates: Dict[int, float] = {}
    est_ip_rates: Dict[int, float] = {}
    active_hours = sorted(
        set(range(8, 17))
        | set(int(h) for h in df["arrival_hour"].dropna().unique() if 0 <= int(h) <= 23)
    )
    for hr in active_hours:
        est_op_rates[hr] = float((op_df["arrival_hour"] == hr).sum() / n_days)
        est_ip_rates[hr] = float((ip_df["arrival_hour"] == hr).sum() / n_days)

    return fit_results, est_op_rates, est_ip_rates


def _read_csv_flexible_encoding(source: Path | object) -> pd.DataFrame:
    """Read CSV bytes using UTF-8-SIG, CP1252 (Windows/Excel), or Latin-1 fallback."""
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        if isinstance(raw_bytes, str):
            return pd.read_csv(io.StringIO(raw_bytes))
    else:
        raw_bytes = Path(source).read_bytes()

    last_err: Exception | None = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            return pd.read_csv(io.StringIO(text))
        except UnicodeDecodeError as exc:
            last_err = exc
    raise ValueError(f"Unable to decode CSV file with UTF-8, CP1252, or Latin-1: {last_err}")


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Auto-map flexible user CSV column headers (case/punctuation/en-dash variants) to canonical names."""
    import re
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    canonical_targets = {
        "registration_min": ["registration_min", "registration", "reg_min", "reg_time", "checkin", "check_in"],
        "doctor_min": ["doctor_min", "doctor", "doc_min", "consult", "consultation", "physician"],
        "xray_scan_min": ["xray_scan_min", "xray", "x_ray", "xray_scan", "x_ray_scan", "scan", "imaging", "radiology"],
        "billing_min": ["billing_min", "billing", "bill_min", "cashier", "payment"],
        "pharmacy_min": ["pharmacy_min", "pharmacy", "pharm_min", "rx"],
        "dressing_min": ["dressing_min", "dressing", "dress_min", "wound"],
        "obs_day": ["obs_day", "day", "obs_date", "date"],
        "patient_type": ["patient_type", "type", "patient_category", "category"],
        "arrival_hour": ["arrival_hour", "hour", "arr_hr"],
        "arrival_min_of_day": ["arrival_min_of_day", "arrival_min", "arr_min"],
        "arrival_time": ["arrival_time", "arr_time", "timestamp"],
    }
    rename_map: Dict[str, str] = {}
    used_targets = set(out.columns)
    for col in out.columns:
        if col in canonical_targets:
            continue
        norm = re.sub(r"[^a-z0-9]+", "_", col.lower()).strip("_")
        # Remove trailing unit hints like _min, _mins, _minutes for matching
        norm_base = re.sub(r"_(min|mins|minutes)$", "", norm)
        for target, aliases in canonical_targets.items():
            if target in used_targets:
                continue
            if norm in aliases or norm_base in aliases or any(norm_base.startswith(a) for a in aliases if len(a) >= 4):
                # Avoid matching pharm_billing to billing or pharmacy
                if target in ("billing_min", "pharmacy_min") and "pharm" in norm and "bill" in norm:
                    continue
                rename_map[col] = target
                used_targets.add(target)
                break
    if rename_map:
        out = out.rename(columns=rename_map)
    return out


def extract_empirical_samples(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Return raw positive empirical arrays per service for bootstrap resampling mode."""
    col_map = {
        "registration": "registration_min",
        "doctor": "doctor_min",
        "xray_scan": "xray_scan_min",
        "billing": "billing_min",
        "pharmacy": "pharmacy_min",
        "dressing": "dressing_min",
    }
    return {
        svc: df[col].dropna().to_numpy(dtype=float)
        for svc, col in col_map.items()
    }


def load_and_validate_input_csv(source: Path | object) -> pd.DataFrame:
    """
    Load and validate a user-provided clinic observations CSV (path or file-like buffer).

    Required service columns (minutes):
      registration_min, doctor_min, xray_scan_min, billing_min, pharmacy_min, dressing_min
      (flexible header variants such as 'Registration (min)', 'X-Ray–Scan', etc. are auto-mapped).
    Optional / auto-normalized columns:
      obs_day (int or date string; defaults to 1),
      patient_type ('OP'/'IP'; defaults to 'OP'),
      arrival_hour (auto-derived from arrival_min_of_day / arrival_time, or distributed across 08:00-16:00 if absent).
    """
    df = _read_csv_flexible_encoding(source)
    df = _normalize_column_names(df)
    if df.empty:
        raise ValueError("Input CSV is empty.")

    required_svc_cols = [
        "registration_min",
        "doctor_min",
        "xray_scan_min",
        "billing_min",
        "pharmacy_min",
        "dressing_min",
    ]
    missing = [c for c in required_svc_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required service columns: {missing}. "
            f"Detected columns: {list(df.columns)}"
        )

    if "obs_day" not in df.columns:
        df["obs_day"] = 1
    else:
        if not pd.api.types.is_numeric_dtype(df["obs_day"]):
            unique_days = {v: i + 1 for i, v in enumerate(pd.unique(df["obs_day"]))}
            df["obs_day"] = df["obs_day"].map(unique_days)
        df["obs_day"] = pd.to_numeric(df["obs_day"], errors="raise").astype(int)

    if "patient_type" not in df.columns:
        df["patient_type"] = "OP"
    else:
        df["patient_type"] = df["patient_type"].astype(str).str.strip().str.upper()

    if "arrival_hour" not in df.columns:
        if "arrival_min_of_day" in df.columns:
            df["arrival_hour"] = (pd.to_numeric(df["arrival_min_of_day"], errors="coerce") // 60).astype("Int64")
        elif "arrival_time" in df.columns:
            parsed = pd.to_datetime(df["arrival_time"], errors="coerce")
            df["arrival_hour"] = parsed.dt.hour.astype("Int64")
        else:
            # Distribute across standard 08:00-16:00 operating hours when no arrival timestamp column is present
            df["arrival_hour"] = pd.Series([8 + (i % 9) for i in range(len(df))], index=df.index, dtype="Int64")
    else:
        df["arrival_hour"] = pd.to_numeric(df["arrival_hour"], errors="coerce").astype("Int64")

    for col in required_svc_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        valid = df[col].dropna()
        valid = valid[valid > 0]
        if len(valid) < 5:
            raise ValueError(f"Column '{col}' must contain at least 5 positive numeric values (found {len(valid)}).")
        df.loc[df[col] <= 0, col] = np.nan

    return df


def estimate_routing_probs(df: pd.DataFrame) -> Dict[str, float]:
    """Estimate outpatient service routing probabilities from empirical OP observations."""
    op_df = df[df["patient_type"] == "OP"]
    if len(op_df) == 0:
        return {"xray": 0.34, "pharmacy": 0.72, "dressing": 0.24}
    return {
        "xray": float(np.clip(op_df["xray_scan_min"].notna().mean(), 0.0, 1.0)),
        "pharmacy": float(np.clip(op_df["pharmacy_min"].notna().mean(), 0.0, 1.0)),
        "dressing": float(np.clip(op_df["dressing_min"].notna().mean(), 0.0, 1.0)),
    }


def save_fitted_parameters(
    fit_results: Dict[str, FitResult],
    op_rates: Dict[int, float],
    ip_rates: Dict[int, float],
    output_json: Path,
    routing_probs: Dict[str, float] | None = None,
) -> None:
    payload = {
        "services": {k: asdict(v) for k, v in fit_results.items()},
        "hourly_op_arrival_rates": op_rates,
        "hourly_ip_arrival_rates": ip_rates,
        "routing_probs": routing_probs or {"xray": 0.34, "pharmacy": 0.72, "dressing": 0.24},
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def validate_arrival_rates(hourly_rates: Dict[int, float]) -> Dict[int, float]:
    """Validate that hourly arrival rates map hours [0, 23] to non-negative rates."""
    cleaned: Dict[int, float] = {}
    for hour, rate in hourly_rates.items():
        if not (0 <= int(hour) <= 23):
            raise ValueError(f"Hour must be in 0..23, got {hour}")
        if float(rate) < 0:
            raise ValueError(f"Arrival rate for hour {hour} cannot be negative: {rate}")
        cleaned[int(hour)] = float(rate)
    return cleaned


def sample_fitted_variate(fit: FitResult, rng: np.random.Generator) -> float:
    """Fast Ch. 3 variate generation using native NumPy Generator (100x faster than scipy.rvs)."""
    d = fit.best_dist
    p = fit.params
    if d == "expon":
        loc, scale = p
        val = loc + float(rng.exponential(scale))
    elif d == "erlang":
        a, loc, scale = p
        val = loc + float(rng.gamma(a, scale))
    elif d == "weibull_min":
        c, loc, scale = p
        val = loc + scale * float(rng.weibull(c))
    elif d == "lognorm":
        s, loc, scale = p
        val = loc + float(rng.lognormal(mean=float(np.log(scale)), sigma=s))
    elif d == "triang":
        c, loc, scale = p
        val = float(rng.triangular(left=loc, mode=loc + c * scale, right=loc + scale))
    else:
        dist = getattr(stats, d)
        val = float(dist.rvs(*p, random_state=rng))
    return max(0.25, val)
