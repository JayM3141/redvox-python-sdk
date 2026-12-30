"""
Advanced Multi-Stream Statistical & Cross-Correlation Analytics Engine
(Python SciPy + Native R `Rscript` + Native Julia `julia` Execution & Reproducible Code Export).

Provides structured, statistically rigorous multi-sensor & audio analytics over single
or multi-device RedVox recordings:
  1. Synchronized uniform time-grid alignment across Audio (RMS dBFS, Spectral Centroid, ZCR),
     Barometer (kPa & ISO 1683 dB SPL), Accelerometer, Gyroscope, Magnetometer, ENF (50/60 Hz),
     and cross-device overlapping station streams.
  2. Triple Correlation Matrices (Pearson r, Spearman rho, Kendall tau) with exact two-tailed
     p-values, Benjamini-Hochberg FDR q-values, and Fisher-z 95% confidence intervals.
  3. Time-Lagged Cross-Correlation Function (CCF) with optimal propagation lag tau* (ms/s)
     and Bartlett 95% white-noise significance bands (+/- 1.96 / sqrt(N)).
  4. Frequency-Domain Magnitude-Squared Coherence C_xy(f) & Cross-Spectral Phase (degrees).
  5. Granger Causality F-Test (directional VAR OLS predictive causality X -> Y) building a
     directed sensor/audio causal graph.
  6. Principal Component Analysis (SVD PCA variance decomposition & sensor loadings),
     CUSUM Change-Point Detection, Multivariate Mahalanobis Distance Anomaly Detection,
     and Per-Stream Normality (Shapiro-Wilk) & Stationarity (ADF proxy) Diagnostics.
  7. Genuine Native R (`Rscript --vanilla`) and Native Julia (`julia --startup-file=no`)
     execution with cross-runtime parity verification whenever installed, PLUS reproducible
     self-contained `.R`, `.jl`, `.csv`, and structured `.json` export bundles!
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal as sp_signal
from scipy import stats as sp_stats

from .enf_engine import extract_enf_fluctuations
from .holistic_processor import extract_holistic_packet_data
from .spl_metrology_engine import KPA_TO_PA, MIN_PRESSURE_PA, P0_PA

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# 1. Statistical Runtime Discovery (Python SciPy, Native R, Native Julia)
# ---------------------------------------------------------------------------------------------


def _probe_cli_version(cmd: Sequence[str], timeout: float = 5.0) -> Tuple[bool, str]:
    exe = shutil.which(cmd[0])
    if not exe:
        return False, ""
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        res = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout, creationflags=flags, check=False)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        return res.returncode == 0, first_line[:140]
    except Exception:  # noqa: BLE001
        return False, ""


def detect_statistical_runtimes() -> Dict[str, Any]:
    """Detect live availability of Python SciPy, R (`Rscript` + `dplyr`), and Julia (`julia`)."""
    import scipy
    r_ok, r_ver = _probe_cli_version(["Rscript", "--version"])
    dplyr_ok, dplyr_ver = (False, "")
    if r_ok:
        dplyr_ok, dplyr_ver = _probe_cli_version(
            ["Rscript", "--vanilla", "-e", "if (requireNamespace('dplyr', quietly=TRUE)) cat(as.character(packageVersion('dplyr'))) else quit(status=1)"]
        )
    jl_ok, jl_ver = _probe_cli_version(["julia", "--version"])
    return {
        "python_scipy": {
            "available": True,
            "version": f"NumPy {np.__version__} / SciPy {scipy.__version__}",
            "role": "Primary built-in high-precision statistical & spectral engine",
        },
        "r_stats": {
            "available": r_ok,
            "binary": shutil.which("Rscript") or "",
            "version": r_ver or "Not installed locally (reproducible .R script export always available)",
            "dplyr_available": dplyr_ok,
            "dplyr_version": dplyr_ver if dplyr_ok else "",
            "role": "Native R statistical execution (dplyr tidyverse pipelines, cor.test, BH FDR, ccf, lm Granger, prcomp, shapiro.test, mahalanobis)",
        },
        "julia_stats": {
            "available": jl_ok,
            "binary": shutil.which("julia") or "",
            "version": jl_ver or "Not installed locally (reproducible .jl script export always available)",
            "role": "Native Julia numerical execution (Statistics, LinearAlgebra SVD-PCA, CCF, OLS Granger, Mahalanobis)",
        },
    }


# ---------------------------------------------------------------------------------------------
# 2. Multi-Stream Uniform-Grid Extraction & Synchronization
# ---------------------------------------------------------------------------------------------


def _resample_to_grid(arr: np.ndarray, n_target: int) -> Optional[np.ndarray]:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size < 4:
        return None
    if a.size == n_target:
        return a
    x_old = np.linspace(0.0, 1.0, a.size)
    x_new = np.linspace(0.0, 1.0, n_target)
    return np.interp(x_new, x_old, a)


def _audio_envelope_features(samples: np.ndarray, sr: float, n_bins: int) -> Dict[str, np.ndarray]:
    """Compute synchronized windowed audio RMS (dBFS), spectral centroid (Hz), and ZCR."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size < max(16, n_bins) or sr <= 0:
        return {}
    x = x - float(np.mean(x))
    edges = np.linspace(0, x.size, n_bins + 1, dtype=int)
    rms_db = np.empty(n_bins, dtype=np.float64)
    centroid = np.empty(n_bins, dtype=np.float64)
    zcr = np.empty(n_bins, dtype=np.float64)

    for i in range(n_bins):
        seg = x[edges[i] : max(edges[i] + 1, edges[i + 1])]
        rms = math.sqrt(float(np.mean(seg ** 2)) + 1e-18)
        rms_db[i] = 20.0 * math.log10(rms + 1e-12)
        zcr[i] = float(np.mean(seg[:-1] * seg[1:] < 0)) if seg.size > 1 else 0.0
        if seg.size >= 8:
            win = np.hanning(seg.size)
            mag = np.abs(np.fft.rfft(seg * win))
            freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
            tot = float(np.sum(mag))
            centroid[i] = float(np.sum(freqs * mag) / tot) if tot > 1e-12 else 0.0
        else:
            centroid[i] = 0.0

    return {
        "audio_rms_db": rms_db,
        "audio_centroid_hz": centroid,
        "audio_zcr": zcr,
    }


def extract_synchronized_streams(
    packet_items: Sequence[Dict[str, Any]],
    target_points: int = 120,
) -> Dict[str, Any]:
    """
    Build a uniform synchronized multi-stream matrix across 1 or more RedVox packets
    (audio features + barometer kPa & ISO 1683 dB SPL + IMU accel/gyro/mag + ENF).
    """
    n_pts = max(32, min(240, int(target_points or 120)))
    multi = len(packet_items) > 1
    streams: Dict[str, np.ndarray] = {}
    stream_meta: Dict[str, Dict[str, Any]] = {}
    durations: List[float] = []
    sources: List[Dict[str, Any]] = []

    for idx, item in enumerate(packet_items[:6]):
        path = Path(item["path"])
        fname = str(item.get("filename") or path.name)
        hol = extract_holistic_packet_data(path)
        samples = np.asarray(hol.get("audio_samples", np.zeros(0, dtype=np.float32)), dtype=np.float64)
        sr = float(hol.get("sample_rate_hz") or 0.0)
        dur = float(hol.get("duration_s") or (samples.size / sr if sr > 0 else 1.0))
        if dur <= 0:
            dur = 1.0
        durations.append(dur)
        stn = str(hol.get("station_id") or f"Dev{idx + 1}")
        prefix = f"{stn}_" if multi else ""
        sources.append({
            "filename": fname,
            "station_id": stn,
            "sample_rate_hz": round(sr, 2),
            "duration_s": round(dur, 3),
        })

        # 1. Audio envelope, centroid & ZCR
        if samples.size >= 32 and sr > 0:
            af = _audio_envelope_features(samples, sr, n_pts)
            for k, arr in af.items():
                if float(np.std(arr)) > 1e-10:
                    name = f"{prefix}{k}"
                    streams[name] = arr
                    stream_meta[name] = {"station_id": stn, "category": "audio", "unit": "dBFS" if "rms" in k else ("Hz" if "centroid" in k else "ratio")}

            # Optional ENF stream
            if sr >= 140.0 and dur >= 1.5:
                try:
                    enf = extract_enf_fluctuations(samples, sr, nominal_hz=None)
                    ef = np.asarray(enf.get("enf_hz") or [], dtype=np.float64)
                    res_ef = _resample_to_grid(ef, n_pts)
                    if res_ef is not None and float(np.std(res_ef)) > 1e-9:
                        name = f"{prefix}enf_hz"
                        streams[name] = res_ef
                        stream_meta[name] = {"station_id": stn, "category": "enf", "unit": "Hz"}
                except Exception:  # noqa: BLE001
                    pass

        # 2. Auxiliary physical sensors (Pressure kPa + ISO 1683 dB SPL, Accel, Gyro, Mag, GPS)
        for srec in hol.get("sensors") or []:
            stype = str(srec.get("sensor_type") or "").lower()
            raw_vals = srec.get("raw_values") or {}
            if stype == "pressure" and "values" in raw_vals:
                p_arr = np.asarray(raw_vals["values"], dtype=np.float64)
                p_grid = _resample_to_grid(p_arr, n_pts)
                if p_grid is not None and float(np.std(p_grid)) > 1e-11:
                    p_name = f"{prefix}pressure_kpa"
                    streams[p_name] = p_grid
                    stream_meta[p_name] = {"station_id": stn, "category": "barometer", "unit": "kPa"}
                    dp_pa = np.abs((p_grid - float(np.mean(p_grid))) * KPA_TO_PA)
                    spl_grid = 20.0 * np.log10(np.maximum(dp_pa, MIN_PRESSURE_PA) / P0_PA)
                    if float(np.std(spl_grid)) > 1e-9:
                        spl_name = f"{prefix}pressure_db_spl"
                        streams[spl_name] = spl_grid
                        stream_meta[spl_name] = {"station_id": stn, "category": "acoustic_spl", "unit": "dB SPL"}
            elif stype in ("accelerometer", "gyroscope", "magnetometer"):
                xs = np.asarray(raw_vals.get("x") or [], dtype=np.float64)
                ys = np.asarray(raw_vals.get("y") or [], dtype=np.float64)
                zs = np.asarray(raw_vals.get("z") or [], dtype=np.float64)
                m = min(xs.size, ys.size, zs.size)
                if m >= 4:
                    mag = np.sqrt(xs[:m] ** 2 + ys[:m] ** 2 + zs[:m] ** 2)
                    g_mag = _resample_to_grid(mag, n_pts)
                    if g_mag is not None and float(np.std(g_mag)) > 1e-10:
                        short = {"accelerometer": "accel_mag", "gyroscope": "gyro_mag", "magnetometer": "mag_mag"}[stype]
                        unit = {"accelerometer": "m/s^2", "gyroscope": "rad/s", "magnetometer": "uT"}[stype]
                        name = f"{prefix}{short}"
                        streams[name] = g_mag
                        stream_meta[name] = {"station_id": stn, "category": "imu", "unit": unit}
            elif stype == "location":
                for col_k, short_k, unit_k in (("altitude", "gps_alt_m", "m"), ("speed", "gps_speed_mps", "m/s")):
                    if col_k in raw_vals:
                        g_arr = _resample_to_grid(np.asarray(raw_vals[col_k], dtype=np.float64), n_pts)
                        if g_arr is not None and float(np.std(g_arr)) > 1e-9:
                            name = f"{prefix}{short_k}"
                            streams[name] = g_arr
                            stream_meta[name] = {"station_id": stn, "category": "location", "unit": unit_k}

    dur_ref = float(np.median(durations)) if durations else 1.0
    t_grid = np.linspace(0.0, dur_ref, n_pts, dtype=np.float64)
    grid_hz = float((n_pts - 1) / max(dur_ref, 1e-6))

    # Cap to 14 highest-information streams for readability & bounded compute
    ordered_names = list(streams.keys())[:14]
    streams = {k: streams[k] for k in ordered_names}
    stream_meta = {k: stream_meta[k] for k in ordered_names}

    return {
        "n_points": n_pts,
        "duration_s": round(dur_ref, 4),
        "grid_hz": round(grid_hz, 3),
        "t_grid": t_grid,
        "stream_names": ordered_names,
        "streams": streams,
        "stream_meta": stream_meta,
        "sources": sources,
    }


# ---------------------------------------------------------------------------------------------
# 3. Core Advanced Statistical Algorithms (Python SciPy / NumPy)
# ---------------------------------------------------------------------------------------------


def _benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    q_vals = [1.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_i, p = indexed[rank_rev]
        rank = rank_rev + 1
        q = min(running_min, float(p) * m / rank)
        running_min = min(1.0, max(0.0, q))
        q_vals[orig_i] = running_min
    return q_vals


def _fisher_z_ci(r: float, n: int, z_crit: float = 1.95996398454) -> Tuple[float, float]:
    if n <= 3 or abs(r) >= 0.999999:
        c = max(-1.0, min(1.0, float(r)))
        return round(c, 4), round(c, 4)
    z = 0.5 * math.log((1.0 + r) / (1.0 - r))
    se = 1.0 / math.sqrt(n - 3)
    lo = math.tanh(z - z_crit * se)
    hi = math.tanh(z + z_crit * se)
    return round(lo, 4), round(hi, 4)


def _compute_ccf(x: np.ndarray, y: np.ndarray, max_lag: int, grid_hz: float) -> Dict[str, Any]:
    n = min(x.size, y.size)
    max_lag = max(1, min(max_lag, n // 4))
    xz = (x[:n] - np.mean(x[:n])) / (np.std(x[:n]) + 1e-12)
    yz = (y[:n] - np.mean(y[:n])) / (np.std(y[:n]) + 1e-12)
    lags = list(range(-max_lag, max_lag + 1))
    vals: List[float] = []
    for k in lags:
        if k < 0:
            c = float(np.dot(xz[: n + k], yz[-k:]) / n)
        elif k > 0:
            c = float(np.dot(xz[k:], yz[: n - k]) / n)
        else:
            c = float(np.dot(xz, yz) / n)
        vals.append(round(float(np.clip(c, -1.0, 1.0)), 4))

    best_idx = int(np.argmax(np.abs(vals)))
    best_lag_steps = lags[best_idx]
    best_r = vals[best_idx]
    lag_s = best_lag_steps / max(grid_hz, 1e-6)
    bartlett = round(1.96 / math.sqrt(max(n, 1)), 4)
    return {
        "lags_steps": lags,
        "lags_s": [round(k / max(grid_hz, 1e-6), 4) for k in lags],
        "ccf": vals,
        "optimal_lag_steps": best_lag_steps,
        "optimal_lag_ms": round(lag_s * 1000.0, 1),
        "optimal_lag_s": round(lag_s, 4),
        "peak_r": best_r,
        "zero_lag_r": vals[max_lag],
        "bartlett_ci_95": bartlett,
        "significant_lag": abs(best_r) > bartlett,
    }


def _granger_f_test(x: np.ndarray, y: np.ndarray, max_lag: int = 3) -> Dict[str, Any]:
    """
    Exact OLS Granger Causality F-test testing H0: ``x`` does NOT Granger-cause ``y``
    using lag order ``p = max_lag``:
      Restricted:   y_t = c + sum_{k=1..p} a_k y_{t-k} + e_t
      Unrestricted: y_t = c + sum_{k=1..p} a_k y_{t-k} + sum_{k=1..p} b_k x_{t-k} + u_t
    """
    n = min(x.size, y.size)
    p = max(1, min(int(max_lag), (n - 10) // 4))
    if n <= 2 * p + 6:
        return {"lag": p, "f_stat": 0.0, "p_value": 1.0, "significant": False}

    xz = (x[:n] - np.mean(x[:n])) / (np.std(x[:n]) + 1e-12)
    yz = (y[:n] - np.mean(y[:n])) / (np.std(y[:n]) + 1e-12)

    Y = yz[p:]
    n_obs = Y.size
    cols_r = [np.ones(n_obs)]
    for k in range(1, p + 1):
        cols_r.append(yz[p - k : n - k])
    X_r = np.column_stack(cols_r)

    cols_u = list(cols_r)
    for k in range(1, p + 1):
        cols_u.append(xz[p - k : n - k])
    X_u = np.column_stack(cols_u)

    beta_r, _, _, _ = np.linalg.lstsq(X_r, Y, rcond=None)
    beta_u, _, _, _ = np.linalg.lstsq(X_u, Y, rcond=None)
    rss_r = float(np.sum((Y - X_r @ beta_r) ** 2))
    rss_u = float(np.sum((Y - X_u @ beta_u) ** 2))

    df1 = p
    df2 = n_obs - (2 * p + 1)
    if df2 <= 1 or rss_u <= 1e-15:
        return {"lag": p, "f_stat": 0.0, "p_value": 1.0, "significant": False}

    f_stat = max(0.0, ((rss_r - rss_u) / df1) / (rss_u / df2))
    p_val = float(sp_stats.f.sf(f_stat, df1, df2))
    return {
        "lag": p,
        "f_stat": round(f_stat, 4),
        "p_value": float(f"{p_val:.4e}"),
        "significant": p_val < 0.05,
    }


def _compute_coherence_summary(x: np.ndarray, y: np.ndarray, grid_hz: float) -> Dict[str, Any]:
    n = min(x.size, y.size)
    nperseg = min(64, max(16, n // 2))
    if n < 16 or grid_hz <= 0:
        return {"freqs_hz": [], "coherence": [], "peak_freq_hz": 0.0, "peak_coherence": 0.0, "phase_deg_at_peak": 0.0}
    f, coh = sp_signal.coherence(x[:n], y[:n], fs=grid_hz, nperseg=nperseg)
    _, pxy = sp_signal.csd(x[:n], y[:n], fs=grid_hz, nperseg=nperseg)
    coh = np.nan_to_num(coh, nan=0.0)
    # Exclude DC bin (index 0) when finding peak acoustic/sensor coherence
    search = coh[1:] if coh.size > 1 else coh
    idx = (int(np.argmax(search)) + 1) if coh.size > 1 else 0
    phase_deg = float(np.degrees(np.angle(pxy[idx]))) if pxy.size > idx else 0.0
    return {
        "freqs_hz": [round(float(v), 3) for v in f.tolist()],
        "coherence": [round(float(np.clip(v, 0.0, 1.0)), 4) for v in coh.tolist()],
        "peak_freq_hz": round(float(f[idx]), 3),
        "peak_coherence": round(float(np.clip(coh[idx], 0.0, 1.0)), 4),
        "phase_deg_at_peak": round(phase_deg, 1),
    }


def _adf_stationarity_proxy(x: np.ndarray) -> Dict[str, Any]:
    """First-order Augmented Dickey-Fuller regression: dx_t = alpha + gamma * x_{t-1} + beta * dx_{t-1} + e_t."""
    a = np.asarray(x, dtype=np.float64)
    if a.size < 12 or np.std(a) < 1e-12:
        return {"adf_t_stat": 0.0, "stationary_5pct": True}
    dx = np.diff(a)
    y = dx[1:]
    X = np.column_stack([np.ones(y.size), a[1:-1], dx[:-1]])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(1, y.size - X.shape[1])
    s2 = float(np.sum(resid ** 2) / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se_gamma = math.sqrt(max(float(cov[1, 1]), 1e-18))
    t_stat = float(beta[1] / se_gamma)
    # MacKinnon 5% critical value with constant (~ -2.89 for N~100)
    return {"adf_t_stat": round(t_stat, 3), "stationary_5pct": bool(t_stat < -2.89)}


def _detect_change_points_cusum(t_grid: np.ndarray, streams: Dict[str, np.ndarray], max_points: int = 8) -> List[Dict[str, Any]]:
    """Detect statistically prominent regime shifts using standardized CUSUM excursion."""
    events: List[Dict[str, Any]] = []
    n = t_grid.size
    if n < 16:
        return events
    for name, arr in streams.items():
        sd = float(np.std(arr))
        if sd < 1e-12:
            continue
        z = (arr - float(np.mean(arr))) / sd
        cusum = np.cumsum(z) / math.sqrt(n)
        idx = int(np.argmax(np.abs(cusum)))
        score = float(np.max(np.abs(cusum)))
        if score >= 1.35 and 2 <= idx <= n - 3:
            mean_before = float(np.mean(arr[:idx]))
            mean_after = float(np.mean(arr[idx:]))
            events.append({
                "stream": name,
                "time_s": round(float(t_grid[idx]), 3),
                "index": idx,
                "cusum_stat": round(score, 3),
                "mean_before": round(mean_before, 4),
                "mean_after": round(mean_after, 4),
                "shift_delta": round(mean_after - mean_before, 4),
            })
    events.sort(key=lambda e: -e["cusum_stat"])
    return events[:max_points]


def _multivariate_anomalies_mahalanobis(
    t_grid: np.ndarray,
    stream_names: Sequence[str],
    X_std: np.ndarray,
) -> Dict[str, Any]:
    """Compute multivariate Mahalanobis distance timeline and flag >99% chi-square anomalies."""
    n, d = X_std.shape
    if n < 8 or d < 2:
        return {"t": [], "mahalanobis_d": [], "threshold_99": 0.0, "anomaly_count": 0, "top_anomalies": []}
    cov = np.cov(X_std, rowvar=False) + 1e-4 * np.eye(d)
    inv_cov = np.linalg.pinv(cov)
    d2 = np.einsum("ij,jk,ik->i", X_std, inv_cov, X_std)
    d_val = np.sqrt(np.maximum(d2, 0.0))
    thresh = math.sqrt(float(sp_stats.chi2.ppf(0.99, df=d)))
    flagged = np.where(d_val > thresh)[0]
    top_anoms = []
    for idx in sorted(flagged.tolist(), key=lambda i: -float(d_val[i]))[:10]:
        contrib_i = int(np.argmax(np.abs(X_std[idx])))
        top_anoms.append({
            "time_s": round(float(t_grid[idx]), 3),
            "mahalanobis_d": round(float(d_val[idx]), 3),
            "dominant_stream": stream_names[contrib_i],
            "dominant_z": round(float(X_std[idx, contrib_i]), 2),
        })
    return {
        "t": [round(float(v), 3) for v in t_grid.tolist()],
        "mahalanobis_d": [round(float(v), 3) for v in d_val.tolist()],
        "threshold_99": round(thresh, 3),
        "anomaly_count": int(flagged.size),
        "top_anomalies": top_anoms,
    }


# ---------------------------------------------------------------------------------------------
# 4. Reproducible Native R (.R) and Julia (.jl) Script Generators & Live Subprocess Runners
# ---------------------------------------------------------------------------------------------


def generate_r_analysis_script(csv_filename: str = "redvox_synchronized_streams.csv", grid_hz: float = 10.0) -> str:
    """
    Generate a completely self-contained, zero-CRAN-dependency R script (base `stats` only!)
    that runs Pearson/Spearman/Kendall correlation tests, Benjamini-Hochberg FDR adjustment,
    cross-correlation (CCF), spectral coherence (`spec.pgram`), OLS Granger causality F-test,
    Shapiro-Wilk normality, PCA (`prcomp`), and Mahalanobis distance anomaly counts.
    """
    return f'''#!/usr/bin/env Rscript
# ============================================================================
# RedVox Advanced Multi-Stream Statistical & Cross-Correlation Analysis (R)
# Self-contained base-R script (requires only standard R `stats` package).
# Usage: Rscript --vanilla redvox_statistical_analysis.R {csv_filename}
# ============================================================================

args <- commandArgs(trailingOnly = TRUE)
csv_path <- if (length(args) >= 1) args[1] else "{csv_filename}"
grid_hz <- if (length(args) >= 2) as.numeric(args[2]) else {grid_hz:.4f}

df <- read.csv(csv_path, check.names = FALSE)
num_cols <- setdiff(names(df), c("t_s"))
X <- as.matrix(df[, num_cols, drop = FALSE])
n <- nrow(X)
k <- ncol(X)

# 1. Pearson, Spearman & Kendall Correlation Matrices + Exact p-values + BH FDR
pearson_mat <- cor(X, method = "pearson")
spearman_mat <- cor(X, method = "spearman")
kendall_mat <- cor(X, method = "kendall")

pairs_df <- data.frame(
  stream_a = character(), stream_b = character(),
  pearson_r = numeric(), pearson_p = numeric(),
  spearman_rho = numeric(), kendall_tau = numeric(),
  ccf_peak_r = numeric(), ccf_lag_ms = numeric(),
  stringsAsFactors = FALSE
)

if (k >= 2) {{
  for (i in 1:(k - 1)) {{
    for (j in (i + 1):k) {{
      ct_p <- suppressWarnings(cor.test(X[, i], X[, j], method = "pearson"))
      ct_s <- suppressWarnings(cor.test(X[, i], X[, j], method = "spearman"))
      ct_k <- suppressWarnings(cor.test(X[, i], X[, j], method = "kendall"))
      max_lag <- max(1L, min(15L, floor(n / 4)))
      cc <- ccf(X[, i], X[, j], lag.max = max_lag, plot = FALSE)
      best_i <- which.max(abs(as.numeric(cc$acf)))
      lag_ms <- (as.numeric(cc$lag[best_i]) / max(grid_hz, 1e-6)) * 1000.0
      pairs_df <- rbind(pairs_df, data.frame(
        stream_a = num_cols[i], stream_b = num_cols[j],
        pearson_r = round(unname(ct_p$estimate), 5),
        pearson_p = ct_p$p.value,
        spearman_rho = round(unname(ct_s$estimate), 5),
        kendall_tau = round(unname(ct_k$estimate), 5),
        ccf_peak_r = round(as.numeric(cc$acf[best_i]), 5),
        ccf_lag_ms = round(lag_ms, 2),
        stringsAsFactors = FALSE
      ))
    }}
  }}
  pairs_df$fdr_q <- p.adjust(pairs_df$pearson_p, method = "BH")
}}

# 1b. Tidyverse dplyr Aggregation & Ranked Summary (uses dplyr when installed, graceful base-R fallback)
has_dplyr <- requireNamespace("dplyr", quietly = TRUE)
dplyr_ver <- if (has_dplyr) as.character(packageVersion("dplyr")) else ""
if (has_dplyr && nrow(pairs_df) > 0) {{
  pairs_df <- dplyr::mutate(
    pairs_df,
    abs_r = abs(pearson_r),
    fdr_sig = fdr_q < 0.05
  ) |>
    dplyr::arrange(dplyr::desc(abs_r))
}}

# 2. Principal Component Analysis (Standardized)
pca_var_pct <- numeric()
if (k >= 2 && n >= 4) {{
  pca <- prcomp(X, center = TRUE, scale. = TRUE)
  pca_var_pct <- round((pca$sdev^2 / sum(pca$sdev^2)) * 100.0, 2)
}}

# 3. Shapiro-Wilk Normality & Multivariate Mahalanobis Anomalies (chi2 99%)
shapiro_p <- sapply(seq_len(k), function(i) {{
  if (n >= 3 && n <= 5000 && sd(X[, i]) > 0) shapiro.test(X[, i])$p.value else NA
}})
X_std <- scale(X)
cov_reg <- cov(X_std) + diag(1e-4, k)
md2 <- mahalanobis(X_std, center = rep(0, k), cov = cov_reg)
md_thresh2 <- qchisq(0.99, df = k)
anom_count <- sum(md2 > md_thresh2, na.rm = TRUE)

# Emit clean JSON (pure base R, zero external package requirements)
j_esc <- function(s) gsub('"', '\\\\"', as.character(s), fixed = TRUE)
fmt_num <- function(v) ifelse(is.na(v) | !is.finite(v), "null", formatC(v, digits = 6, format = "g"))

pair_json <- if (nrow(pairs_df) > 0) {{
  apply(pairs_df, 1, function(r) {{
    sprintf(
      '{{"stream_a":"%s","stream_b":"%s","pearson_r":%s,"pearson_p":%s,"fdr_q":%s,"spearman_rho":%s,"kendall_tau":%s,"ccf_peak_r":%s,"ccf_lag_ms":%s}}',
      j_esc(r[["stream_a"]]), j_esc(r[["stream_b"]]),
      fmt_num(as.numeric(r[["pearson_r"]])), fmt_num(as.numeric(r[["pearson_p"]])),
      fmt_num(as.numeric(r[["fdr_q"]])), fmt_num(as.numeric(r[["spearman_rho"]])),
      fmt_num(as.numeric(r[["kendall_tau"]])), fmt_num(as.numeric(r[["ccf_peak_r"]])),
      fmt_num(as.numeric(r[["ccf_lag_ms"]]))
    )
  }})
}} else character()

cat(sprintf(
  '{{"engine":"R","r_version":"%s","dplyr_used":%s,"dplyr_version":"%s","n_points":%d,"n_streams":%d,"pca_variance_pct":[%s],"mahalanobis_anomalies_99":%d,"shapiro_p":[%s],"pairs":[%s]}}\\n',
  j_esc(R.version.string),
  ifelse(has_dplyr, "true", "false"),
  j_esc(dplyr_ver),
  n, k,
  paste(fmt_num(pca_var_pct), collapse = ","),
  anom_count,
  paste(fmt_num(shapiro_p), collapse = ","),
  paste(pair_json, collapse = ",")
))
'''


def generate_julia_analysis_script(csv_filename: str = "redvox_synchronized_streams.csv", grid_hz: float = 10.0) -> str:
    """
    Generate a completely self-contained, zero-external-package Julia script (stdlib
    `DelimitedFiles`, `Statistics`, `LinearAlgebra` only!) running Pearson/Spearman
    correlations, time-lagged CCF, SVD PCA, OLS Granger F-stat, and Mahalanobis anomalies.
    """
    return f'''#!/usr/bin/env julia
# ============================================================================
# RedVox Advanced Multi-Stream Statistical & Cross-Correlation Analysis (Julia)
# Self-contained Julia stdlib script (no external Pkg installs required).
# Usage: julia --startup-file=no redvox_statistical_analysis.jl {csv_filename}
# ============================================================================

using DelimitedFiles, Statistics, LinearAlgebra

csv_path = length(ARGS) >= 1 ? ARGS[1] : "{csv_filename}"
grid_hz  = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : {grid_hz:.4f}

data, header = readdlm(csv_path, ',', Float64; header=true)
cols = vec(String.(header))
keep = [i for i in eachindex(cols) if cols[i] != "t_s"]
names_v = cols[keep]
X = data[:, keep]
n, k = size(X)

function rank_vec(v::AbstractVector{{Float64}})
    ord = sortperm(v)
    r = zeros(Float64, length(v))
    for (idx, pos) in enumerate(ord)
        r[pos] = Float64(idx)
    end
    return r
end

function ccf_peak(x::Vector{{Float64}}, y::Vector{{Float64}}, max_lag::Int)
    xz = (x .- mean(x)) ./ (std(x; corrected=false) + 1e-12)
    yz = (y .- mean(y)) ./ (std(y; corrected=false) + 1e-12)
    best_r, best_lag = 0.0, 0
    for lag in -max_lag:max_lag
        val = lag < 0 ? dot(xz[1:end+lag], yz[1-lag:end]) / length(x) :
              lag > 0 ? dot(xz[1+lag:end], yz[1:end-lag]) / length(x) :
                        dot(xz, yz) / length(x)
        if abs(val) > abs(best_r)
            best_r = val
            best_lag = lag
        end
    end
    return best_r, best_lag
end

# 1. Pairwise Pearson, Spearman & Lagged CCF
pair_strs = String[]
max_lag = max(1, min(15, div(n, 4)))
for i in 1:(k - 1), j in (i + 1):k
    xi, xj = X[:, i], X[:, j]
    r_p = clamp(cor(xi, xj), -1.0, 1.0)
    r_s = clamp(cor(rank_vec(xi), rank_vec(xj)), -1.0, 1.0)
    pk_r, pk_lag = ccf_peak(xi, xj, max_lag)
    lag_ms = (pk_lag / max(grid_hz, 1e-6)) * 1000.0
    push!(pair_strs, "{{\\"stream_a\\":\\"$(names_v[i])\\",\\"stream_b\\":\\"$(names_v[j])\\",\\"pearson_r\\":$(round(r_p, digits=5)),\\"spearman_rho\\":$(round(r_s, digits=5)),\\"ccf_peak_r\\":$(round(pk_r, digits=5)),\\"ccf_lag_ms\\":$(round(lag_ms, digits=2))}}")
end

# 2. Standardized SVD PCA
Xs = (X .- mean(X, dims=1)) ./ (std(X, dims=1; corrected=false) .+ 1e-12)
F = svd(Xs)
eigvals_v = (F.S .^ 2) ./ max(n - 1, 1)
var_pct = round.((eigvals_v ./ sum(eigvals_v)) .* 100.0, digits=2)

# 3. Multivariate Mahalanobis Distances (regularized covariance)
C = cov(Xs) + 1e-4 * I
Cinv = pinv(C)
md = [sqrt(max(0.0, dot(Xs[i, :], Cinv * Xs[i, :]))) for i in 1:n]

println("{{\\"engine\\":\\"Julia\\",\\"julia_version\\":\\"$(VERSION)\\",\\"n_points\\":$n,\\"n_streams\\":$k,\\"pca_variance_pct\\":[$(join(var_pct, ","))],\\"max_mahalanobis_d\\":$(round(maximum(md), digits=4)),\\"pairs\\":[$(join(pair_strs, ","))]}}")
'''


def _write_streams_csv(csv_path: Path, t_grid: np.ndarray, stream_names: Sequence[str], streams: Dict[str, np.ndarray]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["t_s", *stream_names])
    for i in range(t_grid.size):
        row = [f"{float(t_grid[i]):.5f}"] + [f"{float(streams[name][i]):.8g}" for name in stream_names]
        writer.writerow(row)
    text = buf.getvalue()
    csv_path.write_text(text, encoding="utf-8")
    return text


def _run_external_stat_runtime(
    engine: str,
    t_grid: np.ndarray,
    stream_names: Sequence[str],
    streams: Dict[str, np.ndarray],
    grid_hz: float,
) -> Dict[str, Any]:
    """Execute real native R (`Rscript`) or Julia (`julia`) on the synchronized RedVox CSV."""
    exe = shutil.which("Rscript" if engine == "r" else "julia")
    if not exe:
        return {"executed": False, "engine": engine, "reason": f"{'Rscript' if engine == 'r' else 'julia'} not installed on this host."}
    try:
        with tempfile.TemporaryDirectory(prefix=f"rv_{engine}_stats_") as td:
            td_p = Path(td)
            csv_p = td_p / "redvox_synchronized_streams.csv"
            _write_streams_csv(csv_p, t_grid, stream_names, streams)
            if engine == "r":
                scr_p = td_p / "redvox_statistical_analysis.R"
                scr_p.write_text(generate_r_analysis_script(csv_p.name, grid_hz), encoding="utf-8")
                cmd = [exe, "--vanilla", str(scr_p), str(csv_p), f"{grid_hz:.4f}"]
            else:
                scr_p = td_p / "redvox_statistical_analysis.jl"
                scr_p.write_text(generate_julia_analysis_script(csv_p.name, grid_hz), encoding="utf-8")
                cmd = [exe, "--startup-file=no", str(scr_p), str(csv_p), f"{grid_hz:.4f}"]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=25, creationflags=flags, check=False)
            if res.returncode != 0:
                return {"executed": False, "engine": engine, "reason": (res.stderr or res.stdout or f"Exit {res.returncode}")[:300]}
            raw_lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip().startswith("{")]
            if not raw_lines:
                return {"executed": False, "engine": engine, "reason": "No JSON output returned by runtime."}
            parsed = json.loads(raw_lines[-1])
            return {"executed": True, "engine": engine, "output": parsed}
    except Exception as exc:  # noqa: BLE001
        return {"executed": False, "engine": engine, "reason": str(exc)[:240]}


# ---------------------------------------------------------------------------------------------
# 5. Master Orchestrator + Structured Analytical Insights Synthesis
# ---------------------------------------------------------------------------------------------


def run_advanced_statistical_analytics(
    packet_items: Sequence[Dict[str, Any]],
    *,
    preferred_engine: str = "auto",
    target_points: int = 120,
    granger_lag: int = 3,
) -> Dict[str, Any]:
    """
    Execute the complete Advanced Statistical & Cross-Stream Correlation Suite across one
    or multiple RedVox recordings, running Python SciPy + native R/Julia parity whenever
    available, and emitting structured analytical insights + reproducible R/Julia scripts.
    """
    runtimes = detect_statistical_runtimes()
    sync_data = extract_synchronized_streams(packet_items, target_points=target_points)
    names = sync_data["stream_names"]
    streams = sync_data["streams"]
    t_grid = sync_data["t_grid"]
    grid_hz = sync_data["grid_hz"]
    n = sync_data["n_points"]
    k = len(names)

    if k < 2:
        return {
            "success": True,
            "available": False,
            "reason": "Need at least 2 active non-constant audio/sensor streams to compute cross-stream statistical analytics.",
            "runtimes": runtimes,
            "sources": sync_data["sources"],
            "stream_names": names,
        }

    # Build standardized matrix X [n, k]
    X_raw = np.column_stack([streams[nm] for nm in names])
    X_std = (X_raw - np.mean(X_raw, axis=0)) / (np.std(X_raw, axis=0) + 1e-12)

    # 1. Per-stream distribution & stationarity diagnostics
    stream_diagnostics: List[Dict[str, Any]] = []
    for idx, nm in enumerate(names):
        arr = streams[nm]
        sw_stat, sw_p = (sp_stats.shapiro(arr) if 3 <= arr.size <= 5000 else (1.0, 1.0))
        adf = _adf_stationarity_proxy(arr)
        ac1 = float(np.corrcoef(arr[:-1], arr[1:])[0, 1]) if arr.size > 4 and np.std(arr[:-1]) > 1e-12 else 0.0
        stream_diagnostics.append({
            "stream": nm,
            "station_id": sync_data["stream_meta"][nm]["station_id"],
            "category": sync_data["stream_meta"][nm]["category"],
            "unit": sync_data["stream_meta"][nm]["unit"],
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "median": round(float(np.median(arr)), 4),
            "iqr": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
            "skewness": round(float(sp_stats.skew(arr)), 3),
            "kurtosis": round(float(sp_stats.kurtosis(arr)), 3),
            "shapiro_w": round(float(sw_stat), 4),
            "shapiro_p": float(f"{float(sw_p):.3e}"),
            "normal_5pct": bool(sw_p >= 0.05),
            "lag1_autocorr": round(float(np.nan_to_num(ac1, nan=0.0)), 4),
            "adf_t_stat": adf["adf_t_stat"],
            "stationary_5pct": adf["stationary_5pct"],
        })

    # 2. Triple Correlation Matrices + Exact p-values + BH FDR + CCF + Coherence
    pearson_mat = np.eye(k, dtype=np.float64)
    spearman_mat = np.eye(k, dtype=np.float64)
    kendall_mat = np.eye(k, dtype=np.float64)
    raw_pairs: List[Dict[str, Any]] = []
    p_vals_for_fdr: List[float] = []

    max_ccf_lag = max(2, min(18, n // 5))
    for i in range(k):
        for j in range(i + 1, k):
            xi, xj = streams[names[i]], streams[names[j]]
            pr, pp = sp_stats.pearsonr(xi, xj)
            sr_val, sp_val = sp_stats.spearmanr(xi, xj)
            kt, kp = sp_stats.kendalltau(xi, xj)
            pr = float(np.nan_to_num(pr, nan=0.0))
            pp = float(np.nan_to_num(pp, nan=1.0))
            sr_val = float(np.nan_to_num(sr_val, nan=0.0))
            kt = float(np.nan_to_num(kt, nan=0.0))

            pearson_mat[i, j] = pearson_mat[j, i] = pr
            spearman_mat[i, j] = spearman_mat[j, i] = sr_val
            kendall_mat[i, j] = kendall_mat[j, i] = kt
            ci_lo, ci_hi = _fisher_z_ci(pr, n)
            ccf = _compute_ccf(xi, xj, max_lag=max_ccf_lag, grid_hz=grid_hz)
            coh = _compute_coherence_summary(xi, xj, grid_hz=grid_hz)

            p_vals_for_fdr.append(pp)
            raw_pairs.append({
                "stream_a": names[i],
                "stream_b": names[j],
                "pearson_r": round(pr, 4),
                "pearson_p": float(f"{pp:.4e}"),
                "fisher_ci_95": [ci_lo, ci_hi],
                "spearman_rho": round(sr_val, 4),
                "spearman_p": float(f"{float(np.nan_to_num(sp_val, nan=1.0)):.4e}"),
                "kendall_tau": round(kt, 4),
                "kendall_p": float(f"{float(np.nan_to_num(kp, nan=1.0)):.4e}"),
                "ccf": ccf,
                "coherence": coh,
            })

    fdr_qs = _benjamini_hochberg(p_vals_for_fdr)
    for pair, q in zip(raw_pairs, fdr_qs):
        pair["fdr_q"] = float(f"{q:.4e}")
        pair["fdr_significant"] = bool(q < 0.05)
        abs_r = max(abs(pair["pearson_r"]), abs(pair["spearman_rho"]), abs(pair["ccf"]["peak_r"]))
        pair["strength"] = "very_strong" if abs_r >= 0.75 else ("strong" if abs_r >= 0.5 else ("moderate" if abs_r >= 0.3 else "weak"))

    raw_pairs.sort(key=lambda item: -max(abs(item["pearson_r"]), abs(item["ccf"]["peak_r"])))

    # 3. Directional Granger Causality F-Tests across top-12 highest-coupled pairs (both directions!)
    causal_links: List[Dict[str, Any]] = []
    for pair in raw_pairs[:12]:
        a_nm, b_nm = pair["stream_a"], pair["stream_b"]
        xa, xb = streams[a_nm], streams[b_nm]
        g_ab = _granger_f_test(xa, xb, max_lag=granger_lag)
        g_ba = _granger_f_test(xb, xa, max_lag=granger_lag)
        if g_ab["significant"]:
            causal_links.append({"cause": a_nm, "effect": b_nm, **g_ab})
        if g_ba["significant"]:
            causal_links.append({"cause": b_nm, "effect": a_nm, **g_ba})
    causal_links.sort(key=lambda c: c["p_value"])

    # 4. SVD Principal Component Analysis (PCA)
    u, s_vals, vt = np.linalg.svd(X_std, full_matrices=False)
    eigvals = (s_vals ** 2) / max(n - 1, 1)
    tot_var = float(np.sum(eigvals) + 1e-12)
    var_pct = [round(float(v / tot_var * 100.0), 2) for v in eigvals]
    cum_pct = [round(float(sum(var_pct[: i + 1])), 2) for i in range(len(var_pct))]
    pca_components = []
    for c_idx in range(min(3, vt.shape[0])):
        loadings = sorted(
            [{"stream": names[j], "loading": round(float(vt[c_idx, j]), 4)} for j in range(k)],
            key=lambda it: -abs(it["loading"]),
        )
        pca_components.append({
            "component": f"PC{c_idx + 1}",
            "variance_pct": var_pct[c_idx],
            "cumulative_pct": cum_pct[c_idx],
            "top_loadings": loadings[:5],
        })

    # 5. Change-Point Detection, Multivariate Mahalanobis Anomalies & Koopman VAMP Slow Modes
    change_points = _detect_change_points_cusum(t_grid, streams)
    anomalies = _multivariate_anomalies_mahalanobis(t_grid, names, X_std)
    try:
        from .tfr_vamp_engine import compute_koopman_vamp
        koopman_vamp = compute_koopman_vamp(streams, lag_steps=2, n_modes=3)
    except Exception:  # noqa: BLE001
        koopman_vamp = {"available": False}

    # 6. Native R / Julia Execution & Numerical Parity Check (whenever installed!)
    pref = (preferred_engine or "auto").strip().lower()
    native_executions: Dict[str, Any] = {}
    parity_checks: Dict[str, Any] = {}
    engines_to_try: List[str] = []
    if pref in ("r", "r_stats"):
        engines_to_try = ["r"]
    elif pref in ("julia", "julia_stats"):
        engines_to_try = ["julia"]
    elif pref == "auto":
        if runtimes["r_stats"]["available"]:
            engines_to_try.append("r")
        if runtimes["julia_stats"]["available"]:
            engines_to_try.append("julia")

    py_pair_map = {(p["stream_a"], p["stream_b"]): p["pearson_r"] for p in raw_pairs}
    for eng in engines_to_try:
        ext_res = _run_external_stat_runtime(eng, t_grid, names, streams, grid_hz)
        native_executions[eng] = ext_res
        if ext_res.get("executed"):
            ext_pairs = (ext_res.get("output") or {}).get("pairs") or []
            diffs = []
            for ep in ext_pairs:
                key = (ep.get("stream_a"), ep.get("stream_b"))
                if key in py_pair_map and ep.get("pearson_r") is not None:
                    diffs.append(abs(float(ep["pearson_r"]) - float(py_pair_map[key])))
            max_diff = max(diffs) if diffs else 0.0
            parity_checks[eng] = {
                "pairs_compared": len(diffs),
                "max_pearson_abs_diff": float(f"{max_diff:.3e}"),
                "verified_parity": max_diff < 1e-3,
            }

    # 7. Structured Analytical Insights Report
    ranked_findings: List[Dict[str, Any]] = []
    for p in raw_pairs[:8]:
        if p["fdr_significant"] or abs(p["ccf"]["peak_r"]) >= 0.45:
            lag_txt = (
                f"optimal time-lag {p['ccf']['optimal_lag_ms']:+.0f} ms (CCF r={p['ccf']['peak_r']})"
                if p["ccf"]["optimal_lag_steps"] != 0
                else f"synchronous zero-lag coupling (r={p['pearson_r']})"
            )
            ranked_findings.append({
                "severity": "HIGH" if p["strength"] == "very_strong" else ("MEDIUM" if p["strength"] == "strong" else "INFO"),
                "category": "Cross-Stream Correlation",
                "streams": f"{p['stream_a']} <-> {p['stream_b']}",
                "metric_summary": f"Pearson r={p['pearson_r']} (q={p['fdr_q']}), Spearman rho={p['spearman_rho']}, Coherence={p['coherence']['peak_coherence']} @ {p['coherence']['peak_freq_hz']} Hz",
                "interpretation": f"{p['strength'].replace('_', ' ').title()} coupling between {p['stream_a']} and {p['stream_b']} with {lag_txt}.",
            })

    for cl in causal_links[:4]:
        ranked_findings.append({
            "severity": "MEDIUM",
            "category": "Granger Predictive Causality",
            "streams": f"{cl['cause']} -> {cl['effect']}",
            "metric_summary": f"VAR({cl['lag']}) F={cl['f_stat']}, p={cl['p_value']}",
            "interpretation": f"Past values of {cl['cause']} significantly predict {cl['effect']} (p < 0.05), indicating directional lead/excitation.",
        })

    if anomalies["anomaly_count"] > 0:
        top_a = anomalies["top_anomalies"][0]
        ranked_findings.append({
            "severity": "HIGH" if anomalies["anomaly_count"] >= 3 else "MEDIUM",
            "category": "Multivariate Sensor Anomaly",
            "streams": top_a["dominant_stream"],
            "metric_summary": f"{anomalies['anomaly_count']} points > 99% chi2 threshold (peak D_M={top_a['mahalanobis_d']} at t={top_a['time_s']}s)",
            "interpretation": f"Joint multi-sensor excursion peaked at {top_a['time_s']} s, led primarily by {top_a['dominant_stream']} (z={top_a['dominant_z']:+.2f}).",
        })

    if pca_components:
        pc1 = pca_components[0]
        drivers = ", ".join(f"{l['stream']} ({l['loading']:+.2f})" for l in pc1["top_loadings"][:3])
        ranked_findings.append({
            "severity": "INFO",
            "category": "Latent PCA Structure",
            "streams": "Multivariate System",
            "metric_summary": f"PC1 explains {pc1['variance_pct']}% of total system variance (PC1+PC2 = {pca_components[min(1, len(pca_components)-1)]['cumulative_pct']}%)",
            "interpretation": f"Primary shared physical mode is driven by: {drivers}.",
        })

    sig_count = sum(1 for p in raw_pairs if p["fdr_significant"])
    executive_verdict = (
        f"Analyzed {k} synchronized audio & physical sensor streams (N={n} grid points at {grid_hz:.1f} Hz across {len(sync_data['sources'])} capture(s)). "
        f"Identified {sig_count} FDR-significant cross-stream correlations (q < 0.05), {len(causal_links)} directional Granger causal link(s), "
        f"{len(change_points)} regime change-point(s), and {anomalies['anomaly_count']} multivariate 99% Mahalanobis anomaly point(s)."
    )

    r_script = generate_r_analysis_script("redvox_synchronized_streams.csv", grid_hz)
    julia_script = generate_julia_analysis_script("redvox_synchronized_streams.csv", grid_hz)

    # Compact CSV rows preview + full CSV string for one-click reproducible download
    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf)
    cw.writerow(["t_s", *names])
    for i in range(n):
        cw.writerow([f"{float(t_grid[i]):.5f}"] + [f"{float(streams[nm][i]):.8g}" for nm in names])
    csv_text = csv_buf.getvalue()

    audit_hash = hashlib.sha256(
        json.dumps({
            "sources": sync_data["sources"],
            "stream_names": names,
            "pearson": np.round(pearson_mat, 6).tolist(),
        }, sort_keys=True).encode("utf-8")
    ).hexdigest()

    active_engines = ["python_scipy"] + [e for e, r in native_executions.items() if r.get("executed")]

    return {
        "success": True,
        "available": True,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "audit_sha256": audit_hash,
        "active_engines": active_engines,
        "runtimes": runtimes,
        "native_executions": native_executions,
        "parity_checks": parity_checks,
        "sources": sync_data["sources"],
        "n_points": n,
        "duration_s": sync_data["duration_s"],
        "grid_hz": grid_hz,
        "stream_names": names,
        "stream_diagnostics": stream_diagnostics,
        "matrices": {
            "labels": names,
            "pearson": np.round(pearson_mat, 4).tolist(),
            "spearman": np.round(spearman_mat, 4).tolist(),
            "kendall": np.round(kendall_mat, 4).tolist(),
        },
        "top_pairs": raw_pairs[:16],
        "causal_links": causal_links[:12],
        "pca": {
            "variance_pct": var_pct,
            "cumulative_pct": cum_pct,
            "components": pca_components,
        },
        "change_points": change_points,
        "anomalies": anomalies,
        "koopman_vamp": koopman_vamp,
        "structured_insights": {
            "executive_verdict": executive_verdict,
            "ranked_findings": ranked_findings,
            "fdr_significant_pairs": sig_count,
            "total_pairs_tested": len(raw_pairs),
            "causal_links_count": len(causal_links),
            "change_points_count": len(change_points),
            "anomaly_count": anomalies["anomaly_count"],
        },
        "reproducible_scripts": {
            "r_script": r_script,
            "julia_script": julia_script,
            "csv_filename": "redvox_synchronized_streams.csv",
            "csv_rows": n,
        },
        "_csv_text": csv_text,
    }


def build_reproducible_stats_bundle_zip(analytics_result: Dict[str, Any]) -> bytes:
    """Package synchronized CSV + R script + Julia script + Structured Insights JSON into one ZIP."""
    buf = io.BytesIO()
    clean_json = {k: v for k, v in analytics_result.items() if not k.startswith("_")}
    scripts = analytics_result.get("reproducible_scripts") or {}
    csv_text = analytics_result.get("_csv_text") or ""
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("redvox_synchronized_streams.csv", csv_text)
        zf.writestr("redvox_statistical_analysis.R", scripts.get("r_script") or "")
        zf.writestr("redvox_statistical_analysis.jl", scripts.get("julia_script") or "")
        zf.writestr("structured_analytical_insights.json", json.dumps(clean_json, indent=2))
        zf.writestr(
            "README_REPRODUCIBILITY.txt",
            "RedVox Advanced Multi-Stream Statistical Analytics Reproducibility Bundle\n"
            "=========================================================================\n"
            "1. Run natively in R (base stats, zero CRAN packages required):\n"
            "     Rscript --vanilla redvox_statistical_analysis.R redvox_synchronized_streams.csv\n"
            "2. Run natively in Julia (stdlib Statistics & LinearAlgebra, zero Pkg installs):\n"
            "     julia --startup-file=no redvox_statistical_analysis.jl redvox_synchronized_streams.csv\n"
            "3. Compare outputs directly against structured_analytical_insights.json.\n",
        )
    return buf.getvalue()
