"""
Interactive 2D/3D Signal Analysis Studio Backend & Multi-Format Visual Export Engine.

Powers ``/analysis/`` with:
  - Single & multi-file `.rdvxm`/`.rdvxz` analysis (enabling side-by-side AND superimposed comparison!)
  - Browser-playable WAV playback for ALL sample rates (auto-resamples <8 kHz infrasound to 16 kHz)
  - Interactive Plotly JSON series for Waveform, FFT Spectrum, 2D Spectrogram,
    3D Rotatable Spectrogram Surface (Time x Frequency x Power dB), Cross-Sensor Correlation
    Heatmap, 3D Geospatial Lon x Lat x Altitude distribution, and every auxiliary sensor
  - YAMNet-521 ML event detections grouped by event type and frequency/occurrence count
  - High-DPI per-chart PNG ZIP export, Single Combined Professional Image Collage PNG export
    (embedding saved persistent custom metadata fields), Standalone Heatmap PNG export, and
    Succinct Customizable PDF Report export with AI LLM NLP/NLU Executive Summary!
"""

from __future__ import annotations

import gc
import io
import json
import logging
import math
import tempfile
import textwrap
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from django.conf import settings
from django.http import Http404, HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods, require_POST
from scipy import signal as sp_signal

from .advanced_analytics_engine import (
    build_reproducible_stats_bundle_zip,
    detect_statistical_runtimes,
    run_advanced_statistical_analytics,
)
from .ai_summary_engine import generate_ai_executive_summary
from .audio_engine import audio_catalog, extract_audio_samples, media_root
from .device_orientation_engine import infer_device_orientation, render_3d_phone_matplotlib_png
from .enf_engine import (
    compute_cross_file_enf_correlation,
    extract_enf_fluctuations,
    render_enf_matplotlib_png,
)
from .spl_metrology_engine import (
    analyze_pressure_kpa_to_spl,
    build_spl_validation_certificate,
    generate_spl_validation_certificate_pdf,
    render_pressure_spl_matplotlib_png,
    verify_single_conversion,
)
from .holistic_processor import convert_samples_to_wav_bytes, extract_holistic_packet_data
from .profile_settings import (
    format_timestamp_with_pattern,
    get_active_date_format,
    get_saved_chart_preferences,
    get_saved_custom_report_fields,
)
from .yamnet_classes import classify_waveform_yamnet

logger = logging.getLogger(__name__)

SUPPORTED_COLORSCALES: Dict[str, str] = {
    "Viridis": "viridis",
    "Magma": "magma",
    "Inferno": "inferno",
    "Plasma": "plasma",
    "Cividis": "cividis",
    "Turbo": "turbo",
    "RdBu": "RdBu_r",
    "Jet": "jet",
    "Portland": "Spectral_r",
    "Electric": "gnuplot2",
    "Earth": "terrain",
    "Greys": "gray",
}


def _analysis_sessions_dir() -> Path:
    d = media_root() / "analysis_sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_session_payload(session_id: str) -> Dict[str, Any]:
    clean = "".join(ch for ch in str(session_id or "") if ch.isalnum() or ch in ("-", "_"))[:64]
    if not clean:
        raise Http404("Invalid analysis session ID.")
    root = _analysis_sessions_dir().resolve()
    target = (root / f"{clean}.json").resolve()
    if root not in target.parents or not target.exists():
        raise Http404("Analysis session not found. Please re-analyze the file(s).")
    return json.loads(target.read_text(encoding="utf-8"))


def _decimate_xy(t: np.ndarray, y: np.ndarray, max_points: int = 2000) -> Tuple[List[float], List[float]]:
    n = min(t.size, y.size)
    if n == 0:
        return [], []
    step = max(1, n // max_points)
    return (
        [round(float(v), 5) for v in t[:n:step]],
        [round(float(v), 6) for v in y[:n:step]],
    )


def _compute_correlation_matrix(sensor_series: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Compute a clean Pearson correlation matrix across >=2 available sensor channels."""
    keys = [k for k, arr in sensor_series.items() if isinstance(arr, np.ndarray) and arr.size >= 4]
    if len(keys) < 2:
        return {"labels": [], "matrix": [], "strong_correlations": [], "method": "pearson"}

    target_len = min(256, max(16, min(sensor_series[k].size for k in keys)))
    cols = []
    valid_keys = []
    for k in keys[:14]:
        arr = np.nan_to_num(sensor_series[k].astype(np.float64), copy=False)
        if float(np.std(arr)) < 1e-12:
            continue
        if arr.size != target_len:
            idx_old = np.linspace(0.0, 1.0, arr.size)
            idx_new = np.linspace(0.0, 1.0, target_len)
            arr = np.interp(idx_new, idx_old, arr)
        cols.append(arr)
        valid_keys.append(k)

    if len(valid_keys) < 2:
        return {"labels": [], "matrix": [], "strong_correlations": [], "method": "pearson"}

    mat = np.corrcoef(np.vstack(cols))
    mat = np.nan_to_num(mat, nan=0.0)
    strong = []
    for i in range(len(valid_keys)):
        for j in range(i + 1, len(valid_keys)):
            r = float(mat[i, j])
            if abs(r) >= 0.5:
                strong.append({"sensor_a": valid_keys[i], "sensor_b": valid_keys[j], "r": round(r, 4)})
    strong.sort(key=lambda item: -abs(item["r"]))
    return {
        "labels": valid_keys,
        "matrix": [[round(float(v), 4) for v in row] for row in mat.tolist()],
        "strong_correlations": strong,
        "method": "pearson",
    }


def analyze_single_packet_interactive(
    path: Path,
    filename: str,
    date_format: Optional[str] = None,
    enf_nominal_hz: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Extract complete interactive Plotly datasets, browser-playable WAV audio, hardware metadata,
    YAMNet-521 ML event detections, 3D spectrogram surface, 3D geospatial coordinates, and
    cross-sensor correlation matrix from a single `.rdvxm` or `.rdvxz` file (safe for 512 MB RAM!).
    """
    fmt = date_format or get_active_date_format()
    ext = path.suffix.lower()
    hol = extract_holistic_packet_data(path)

    samples = np.asarray(hol.get("audio_samples", np.zeros(0, dtype=np.float32)), dtype=np.float32)
    sr = float(hol.get("sample_rate_hz") or 0.0)
    if (samples.size == 0 or sr <= 0) and ext in (".rdvxm", ".rdvxz"):
        try:
            dec_s, dec_sr = extract_audio_samples(path)
            samples = np.asarray(dec_s, dtype=np.float32)
            sr = float(dec_sr or 0.0)
        except Exception:  # noqa: BLE001
            pass

    start_us = int(hol.get("packet_start_epoch_us") or 0)
    start_s = start_us / 1e6 if start_us > 0 else 0.0
    duration_s = float(hol.get("duration_s") or (samples.size / sr if sr > 0 else 0.0))
    station_id = str(hol.get("station_id") or "Unknown")
    device_make = str(hol.get("device_make") or "")
    device_model = str(hol.get("device_model") or "")
    device_label = " ".join(x for x in (device_make, device_model) if x and x.lower() != "n/a") or "RedVox Sensor"
    formatted_ts = format_timestamp_with_pattern(start_us or filename, fmt)

    # Browser-playable WAV (automatically resamples <8 kHz infrasound to 16 kHz so audio ALWAYS plays!)
    audio_url = ""
    wav_sr = 0
    if samples.size > 0 and sr > 0:
        try:
            wav_bytes, wav_sr = convert_samples_to_wav_bytes(samples, sr)
            gen_dir = media_root() / "generated"
            gen_dir.mkdir(parents=True, exist_ok=True)
            wav_name = f"analysis_{Path(filename).stem}_{uuid.uuid4().hex[:8]}.wav"
            (gen_dir / wav_name).write_bytes(wav_bytes)
            audio_url = f"/media/generated/{wav_name}"
        except Exception as exc:  # noqa: BLE001
            logger.debug("Analysis WAV generation note: %s", exc)

    # Audio stats + Interactive Waveform + FFT + 2D/3D Spectrogram + YAMNet-521
    waveform = {"t": [], "y": []}
    fft_data = {"freq_hz": [], "magnitude": [], "magnitude_db": [], "peak_freq_hz": 0.0}
    spectrogram = {"t": [], "f": [], "z_db": []}
    yamnet_events: List[Dict[str, Any]] = []
    yamnet_bands: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}
    corr_inputs: Dict[str, np.ndarray] = {}
    rms_db_val: Optional[float] = None
    peak_hz_val: Optional[float] = None

    if samples.size > 0 and sr > 0:
        s64 = samples.astype(np.float64)
        rms = float(np.sqrt(np.mean(s64 ** 2)))
        rms_db = round(20.0 * math.log10(rms + 1e-12), 2)
        rms_db_val = rms_db
        t_full = np.linspace(0.0, duration_s, samples.size, dtype=np.float32)
        wf_t, wf_y = _decimate_xy(t_full, samples, max_points=2200)
        waveform = {"t": wf_t, "y": wf_y}
        corr_inputs["audio"] = samples[:: max(1, samples.size // 512)].astype(np.float64)

        # FFT (bounded <= 262,144 samples for 512 MB RAM safety)
        fft_in = samples[:262144].astype(np.float32)
        fft_mag = np.abs(np.fft.rfft(fft_in)).astype(np.float32)
        fft_freqs = np.fft.rfftfreq(fft_in.size, d=1.0 / sr).astype(np.float32)
        pk_i = int(np.argmax(fft_mag)) if fft_mag.size else 0
        peak_hz = round(float(fft_freqs[pk_i]), 2) if fft_freqs.size else 0.0
        peak_hz_val = peak_hz
        f_x, f_m = _decimate_xy(fft_freqs, fft_mag, max_points=1400)
        f_db = [round(20.0 * math.log10(max(v, 1e-12)), 2) for v in f_m]
        fft_data = {"freq_hz": f_x, "magnitude": f_m, "magnitude_db": f_db, "peak_freq_hz": peak_hz}

        stats = {
            "Sample Rate": f"{sr:.2f} Hz",
            "Num Samples": int(samples.size),
            "Duration": f"{duration_s:.3f} s",
            "Min Value": f"{float(samples.min()):.4f}",
            "Max Value": f"{float(samples.max()):.4f}",
            "Mean": f"{float(samples.mean()):.6f}",
            "Std Dev": f"{float(samples.std()):.6f}",
            "RMS": f"{rms:.6f} ({rms_db} dBFS)",
            "Peak Frequency": f"{peak_hz:.2f} Hz",
        }

        # Compact 2D & 3D Spectrogram grid (<= 96 freq bins x <= 120 time cols -> fast 3D WebGL rotation!)
        if samples.size >= 64:
            spec_in = samples[:480000].astype(np.float32)
            nperseg = min(512, max(64, spec_in.size // 32)) if spec_in.size > 4096 else min(256, max(32, spec_in.size // 4))
            f_sp, t_sp, sxx = sp_signal.spectrogram(spec_in, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
            z_db = (10.0 * np.log10(sxx + 1e-12)).astype(np.float32)
            r_step = max(1, z_db.shape[0] // 80)
            c_step = max(1, z_db.shape[1] // 110)
            z_sub = z_db[::r_step, ::c_step]
            f_sub = f_sp[::r_step]
            t_sub = t_sp[::c_step]
            spectrogram = {
                "t": [round(float(v), 4) for v in t_sub],
                "f": [round(float(v), 2) for v in f_sub],
                "z_db": [[round(float(val), 2) for val in row] for row in z_sub.tolist()],
            }
            del sxx, z_db

        # YAMNet-521 ML event classification (by type & occurrence frequency)
        try:
            ym = classify_waveform_yamnet(
                samples,
                sr,
                packet_obj=hol.get("packet_obj"),
                api_version=str(hol.get("api_version") or "API 1000"),
                packet_start_epoch_us=start_us,
                num_waveform_points=240,
            )
            yamnet_events = ym.get("top_classes") or []
            yamnet_bands = ym.get("bands") or []
        except Exception as exc:  # noqa: BLE001
            logger.debug("YAMNet analysis note: %s", exc)
    else:
        stats = {"Audio Channel": "Not Present", "Sensors Detected": len(hol.get("sensor_records") or [])}

    # Extract interactive time series for all auxiliary sensors & 3D Geospatial coordinates
    sensors_interactive: List[Dict[str, Any]] = []
    spatial_points_3d: List[Dict[str, Any]] = []
    ml_sdata = hol.get("ml_sensor_data") or {}

    for rec in (hol.get("sensor_records") or []):
        stype = str(rec.get("sensor_type") or "")
        if stype == "audio":
            continue
        raw_entry = ml_sdata.get(stype)
        s_sr = float(rec.get("sample_rate_hz") or 0.0)
        entry_dict: Dict[str, Any] = {
            "sensor_type": stype,
            "sensor_name": stype.replace("_", " ").title(),
            "unit": rec.get("unit", ""),
            "sample_rate_hz": round(s_sr, 2),
            "sample_count": int(rec.get("sample_count") or 0),
            "stats": rec.get("stats") or {},
            "series": [],
        }

        if isinstance(raw_entry, dict):
            if "x" in raw_entry and "y" in raw_entry and "z" in raw_entry:
                x_a = np.asarray(raw_entry["x"], dtype=np.float64)
                y_a = np.asarray(raw_entry["y"], dtype=np.float64)
                z_a = np.asarray(raw_entry["z"], dtype=np.float64)
                n_a = min(x_a.size, y_a.size, z_a.size)
                if n_a > 0:
                    t_a = np.linspace(0.0, duration_s if duration_s > 0 else n_a / max(s_sr, 1.0), n_a)
                    tx, vx = _decimate_xy(t_a, x_a[:n_a], max_points=1000)
                    _, vy = _decimate_xy(t_a, y_a[:n_a], max_points=1000)
                    _, vz = _decimate_xy(t_a, z_a[:n_a], max_points=1000)
                    entry_dict["series"] = [
                        {"name": "X", "t": tx, "y": vx},
                        {"name": "Y", "t": tx, "y": vy},
                        {"name": "Z", "t": tx, "y": vz},
                    ]
                    corr_inputs[f"{stype}_x"] = x_a[:n_a]
                    corr_inputs[f"{stype}_y"] = y_a[:n_a]
                    corr_inputs[f"{stype}_z"] = z_a[:n_a]
            elif "samples" in raw_entry:
                v_a = np.asarray(raw_entry["samples"], dtype=np.float64)
                if v_a.size > 0:
                    t_a = np.linspace(0.0, duration_s if duration_s > 0 else v_a.size / max(s_sr, 1.0), v_a.size)
                    tv, vv = _decimate_xy(t_a, v_a, max_points=1200)
                    entry_dict["series"] = [{"name": entry_dict["sensor_name"], "t": tv, "y": vv}]
                    corr_inputs[stype] = v_a
            elif "latitude" in raw_entry and "longitude" in raw_entry:
                lats = np.asarray(raw_entry["latitude"], dtype=np.float64)
                lons = np.asarray(raw_entry["longitude"], dtype=np.float64)
                alts = np.asarray(raw_entry.get("altitude", np.zeros_like(lats)), dtype=np.float64)
                n_g = min(lats.size, lons.size)
                for gi in range(0, n_g, max(1, n_g // 200)):
                    alt_v = float(alts[gi]) if gi < alts.size and np.isfinite(alts[gi]) else 0.0
                    if np.isfinite(lats[gi]) and np.isfinite(lons[gi]):
                        spatial_points_3d.append({
                            "lat": round(float(lats[gi]), 6),
                            "lon": round(float(lons[gi]), 6),
                            "alt": round(alt_v, 2),
                            "station_id": station_id,
                            "filename": filename,
                            "rms_db": rms_db_val if rms_db_val is not None else -40.0,
                            "timestamp": formatted_ts,
                        })
        sensors_interactive.append(entry_dict)

    # Fallback single GPS coordinate if location sensor summary exists
    if not spatial_points_3d and hol.get("latitude") is not None and hol.get("longitude") is not None:
        spatial_points_3d.append({
            "lat": round(float(hol["latitude"]), 6),
            "lon": round(float(hol["longitude"]), 6),
            "alt": round(float(hol.get("altitude_m") or 0.0), 2),
            "station_id": station_id,
            "filename": filename,
            "rms_db": rms_db_val if rms_db_val is not None else -40.0,
            "timestamp": formatted_ts,
        })

    # Infer 3D Device Orientation & Placement from Gyroscope / Accelerometer / Gravity / Magnetometer
    device_orientation = infer_device_orientation(hol, max_points=320)
    if device_orientation.get("available"):
        corr_inputs["orient_roll_deg"] = np.asarray(device_orientation["roll_deg"], dtype=np.float64)
        corr_inputs["orient_pitch_deg"] = np.asarray(device_orientation["pitch_deg"], dtype=np.float64)
        corr_inputs["orient_tilt_deg"] = np.asarray(device_orientation["tilt_deg"], dtype=np.float64)

    # Extract Electric Network Frequency (ENF) fluctuations & harmonic SNR
    enf_data = extract_enf_fluctuations(samples, sr, nominal_hz=enf_nominal_hz) if (samples.size > 0 and sr > 0) else extract_enf_fluctuations(np.zeros(0), 0.0, nominal_hz=enf_nominal_hz)
    if enf_data.get("available") and len(enf_data.get("deviation_mhz") or []) >= 4:
        corr_inputs["enf_dev_mhz"] = np.asarray(enf_data["deviation_mhz"], dtype=np.float64)

    # Forensic Barometer Pressure (kPa) -> Dynamic Acoustic Sound Pressure Level (dB SPL re 20 uPa)
    p_raw_entry = ml_sdata.get("pressure")
    p_samples = p_raw_entry.get("samples", []) if isinstance(p_raw_entry, dict) else []
    p_sr = 0.0
    for rec in (hol.get("sensor_records") or []):
        if str(rec.get("sensor_type") or "") == "pressure":
            p_sr = float(rec.get("sample_rate_hz") or 0.0)
            break
    pressure_spl = analyze_pressure_kpa_to_spl(
        p_samples,
        sample_rate_hz=p_sr,
        duration_s=duration_s,
        source_context={"filename": filename, "station_id": station_id, "device": device_label, "timestamp": formatted_ts},
    )
    if pressure_spl.get("available") and len(pressure_spl.get("inst_db_spl") or []) >= 4:
        corr_inputs["pressure_db_spl"] = np.asarray(pressure_spl["inst_db_spl"], dtype=np.float64)

    correlation = _compute_correlation_matrix(corr_inputs)
    orient_sum = device_orientation.get("summary") or {}
    enf_sum = enf_data.get("summary") or {}
    pspl_sum = pressure_spl.get("summary") or {}
    gc.collect()

    return {
        "file_uid": uuid.uuid4().hex[:10],
        "filename": filename,
        "api": str(hol.get("api_version") or ("API 900" if ext == ".rdvxz" else "API 1000/M")),
        "metadata": {
            "filename": filename,
            "station_id": station_id,
            "station_uuid": str(hol.get("station_uuid") or ""),
            "device_make": device_make,
            "device_model": device_model,
            "device_label": device_label,
            "device_os": str(hol.get("device_os") or ""),
            "app_version": str(hol.get("app_version") or ""),
            "sample_rate_hz": round(sr, 2),
            "wav_sample_rate_hz": int(wav_sr),
            "duration_s": round(duration_s, 3),
            "start_epoch_us": start_us,
            "start_epoch_s": round(start_s, 3),
            "formatted_timestamp": formatted_ts,
            "date_format": fmt,
            "latitude": hol.get("latitude"),
            "longitude": hol.get("longitude"),
            "altitude_m": hol.get("altitude_m"),
            "audio_rms_db": rms_db_val,
            "dominant_freq_hz": peak_hz_val,
            "device_placement": orient_sum.get("dominant_placement", "Unavailable"),
            "motion_state": orient_sum.get("motion_state", "Unknown"),
            "compass_heading": orient_sum.get("compass_heading", "N/A"),
            "enf_nominal_hz": enf_sum.get("nominal_hz"),
            "enf_mean_hz": enf_sum.get("mean_hz"),
            "enf_snr_db": enf_sum.get("mean_snr_db"),
            "enf_quality": enf_sum.get("quality_grade", "Unavailable"),
            "pressure_mean_kpa": pspl_sum.get("ambient_mean_kpa"),
            "pressure_delta_rms_pa": pspl_sum.get("delta_p_rms_pa"),
            "pressure_db_spl_rms": pspl_sum.get("db_spl_rms"),
            "pressure_db_spl_peak": pspl_sum.get("db_spl_peak"),
            "pressure_db_spl_detrended": pspl_sum.get("db_spl_rms_detrended"),
            "pressure_static_equiv_db": pspl_sum.get("static_baro_equiv_db_re_20upa"),
        },
        "hardware_info": hol.get("hardware_metadata") or {},
        "stats": stats,
        "audio_url": audio_url,
        "waveform": waveform,
        "fft": fft_data,
        "spectrogram": spectrogram,
        "correlation": correlation,
        "sensors": sensors_interactive,
        "spatial_3d": spatial_points_3d,
        "ml_events": yamnet_events,
        "ml_bands": yamnet_bands,
        "device_orientation": device_orientation,
        "enf": enf_data,
        "pressure_spl": pressure_spl,
    }


def _render_matplotlib_charts_from_session(
    session_data: Dict[str, Any],
    colorscale: str = "Viridis",
) -> Dict[str, bytes]:
    """Render high-DPI PNG bytes for every chart in an analysis session (used by ZIP, Collage & Heatmap exports)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap_name = SUPPORTED_COLORSCALES.get(colorscale, "viridis")
    files_list = session_data.get("files") or []
    if not files_list:
        return {}
    primary = files_list[0]
    meta = primary.get("metadata") or {}
    meta_sub = f"Station {meta.get('station_id')} | {meta.get('device_label')} | {meta.get('formatted_timestamp')} | {meta.get('sample_rate_hz')} Hz"
    charts: Dict[str, bytes] = {}

    def _fig_png(fig) -> bytes:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#0f172a")
        plt.close(fig)
        return buf.getvalue()

    palette = ["#38bdf8", "#f43f5e", "#4ade80", "#fbbf24", "#c084fc", "#fb923c"]

    # 1. Waveform (supports superimposed multi-file comparison!)
    fig, ax = plt.subplots(figsize=(9, 3.0), facecolor="#0f172a")
    ax.set_facecolor("#0b1120")
    for idx, fobj in enumerate(files_list):
        wf = fobj.get("waveform") or {}
        if wf.get("t"):
            lbl = f"{fobj['metadata']['station_id']} — {fobj['filename']} ({fobj['metadata']['formatted_timestamp']})"
            ax.plot(wf["t"], wf["y"], color=palette[idx % len(palette)], linewidth=0.8, alpha=0.88, label=lbl)
    ax.set_title(f"Audio Waveform — {meta_sub}", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (s)", color="#cbd5e1")
    ax.set_ylabel("Amplitude", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.5)
    if len(files_list) > 0:
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5)
    charts["01_waveform.png"] = _fig_png(fig)

    # 2. FFT Spectrum
    fig, ax = plt.subplots(figsize=(9, 3.0), facecolor="#0f172a")
    ax.set_facecolor("#0b1120")
    for idx, fobj in enumerate(files_list):
        ff = fobj.get("fft") or {}
        if ff.get("freq_hz"):
            lbl = f"{fobj['metadata']['station_id']} (Peak {ff.get('peak_freq_hz')} Hz)"
            ax.plot(ff["freq_hz"], ff["magnitude_db"], color=palette[idx % len(palette)], linewidth=0.9, label=lbl)
    ax.set_title(f"FFT Frequency Spectrum — {meta_sub}", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)", color="#cbd5e1")
    ax.set_ylabel("Magnitude (dB)", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1")
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.5)
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5)
    charts["02_fft_spectrum.png"] = _fig_png(fig)

    # 3. 2D Spectrogram
    sp = primary.get("spectrogram") or {}
    if sp.get("z_db"):
        z = np.asarray(sp["z_db"], dtype=np.float32)
        t_sp = sp["t"]
        f_sp = sp["f"]
        fig, ax = plt.subplots(figsize=(9, 3.3), facecolor="#0f172a")
        im = ax.imshow(
            z, aspect="auto", origin="lower", cmap=cmap_name, interpolation="bilinear",
            extent=[t_sp[0], t_sp[-1] if len(t_sp) > 1 else 1.0, f_sp[0], f_sp[-1] if len(f_sp) > 1 else 1.0],
        )
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label("Power (dB)", color="#cbd5e1")
        cb.ax.yaxis.set_tick_params(colors="#cbd5e1")
        ax.set_title(f"2D Spectrogram ({colorscale}) — {meta_sub}", color="#f8fafc", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)", color="#cbd5e1")
        ax.set_ylabel("Frequency (Hz)", color="#cbd5e1")
        ax.tick_params(colors="#cbd5e1")
        charts["03_spectrogram_2d.png"] = _fig_png(fig)

        # 4. 3D Spectrogram Surface
        fig3 = plt.figure(figsize=(9, 4.5), facecolor="#0f172a")
        ax3 = fig3.add_subplot(111, projection="3d", facecolor="#0f172a")
        T_grid, F_grid = np.meshgrid(np.asarray(t_sp, dtype=np.float32), np.asarray(f_sp, dtype=np.float32))
        ax3.plot_surface(T_grid, F_grid, z, cmap=cmap_name, linewidth=0, antialiased=True, rstride=2, cstride=2)
        ax3.set_title(f"3D Spectrogram Surface — {meta_sub}", color="#f8fafc", fontsize=10, fontweight="bold")
        ax3.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8)
        ax3.set_ylabel("Freq (Hz)", color="#cbd5e1", fontsize=8)
        ax3.set_zlabel("Power (dB)", color="#cbd5e1", fontsize=8)
        ax3.tick_params(colors="#cbd5e1", labelsize=7)
        charts["04_spectrogram_3d.png"] = _fig_png(fig3)

    # 5. Cross-Sensor Correlation Heatmap
    corr = primary.get("correlation") or {}
    if corr.get("labels") and corr.get("matrix"):
        cmat = np.asarray(corr["matrix"], dtype=np.float64)
        labels = corr["labels"]
        fig, ax = plt.subplots(figsize=(6.5, 5.2), facecolor="#0f172a")
        im = ax.imshow(cmat, cmap=cmap_name if colorscale in ("RdBu", "Viridis", "Plasma", "Cividis", "Turbo") else "RdBu_r", vmin=-1.0, vmax=1.0)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=38, ha="right", color="#f8fafc", fontsize=8)
        ax.set_yticklabels(labels, color="#f8fafc", fontsize=8)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{cmat[i, j]:.2f}", ha="center", va="center", color="#ffffff" if abs(cmat[i, j]) > 0.45 else "#0f172a", fontsize=7.5, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label("Pearson r", color="#cbd5e1")
        cb.ax.yaxis.set_tick_params(colors="#cbd5e1")
        ax.set_title(f"Cross-Sensor Correlation Heatmap — {meta.get('station_id')}", color="#f8fafc", fontsize=10, fontweight="bold")
        charts["05_correlation_heatmap.png"] = _fig_png(fig)

    # 6. 3D Geospatial Distribution (across all analyzed files)
    pts3d = [pt for fobj in files_list for pt in (fobj.get("spatial_3d") or [])]
    if pts3d:
        figg = plt.figure(figsize=(7.5, 4.5), facecolor="#0f172a")
        axg = figg.add_subplot(111, projection="3d", facecolor="#0f172a")
        lons = [p["lon"] for p in pts3d]
        lats = [p["lat"] for p in pts3d]
        alts = [p["alt"] for p in pts3d]
        cols = [p.get("rms_db") if p.get("rms_db") is not None else -40.0 for p in pts3d]
        sc = axg.scatter(lons, lats, alts, c=cols, cmap=cmap_name, s=55)
        axg.set_xlabel("Lon (°)", color="#cbd5e1", fontsize=8)
        axg.set_ylabel("Lat (°)", color="#cbd5e1", fontsize=8)
        axg.set_zlabel("Alt (m)", color="#cbd5e1", fontsize=8)
        axg.tick_params(colors="#cbd5e1", labelsize=7)
        axg.set_title("3D Geospatial Sensor & Event Distribution", color="#f8fafc", fontsize=10, fontweight="bold")
        figg.colorbar(sc, ax=axg, shrink=0.65).set_label("RMS (dBFS)", color="#cbd5e1")
        charts["06_spatial_3d.png"] = _fig_png(figg)

    # 7. 3D Device Orientation & Placement Inference
    orient0 = primary.get("device_orientation") or {}
    if orient0.get("available"):
        charts["07_device_orientation_3d.png"] = render_3d_phone_matplotlib_png(
            orient0, title=f"Device Orientation — Stn {meta.get('station_id')}"
        )

    # 8. Electric Network Frequency (ENF) Fluctuations & Harmonic SNR
    if any((f.get("enf") or {}).get("available") for f in files_list):
        charts["08_enf_fluctuations.png"] = render_enf_matplotlib_png(
            files_list, title=f"ENF Fluctuations — {meta_sub}"
        )

    # 8b. Forensic Barometric Pressure (kPa) & Dynamic Sound Pressure Level (dB SPL re 20 uPa)
    pspl0 = primary.get("pressure_spl") or {}
    if pspl0.get("available"):
        charts["08b_pressure_kpa_db_spl.png"] = render_pressure_spl_matplotlib_png(
            pspl0, title=f"Barometric Pressure (kPa) & Acoustic dB SPL — {meta_sub}"
        )

    # 9. Auxiliary Sensors
    for s_idx, s_obj in enumerate((primary.get("sensors") or [])[:6]):
        if not s_obj.get("series"):
            continue
        fig, ax = plt.subplots(figsize=(9, 2.6), facecolor="#0f172a")
        ax.set_facecolor("#0b1120")
        for ti, tr in enumerate(s_obj["series"]):
            ax.plot(tr["t"], tr["y"], color=palette[ti % len(palette)], linewidth=0.85, label=tr["name"])
        ax.set_title(f"{s_obj['sensor_name']} ({s_obj.get('unit') or ''}) — {meta_sub}", color="#f8fafc", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Time (s)", color="#cbd5e1")
        ax.tick_params(colors="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5)
        charts[f"09_sensor_{s_idx+1:02d}_{s_obj['sensor_type']}.png"] = _fig_png(fig)

    gc.collect()
    return charts


def _render_professional_collage_png(
    session_data: Dict[str, Any],
    colorscale: str = "Viridis",
    custom_fields: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Combine all active analytical charts + saved custom user fields + AI summary into ONE crisp PNG collage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from PIL import Image

    charts = _render_matplotlib_charts_from_session(session_data, colorscale=colorscale)
    cf = custom_fields if custom_fields is not None else get_saved_custom_report_fields()
    files_list = session_data.get("files") or []
    primary = files_list[0] if files_list else {}
    meta = primary.get("metadata") or {}

    # Generate concise AI Executive Summary for the collage header
    ai_sum = generate_ai_executive_summary({
        "scope": "signal_analysis",
        "range_label": ", ".join(f["filename"] for f in files_list[:4]),
        "file_count": len(files_list),
        "stations": sorted({f["metadata"]["station_id"] for f in files_list}),
        "devices": sorted({f["metadata"]["device_label"] for f in files_list}),
        "total_duration_s": sum(float(f["metadata"].get("duration_s") or 0.0) for f in files_list),
        "sample_rate_hz": float(meta.get("sample_rate_hz") or 0.0),
        "mean_rms_db": meta.get("audio_rms_db"),
        "mean_dominant_freq_hz": meta.get("dominant_freq_hz"),
        "sensor_types": [s["sensor_name"] for s in (primary.get("sensors") or [])],
        "ml_event_frequencies": primary.get("ml_events") or [],
        "strong_correlations": (primary.get("correlation") or {}).get("strong_correlations") or [],
        "geolocated_points": sum(len(f.get("spatial_3d") or []) for f in files_list),
        "device_orientation": (primary.get("device_orientation") or {}).get("summary") or {},
        "enf_summary": (primary.get("enf") or {}).get("summary") or {},
        "custom_fields": cf,
    })

    # Arrange rendered chart images in a clean 2-column professional poster canvas (includes 3D Pose + ENF!)
    chart_keys = sorted(charts.keys())[:8]
    n_rows = max(1, math.ceil(len(chart_keys) / 2.0))
    fig_h = 4.0 + n_rows * 3.8
    fig = plt.figure(figsize=(15.0, fig_h), facecolor="#0b1120")

    # Top Title & Custom Metadata Banner
    title_str = cf.get("project_title") or f"RedVox Signal Analysis Report — {meta.get('filename', 'Session')}"
    fig.text(0.025, 1.0 - 0.35 / fig_h, title_str[:110], color="#f8fafc", fontsize=16, fontweight="bold", va="top")
    meta_line = (
        f"Station(s): {', '.join(sorted({f['metadata']['station_id'] for f in files_list}))}  |  "
        f"Device: {meta.get('device_label', 'RedVox')}  |  Timestamp: {meta.get('formatted_timestamp', '—')}  |  "
        f"Color Scheme: {colorscale}"
    )
    fig.text(0.025, 1.0 - 0.85 / fig_h, meta_line[:145], color="#38bdf8", fontsize=9.5, va="top")

    custom_parts = []
    for k_lbl, k_key in (
        ("Analyst", "analyst_name"),
        ("Org", "organization"),
        ("Site", "site_location"),
        ("Ref", "case_reference"),
        ("Equipment", "equipment_notes"),
    ):
        if cf.get(k_key):
            custom_parts.append(f"{k_lbl}: {cf[k_key]}")
    for ef in (cf.get("extra_fields") or []):
        if isinstance(ef, dict) and ef.get("label") and ef.get("value"):
            custom_parts.append(f"{ef['label']}: {ef['value']}")
    if custom_parts:
        fig.text(0.025, 1.0 - 1.25 / fig_h, "  |  ".join(custom_parts)[:155], color="#cbd5e1", fontsize=8.5, va="top")

    # AI Executive Summary Callout
    wrapped_ai = "\n".join(textwrap.wrap(f"AI Executive Summary ({ai_sum['engine']}): {ai_sum['overview']}", width=148)[:4])
    fig.text(0.025, 1.0 - 1.75 / fig_h, wrapped_ai, color="#e2e8f0", fontsize=8.5, va="top",
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#1e293b", edgecolor="#38bdf8", linewidth=0.9))

    if cf.get("custom_notes"):
        notes_wrapped = "Notes: " + " ".join(textwrap.wrap(str(cf["custom_notes"]), width=145)[:2])
        fig.text(0.025, 1.0 - 3.10 / fig_h, notes_wrapped, color="#fbbf24", fontsize=8.0, va="top")

    top_frac = 1.0 - 3.65 / fig_h
    row_h = (top_frac - 0.03) / n_rows
    for idx, ck in enumerate(chart_keys):
        r_i, c_i = divmod(idx, 2)
        left = 0.02 + c_i * 0.49
        bottom = top_frac - (r_i + 1) * row_h + 0.01
        ax = fig.add_axes([left, bottom, 0.47, row_h - 0.02])
        ax.axis("off")
        img = Image.open(io.BytesIO(charts[ck]))
        ax.imshow(img)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor="#0b1120")
    plt.close(fig)
    gc.collect()
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------
# Django API Endpoints for Interactive Signal Analysis Studio
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_interactive(request):
    """
    Analyze one or multiple uploaded `.rdvxm`/`.rdvxz` files, a bundled sample name, or
    server-side selectors (`file_ids`, `packet_ids`, `extracted_ids`, `filename`, `stations`,
    `date`, `start`, `end`, `latest`) and return interactive Plotly JSON data + playable WAV
    URLs + `session_id`.
    """
    from .views_workspace import (
        _parse_int_list,
        _split_csv,
        build_device_lookup,
        device_info_for_station,
        parse_request_params,
        resolve_unified_targets,
    )

    date_fmt = get_active_date_format()
    params = parse_request_params(request)
    uploaded_files = request.FILES.getlist("files") or request.FILES.getlist("file") if request.method == "POST" else []
    sample_name = str(params.get("sample") or "").strip()
    file_ids = _split_csv(params.get("file_ids") or params.get("file_id"))
    packet_ids = _parse_int_list(params.get("packet_ids") or params.get("packet_id"))
    extracted_ids = _parse_int_list(params.get("extracted_ids") or params.get("extracted_id"))
    filename = str(params.get("filename") or "").strip()
    stations = _split_csv(params.get("stations") or params.get("station_id"))
    date_str = str(params.get("date") or "").strip()
    start_val = params.get("start")
    end_val = params.get("end")
    try:
        latest_n = int(params.get("latest") or 0)
    except (TypeError, ValueError):
        latest_n = 0
    # Bound heavy 3D Plotly / spectrogram computation for 512 MB RAM safety
    try:
        max_files = min(8, max(1, int(params.get("max_files") or (latest_n if latest_n > 0 else 4))))
    except (TypeError, ValueError):
        max_files = 4
    raw_enf_nom = str(params.get("enf_nominal_hz") or "").strip()

    enf_nom_val: Optional[float] = None
    if raw_enf_nom in ("50", "50.0", "60", "60.0"):
        enf_nom_val = float(raw_enf_nom)

    analyzed: List[Dict[str, Any]] = []
    temp_paths: List[Path] = []
    total_matched = 0
    by_station, _ = build_device_lookup()

    def _enrich_device_meta(res: Dict[str, Any], file_id: str = "", packet_id: Optional[int] = None) -> Dict[str, Any]:
        meta = res.setdefault("metadata", {})
        sid = str(meta.get("station_id") or "")
        dev = device_info_for_station(sid, by_station, fallback_label=meta.get("device_label") or "")
        meta["device_display_name"] = dev["display_name"]
        meta["device_color"] = dev["color_hex"]
        if file_id:
            res["file_id"] = file_id
            meta["file_id"] = file_id
        if packet_id is not None:
            res["packet_id"] = packet_id
            meta["packet_id"] = packet_id
        return res

    try:
        for up in uploaded_files[:max_files]:
            ext = Path(up.name).suffix.lower()
            if ext not in (".rdvxm", ".rdvxz"):
                continue
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                for chunk in up.chunks():
                    tmp.write(chunk)
                tp = Path(tmp.name)
            temp_paths.append(tp)
            analyzed.append(_enrich_device_meta(
                analyze_single_packet_interactive(tp, Path(up.name).name, date_format=date_fmt, enf_nominal_hz=enf_nom_val)
            ))
            total_matched += 1

        has_server_selector = bool(
            sample_name or file_ids or packet_ids or extracted_ids or filename
            or stations or date_str or start_val or end_val or latest_n > 0
        )
        if has_server_selector and len(analyzed) < max_files:
            remaining = max_files - len(analyzed)
            resolved, matched_cnt = resolve_unified_targets(
                file_ids=file_ids,
                packet_ids=packet_ids,
                extracted_ids=extracted_ids,
                sample=sample_name,
                filename=filename,
                stations=stations,
                date=date_str,
                start=start_val,
                end=end_val,
                latest=latest_n,
                max_items=remaining,
            )
            total_matched += matched_cnt
            for entry in resolved:
                p = entry.get("path")
                if p is not None and p.exists() and p.suffix.lower() in (".rdvxm", ".rdvxz"):
                    analyzed.append(_enrich_device_meta(
                        analyze_single_packet_interactive(p, entry["filename"], date_format=date_fmt, enf_nominal_hz=enf_nom_val),
                        file_id=entry.get("file_id") or "",
                        packet_id=entry.get("packet_id"),
                    ))

        if not analyzed:
            if latest_n > 0 or (request.method == "GET" and has_server_selector):
                return JsonResponse({
                    "success": True,
                    "empty": True,
                    "file_count": 0,
                    "total_matched": 0,
                    "truncated": False,
                    "files": [],
                    "message": "No RedVox .rdvxm / .rdvxz recordings are currently available for the requested selection.",
                })
            return JsonResponse(
                {"success": False, "error": "Please upload one or more .rdvxm / .rdvxz files or select a sample/catalog file."},
                status=400,
            )

        session_id = f"an_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        cross_file_enf = compute_cross_file_enf_correlation(analyzed)
        session_payload = {
            "session_id": session_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "date_format": date_fmt,
            "file_count": len(analyzed),
            "total_matched": max(total_matched, len(analyzed)),
            "truncated": total_matched > len(analyzed),
            "files": analyzed,
            "cross_file_enf": cross_file_enf,
            "spl_validation_certificate": build_spl_validation_certificate(),
        }
        (_analysis_sessions_dir() / f"{session_id}.json").write_text(
            json.dumps(session_payload), encoding="utf-8"
        )

        return JsonResponse({
            "success": True,
            **session_payload,
            "colorscales": list(SUPPORTED_COLORSCALES.keys()),
            "chart_preferences": get_saved_chart_preferences(),
            "custom_report_fields": get_saved_custom_report_fields(),
        })
    except Exception as exc:  # noqa: BLE001
        logger.exception("Interactive Signal Analysis failed")
        return JsonResponse({"success": False, "error": f"Signal analysis failed: {exc}"}, status=500)
    finally:
        for tp in temp_paths:
            try:
                tp.unlink()
            except OSError:
                pass


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_export_zip(request):
    """Export all charts from an analysis session as separate high-DPI PNG images inside a ZIP."""
    session_id = request.GET.get("session_id") or request.POST.get("session_id") or ""
    colorscale = request.GET.get("colorscale") or request.POST.get("colorscale") or "Viridis"
    sess = _load_session_payload(session_id)
    charts = _render_matplotlib_charts_from_session(sess, colorscale=colorscale)
    cf = get_saved_custom_report_fields()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, png_bytes in charts.items():
            zf.writestr(fname, png_bytes)
        zf.writestr("report_metadata.json", json.dumps({
            "session_id": session_id,
            "colorscale": colorscale,
            "custom_report_fields": cf,
            "files": [f.get("metadata") for f in (sess.get("files") or [])],
        }, indent=2))
    payload = buf.getvalue()
    resp = HttpResponse(payload, content_type="application/zip")
    resp["Content-Disposition"] = f'attachment; filename="redvox_charts_{session_id}.zip"'
    resp["Content-Length"] = str(len(payload))
    return resp


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_export_collage(request):
    """Export all analytical charts combined into a single professional PNG collage with saved custom fields."""
    session_id = request.GET.get("session_id") or request.POST.get("session_id") or ""
    colorscale = request.GET.get("colorscale") or request.POST.get("colorscale") or "Viridis"
    sess = _load_session_payload(session_id)
    png_bytes = _render_professional_collage_png(sess, colorscale=colorscale)
    resp = HttpResponse(png_bytes, content_type="image/png")
    resp["Content-Disposition"] = f'attachment; filename="redvox_collage_{session_id}.png"'
    resp["Content-Length"] = str(len(png_bytes))
    return resp


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_heatmap_png(request):
    """Export standalone high-DPI PNG of the Cross-Sensor Correlation Heatmap."""
    session_id = request.GET.get("session_id") or request.POST.get("session_id") or ""
    colorscale = request.GET.get("colorscale") or request.POST.get("colorscale") or "RdBu"
    sess = _load_session_payload(session_id)
    charts = _render_matplotlib_charts_from_session(sess, colorscale=colorscale)
    png_bytes = charts.get("05_correlation_heatmap.png")
    if not png_bytes:
        return JsonResponse({"success": False, "error": "Insufficient multi-sensor channels for a correlation heatmap."}, status=400)
    resp = HttpResponse(png_bytes, content_type="image/png")
    resp["Content-Disposition"] = f'attachment; filename="redvox_correlation_heatmap_{session_id}.png"'
    resp["Content-Length"] = str(len(png_bytes))
    return resp


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_export_pdf(request):
    """
    Generate a succinct, customizable 4-page professional PDF report directly from an interactive
    Signal Analysis session — including AI LLM NLP/NLU Executive Summary, saved custom fields,
    waveform, spectrogram, correlation heatmap, 3D geospatial, and ML Event Detections by type & frequency!
    """
    from .holistic_pdf_report import generate_analysis_session_pdf_report

    session_id = request.GET.get("session_id") or request.POST.get("session_id") or ""
    colorscale = request.GET.get("colorscale") or request.POST.get("colorscale") or None
    preset_layout = (request.GET.get("preset_layout") or request.POST.get("preset_layout") or "").strip() or None
    sess = _load_session_payload(session_id)
    cf = get_saved_custom_report_fields()
    pdf_bytes = generate_analysis_session_pdf_report(
        sess,
        colorscale=colorscale,
        custom_fields=cf,
        preset_layout=preset_layout,
    )
    resp = HttpResponse(pdf_bytes, content_type="application/pdf")
    resp["Content-Disposition"] = f'attachment; filename="redvox_signal_report_{session_id}.pdf"'
    resp["Content-Length"] = str(len(pdf_bytes))
    return resp


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_orientation_png(request):
    """Export standalone high-DPI PNG of the 3D Device Orientation & Pose timeline at optional `time_s`."""
    session_id = request.GET.get("session_id") or request.POST.get("session_id") or ""
    file_idx = int(request.GET.get("file_index") or request.POST.get("file_index") or 0)
    raw_t = request.GET.get("time_s") or request.POST.get("time_s")
    time_s = float(raw_t) if raw_t not in (None, "") else None
    sess = _load_session_payload(session_id)
    files_list = sess.get("files") or []
    target = files_list[min(max(0, file_idx), len(files_list) - 1)] if files_list else {}
    png_bytes = render_3d_phone_matplotlib_png(
        target.get("device_orientation") or {},
        time_s=time_s,
        title=f"3D Device Orientation — Stn {(target.get('metadata') or {}).get('station_id', 'RedVox')}",
    )
    resp = HttpResponse(png_bytes, content_type="image/png")
    resp["Content-Disposition"] = f'attachment; filename="redvox_orientation_3d_{session_id}.png"'
    resp["Content-Length"] = str(len(png_bytes))
    return resp


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_enf_png(request):
    """Export standalone high-DPI PNG of Electric Network Frequency (ENF) fluctuations & Harmonic SNR."""
    session_id = request.GET.get("session_id") or request.POST.get("session_id") or ""
    sess = _load_session_payload(session_id)
    png_bytes = render_enf_matplotlib_png(sess.get("files") or [])
    resp = HttpResponse(png_bytes, content_type="image/png")
    resp["Content-Disposition"] = f'attachment; filename="redvox_enf_fluctuations_{session_id}.png"'
    resp["Content-Length"] = str(len(png_bytes))
    return resp


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_spl_png(request):
    """Export standalone high-DPI PNG of Barometric Pressure (kPa) & Dynamic Sound Pressure Level (dB SPL)."""
    session_id = request.GET.get("session_id") or request.POST.get("session_id") or ""
    file_idx = int(request.GET.get("file_index") or request.POST.get("file_index") or 0)
    sess = _load_session_payload(session_id)
    files_list = sess.get("files") or []
    target = files_list[min(max(0, file_idx), len(files_list) - 1)] if files_list else {}
    pspl = target.get("pressure_spl") or {}
    if not pspl.get("available"):
        return JsonResponse({"success": False, "error": "No barometer pressure (kPa) channel in selected file."}, status=400)
    meta = target.get("metadata") or {}
    png_bytes = render_pressure_spl_matplotlib_png(
        pspl,
        title=f"Barometric Pressure (kPa) & dB SPL — Stn {meta.get('station_id', 'RedVox')} ({target.get('filename', '')})",
    )
    resp = HttpResponse(png_bytes, content_type="image/png")
    resp["Content-Disposition"] = f'attachment; filename="redvox_pressure_spl_{session_id}.png"'
    resp["Content-Length"] = str(len(png_bytes))
    return resp


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_spl_validate(request):
    """
    Forensic kPa <-> Pa <-> dB SPL (re 20 uPa) converter, 50-digit Decimal mathematical proof,
    8-point ISO 1683 / IEC 61672-1 validation suite, and court-ready Legal Admissibility Certificate
    (returns JSON by default, or a standalone 2-page PDF certificate when ``format=pdf``).
    """
    from .views_workspace import parse_request_params

    params = parse_request_params(request)
    fmt = str(params.get("format") or "json").strip().lower()
    session_id = str(params.get("session_id") or "").strip()
    raw_val = params.get("value")
    unit = str(params.get("unit") or "kPa").strip()
    context_mode = str(params.get("context_mode") or "dynamic_acoustic_rms").strip()
    try:
        cal_off = float(params.get("calibration_offset_db") or 0.0)
    except (TypeError, ValueError):
        cal_off = 0.0
    raw_u = params.get("expanded_uncertainty_db")
    try:
        exp_u = float(raw_u) if raw_u not in (None, "") else None
    except (TypeError, ValueError):
        exp_u = None
    cal_model = str(params.get("calibrator_model") or "").strip()
    cal_cert_id = str(params.get("calibration_certificate_id") or "").strip()

    spl_data = None
    if session_id:
        try:
            sess = _load_session_payload(session_id)
            fidx = int(params.get("file_index") or 0)
            flist = sess.get("files") or []
            if flist:
                spl_data = flist[min(max(0, fidx), len(flist) - 1)].get("pressure_spl")
        except Http404:
            spl_data = None

    conversion = None
    try:
        if raw_val not in (None, ""):
            res = verify_single_conversion(
                float(raw_val),
                input_unit=unit,
                context_mode=context_mode,
                calibration_offset_db=cal_off,
                expanded_uncertainty_db=exp_u,
                calibrator_model=cal_model,
                calibration_certificate_id=cal_cert_id,
            )
            conversion = res["conversion"]
            cert = res["certificate"]
        elif spl_data and spl_data.get("certificate"):
            cert = spl_data["certificate"]
            conversion = spl_data.get("worked_proof")
        else:
            # Default illustrative proof at the IEC 60942 1.0 Pa (0.001 kPa) calibrator point
            res = verify_single_conversion(
                0.001,
                input_unit="kPa",
                context_mode="dynamic_acoustic_rms",
                calibration_offset_db=cal_off,
                expanded_uncertainty_db=exp_u,
                calibrator_model=cal_model,
                calibration_certificate_id=cal_cert_id,
            )
            conversion = res["conversion"]
            cert = res["certificate"]
    except ValueError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)

    if fmt == "pdf":
        cf = get_saved_custom_report_fields()
        pdf_bytes = generate_spl_validation_certificate_pdf(cert, spl_data=spl_data, custom_fields=cf)
        resp = HttpResponse(pdf_bytes, content_type="application/pdf")
        tag = session_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        resp["Content-Disposition"] = f'attachment; filename="redvox_spl_legal_validation_{tag}.pdf"'
        resp["Content-Length"] = str(len(pdf_bytes))
        return resp

    return JsonResponse({
        "success": True,
        "conversion": conversion,
        "certificate": cert,
        "has_measured_series": bool(spl_data and spl_data.get("available")),
    })


@csrf_exempt
@require_http_methods(["GET"])
def api_analysis_statistical_runtimes(request):
    """Report availability of Python SciPy, native R (`Rscript`), and native Julia (`julia`) engines."""
    return JsonResponse({"success": True, "runtimes": detect_statistical_runtimes()})


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_statistical_suite(request):
    """
    Execute Advanced Multi-Stream Statistical & Cross-Correlation Analytics across 1 or multiple
    RedVox recordings (Pearson/Spearman/Kendall + BH FDR + Time-Lagged CCF + Welch Coherence +
    Granger Causality F-Test + SVD PCA + CUSUM Change-Points + Mahalanobis Anomalies +
    Native R / Julia execution & reproducible `.R` / `.jl` / `.csv` / `.zip` exports).
    """
    from .views_workspace import _parse_int_list, _split_csv, parse_request_params, resolve_unified_targets

    params = parse_request_params(request)
    preferred_engine = str(params.get("engine") or "auto").strip().lower()
    export_fmt = str(params.get("export") or params.get("format") or "json").strip().lower()
    try:
        target_points = max(32, min(240, int(params.get("target_points") or 120)))
    except (TypeError, ValueError):
        target_points = 120
    try:
        granger_lag = max(1, min(6, int(params.get("granger_lag") or 3)))
    except (TypeError, ValueError):
        granger_lag = 3

    packet_items: List[Dict[str, Any]] = []
    temp_paths: List[Path] = []
    try:
        uploaded = request.FILES.getlist("files") or request.FILES.getlist("file")
        for up in uploaded[:6]:
            ext = Path(up.name).suffix.lower()
            if ext not in (".rdvxm", ".rdvxz"):
                continue
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                for chunk in up.chunks():
                    tmp.write(chunk)
                tp = Path(tmp.name)
            temp_paths.append(tp)
            packet_items.append({"path": tp, "filename": Path(up.name).name})

        if not packet_items:
            file_ids = _split_csv(params.get("file_ids") or params.get("file_id"))
            packet_ids = _parse_int_list(params.get("packet_ids") or params.get("packet_id"))
            extracted_ids = _parse_int_list(params.get("extracted_ids") or params.get("extracted_id"))
            filename = str(params.get("filename") or "").strip()
            stations = _split_csv(params.get("stations") or params.get("station_id"))
            date_str = str(params.get("date") or "").strip()
            try:
                latest_n = int(params.get("latest") or 0)
            except (TypeError, ValueError):
                latest_n = 0

            # If a session_id is supplied, extract matching filenames/ids cleanly
            sess_id = str(params.get("session_id") or "").strip()
            if sess_id and not (file_ids or packet_ids or extracted_ids or filename or stations or date_str or latest_n > 0):
                try:
                    sess = _load_session_payload(sess_id)
                    s_fids = [str(f.get("file_id") or "") for f in (sess.get("files") or []) if f.get("file_id")]
                    s_pids = [int(f["packet_id"]) for f in (sess.get("files") or []) if f.get("packet_id")]
                    if s_fids:
                        file_ids = s_fids[:6]
                    elif s_pids:
                        packet_ids = s_pids[:6]
                    elif sess.get("files"):
                        filename = str(sess["files"][0].get("filename") or "")
                except Http404:
                    pass

            if not (file_ids or packet_ids or extracted_ids or filename or stations or date_str or latest_n > 0):
                latest_n = 2

            resolved, _ = resolve_unified_targets(
                file_ids=file_ids,
                packet_ids=packet_ids,
                extracted_ids=extracted_ids,
                filename=filename,
                stations=stations,
                date=date_str,
                latest=latest_n,
                max_items=6,
            )
            for r_item in resolved:
                p = r_item.get("path")
                if p is not None and p.exists():
                    packet_items.append({"path": p, "filename": r_item["filename"]})

        if not packet_items:
            return JsonResponse({
                "success": True,
                "available": False,
                "reason": "No indexed RedVox recordings available yet. Upload, pull via Cloud API, or extract from a device first.",
                "runtimes": detect_statistical_runtimes(),
            })

        result = run_advanced_statistical_analytics(
            packet_items,
            preferred_engine=preferred_engine,
            target_points=target_points,
            granger_lag=granger_lag,
        )

        if export_fmt == "zip" and result.get("available"):
            zbytes = build_reproducible_stats_bundle_zip(result)
            resp = HttpResponse(zbytes, content_type="application/zip")
            resp["Content-Disposition"] = f'attachment; filename="redvox_statistical_bundle_{datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")}.zip"'
            resp["Content-Length"] = str(len(zbytes))
            return resp
        if export_fmt == "r" and result.get("available"):
            txt = (result.get("reproducible_scripts") or {}).get("r_script") or ""
            resp = HttpResponse(txt, content_type="text/plain; charset=utf-8")
            resp["Content-Disposition"] = 'attachment; filename="redvox_statistical_analysis.R"'
            return resp
        if export_fmt == "julia" and result.get("available"):
            txt = (result.get("reproducible_scripts") or {}).get("julia_script") or ""
            resp = HttpResponse(txt, content_type="text/plain; charset=utf-8")
            resp["Content-Disposition"] = 'attachment; filename="redvox_statistical_analysis.jl"'
            return resp
        if export_fmt == "csv" and result.get("available"):
            txt = result.get("_csv_text") or ""
            resp = HttpResponse(txt, content_type="text/csv; charset=utf-8")
            resp["Content-Disposition"] = 'attachment; filename="redvox_synchronized_streams.csv"'
            return resp

        result.pop("_csv_text", None)
        return JsonResponse(result)
    finally:
        for tp in temp_paths:
            try:
                tp.unlink()
            except OSError:
                pass


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_enf_validate(request):
    """
    UK Metropolitan Police (Cooper 2008/2009) / Grigoras / ENFSI FSAAWG / CrimPR Part 19
    ENF Forensic Validation & Reference Grid Matcher endpoint (JSON or court-ready PDF via format=pdf).
    """
    from .audio_engine import load_normalized_samples, parse_packet_metadata
    from .enf_engine import build_enf_uk_forensic_certificate, generate_enf_forensic_certificate_pdf
    from .views_workspace import _parse_int_list, _split_csv, parse_request_params, resolve_unified_targets

    params = parse_request_params(request)
    fmt = str(params.get("format") or "json").strip().lower()
    raw_nom = params.get("nominal_hz")
    try:
        nom_hz = float(raw_nom) if raw_nom not in (None, "", "auto") else 50.0
    except (TypeError, ValueError):
        nom_hz = 50.0

    ref_series = params.get("reference_enf_hz")
    if isinstance(ref_series, str) and ref_series.strip():
        try:
            ref_series = [float(x.strip()) for x in ref_series.replace("\n", ",").split(",") if x.strip()]
        except ValueError:
            ref_series = None
    elif not isinstance(ref_series, list):
        ref_series = None

    samples = None
    sr = 0.0
    src_ctx: Dict[str, Any] = {}
    temp_path: Optional[Path] = None
    try:
        up = request.FILES.get("file") or (request.FILES.getlist("files")[0] if request.FILES.getlist("files") else None)
        if up is not None:
            ext = Path(up.name).suffix.lower()
            if ext in (".rdvxm", ".rdvxz"):
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                    for ch in up.chunks():
                        tmp.write(ch)
                    temp_path = Path(tmp.name)
                meta = parse_packet_metadata(temp_path)
                if meta is not None:
                    samples = load_normalized_samples(meta)
                    sr = float(meta.sample_rate_hz or 0.0)
                    src_ctx = {"filename": up.name, "station_id": meta.station_id, "sample_rate_hz": sr}
        if samples is None:
            fids = _split_csv(params.get("file_ids") or params.get("file_id"))
            pids = _parse_int_list(params.get("packet_ids") or params.get("packet_id"))
            eids = _parse_int_list(params.get("extracted_ids") or params.get("extracted_id"))
            latest_n = int(params.get("latest") or 0) if str(params.get("latest") or "").isdigit() else 0
            if fids or pids or eids or latest_n > 0:
                resolved, _ = resolve_unified_targets(file_ids=fids, packet_ids=pids, extracted_ids=eids, latest=latest_n, max_items=1)
                if resolved and resolved[0].get("path") and resolved[0]["path"].exists():
                    meta = parse_packet_metadata(resolved[0]["path"])
                    if meta is not None:
                        samples = load_normalized_samples(meta)
                        sr = float(meta.sample_rate_hz or 0.0)
                        src_ctx = {"filename": resolved[0]["filename"], "station_id": meta.station_id, "sample_rate_hz": sr}

        cert = build_enf_uk_forensic_certificate(
            samples=samples,
            sample_rate_hz=sr,
            nominal_hz=nom_hz,
            reference_enf_hz=ref_series,
            source_context=src_ctx,
        )
        if fmt == "pdf":
            cf = get_saved_custom_report_fields()
            pdf_bytes = generate_enf_forensic_certificate_pdf(cert, custom_fields=cf)
            resp = HttpResponse(pdf_bytes, content_type="application/pdf")
            resp["Content-Disposition"] = f'attachment; filename="redvox_uk_enf_forensic_certificate_{datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")}.pdf"'
            resp["Content-Length"] = str(len(pdf_bytes))
            return resp
        return JsonResponse({"success": True, "certificate": cert})
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_analysis_forecast(request):
    """
    Open-Weights Multi-Horizon Time-Series Forecasting (Amazon Chronos-Bolt [Apache-2.0] +
    Distribution-Free Split-Conformal Prediction Intervals) over RedVox barometer, dB SPL,
    audio RMS, or ENF streams — with UK & international legal admissibility disclosure.
    (Excludes proprietary SaaS predictors such as PredictAI.)
    """
    from .advanced_analytics_engine import extract_synchronized_streams
    from .timeseries_forecast_engine import forecast_redvox_series
    from .views_workspace import _parse_int_list, _split_csv, parse_request_params, resolve_unified_targets

    params = parse_request_params(request)
    try:
        horizon = max(3, min(120, int(params.get("horizon") or 20)))
    except (TypeError, ValueError):
        horizon = 20
    stream_pref = str(params.get("stream") or "").strip()
    prefer_cb = str(params.get("prefer_chronos_bolt", "true")).strip().lower() not in ("0", "false", "no")

    # Allow direct numeric series forecasting OR automatic extraction from RedVox packets
    raw_vals = params.get("values")
    if isinstance(raw_vals, list) and len(raw_vals) >= 12:
        res = forecast_redvox_series(
            raw_vals,
            timestamps=params.get("timestamps") if isinstance(params.get("timestamps"), list) else None,
            stream_name=stream_pref or "custom_sensor_series",
            unit=str(params.get("unit") or ""),
            horizon=horizon,
            prefer_chronos_bolt=prefer_cb,
        )
        return JsonResponse(res, status=200 if res.get("success") else 400)

    fids = _split_csv(params.get("file_ids") or params.get("file_id"))
    pids = _parse_int_list(params.get("packet_ids") or params.get("packet_id"))
    eids = _parse_int_list(params.get("extracted_ids") or params.get("extracted_id"))
    try:
        latest_n = int(params.get("latest") or 0)
    except (TypeError, ValueError):
        latest_n = 0
    if not (fids or pids or eids or latest_n > 0):
        latest_n = 2

    resolved, _ = resolve_unified_targets(file_ids=fids, packet_ids=pids, extracted_ids=eids, latest=latest_n, max_items=4)
    pkt_items = [{"path": r["path"], "filename": r["filename"]} for r in resolved if r.get("path") and r["path"].exists()]
    if not pkt_items:
        # Provide deterministic synthetic barometer/dB SPL demonstration series if catalog is empty
        t_demo = np.linspace(0, 60, 64)
        y_demo = 62.5 + 1.8 * np.sin(2 * np.pi * t_demo / 15.0) + 0.03 * t_demo + 0.25 * np.cos(2 * np.pi * t_demo / 6.0)
        res = forecast_redvox_series(
            y_demo, timestamps=t_demo, stream_name="demo_acoustic_db_spl", unit="dB SPL",
            horizon=horizon, prefer_chronos_bolt=prefer_cb,
        )
        res["demo_series"] = True
        return JsonResponse(res)

    sync = extract_synchronized_streams(pkt_items, target_points=96)
    names = sync.get("stream_names") or []
    streams = sync.get("streams") or {}
    if not names:
        return JsonResponse({"success": False, "available": False, "error": "No non-constant sensor or audio streams found in selected packets."}, status=400)

    chosen = stream_pref if stream_pref in streams else next(
        (nm for nm in names if "spl" in nm.lower() or "pressure" in nm.lower() or "rms" in nm.lower() or "enf" in nm.lower()),
        names[0],
    )
    unit = (sync.get("stream_meta") or {}).get(chosen, {}).get("unit", "")
    res = forecast_redvox_series(
        streams[chosen],
        timestamps=sync.get("t_grid"),
        stream_name=chosen,
        unit=unit,
        horizon=horizon,
        prefer_chronos_bolt=prefer_cb,
    )
    res["available_streams"] = names
    return JsonResponse(res)
