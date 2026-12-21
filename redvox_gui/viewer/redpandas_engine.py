"""
RedPandas Master Table, Merged Multi-Sensor Time-Series, Multi-Format Exporters
(CSV / Excel .xlsx / Parquet / JSON), Date-Range Preset Resolver, and Sensor &
Cross-Sensor Correlation Heatmapping Engine.

Integrates natively with ``redpandas`` (when installed) + ``pandas`` + ``pyarrow``.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .audio_engine import AudioPacketMetadata, parse_time_param
from .holistic_processor import extract_holistic_packet_data
from .yamnet_classes import YAMNET_CLASS_TO_INDEX, classify_waveform_yamnet

logger = logging.getLogger(__name__)

# Supported user-friendly selective date-range presets
DATE_RANGE_PRESETS = {
    "12h": ("Last 12 Hours", 12 * 3600),
    "1d": ("Single Day (24 Hours)", 24 * 3600),
    "24h": ("Single Day (24 Hours)", 24 * 3600),
    "3d": ("3-Day Period", 3 * 24 * 3600),
    "7d": ("7-Day Period", 7 * 24 * 3600),
    "1m": ("Full Month", None),
    "month": ("Full Month", None),
    "all": ("All Files Overall", None),
    "custom": ("Custom UTC Date Range", None),
}

NUMERIC_SENSOR_COLUMNS: Tuple[str, ...] = (
    "audio_rms_db",
    "audio_peak",
    "dominant_freq_hz",
    "pressure_kpa",
    "pressure_delta_pa",
    "pressure_db_spl",
    "accel_x",
    "accel_y",
    "accel_z",
    "accel_mag",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "gyro_mag",
    "mag_x",
    "mag_y",
    "mag_z",
    "mag_mag",
    "light_lux",
    "altitude_m",
    "ambient_temp_c",
    "rel_humidity_pct",
    "roll_deg",
    "pitch_deg",
    "yaw_deg",
    "tilt_deg",
    "enf_hz",
    "enf_dev_mhz",
    "enf_snr_db",
)


def redpandas_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("redpandas") is not None


def resolve_date_range(
    preset: str = "all",
    start: Any = None,
    end: Any = None,
    date: Any = None,
    year: Any = None,
    month: Any = None,
    day: Any = None,
    anchor_epoch_s: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float], str]:
    """
    Resolve selective date-range controls (``12h``, ``1d``/``24h``, ``3d``, ``7d``,
    ``1m``/``month``, ``all``, ``custom``, or explicit ``date``/``year``/``month``/``day``/
    ``start``/``end``) into ``(start_epoch_s, end_epoch_s, human_label)``.
    """
    preset_key = str(preset or "all").strip().lower()
    s_explicit = parse_time_param(start)
    e_explicit = parse_time_param(end)

    if s_explicit is not None or e_explicit is not None:
        s_iso = datetime.fromtimestamp(s_explicit, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ") if s_explicit else "Beginning"
        e_iso = datetime.fromtimestamp(e_explicit, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ") if e_explicit else "Latest"
        return s_explicit, e_explicit, f"Custom Range ({s_iso} to {e_iso})"

    # Explicit YYYY-MM-DD single day
    if date and str(date).strip() and str(date).strip().upper() != "ALL":
        d_str = str(date).strip()[:10]
        if len(d_str) == 7:  # YYYY-MM full month
            y_i, m_i = int(d_str[:4]), int(d_str[5:7])
            m_start = datetime(y_i, m_i, 1, tzinfo=timezone.utc)
            m_end = datetime(y_i + 1, 1, 1, tzinfo=timezone.utc) if m_i == 12 else datetime(y_i, m_i + 1, 1, tzinfo=timezone.utc)
            return m_start.timestamp(), m_end.timestamp(), f"Full Month {d_str}"
        day_dt = datetime.strptime(d_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if preset_key in ("3d", "7d"):
            span_days = 3 if preset_key == "3d" else 7
            end_dt = day_dt + timedelta(days=span_days)
            return day_dt.timestamp(), end_dt.timestamp(), f"{span_days}-Day Period from {d_str}"
        if preset_key in ("1m", "month"):
            m_start = datetime(day_dt.year, day_dt.month, 1, tzinfo=timezone.utc)
            m_end = datetime(day_dt.year + 1, 1, 1, tzinfo=timezone.utc) if day_dt.month == 12 else datetime(day_dt.year, day_dt.month + 1, 1, tzinfo=timezone.utc)
            return m_start.timestamp(), m_end.timestamp(), f"Full Month {day_dt.strftime('%Y-%m')}"
        if preset_key == "12h":
            return day_dt.timestamp(), (day_dt + timedelta(hours=12)).timestamp(), f"12-Hour Period ({d_str} 00:00–12:00 UTC)"
        return day_dt.timestamp(), (day_dt + timedelta(days=1)).timestamp(), f"Full Day {d_str} UTC"

    # Explicit year / month / day dropdowns
    if year and str(year).strip().upper() != "ALL":
        y_i = int(year)
        m_s = str(month or "").strip()
        d_s = str(day or "").strip()
        if m_s and m_s.upper() != "ALL" and d_s and d_s.upper() != "ALL":
            day_dt = datetime(y_i, int(m_s), int(d_s), tzinfo=timezone.utc)
            return day_dt.timestamp(), (day_dt + timedelta(days=1)).timestamp(), f"Full Day {day_dt.strftime('%Y-%m-%d')} UTC"
        if m_s and m_s.upper() != "ALL":
            m_i = int(m_s)
            m_start = datetime(y_i, m_i, 1, tzinfo=timezone.utc)
            m_end = datetime(y_i + 1, 1, 1, tzinfo=timezone.utc) if m_i == 12 else datetime(y_i, m_i + 1, 1, tzinfo=timezone.utc)
            return m_start.timestamp(), m_end.timestamp(), f"Full Month {y_i:04d}-{m_i:02d}"
        return (
            datetime(y_i, 1, 1, tzinfo=timezone.utc).timestamp(),
            datetime(y_i + 1, 1, 1, tzinfo=timezone.utc).timestamp(),
            f"Full Year {y_i}",
        )

    if preset_key == "all":
        return None, None, "All Files Overall"

    anchor = float(anchor_epoch_s) if anchor_epoch_s is not None else datetime.now(timezone.utc).timestamp()
    anchor_dt = datetime.fromtimestamp(anchor, tz=timezone.utc)

    if preset_key == "12h":
        return anchor - 12 * 3600, anchor + 1.0, "12-Hour Window"
    if preset_key in ("1d", "24h"):
        day_start = datetime(anchor_dt.year, anchor_dt.month, anchor_dt.day, tzinfo=timezone.utc)
        return day_start.timestamp(), (day_start + timedelta(days=1)).timestamp(), f"Full Day {day_start.strftime('%Y-%m-%d')} UTC"
    if preset_key == "3d":
        return anchor - 3 * 86400, anchor + 1.0, "3-Day Window"
    if preset_key == "7d":
        return anchor - 7 * 86400, anchor + 1.0, "7-Day Window"
    if preset_key in ("1m", "month"):
        m_start = datetime(anchor_dt.year, anchor_dt.month, 1, tzinfo=timezone.utc)
        m_end = (
            datetime(anchor_dt.year + 1, 1, 1, tzinfo=timezone.utc)
            if anchor_dt.month == 12
            else datetime(anchor_dt.year, anchor_dt.month + 1, 1, tzinfo=timezone.utc)
        )
        return m_start.timestamp(), m_end.timestamp(), f"Full Month {anchor_dt.strftime('%Y-%m')}"

    return None, None, "All Files Overall"


# ---------------------------------------------------------------------------------------------
# 1. RedPandas Master Table & Merged Multi-Sensor Time-Series Builder
# ---------------------------------------------------------------------------------------------


def _extract_binned_series(
    values: np.ndarray,
    timestamps_us: np.ndarray,
    bin_edges_s: np.ndarray,
) -> np.ndarray:
    """Bin irregularly sampled sensor readings onto common chronological time bins."""
    n_bins = max(0, len(bin_edges_s) - 1)
    out = np.full(n_bins, np.nan, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    ts = np.asarray(timestamps_us, dtype=np.float64) / 1e6
    m = min(vals.size, ts.size)
    if m == 0 or n_bins == 0:
        return out
    vals, ts = vals[:m], ts[:m]
    mask = np.isfinite(vals) & np.isfinite(ts)
    if not np.any(mask):
        return out
    vals, ts = vals[mask], ts[mask]
    idx = np.searchsorted(bin_edges_s, ts, side="right") - 1
    valid = (idx >= 0) & (idx < n_bins)
    if not np.any(valid):
        return out
    idx = idx[valid]
    vals = vals[valid]
    for b in np.unique(idx):
        out[b] = float(np.mean(vals[idx == b]))
    # Fill tiny internal gaps via nearest-previous valid reading if dense
    if np.any(np.isfinite(out)) and np.any(np.isnan(out)):
        s = pd.Series(out).ffill(limit=2).bfill(limit=2)
        out = s.to_numpy(dtype=np.float64)
    return out


def _extract_packet_sensor_timeseries(
    file_path: Path,
    extracted: Dict[str, Any],
    grid_hz: float = 1.0,
) -> pd.DataFrame:
    """Extract a uniform chronological multi-sensor DataFrame for a single `.rdvxm`/`.rdvxz` packet."""
    start_s = float(extracted["packet_start_epoch_us"]) / 1e6
    dur_s = max(1.0 / max(grid_hz, 0.1), float(extracted["duration_s"] or 1.0))
    step_s = 1.0 / max(grid_hz, 0.1)
    n_bins = max(1, min(3600, int(math.ceil(dur_s / step_s))))
    edges = start_s + np.arange(n_bins + 1, dtype=np.float64) * step_s
    centers = edges[:-1] + 0.5 * step_s

    cols: Dict[str, Any] = {
        "timestamp_utc": [datetime.fromtimestamp(t, tz=timezone.utc).isoformat() for t in centers],
        "epoch_s": np.round(centers, 3),
        "station_id": [extracted["station_id"]] * n_bins,
        "device": [f"{extracted['device_make']} {extracted['device_model']}".strip() or "RedVox"] * n_bins,
        "source_file": [file_path.name] * n_bins,
        "canonical_stem": [extracted["canonical_stem"]] * n_bins,
    }
    for c in NUMERIC_SENSOR_COLUMNS:
        cols[c] = np.full(n_bins, np.nan, dtype=np.float64)
    cols["latitude"] = np.full(n_bins, np.nan, dtype=np.float64)
    cols["longitude"] = np.full(n_bins, np.nan, dtype=np.float64)

    # Audio per-bin RMS dB, peak, and dominant frequency
    samples = extracted.get("audio_samples", np.array([], dtype=np.float32))
    rate = float(extracted.get("sample_rate_hz") or 0.0)
    if samples.size > 0 and rate > 0:
        chunks = np.array_split(samples, n_bins)
        rms_arr = np.full(n_bins, np.nan, dtype=np.float64)
        pk_arr = np.full(n_bins, np.nan, dtype=np.float64)
        df_arr = np.full(n_bins, np.nan, dtype=np.float64)
        for bi, ch in enumerate(chunks):
            if ch.size < 4:
                continue
            c64 = ch.astype(np.float64) - float(np.mean(ch))
            r_val = float(np.sqrt(np.mean(c64 ** 2)))
            rms_arr[bi] = round(20.0 * math.log10(max(r_val, 1e-7)), 3)
            pk_arr[bi] = round(float(np.max(np.abs(ch))), 5)
            spec = np.abs(np.fft.rfft(c64 * np.hanning(c64.size)))
            if spec.size > 1:
                freqs = np.fft.rfftfreq(c64.size, d=1.0 / rate)
                df_arr[bi] = round(float(freqs[int(np.argmax(spec[1:]) + 1)]), 2)
        cols["audio_rms_db"] = rms_arr
        cols["audio_peak"] = pk_arr
        cols["dominant_freq_hz"] = df_arr

    # Extract raw auxiliary sensors directly from packet_obj
    pkt_obj = extracted.get("packet_obj")
    api_ver = extracted.get("api_version", "API 1000")
    if pkt_obj is not None:
        try:
            if api_ver == "API 1000":
                s = pkt_obj.get_sensors()
                if s.has_pressure():
                    obj = s.get_pressure()
                    pk = _extract_binned_series(obj.get_samples().get_values(), obj.get_timestamps().get_timestamps(), edges)
                    cols["pressure_kpa"] = pk
                    fin = pk[np.isfinite(pk)]
                    if fin.size >= 2:
                        dp_pa = (pk - float(np.mean(fin))) * 1000.0
                        cols["pressure_delta_pa"] = dp_pa
                        cols["pressure_db_spl"] = np.where(
                            np.isfinite(dp_pa),
                            20.0 * np.log10(np.maximum(np.abs(dp_pa), 1.0e-8) / 2.0e-5),
                            np.nan,
                        )
                if s.has_light():
                    obj = s.get_light()
                    cols["light_lux"] = _extract_binned_series(obj.get_samples().get_values(), obj.get_timestamps().get_timestamps(), edges)
                if hasattr(s, "has_ambient_temperature") and s.has_ambient_temperature():
                    obj = s.get_ambient_temperature()
                    cols["ambient_temp_c"] = _extract_binned_series(obj.get_samples().get_values(), obj.get_timestamps().get_timestamps(), edges)
                if hasattr(s, "has_relative_humidity") and s.has_relative_humidity():
                    obj = s.get_relative_humidity()
                    cols["rel_humidity_pct"] = _extract_binned_series(obj.get_samples().get_values(), obj.get_timestamps().get_timestamps(), edges)
                for prefix, has_m, get_m in (
                    ("accel", "has_accelerometer", "get_accelerometer"),
                    ("gyro", "has_gyroscope", "get_gyroscope"),
                    ("mag", "has_magnetometer", "get_magnetometer"),
                ):
                    if hasattr(s, has_m) and getattr(s, has_m)():
                        obj = getattr(s, get_m)()
                        ts = obj.get_timestamps().get_timestamps()
                        bx = _extract_binned_series(obj.get_x_samples().get_values(), ts, edges)
                        by = _extract_binned_series(obj.get_y_samples().get_values(), ts, edges)
                        bz = _extract_binned_series(obj.get_z_samples().get_values(), ts, edges)
                        cols[f"{prefix}_x"] = bx
                        cols[f"{prefix}_y"] = by
                        cols[f"{prefix}_z"] = bz
                        cols[f"{prefix}_mag"] = np.sqrt(bx ** 2 + by ** 2 + bz ** 2)
                if s.has_location():
                    loc = s.get_location()
                    ts = loc.get_timestamps().get_timestamps()
                    cols["latitude"] = _extract_binned_series(loc.get_latitude_samples().get_values(), ts, edges)
                    cols["longitude"] = _extract_binned_series(loc.get_longitude_samples().get_values(), ts, edges)
                    if hasattr(loc, "get_altitude_samples"):
                        cols["altitude_m"] = _extract_binned_series(loc.get_altitude_samples().get_values(), ts, edges)
            else:
                if pkt_obj.has_barometer_sensor():
                    obj = pkt_obj.barometer_sensor()
                    pk = _extract_binned_series(obj.payload_values(), obj.timestamps_microseconds_utc(), edges)
                    cols["pressure_kpa"] = pk
                    fin = pk[np.isfinite(pk)]
                    if fin.size >= 2:
                        dp_pa = (pk - float(np.mean(fin))) * 1000.0
                        cols["pressure_delta_pa"] = dp_pa
                        cols["pressure_db_spl"] = np.where(
                            np.isfinite(dp_pa),
                            20.0 * np.log10(np.maximum(np.abs(dp_pa), 1.0e-8) / 2.0e-5),
                            np.nan,
                        )
                if pkt_obj.has_light_sensor():
                    obj = pkt_obj.light_sensor()
                    cols["light_lux"] = _extract_binned_series(obj.payload_values(), obj.timestamps_microseconds_utc(), edges)
                for prefix, has_m, get_m in (
                    ("accel", "has_accelerometer_sensor", "accelerometer_sensor"),
                    ("gyro", "has_gyroscope_sensor", "gyroscope_sensor"),
                    ("mag", "has_magnetometer_sensor", "magnetometer_sensor"),
                ):
                    if getattr(pkt_obj, has_m)():
                        obj = getattr(pkt_obj, get_m)()
                        ts = obj.timestamps_microseconds_utc()
                        bx = _extract_binned_series(obj.payload_values_x(), ts, edges)
                        by = _extract_binned_series(obj.payload_values_y(), ts, edges)
                        bz = _extract_binned_series(obj.payload_values_z(), ts, edges)
                        cols[f"{prefix}_x"] = bx
                        cols[f"{prefix}_y"] = by
                        cols[f"{prefix}_z"] = bz
                        cols[f"{prefix}_mag"] = np.sqrt(bx ** 2 + by ** 2 + bz ** 2)
                if pkt_obj.has_location_sensor():
                    loc = pkt_obj.location_sensor()
                    ts = loc.timestamps_microseconds_utc()
                    cols["latitude"] = _extract_binned_series(loc.payload_values_latitude(), ts, edges)
                    cols["longitude"] = _extract_binned_series(loc.payload_values_longitude(), ts, edges)
                    cols["altitude_m"] = _extract_binned_series(loc.payload_values_altitude(), ts, edges)
        except Exception as e:  # noqa: BLE001
            logger.debug("Time-series extraction fallback note for %s: %s", file_path.name, e)

    # Interpolate inferred 3D Device Orientation (Roll/Pitch/Yaw/Tilt) & ENF fluctuations onto the uniform sensor grid
    rel_centers = centers - start_s
    ori = extracted.get("device_orientation") or {}
    if ori.get("available") and ori.get("t"):
        t_o = np.asarray(ori["t"], dtype=np.float64)
        for col_k, src_k in (
            ("roll_deg", "roll_deg"),
            ("pitch_deg", "pitch_deg"),
            ("yaw_deg", "yaw_deg"),
            ("tilt_deg", "tilt_deg"),
        ):
            vals_o = np.asarray(ori.get(src_k) or [], dtype=np.float64)
            if vals_o.size == t_o.size and t_o.size >= 1:
                cols[col_k] = np.round(np.interp(rel_centers, t_o, vals_o), 2)

    enf = extracted.get("enf") or {}
    if enf.get("available") and enf.get("t"):
        t_e = np.asarray(enf["t"], dtype=np.float64)
        for col_k, src_k, nd in (
            ("enf_hz", "enf_hz", 5),
            ("enf_dev_mhz", "deviation_mhz", 2),
            ("enf_snr_db", "snr_db", 2),
        ):
            vals_e = np.asarray(enf.get(src_k) or [], dtype=np.float64)
            if vals_e.size == t_e.size and t_e.size >= 1:
                cols[col_k] = np.round(np.interp(rel_centers, t_e, vals_e), nd)

    return pd.DataFrame(cols)


def build_redpandas_master_and_merged_sensors(
    items: Sequence[AudioPacketMetadata],
    grid_hz: float = 1.0,
    include_yamnet: bool = True,
    max_timeseries_files: int = 200,
) -> Dict[str, Any]:
    """
    Build BOTH:
      1. ``master_df``: RedPandas-schema Master DataFrame summarizing every selected RedVox
         file (device, location, acoustic metrics, YAMNet 521 top class, transcript/speaker info,
         holistic multi-sensor statistics, and correlated filenames).
      2. ``merged_sensors_df``: Unified chronological merged multi-sensor time-series DataFrame
         joining all sensor channels across the entire selected date range.
      3. ``individual_sensors``: Per-file structured sensor records (preserving individual access).
      4. ``yamnet_events``: Flattened DataFrame of YAMNet 521 sound events across all files.
    """
    from .models import ProcessedPacket

    ordered = sorted(items, key=lambda m: (m.epoch_s, m.station_id))
    master_rows: List[Dict[str, Any]] = []
    ts_frames: List[pd.DataFrame] = []
    individual_sensors: List[Dict[str, Any]] = []
    yamnet_rows: List[Dict[str, Any]] = []

    # Pre-fetch any already-processed DB records for transcript/speaker/file correlation enrichment
    db_by_stem: Dict[str, Any] = {}
    db_by_station_ts: Dict[Tuple[str, int], Any] = {}
    try:
        for p in ProcessedPacket.objects.select_related("transcript").all():
            db_by_stem[p.canonical_stem] = p
            db_by_station_ts[(p.station_id, int(p.packet_start_epoch_us))] = p
    except Exception:  # noqa: BLE001
        pass

    for idx, meta in enumerate(ordered):
        if not meta.file_path.exists():
            continue
        try:
            ext = extract_holistic_packet_data(meta.file_path)
        except Exception as e:  # noqa: BLE001
            logger.warning("Skipping unreadable packet %s: %s", meta.filename, e)
            continue

        start_us = int(ext["packet_start_epoch_us"])
        start_dt = datetime.fromtimestamp(start_us / 1e6, tz=timezone.utc)
        end_dt = start_dt + timedelta(seconds=max(0.0, float(ext["duration_s"])))
        device_str = " ".join(p for p in (ext["device_make"], ext["device_model"]) if p and p.lower() != "n/a") or "RedVox Device"

        # Lookup sensor stats by sensor_type
        smap = {rec["sensor_type"]: rec for rec in ext["sensor_records"]}

        def _stat(stype: str, key: str, nested: Optional[str] = None) -> Optional[float]:
            rec = smap.get(stype)
            if not rec:
                return None
            st = rec.get("stats") or {}
            if nested:
                st = st.get(nested) or {}
            v = st.get(key)
            return round(float(v), 4) if v is not None else None

        # YAMNet 521 classification for waveform & master table
        ym_top_label = ""
        ym_top_idx = -1
        ym_top_score = 0.0
        ym_cat = ""
        if include_yamnet and ext["audio_samples"].size > 0 and ext["sample_rate_hz"] > 0:
            ym_res = classify_waveform_yamnet(
                ext["audio_samples"],
                ext["sample_rate_hz"],
                packet_obj=ext["packet_obj"],
                api_version=ext["api_version"],
                packet_start_epoch_us=start_us,
                num_waveform_points=80,
            )
            if ym_res["top_classes"]:
                top0 = ym_res["top_classes"][0]
                ym_top_label = top0["label"]
                ym_top_idx = top0["class_index"]
                ym_top_score = top0["max_confidence"]
                ym_cat = top0["category"]
            for band in ym_res["bands"]:
                yamnet_rows.append({
                    "file_id": meta.file_id,
                    "station_id": ext["station_id"],
                    "canonical_stem": ext["canonical_stem"],
                    "packet_start_utc": start_dt.isoformat(),
                    "start_s": band["start_s"],
                    "end_s": band["end_s"],
                    "class_index": band["class_index"],
                    "yamnet_class": band["label"],
                    "category": band["category"],
                    "confidence": band["confidence"],
                    "source": band["source"],
                })

        # Enrich with DB ProcessedPacket / AudioTranscript if available
        db_pkt = db_by_stem.get(ext["canonical_stem"]) or db_by_station_ts.get((ext["station_id"], start_us))
        tr_obj = getattr(db_pkt, "transcript", None) if db_pkt else None

        sensor_events_flat = []
        for stype, ev_dict in (ext.get("sensor_events") or {}).items():
            for ev_lbl, sc in (ev_dict or {}).items():
                if float(sc) >= 0.35:
                    sensor_events_flat.append(f"{stype}:{ev_lbl}({sc:.2f})")

        ori_sum = (ext.get("device_orientation") or {}).get("summary") or {}
        enf_sum = (ext.get("enf") or {}).get("summary") or {}

        master_rows.append({
            "file_id": meta.file_id,
            "canonical_stem": ext["canonical_stem"],
            "station_id": ext["station_id"],
            "station_uuid": ext["station_uuid"],
            "device": device_str,
            "api_version": ext["api_version"],
            "source": meta.source,
            "packet_start_utc": start_dt.isoformat(),
            "packet_end_utc": end_dt.isoformat(),
            "year": start_dt.year,
            "month": start_dt.month,
            "day": start_dt.day,
            "duration_s": round(float(ext["duration_s"]), 3),
            "latitude": ext["latitude"],
            "longitude": ext["longitude"],
            "altitude_m": ext["altitude_m"],
            "audio_sample_rate_hz": ext["sample_rate_hz"],
            "audio_rms_db": ext["audio_metrics"]["rms_db"],
            "audio_peak": ext["audio_metrics"]["peak"],
            "dominant_freq_hz": ext["audio_metrics"]["dominant_freq_hz"],
            "enf_nominal_hz": enf_sum.get("nominal_hz"),
            "enf_detected": bool(enf_sum.get("detected", False)),
            "enf_mean_hz": enf_sum.get("mean_hz"),
            "enf_std_mhz": enf_sum.get("std_mhz"),
            "enf_snr_db": enf_sum.get("mean_snr_db"),
            "enf_discontinuities": int(enf_sum.get("discontinuity_count") or 0),
            "enf_quality": enf_sum.get("quality_grade", "Unavailable"),
            "device_placement": ori_sum.get("dominant_placement", "Unavailable"),
            "motion_state": ori_sum.get("motion_state", "Unknown"),
            "roll_deg_mean": ori_sum.get("roll_deg_mean"),
            "pitch_deg_mean": ori_sum.get("pitch_deg_mean"),
            "yaw_deg_mean": ori_sum.get("yaw_deg_mean"),
            "tilt_deg_mean": ori_sum.get("tilt_deg_mean"),
            "compass_heading": ori_sum.get("compass_heading", "N/A"),
            "handling_events": int(ori_sum.get("handling_event_count") or 0),
            "yamnet_top_class": ym_top_label,
            "yamnet_top_index": ym_top_idx,
            "yamnet_top_score": ym_top_score,
            "yamnet_category": ym_cat,
            "sensor_count": len(ext["sensor_records"]),
            "sensor_types": ",".join(sorted(smap.keys())),
            "sensor_events": "; ".join(sensor_events_flat[:8]),
            "pressure_mean_kpa": _stat("pressure", "mean"),
            "pressure_std_kpa": _stat("pressure", "std"),
            "pressure_delta_rms_pa": _stat("pressure", "delta_p_rms_pa"),
            "pressure_db_spl_rms": _stat("pressure", "db_spl_rms"),
            "pressure_db_spl_peak": _stat("pressure", "db_spl_peak"),
            "pressure_static_equiv_db": _stat("pressure", "static_baro_equiv_db_re_20upa"),
            "accel_mag_mean": _stat("accelerometer", "mean", "magnitude"),
            "accel_mag_max": _stat("accelerometer", "max", "magnitude"),
            "gyro_mag_mean": _stat("gyroscope", "mean", "magnitude"),
            "mag_mag_mean": _stat("magnetometer", "mean", "magnitude"),
            "light_mean_lux": _stat("light", "mean"),
            "ambient_temp_c": _stat("ambient_temperature", "mean"),
            "rel_humidity_pct": _stat("relative_humidity", "mean"),
            "speaker_count": tr_obj.speaker_count if tr_obj else 0,
            "transcript_word_count": tr_obj.word_count if tr_obj else 0,
            "transcript_excerpt": (tr_obj.full_text[:180].replace("\n", " ") if tr_obj else ""),
            "rdvxm_filename": Path(db_pkt.rdvxm_relpath).name if (db_pkt and db_pkt.rdvxm_relpath) else meta.filename,
            "wav_filename": Path(db_pkt.wav_relpath).name if (db_pkt and db_pkt.wav_relpath) else f"{Path(meta.filename).stem}.wav",
            "transcript_filename": Path(db_pkt.transcript_txt_relpath).name if (db_pkt and db_pkt.transcript_txt_relpath) else "",
        })

        individual_sensors.append({
            "file_id": meta.file_id,
            "canonical_stem": ext["canonical_stem"],
            "filename": meta.filename,
            "station_id": ext["station_id"],
            "device": device_str,
            "packet_start_utc": start_dt.isoformat(),
            "duration_s": round(float(ext["duration_s"]), 3),
            "location": {
                "latitude": ext["latitude"],
                "longitude": ext["longitude"],
                "altitude_m": ext["altitude_m"],
            },
            "hardware_metadata": ext["hardware_metadata"],
            "sensors": ext["sensor_records"],
            "sensor_events": ext["sensor_events"],
            "device_orientation_summary": ori_sum,
            "enf_summary": enf_sum,
        })

        if idx < max_timeseries_files:
            ts_frames.append(_extract_packet_sensor_timeseries(meta.file_path, ext, grid_hz=grid_hz))

    master_df = pd.DataFrame(master_rows)
    if ts_frames:
        merged_sensors_df = pd.concat(ts_frames, ignore_index=True)
        merged_sensors_df.sort_values(by=["epoch_s", "station_id"], inplace=True, kind="mergesort")
        merged_sensors_df.reset_index(drop=True, inplace=True)
    else:
        merged_sensors_df = pd.DataFrame(columns=["timestamp_utc", "epoch_s", "station_id", "device", "source_file", *NUMERIC_SENSOR_COLUMNS])

    yamnet_df = pd.DataFrame(yamnet_rows)

    return {
        "redpandas_available": redpandas_available(),
        "master_df": master_df,
        "merged_sensors_df": merged_sensors_df,
        "yamnet_df": yamnet_df,
        "individual_sensors": individual_sensors,
    }


# ---------------------------------------------------------------------------------------------
# 2. Sensor & Cross-Sensor Correlation Heatmapping (Pearson & Spearman)
# ---------------------------------------------------------------------------------------------


def compute_sensor_correlation_heatmap(
    merged_sensors_df: pd.DataFrame,
    master_df: Optional[pd.DataFrame] = None,
    method: str = "pearson",
    mode: str = "sensor",
    station_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Compute real Pearson or Spearman sensor and cross-sensor correlation matrices + p-values
    and render a dark-theme high-DPI heatmap PNG.

    - ``mode='sensor'``: correlates all numeric sensor channels across the merged time series
      (Audio RMS, Peak, Dominant Freq, Pressure, Accel X/Y/Z/Mag, Gyro, Mag, Light, Altitude, etc.).
    - ``mode='cross_station'``: pivots time-aligned sensor readings across multiple RedVox
      stations (e.g. ``St-20260001:audio_rms_db`` vs ``St-20260002:audio_rms_db`` & barometer/accel)
      to expose cross-device acoustic & environmental coupling!
    """
    method = "spearman" if str(method).lower() == "spearman" else "pearson"
    df = merged_sensors_df.copy() if merged_sensors_df is not None else pd.DataFrame()
    if station_ids and "station_id" in df.columns:
        df = df[df["station_id"].isin([str(s) for s in station_ids])]

    corr_source_df = pd.DataFrame()
    if mode == "cross_station" and not df.empty and "station_id" in df.columns and df["station_id"].nunique() >= 2:
        # Round epoch_s to 1s buckets and pivot top sensors per station
        df["_tbin"] = np.round(df["epoch_s"].astype(float)).astype(int)
        candidate_cols = [c for c in ("audio_rms_db", "audio_peak", "dominant_freq_hz", "pressure_kpa", "accel_mag", "gyro_mag", "light_lux") if c in df.columns]
        pivoted_parts = []
        for col in candidate_cols:
            if df[col].notna().sum() >= 3:
                piv = df.pivot_table(index="_tbin", columns="station_id", values=col, aggfunc="mean")
                piv.columns = [f"St{sid}:{col}" for sid in piv.columns]
                pivoted_parts.append(piv)
        if pivoted_parts:
            corr_source_df = pd.concat(pivoted_parts, axis=1)

    if corr_source_df.empty:
        avail_cols = [
            c for c in NUMERIC_SENSOR_COLUMNS
            if c in df.columns and df[c].notna().sum() >= 3 and float(df[c].std(skipna=True) or 0.0) > 1e-12
        ]
        if len(avail_cols) >= 2:
            corr_source_df = df[avail_cols]
        elif master_df is not None and not master_df.empty:
            fallback_cols = [
                c for c in (
                    "duration_s", "audio_rms_db", "audio_peak", "dominant_freq_hz",
                    "yamnet_top_score", "pressure_mean_kpa", "accel_mag_mean",
                    "gyro_mag_mean", "mag_mag_mean", "light_mean_lux", "altitude_m",
                )
                if c in master_df.columns and master_df[c].notna().sum() >= 3 and float(master_df[c].std(skipna=True) or 0.0) > 1e-12
            ]
            if len(fallback_cols) >= 2:
                corr_source_df = master_df[fallback_cols]

    # Filter out zero-variance columns
    valid_cols = [
        c for c in corr_source_df.columns
        if corr_source_df[c].notna().sum() >= 3 and float(corr_source_df[c].std(skipna=True) or 0.0) > 1e-12
    ]
    if len(valid_cols) < 2:
        return {
            "available": False,
            "method": method,
            "mode": mode,
            "channels": valid_cols,
            "matrix": [],
            "p_values": [],
            "strong_pairs": [],
            "heatmap_png_b64": "",
            "note": "Need at least 2 varying numeric sensor channels with >= 3 samples for correlation analysis.",
        }

    # Cap display width to top 16 most populated channels for clean readability
    valid_cols = sorted(valid_cols, key=lambda c: -int(corr_source_df[c].notna().sum()))[:16]
    sub = corr_source_df[valid_cols]
    n = len(valid_cols)
    mat = np.eye(n, dtype=np.float64)
    pmat = np.zeros((n, n), dtype=np.float64)
    pairs: List[Dict[str, Any]] = []

    for i in range(n):
        for j in range(i + 1, n):
            pair_df = sub[[valid_cols[i], valid_cols[j]]].dropna()
            if len(pair_df) < 3:
                mat[i, j] = mat[j, i] = np.nan
                pmat[i, j] = pmat[j, i] = np.nan
                continue
            a = pair_df.iloc[:, 0].to_numpy(dtype=np.float64)
            b = pair_df.iloc[:, 1].to_numpy(dtype=np.float64)
            if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                mat[i, j] = mat[j, i] = 0.0
                pmat[i, j] = pmat[j, i] = 1.0
                continue
            try:
                r_val, p_val = pearsonr(a, b) if method == "pearson" else spearmanr(a, b)
            except Exception:  # noqa: BLE001
                r_val, p_val = np.nan, np.nan
            if np.isfinite(r_val):
                mat[i, j] = mat[j, i] = float(r_val)
                pmat[i, j] = pmat[j, i] = float(p_val) if np.isfinite(p_val) else 1.0
                pairs.append({
                    "channel_a": valid_cols[i],
                    "channel_b": valid_cols[j],
                    "r": round(float(r_val), 4),
                    "p_value": round(float(p_val), 6) if np.isfinite(p_val) else None,
                    "samples": int(len(pair_df)),
                    "direction": "positive" if r_val >= 0 else "negative",
                    "strength": "strong" if abs(r_val) >= 0.7 else ("moderate" if abs(r_val) >= 0.4 else "weak"),
                })

    pairs.sort(key=lambda x: -abs(x["r"]))

    # Render crisp dark-theme heatmap PNG
    fig_w = max(7.5, min(14.0, 1.0 * n + 2.5))
    fig_h = max(6.0, min(11.5, 0.8 * n + 2.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")
    plot_mat = np.nan_to_num(mat, nan=0.0)
    im = ax.imshow(plot_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(valid_cols, rotation=42, ha="right", color="#e2e8f0", fontsize=8.5)
    ax.set_yticklabels(valid_cols, color="#e2e8f0", fontsize=8.5)
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            txt = "—" if np.isnan(val) else f"{val:.2f}"
            txt_color = "#ffffff" if (not np.isnan(val) and abs(val) > 0.45) else "#0f172a"
            ax.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{method.title()} Correlation (r)", color="#e2e8f0", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#e2e8f0")
    title_label = "Cross-Station & Multi-Sensor" if mode == "cross_station" else "Holistic Sensor & Cross-Sensor"
    ax.set_title(f"{title_label} Correlation Heatmap ({method.title()})", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor="#0f172a")
    plt.close(fig)
    png_bytes = buf.getvalue()

    return {
        "available": True,
        "method": method,
        "mode": mode,
        "sample_rows": int(len(sub)),
        "channels": valid_cols,
        "matrix": [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in mat],
        "p_values": [[None if np.isnan(v) else round(float(v), 6) for v in row] for row in pmat],
        "strong_pairs": pairs[:20],
        "heatmap_png_b64": base64.b64encode(png_bytes).decode("ascii"),
        "heatmap_png_bytes": png_bytes,
    }


# ---------------------------------------------------------------------------------------------
# 3. Multi-Format Scientific Exporters (CSV, Excel .xlsx, Parquet, JSON)
# ---------------------------------------------------------------------------------------------


def _col_letter(col_idx: int) -> str:
    """Convert 1-based column index to Excel column letters (1 -> A, 27 -> AA)."""
    out = []
    n = col_idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out))


def _write_minimal_xlsx_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """
    Zero-dependency, standards-compliant multi-sheet OpenXML `.xlsx` writer fallback
    used when `openpyxl` is not installed (ensuring Excel export works everywhere!).
    """
    sheet_items = list(sheets.items()) or [("Sheet1", pd.DataFrame())]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        content_types = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
            '<Default Extension="xml" ContentType="application/xml"/>',
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        ]
        wb_sheets = []
        wb_rels = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
            '<Relationship Id="rIdStyle" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        ]

        for s_idx, (raw_name, df) in enumerate(sheet_items, start=1):
            clean_name = "".join(c for c in str(raw_name) if c not in '[]:*?/\\')[:31] or f"Sheet{s_idx}"
            content_types.append(
                f'<Override PartName="/xl/worksheets/sheet{s_idx}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
            wb_sheets.append(f'<sheet name="{xml_escape(clean_name)}" sheetId="{s_idx}" r:id="rId{s_idx}"/>')
            wb_rels.append(
                f'<Relationship Id="rId{s_idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{s_idx}.xml"/>'
            )

            rows_xml = []
            cols = list(df.columns) if not df.empty or len(df.columns) else ["Info"]
            # Header row (style s="1" bold)
            hdr_cells = []
            for ci, col_name in enumerate(cols, start=1):
                ref = f"{_col_letter(ci)}1"
                hdr_cells.append(f'<c r="{ref}" t="inlineStr" s="1"><is><t>{xml_escape(str(col_name))}</t></is></c>')
            rows_xml.append(f'<row r="1">{"".join(hdr_cells)}</row>')

            # Data rows (cap per sheet to 50,000 rows for responsive web export)
            for ri, (_, row) in enumerate(df.head(50000).iterrows(), start=2):
                cells = []
                for ci, col_name in enumerate(cols, start=1):
                    val = row[col_name]
                    ref = f"{_col_letter(ci)}{ri}"
                    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                        continue
                    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
                        cells.append(f'<c r="{ref}"><v>{val}</v></c>')
                    else:
                        s_val = str(val).replace("\x00", "")
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(s_val[:32000])}</t></is></c>')
                rows_xml.append(f'<row r="{ri}">{"".join(cells)}</row>')

            ws_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{"".join(rows_xml)}</sheetData>'
                '</worksheet>'
            )
            zf.writestr(f"xl/worksheets/sheet{s_idx}.xml", ws_xml.encode("utf-8"))

        content_types.append("</Types>")
        wb_rels.append("</Relationships>")
        wb_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(wb_sheets)}</sheets>'
            '</workbook>'
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>'
        )
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
            '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>'
            '<fills count="3"><fill><patternFill patternType="none"/></fill>'
            '<fill><patternFill patternType="gray125"/></fill>'
            '<fill><patternFill patternType="solid"><fgColor rgb="FF1A2744"/></patternFill></fill></fills>'
            '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
            '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>'
            '</styleSheet>'
        )
        zf.writestr("[Content_Types].xml", "".join(content_types).encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
        zf.writestr("xl/workbook.xml", wb_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(wb_rels).encode("utf-8"))
        zf.writestr("xl/styles.xml", styles_xml.encode("utf-8"))

    return buf.getvalue()


def export_dataframe_bytes(
    primary_df: pd.DataFrame,
    fmt: str,
    extra_sheets: Optional[Dict[str, pd.DataFrame]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[bytes, str, str]:
    """
    Export a RedPandas Master Table or Merged Sensor DataFrame in any of the 4 requested
    scientific formats: ``csv``, ``xlsx`` (multi-sheet Excel), ``parquet`` (native RedPandas),
    or ``json``. Returns ``(payload_bytes, content_type, extension)``.
    """
    fmt = str(fmt or "csv").strip().lower()

    if fmt == "csv":
        return primary_df.to_csv(index=False).encode("utf-8"), "text/csv; charset=utf-8", "csv"

    if fmt == "parquet":
        # Prefer official redpandas.redpd_df.export_df_to_parquet when available!
        try:
            from redpandas.redpd_df import export_df_to_parquet

            with tempfile.TemporaryDirectory(prefix="rv_rpd_pq_") as tmpd:
                pq_path = export_df_to_parquet(primary_df, output_dir_pqt=tmpd, output_filename_pqt="redpandas_export")
                data = Path(pq_path).read_bytes()
                return data, "application/octet-stream", "parquet"
        except Exception:  # noqa: BLE001
            buf = io.BytesIO()
            primary_df.to_parquet(buf, index=False, engine="pyarrow")
            return buf.getvalue(), "application/octet-stream", "parquet"

    if fmt == "json":
        clean_records = json.loads(primary_df.to_json(orient="records", date_format="iso"))
        payload: Dict[str, Any] = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "redpandas_schema": True,
            "redpandas_installed": redpandas_available(),
            "row_count": int(len(primary_df)),
            "columns": list(primary_df.columns),
            "metadata": metadata or {},
            "records": clean_records,
        }
        if extra_sheets:
            payload["extra_tables"] = {
                name: json.loads(df.head(5000).to_json(orient="records", date_format="iso"))
                for name, df in extra_sheets.items()
            }
        return json.dumps(payload, indent=2).encode("utf-8"), "application/json; charset=utf-8", "json"

    if fmt in ("xlsx", "excel"):
        sheets: Dict[str, pd.DataFrame] = {"Master_RedPandas": primary_df}
        for name, df in (extra_sheets or {}).items():
            if df is not None:
                sheets[name] = df
        try:
            import openpyxl  # noqa: F401

            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                for sname, sdf in sheets.items():
                    clean_name = "".join(c for c in str(sname) if c not in '[]:*?/\\')[:31] or "Sheet"
                    sdf.head(50000).to_excel(writer, sheet_name=clean_name, index=False)
            return (
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "xlsx",
            )
        except ImportError:
            return (
                _write_minimal_xlsx_bytes(sheets),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "xlsx",
            )

    raise ValueError(f"Unsupported export format '{fmt}'. Use csv, xlsx, parquet, or json.")
