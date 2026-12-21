"""
Holistic RedVox Sensor Data Extraction, Aligned File Correlation & Sound-Event
Annotation Suite for the Passive Backend Ingestion Service.

Covers:
- Deterministic aligned file naming (``canonical_stem``) correlating raw ``.rdvxm``/``.rdvxz``,
  converted ``.wav``, holistic ``.sensors.json``, and ``.transcript.json``/``.transcript.txt``
  to the exact same file, device, timestamp, and RedVox Station ID.
- Complete extraction of ALL RedVox API 1000/M and API 900 sensor channels, hardware & timing
  metadata, and 93-class ``SensorEventClassifier`` event detection.
- Sound-event labeling leveraging existing RedVox sound event annotation functionality:
  1. Native RedVox API 1000 ML Inference EventStreams (``redvox.api1000.wrapped_redvox_packet.ml``)
  2. Native RedVox non-ML EventStream annotations (``packet.get_event_streams()``)
  3. RedVox GUI ``YAMNetClassifier`` (when TensorFlow/TF-Hub is installed)
  4. Windowed Acoustic DSP Sound-Event Annotator + ``SensorEventClassifier`` (always available)
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io.wavfile as wavfile

from .audio_engine import (
    API900_FULL_SCALE,
    MIN_BROWSER_AUDIO_SAMPLE_RATE,
    TARGET_RESAMPLE_RATE,
    resample_audio,
    to_pcm16,
)
from .ml_integration import SensorEventClassifier

logger = logging.getLogger(__name__)


def slugify_token(value: str, fallback: str = "unknown", max_len: int = 40) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", (value or "").strip()).strip("-")
    if not cleaned or cleaned.lower() in ("n-a", "none", "unknown"):
        return fallback
    return cleaned[:max_len].strip("-") or fallback


def build_canonical_stem(
    station_id: str,
    packet_start_epoch_us: int,
    device_make: str = "",
    device_model: str = "",
) -> str:
    """
    Build a deterministic, chronologically sortable filename stem shared across every
    retained artifact (.rdvxm/.rdvxz, .wav, .sensors.json, .transcript.json, .transcript.txt).
    """
    epoch_s = packet_start_epoch_us / 1e6
    if epoch_s <= 0 or epoch_s > 4102444800:
        epoch_s = datetime.now(timezone.utc).timestamp()
    dt = datetime.fromtimestamp(epoch_s, tz=timezone.utc)
    ms = int(round((epoch_s - math.floor(epoch_s)) * 1000)) % 1000
    st_slug = slugify_token(str(station_id), fallback="station", max_len=24)
    dev_str = " ".join(p for p in (device_make, device_model) if p and p.lower() != "n/a")
    dev_slug = slugify_token(dev_str, fallback="redvox", max_len=32)
    return f"{dt.strftime('%Y-%m-%d_%H%M%S')}_{ms:03d}__st-{st_slug}__dev-{dev_slug}__ts-{int(packet_start_epoch_us)}"


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_array(values) -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=np.float64)
        return arr[np.isfinite(arr)]
    except Exception:  # noqa: BLE001
        return np.array([], dtype=np.float64)


def _scalar_stats(values) -> Dict[str, Any]:
    arr = _safe_array(values)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "rms": round(float(np.sqrt(np.mean(arr ** 2))), 6),
    }


def _xyz_stats(x, y, z) -> Dict[str, Any]:
    xa, ya, za = _safe_array(x), _safe_array(y), _safe_array(z)
    n = min(xa.size, ya.size, za.size)
    if n == 0:
        return {"count": 0}
    mag = np.sqrt(xa[:n] ** 2 + ya[:n] ** 2 + za[:n] ** 2)
    return {
        "count": int(n),
        "x": _scalar_stats(xa[:n]),
        "y": _scalar_stats(ya[:n]),
        "z": _scalar_stats(za[:n]),
        "magnitude": _scalar_stats(mag),
    }


def _estimate_rate_from_timestamps(timestamps) -> Tuple[float, Optional[int], Optional[int]]:
    ts = _safe_array(timestamps)
    if ts.size == 0:
        return 0.0, None, None
    t0, t1 = int(round(float(ts[0]))), int(round(float(ts[-1])))
    if ts.size < 2:
        return 0.0, t0, t1
    dur_s = (float(ts[-1]) - float(ts[0])) / 1e6
    rate = (ts.size - 1) / dur_s if dur_s > 0 else 0.0
    return round(float(rate), 3), t0, t1


def _audio_metrics(samples: np.ndarray, sample_rate_hz: float) -> Dict[str, Any]:
    if samples.size == 0 or sample_rate_hz <= 0:
        return {"rms_db": -120.0, "peak": 0.0, "dominant_freq_hz": 0.0}
    f64 = samples.astype(np.float64)
    rms = float(np.sqrt(np.mean(f64 ** 2)))
    rms_db = round(20.0 * math.log10(max(rms, 1e-7)), 2)
    peak = round(float(np.max(np.abs(f64))), 6)
    seg = f64[: min(f64.size, int(sample_rate_hz * 10))]
    seg = seg - np.mean(seg)
    dom_hz = 0.0
    if seg.size >= 32 and not np.allclose(seg, 0.0):
        spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(sample_rate_hz))
        if spec.size > 1:
            dom_hz = round(float(freqs[int(np.argmax(spec[1:])) + 1]), 2)
    return {"rms_db": rms_db, "peak": peak, "dominant_freq_hz": dom_hz}


def convert_samples_to_wav_bytes(samples: np.ndarray, native_rate_hz: float) -> Tuple[bytes, int]:
    """
    Convert normalized float32 audio samples to 16-bit PCM WAV bytes.
    Resamples low-rate infrasound (< 8000 Hz) to 16000 Hz for browser & ASR compatibility
    while preserving higher native rates verbatim.
    """
    if samples.size == 0 or native_rate_hz <= 0:
        buf = io.BytesIO()
        wavfile.write(buf, TARGET_RESAMPLE_RATE, np.zeros(0, dtype="<i2"))
        return buf.getvalue(), TARGET_RESAMPLE_RATE

    out_samples = samples.astype(np.float32, copy=False)
    out_rate = int(round(native_rate_hz))
    if native_rate_hz < MIN_BROWSER_AUDIO_SAMPLE_RATE and out_samples.size > 1:
        out_samples = resample_audio(out_samples, native_rate_hz, TARGET_RESAMPLE_RATE)
        out_rate = TARGET_RESAMPLE_RATE

    # Soft peak scaling only if clipping would occur; preserve real dynamic range otherwise
    peak = float(np.max(np.abs(out_samples))) if out_samples.size else 0.0
    if peak > 1.0:
        out_samples = out_samples * (0.98 / peak)

    buf = io.BytesIO()
    wavfile.write(buf, out_rate, to_pcm16(out_samples))
    return buf.getvalue(), out_rate


# ---------------------------------------------------------------------------------------------
# Holistic Sensor Data Extraction (API 1000/M & API 900)
# ---------------------------------------------------------------------------------------------


def _extract_api1000(file_path: Path) -> Dict[str, Any]:
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

    p = WrappedRedvoxPacketM.from_compressed_path(str(file_path))
    si = p.get_station_information()
    ti = p.get_timing_information()
    s = p.get_sensors()

    station_id = si.get_id() or "Unknown"
    station_uuid = si.get_uuid() or ""
    make = si.get_make() or ""
    model = si.get_model() or ""
    os_name = str(si.get_os().name if hasattr(si.get_os(), "name") else si.get_os())
    app_ver = si.get_app_version() or ""

    packet_start_us = int(round(float(ti.get_packet_start_mach_timestamp() or 0.0)))
    packet_end_us = int(round(float(ti.get_packet_end_mach_timestamp() or 0.0)))

    synch_ex = ti.get_synch_exchange_array() if hasattr(ti, "get_synch_exchange_array") else []
    synch_count = (
        len(synch_ex)
        if isinstance(synch_ex, (list, tuple))
        else (int(synch_ex.get_count()) if hasattr(synch_ex, "get_count") else 0)
    )

    hardware_meta: Dict[str, Any] = {
        "api": float(p.get_api()),
        "sub_api": float(p.get_sub_api()),
        "station_id": station_id,
        "station_uuid": station_uuid,
        "make": make,
        "model": model,
        "os": os_name,
        "os_version": si.get_os_version() or "",
        "app_version": app_ver,
        "is_private": bool(si.get_is_private()),
        "packet_start_os_us": float(ti.get_packet_start_os_timestamp() or 0.0),
        "packet_start_mach_us": float(packet_start_us),
        "packet_end_mach_us": float(packet_end_us),
        "synch_exchange_count": synch_count,
        "best_offset_us": float(ti.get_best_offset() or 0.0),
        "best_latency_us": float(ti.get_best_latency() or 0.0),
    }

    sensor_records: List[Dict[str, Any]] = []
    ml_sensor_data: Dict[str, Any] = {}
    ml_sample_rates: Dict[str, float] = {}

    audio_samples = np.array([], dtype=np.float32)
    sample_rate_hz = 0.0
    duration_s = 0.0
    audio_desc = ""
    has_audio = False

    if s.has_audio():
        a = s.get_audio()
        has_audio = True
        audio_samples = np.nan_to_num(
            np.asarray(a.get_samples().get_values(), dtype=np.float32), copy=False
        )
        sample_rate_hz = float(a.get_sample_rate() or 0.0)
        first_audio_us = int(round(float(a.get_first_sample_timestamp() or 0.0)))
        if first_audio_us > 0:
            packet_start_us = first_audio_us
        duration_s = audio_samples.size / sample_rate_hz if sample_rate_hz > 0 else 0.0
        audio_desc = a.get_sensor_description() or "API 1000 Audio"
        last_audio_us = int(round(packet_start_us + duration_s * 1e6))
        sensor_records.append({
            "sensor_type": "audio",
            "sensor_description": audio_desc,
            "unit": "normalized_counts",
            "sample_rate_hz": sample_rate_hz,
            "sample_count": int(audio_samples.size),
            "first_timestamp_us": packet_start_us,
            "last_timestamp_us": last_audio_us,
            "stats": {**_scalar_stats(audio_samples), **_audio_metrics(audio_samples, sample_rate_hz)},
            "events": {},
        })
        ml_sensor_data["audio"] = {"samples": audio_samples, "sample_rate": sample_rate_hz}

    # Single-channel sensors
    single_specs = [
        ("pressure", "has_pressure", "get_pressure", "kPa"),
        ("light", "has_light", "get_light", "lux"),
        ("ambient_temperature", "has_ambient_temperature", "get_ambient_temperature", "degC"),
        ("relative_humidity", "has_relative_humidity", "get_relative_humidity", "%"),
        ("proximity", "has_proximity", "get_proximity", "cm"),
    ]
    for s_type, has_m, get_m, unit in single_specs:
        if hasattr(s, has_m) and getattr(s, has_m)():
            obj = getattr(s, get_m)()
            vals = obj.get_samples().get_values()
            ts = obj.get_timestamps().get_timestamps()
            rate, t0, t1 = _estimate_rate_from_timestamps(ts)
            st_dict = _scalar_stats(vals)
            if s_type == "pressure" and st_dict:
                from .spl_metrology_engine import summarize_pressure_stats_to_spl
                st_dict.update(summarize_pressure_stats_to_spl(
                    st_dict.get("mean"), st_dict.get("std"), st_dict.get("min"), st_dict.get("max")
                ))
            sensor_records.append({
                "sensor_type": s_type,
                "sensor_description": obj.get_sensor_description() or s_type,
                "unit": unit,
                "sample_rate_hz": rate,
                "sample_count": int(len(vals)),
                "first_timestamp_us": t0,
                "last_timestamp_us": t1,
                "stats": st_dict,
                "events": {},
            })
            if s_type in ("pressure", "light"):
                ml_sensor_data[s_type] = {"samples": np.asarray(vals, dtype=np.float64), "timestamps": ts}
                ml_sample_rates[s_type] = rate or 10.0

    # XYZ 3-axis sensors
    xyz_specs = [
        ("accelerometer", "has_accelerometer", "get_accelerometer", "m/s^2"),
        ("gyroscope", "has_gyroscope", "get_gyroscope", "rad/s"),
        ("magnetometer", "has_magnetometer", "get_magnetometer", "uT"),
        ("gravity", "has_gravity", "get_gravity", "m/s^2"),
        ("linear_acceleration", "has_linear_acceleration", "get_linear_acceleration", "m/s^2"),
        ("orientation", "has_orientation", "get_orientation", "rad"),
        ("rotation_vector", "has_rotation_vector", "get_rotation_vector", "unitless"),
        ("velocity", "has_velocity", "get_velocity", "m/s"),
    ]
    for s_type, has_m, get_m, unit in xyz_specs:
        if hasattr(s, has_m) and getattr(s, has_m)():
            obj = getattr(s, get_m)()
            xs = obj.get_x_samples().get_values()
            ys = obj.get_y_samples().get_values()
            zs = obj.get_z_samples().get_values()
            ts = obj.get_timestamps().get_timestamps()
            rate, t0, t1 = _estimate_rate_from_timestamps(ts)
            sensor_records.append({
                "sensor_type": s_type,
                "sensor_description": obj.get_sensor_description() or s_type,
                "unit": unit,
                "sample_rate_hz": rate,
                "sample_count": int(min(len(xs), len(ys), len(zs))),
                "first_timestamp_us": t0,
                "last_timestamp_us": t1,
                "stats": _xyz_stats(xs, ys, zs),
                "events": {},
            })
            if s_type in ("accelerometer", "gyroscope", "magnetometer"):
                ml_sensor_data[s_type] = {
                    "x": np.asarray(xs, dtype=np.float64),
                    "y": np.asarray(ys, dtype=np.float64),
                    "z": np.asarray(zs, dtype=np.float64),
                    "timestamps": ts,
                }
                ml_sample_rates[s_type] = rate or 50.0

    # Location sensor
    latitude = longitude = altitude_m = None
    loc_provider = ""
    if s.has_location():
        loc = s.get_location()
        lats = _safe_array(loc.get_latitude_samples().get_values())
        lons = _safe_array(loc.get_longitude_samples().get_values())
        alts = _safe_array(loc.get_altitude_samples().get_values()) if hasattr(loc, "get_altitude_samples") else np.array([])
        spds = _safe_array(loc.get_speed_samples().get_values()) if hasattr(loc, "get_speed_samples") else np.array([])
        ts = loc.get_timestamps().get_timestamps()
        rate, t0, t1 = _estimate_rate_from_timestamps(ts)
        if lats.size and lons.size:
            latitude = round(float(np.mean(lats)), 6)
            longitude = round(float(np.mean(lons)), 6)
        if alts.size:
            altitude_m = round(float(np.mean(alts)), 2)
        loc_provider = loc.get_sensor_description() or "GPS/Location"
        sensor_records.append({
            "sensor_type": "location",
            "sensor_description": loc_provider,
            "unit": "deg/m",
            "sample_rate_hz": rate,
            "sample_count": int(min(lats.size, lons.size)),
            "first_timestamp_us": t0,
            "last_timestamp_us": t1,
            "stats": {
                "latitude": _scalar_stats(lats),
                "longitude": _scalar_stats(lons),
                "altitude_m": _scalar_stats(alts),
                "speed_m_s": _scalar_stats(spds),
            },
            "events": {},
        })
        ml_sensor_data["location"] = {
            "latitude": lats,
            "longitude": lons,
            "altitude": alts,
            "speed": spds,
            "timestamps": ts,
        }
        ml_sample_rates["location"] = rate or 1.0

    if packet_start_us <= 0:
        packet_start_us = int(round(file_path.stat().st_mtime * 1e6))
    if duration_s <= 0 and packet_end_us > packet_start_us:
        duration_s = (packet_end_us - packet_start_us) / 1e6

    return {
        "packet_obj": p,
        "api_version": "API 1000",
        "station_id": station_id,
        "station_uuid": station_uuid,
        "device_make": make,
        "device_model": model,
        "device_os": os_name,
        "app_version": app_ver,
        "packet_start_epoch_us": packet_start_us,
        "duration_s": duration_s,
        "latitude": latitude,
        "longitude": longitude,
        "altitude_m": altitude_m,
        "location_provider": loc_provider,
        "has_audio": has_audio,
        "audio_samples": audio_samples,
        "sample_rate_hz": sample_rate_hz,
        "audio_sensor_description": audio_desc,
        "hardware_metadata": hardware_meta,
        "sensor_records": sensor_records,
        "ml_sensor_data": ml_sensor_data,
        "ml_sample_rates": ml_sample_rates,
    }


def _extract_api900(file_path: Path) -> Dict[str, Any]:
    from redvox.api900 import reader

    p = reader.read_rdvxz_file(str(file_path))
    station_id = p.redvox_id() or "Unknown"
    station_uuid = p.uuid() or ""
    make = p.device_make() or ""
    model = p.device_model() or ""
    os_name = p.device_os() or ""
    app_ver = p.app_version() or ""

    packet_start_us = int(round(float(p.app_file_start_timestamp_epoch_microseconds_utc() or 0.0)))
    hardware_meta: Dict[str, Any] = {
        "api": 900.0,
        "station_id": station_id,
        "station_uuid": station_uuid,
        "make": make,
        "model": model,
        "os": os_name,
        "os_version": p.device_os_version() or "",
        "app_version": app_ver,
        "is_private": bool(p.is_private()),
    }

    sensor_records: List[Dict[str, Any]] = []
    ml_sensor_data: Dict[str, Any] = {}
    ml_sample_rates: Dict[str, float] = {}

    audio_samples = np.array([], dtype=np.float32)
    sample_rate_hz = 0.0
    duration_s = 0.0
    audio_desc = ""
    has_audio = False

    if p.has_microphone_sensor():
        mic = p.microphone_sensor()
        has_audio = True
        raw = np.asarray(mic.payload_values(), dtype=np.float32) / API900_FULL_SCALE
        audio_samples = np.nan_to_num(raw, copy=False)
        sample_rate_hz = float(mic.sample_rate_hz() or 0.0)
        ts0 = int(round(float(mic.first_sample_timestamp_epoch_microseconds_utc() or 0.0)))
        if ts0 > 0:
            packet_start_us = ts0
        duration_s = audio_samples.size / sample_rate_hz if sample_rate_hz > 0 else 0.0
        audio_desc = "API 900 Microphone"
        sensor_records.append({
            "sensor_type": "audio",
            "sensor_description": audio_desc,
            "unit": "normalized_counts",
            "sample_rate_hz": sample_rate_hz,
            "sample_count": int(audio_samples.size),
            "first_timestamp_us": packet_start_us,
            "last_timestamp_us": int(round(packet_start_us + duration_s * 1e6)),
            "stats": {**_scalar_stats(audio_samples), **_audio_metrics(audio_samples, sample_rate_hz)},
            "events": {},
        })
        ml_sensor_data["audio"] = {"samples": audio_samples, "sample_rate": sample_rate_hz}

    if p.has_barometer_sensor():
        b = p.barometer_sensor()
        vals = b.payload_values()
        rate, t0, t1 = _estimate_rate_from_timestamps(b.timestamps_microseconds_utc())
        b_stats = _scalar_stats(vals)
        if b_stats:
            from .spl_metrology_engine import summarize_pressure_stats_to_spl
            b_stats.update(summarize_pressure_stats_to_spl(
                b_stats.get("mean"), b_stats.get("std"), b_stats.get("min"), b_stats.get("max")
            ))
        sensor_records.append({
            "sensor_type": "pressure",
            "sensor_description": "API 900 Barometer",
            "unit": "kPa",
            "sample_rate_hz": rate,
            "sample_count": int(len(vals)),
            "first_timestamp_us": t0,
            "last_timestamp_us": t1,
            "stats": b_stats,
            "events": {},
        })
        ml_sensor_data["pressure"] = {"samples": np.asarray(vals, dtype=np.float64)}
        ml_sample_rates["pressure"] = rate or 10.0

    if p.has_light_sensor():
        lt = p.light_sensor()
        vals = lt.payload_values()
        rate, t0, t1 = _estimate_rate_from_timestamps(lt.timestamps_microseconds_utc())
        sensor_records.append({
            "sensor_type": "light",
            "sensor_description": "API 900 Light",
            "unit": "lux",
            "sample_rate_hz": rate,
            "sample_count": int(len(vals)),
            "first_timestamp_us": t0,
            "last_timestamp_us": t1,
            "stats": _scalar_stats(vals),
            "events": {},
        })
        ml_sensor_data["light"] = {"samples": np.asarray(vals, dtype=np.float64)}
        ml_sample_rates["light"] = rate or 10.0

    for s_type, has_m, get_m, unit in [
        ("accelerometer", "has_accelerometer_sensor", "accelerometer_sensor", "m/s^2"),
        ("gyroscope", "has_gyroscope_sensor", "gyroscope_sensor", "rad/s"),
        ("magnetometer", "has_magnetometer_sensor", "magnetometer_sensor", "uT"),
    ]:
        if getattr(p, has_m)():
            obj = getattr(p, get_m)()
            xs, ys, zs = obj.payload_values_x(), obj.payload_values_y(), obj.payload_values_z()
            rate, t0, t1 = _estimate_rate_from_timestamps(obj.timestamps_microseconds_utc())
            sensor_records.append({
                "sensor_type": s_type,
                "sensor_description": f"API 900 {s_type.title()}",
                "unit": unit,
                "sample_rate_hz": rate,
                "sample_count": int(min(len(xs), len(ys), len(zs))),
                "first_timestamp_us": t0,
                "last_timestamp_us": t1,
                "stats": _xyz_stats(xs, ys, zs),
                "events": {},
            })
            ml_sensor_data[s_type] = {
                "x": np.asarray(xs, dtype=np.float64),
                "y": np.asarray(ys, dtype=np.float64),
                "z": np.asarray(zs, dtype=np.float64),
            }
            ml_sample_rates[s_type] = rate or 50.0

    latitude = longitude = altitude_m = None
    loc_provider = ""
    if p.has_location_sensor():
        loc = p.location_sensor()
        lats = _safe_array(loc.payload_values_latitude())
        lons = _safe_array(loc.payload_values_longitude())
        alts = _safe_array(loc.payload_values_altitude())
        spds = _safe_array(loc.payload_values_speed())
        rate, t0, t1 = _estimate_rate_from_timestamps(loc.timestamps_microseconds_utc())
        if lats.size and lons.size:
            latitude = round(float(np.mean(lats)), 6)
            longitude = round(float(np.mean(lons)), 6)
        if alts.size:
            altitude_m = round(float(np.mean(alts)), 2)
        loc_provider = "API 900 Location"
        sensor_records.append({
            "sensor_type": "location",
            "sensor_description": loc_provider,
            "unit": "deg/m",
            "sample_rate_hz": rate,
            "sample_count": int(min(lats.size, lons.size)),
            "first_timestamp_us": t0,
            "last_timestamp_us": t1,
            "stats": {
                "latitude": _scalar_stats(lats),
                "longitude": _scalar_stats(lons),
                "altitude_m": _scalar_stats(alts),
                "speed_m_s": _scalar_stats(spds),
            },
            "events": {},
        })
        ml_sensor_data["location"] = {"latitude": lats, "longitude": lons, "altitude": alts, "speed": spds}
        ml_sample_rates["location"] = rate or 1.0

    if packet_start_us <= 0:
        packet_start_us = int(round(file_path.stat().st_mtime * 1e6))

    return {
        "packet_obj": p,
        "api_version": "API 900",
        "station_id": station_id,
        "station_uuid": station_uuid,
        "device_make": make,
        "device_model": model,
        "device_os": os_name,
        "app_version": app_ver,
        "packet_start_epoch_us": packet_start_us,
        "duration_s": duration_s,
        "latitude": latitude,
        "longitude": longitude,
        "altitude_m": altitude_m,
        "location_provider": loc_provider,
        "has_audio": has_audio,
        "audio_samples": audio_samples,
        "sample_rate_hz": sample_rate_hz,
        "audio_sensor_description": audio_desc,
        "hardware_metadata": hardware_meta,
        "sensor_records": sensor_records,
        "ml_sensor_data": ml_sensor_data,
        "ml_sample_rates": ml_sample_rates,
    }


def extract_holistic_packet_data(file_path: Path) -> Dict[str, Any]:
    """
    Extract ALL available sensor data, hardware/timing metadata, audio metrics, and
    ``SensorEventClassifier`` event labels from a ``.rdvxm`` or ``.rdvxz`` packet.
    """
    file_path = Path(file_path)
    ext = file_path.suffix.lower()
    if ext == ".rdvxm":
        extracted = _extract_api1000(file_path)
    elif ext == ".rdvxz":
        extracted = _extract_api900(file_path)
    else:
        raise ValueError(f"Unsupported RedVox file format: {ext}")

    # Run existing RedVox 93-class SensorEventClassifier across all non-audio sensors
    sensor_events: Dict[str, Dict[str, float]] = {}
    if extracted["ml_sensor_data"]:
        try:
            clf = SensorEventClassifier()
            sensor_events = clf.classify_all_sensor_events(
                extracted["ml_sensor_data"], extracted["ml_sample_rates"]
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("SensorEventClassifier skipped: %s", e)

    for rec in extracted["sensor_records"]:
        st = rec["sensor_type"]
        if st in sensor_events:
            rec["events"] = {k: round(float(v), 4) for k, v in sensor_events[st].items()}

    extracted["sensor_events"] = sensor_events
    extracted["audio_metrics"] = _audio_metrics(extracted["audio_samples"], extracted["sample_rate_hz"])

    # Attach 3D Device Orientation & Placement Inference + Electric Network Frequency (ENF) analysis
    try:
        from .device_orientation_engine import infer_device_orientation
        extracted["device_orientation"] = infer_device_orientation(extracted, max_points=180)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Device orientation inference skipped: %s", exc)
        extracted["device_orientation"] = {"available": False, "summary": {}}

    try:
        from .enf_engine import extract_enf_fluctuations
        extracted["enf"] = extract_enf_fluctuations(extracted["audio_samples"], extracted["sample_rate_hz"], max_points=180)
    except Exception as exc:  # noqa: BLE001
        logger.debug("ENF extraction skipped: %s", exc)
        extracted["enf"] = {"available": False, "detected": False, "summary": {}}

    extracted["canonical_stem"] = build_canonical_stem(
        station_id=extracted["station_id"],
        packet_start_epoch_us=extracted["packet_start_epoch_us"],
        device_make=extracted["device_make"],
        device_model=extracted["device_model"],
    )
    return extracted


# ---------------------------------------------------------------------------------------------
# RedVox Sound-Event Labeling Suite (Native ML EventStreams + EventStreams + YAMNet + DSP)
# ---------------------------------------------------------------------------------------------


def _classify_acoustic_window(seg: np.ndarray, sample_rate: float) -> Tuple[str, float, Dict[str, float]]:
    """
    Deterministic spectral/temporal acoustic sound-event labeler for a single window,
    mapped to RedVox / YAMNet taxonomy labels.
    """
    if seg.size < 32 or sample_rate <= 0:
        return "Silence", 0.99, {}

    x = seg.astype(np.float64)
    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(x ** 2)))
    rms_db = 20.0 * math.log10(max(rms, 1e-7))
    peak = float(np.max(np.abs(x)))
    crest = peak / max(rms, 1e-7)

    if rms_db < -50.0:
        return "Silence", 0.96, {"rms_db": round(rms_db, 2)}

    zcr = float(np.mean(np.abs(np.diff(np.signbit(x))))) * (sample_rate / 2.0)
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2 + 1e-18
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    total_e = float(np.sum(spec))

    centroid = float(np.sum(freqs * spec) / total_e)
    geo_mean = float(np.exp(np.mean(np.log(spec))))
    flatness = geo_mean / max(float(np.mean(spec)), 1e-18)

    infra_ratio = float(np.sum(spec[freqs < 20.0]) / total_e)
    low_ratio = float(np.sum(spec[(freqs >= 20.0) & (freqs < 250.0)]) / total_e)
    vocal_ratio = float(np.sum(spec[(freqs >= 250.0) & (freqs <= 3400.0)]) / total_e)
    high_ratio = float(np.sum(spec[freqs > 3400.0]) / total_e)

    # Peak-to-mean tonality indicator
    tonality = float(np.max(spec) / max(np.mean(spec), 1e-18))

    feats = {
        "rms_db": round(rms_db, 2),
        "centroid_hz": round(centroid, 1),
        "crest_factor": round(crest, 2),
        "flatness": round(flatness, 4),
        "vocal_ratio": round(vocal_ratio, 3),
        "low_ratio": round(low_ratio, 3),
        "infra_ratio": round(infra_ratio, 3),
        "zcr_hz": round(zcr, 1),
    }

    if crest > 7.5 and rms_db > -30.0:
        return "Impact / Transient", min(0.95, 0.55 + (crest - 7.5) * 0.05), feats
    if infra_ratio > 0.55:
        return "Wind / Infrasound", min(0.94, 0.5 + infra_ratio * 0.45), feats
    if low_ratio > 0.65 and flatness < 0.2:
        return "Mechanical / Engine Hum", min(0.90, 0.45 + low_ratio * 0.45), feats
    if tonality > 45.0 and flatness < 0.03 and centroid > 200.0:
        # Check if narrow pure/harmonic tone vs modulated speech
        # Compute envelope modulation variance across sub-frames
        n_sub = max(2, min(8, x.size // 64))
        sub_rms = [float(np.sqrt(np.mean(c ** 2))) for c in np.array_split(x, n_sub)]
        env_cv = float(np.std(sub_rms) / max(np.mean(sub_rms), 1e-7))
        if env_cv < 0.25:
            if centroid > 2400.0:
                return "Alarm / Siren / High Tone", 0.84, feats
            return "Music / Harmonic Tone", 0.85, feats
    if vocal_ratio > 0.45 and 220.0 <= centroid <= 2800.0 and flatness < 0.35:
        return "Speech", min(0.92, 0.50 + vocal_ratio * 0.42), feats
    if high_ratio > 0.45 and flatness < 0.25:
        return "Bird / High-Frequency Sound", min(0.88, 0.45 + high_ratio * 0.4), feats
    if flatness >= 0.35:
        return "Wind / Broadband Noise", min(0.85, 0.45 + flatness * 0.45), feats
    return "Ambient Environmental Sound", 0.65, feats


_YAMNET_CHECKED = False
_YAMNET_INSTANCE: Any = None


def _get_yamnet_classifier() -> Any:
    """Lazily initialize & cache YAMNetClassifier once per process (never blocks per packet)."""
    global _YAMNET_CHECKED, _YAMNET_INSTANCE
    if _YAMNET_CHECKED:
        return _YAMNET_INSTANCE
    _YAMNET_CHECKED = True
    import importlib.util
    import os

    # ONNX Runtime + native RedVox ML EventStreams + 521-class acoustic taxonomy are the primary
    # serving path; TF-Hub YAMNet (which imports TensorFlow and downloads from tfhub.dev) is
    # opt-in via REDVOX_ENABLE_TFHUB_YAMNET=1 so background USB/passive ingest never stalls or
    # contends on Python's import lock during Django startup.
    if os.getenv("REDVOX_DISABLE_LIVE_YAMNET", "0").lower() in ("1", "true", "yes"):
        return None
    if os.getenv("REDVOX_ENABLE_TFHUB_YAMNET", "0").lower() not in ("1", "true", "yes"):
        return None
    if importlib.util.find_spec("tensorflow") is None or importlib.util.find_spec("tensorflow_hub") is None:
        return None
    try:
        from .ml_integration import YAMNetClassifier

        ym = YAMNetClassifier()
        if ym.load_model():
            _YAMNET_INSTANCE = ym
    except Exception as e:  # noqa: BLE001
        logger.debug("YAMNet initialization skipped: %s", e)
        _YAMNET_INSTANCE = None
    return _YAMNET_INSTANCE


def extract_redvox_sound_annotations(
    packet_obj: Any,
    api_version: str,
    audio_samples: np.ndarray,
    sample_rate_hz: float,
    packet_start_epoch_us: int,
    duration_s: float,
    sensor_events: Optional[Dict[str, Dict[str, float]]] = None,
    min_score: float = 0.15,
) -> Dict[str, Any]:
    """
    Combine all existing RedVox sound-event annotation sources into a unified,
    chronologically ordered annotation timeline:
      1. Native RedVox API 1000 ML Inference EventStreams (``redvox.api1000.wrapped_redvox_packet.ml``)
      2. Native RedVox non-ML EventStreams (``packet.get_event_streams()``)
      3. Live RedVox GUI ``YAMNetClassifier`` (when TensorFlow is available)
      4. Windowed Acoustic DSP Sound-Event Annotator
      5. Multi-Sensor EventClassifier annotations
    """
    annotations: List[Dict[str, Any]] = []
    redvox_ml_meta: Optional[Dict[str, Any]] = None
    start_epoch_s = packet_start_epoch_us / 1e6

    # --- Tier 1A: Native RedVox API 1000 ML Inference EventStream ---
    if api_version == "API 1000" and packet_obj is not None:
        try:
            from redvox.api1000.wrapped_redvox_packet import ml as rvx_ml

            extracted_ml = rvx_ml.extract_ml_from_packet(packet_obj)
            if extracted_ml is not None:
                extracted_ml.prune_zeros().retain_top(5)
                md = extracted_ml.metadata
                redvox_ml_meta = {
                    "model_name": md.model_name,
                    "model_version": md.model_version,
                    "input_sample_rate": md.input_sample_rate,
                    "input_samples_per_window": md.input_samples_per_window,
                    "input_samples_per_hop": md.input_samples_per_hop,
                }
                win_dur_s = (
                    float(md.input_samples_per_window) / float(md.input_sample_rate)
                    if md.input_sample_rate > 0
                    else 0.96
                )
                for win in extracted_ml.windows:
                    rel_s = max(0.0, (float(win.timestamp) - float(packet_start_epoch_us)) / 1e6)
                    end_s = min(duration_s, rel_s + win_dur_s) if duration_s > 0 else rel_s + win_dur_s
                    ts_dt = datetime.fromtimestamp(float(win.timestamp) / 1e6, tz=timezone.utc)
                    for lbl in win.labels:
                        if lbl.score >= min_score:
                            annotations.append({
                                "source": "redvox_ml_inference",
                                "model_name": f"{md.model_name} v{md.model_version}".strip(),
                                "label": lbl.class_name,
                                "confidence": round(float(lbl.score), 4),
                                "start_s": round(rel_s, 3),
                                "end_s": round(end_s, 3),
                                "timestamp_utc": ts_dt.isoformat(),
                                "metadata": {"window_ts_us": int(win.timestamp)},
                            })
        except Exception as e:  # noqa: BLE001
            logger.debug("RedVox native ML stream extraction note: %s", e)

        # --- Tier 1B: Non-ML Native RedVox EventStreams (user / station sound annotations) ---
        try:
            for stream in packet_obj.get_event_streams().get_values():
                if stream.get_name() == "inference":
                    continue
                s_name = stream.get_name() or "event_stream"
                ts_arr = stream.get_timestamps().get_timestamps()
                ev_list = stream.get_events().get_values()
                for idx, ev in enumerate(ev_list):
                    ev_ts_us = float(ts_arr[idx]) if idx < len(ts_arr) else float(packet_start_epoch_us)
                    rel_s = max(0.0, (ev_ts_us - float(packet_start_epoch_us)) / 1e6)
                    str_p = dict(ev.get_string_payload().get_metadata())
                    num_p = {k: float(v) for k, v in ev.get_numeric_payload().get_metadata().items()}
                    label = (
                        str_p.get("label")
                        or str_p.get("class")
                        or ev.get_description()
                        or s_name
                    )
                    conf = float(num_p.get("confidence", num_p.get("score", 1.0)))
                    dur_ev = float(num_p.get("duration_s", 1.0))
                    annotations.append({
                        "source": "redvox_event_stream",
                        "model_name": s_name,
                        "label": str(label),
                        "confidence": round(min(1.0, max(0.0, conf)), 4),
                        "start_s": round(rel_s, 3),
                        "end_s": round(min(duration_s, rel_s + dur_ev) if duration_s > 0 else rel_s + dur_ev, 3),
                        "timestamp_utc": datetime.fromtimestamp(ev_ts_us / 1e6, tz=timezone.utc).isoformat(),
                        "metadata": {"string_payload": str_p, "numeric_payload": num_p},
                    })
        except Exception as e:  # noqa: BLE001
            logger.debug("RedVox non-ML event_stream extraction note: %s", e)

    # --- Tier 2: Existing RedVox YAMNetClassifier (cached singleton, only if TF + TF-Hub load cleanly) ---
    if audio_samples.size > 0 and sample_rate_hz > 0:
        ym = _get_yamnet_classifier()
        if ym is not None:
            try:
                scores = ym.classify_audio(audio_samples, sample_rate_hz)
                if isinstance(scores, dict) and "error" not in scores:
                    for lbl, sc in scores.items():
                        if float(sc) >= min_score:
                            annotations.append({
                                "source": "yamnet",
                                "model_name": "YAMNet (TF-Hub)",
                                "label": str(lbl),
                                "confidence": round(float(sc), 4),
                                "start_s": 0.0,
                                "end_s": round(duration_s, 3),
                                "timestamp_utc": datetime.fromtimestamp(start_epoch_s, tz=timezone.utc).isoformat(),
                                "metadata": {},
                            })
            except Exception as e:  # noqa: BLE001
                logger.debug("YAMNet live inference skipped: %s", e)

    # --- Tier 3: Windowed Acoustic DSP Sound-Event Annotator (always runs) ---
    if audio_samples.size >= 32 and sample_rate_hz > 0:
        win_s = 1.0
        hop_s = 0.5
        win_n = max(32, int(round(win_s * sample_rate_hz)))
        hop_n = max(16, int(round(hop_s * sample_rate_hz)))
        pos = 0
        raw_dsp: List[Dict[str, Any]] = []
        while pos < audio_samples.size:
            seg = audio_samples[pos : min(audio_samples.size, pos + win_n)]
            if seg.size < 32:
                break
            lbl, conf, feats = _classify_acoustic_window(seg, sample_rate_hz)
            t0 = pos / float(sample_rate_hz)
            t1 = min(duration_s, (pos + seg.size) / float(sample_rate_hz))
            # Merge consecutive identical DSP labels to keep timelines crisp
            if raw_dsp and raw_dsp[-1]["label"] == lbl and t0 <= raw_dsp[-1]["end_s"] + 0.05:
                raw_dsp[-1]["end_s"] = round(t1, 3)
                raw_dsp[-1]["confidence"] = round(max(raw_dsp[-1]["confidence"], conf), 4)
            else:
                raw_dsp.append({
                    "source": "acoustic_dsp",
                    "model_name": "RedVox Acoustic DSP Annotator",
                    "label": lbl,
                    "confidence": round(conf, 4),
                    "start_s": round(t0, 3),
                    "end_s": round(t1, 3),
                    "timestamp_utc": datetime.fromtimestamp(start_epoch_s + t0, tz=timezone.utc).isoformat(),
                    "metadata": feats,
                })
            if pos + win_n >= audio_samples.size:
                break
            pos += hop_n
        annotations.extend(raw_dsp)

    # --- Tier 4: SensorEventClassifier Multimodal Context Labels ---
    for s_type, ev_scores in (sensor_events or {}).items():
        if not isinstance(ev_scores, dict) or not ev_scores:
            continue
        top_ev, top_sc = max(ev_scores.items(), key=lambda kv: kv[1])
        if float(top_sc) >= 0.25:
            annotations.append({
                "source": "sensor_event",
                "model_name": f"SensorEventClassifier ({s_type})",
                "label": f"{s_type.title()}: {top_ev}",
                "confidence": round(float(top_sc), 4),
                "start_s": 0.0,
                "end_s": round(duration_s, 3),
                "timestamp_utc": datetime.fromtimestamp(start_epoch_s, tz=timezone.utc).isoformat(),
                "metadata": {"sensor_type": s_type, "all_scores": ev_scores},
            })

    annotations.sort(key=lambda a: (a["start_s"], -a["confidence"]))

    # Summarize top distinct sound labels (prioritizing native RedVox ML & audio annotations)
    label_best: Dict[str, Dict[str, Any]] = {}
    priority = {
        "redvox_ml_inference": 4,
        "redvox_event_stream": 3,
        "yamnet": 3,
        "acoustic_dsp": 2,
        "sensor_event": 1,
    }
    for ann in annotations:
        key = ann["label"]
        score = ann["confidence"] + priority.get(ann["source"], 0) * 0.1
        if key not in label_best or score > label_best[key]["_rank"]:
            label_best[key] = {
                "label": key,
                "confidence": ann["confidence"],
                "source": ann["source"],
                "_rank": score,
            }

    top_labels = [
        {"label": v["label"], "confidence": v["confidence"], "source": v["source"]}
        for v in sorted(label_best.values(), key=lambda x: -x["_rank"])[:10]
    ]

    return {
        "redvox_native_ml": redvox_ml_meta,
        "total_annotations": len(annotations),
        "top_labels": top_labels,
        "annotations": annotations,
    }
