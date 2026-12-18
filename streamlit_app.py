"""
RedVox Next-Gen Acoustic, Sensor Array, 3D Orientation, ENF & ML Platform — Streamlit Frontend.

Works in two complementary modes:
  1. Standalone RedVox SDK Inspector: Upload any .rdvxm (API 1000) or .rdvxz (API 900)
     packet (or pick a bundled sample) to play audio (including 80 Hz infrasound auto-resampled
     to 16 kHz), download WAV, view waveform + spectrogram, interactively rotate a live
     time-synced 3D Smartphone Orientation & Placement model inferred from Gyroscope /
     Accelerometer / Magnetometer, analyze 50/60 Hz Electric Network Frequency (ENF)
     fluctuations & harmonic SNR, map GPS coordinates, and format Unix timestamps cleanly.
  2. Live Railway Backend Console: Connects over HTTPS to the full unified RedVox
     Django + ONNX INT8 ML + Audio Enhancer + Passive Auto-Ingest deployment on Railway
     (https://redvox-python-sdk-production.up.railway.app).
"""

from __future__ import annotations

import importlib.util
import io
import math
import os
import tempfile
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy import signal as sp_signal

REPO_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = REPO_ROOT / "redvox" / "tests" / "test_data"
DEFAULT_RAILWAY_URL = os.getenv(
    "REDVOX_RAILWAY_URL",
    "https://redvox-python-sdk-production.up.railway.app",
).rstrip("/")


def _load_pure_module(module_name: str, file_path: Path):
    """Load pure-NumPy/SciPy engines directly without requiring Django on Streamlit Cloud."""
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ORIENT_MOD = _load_pure_module(
    "redvox_st_orientation",
    REPO_ROOT / "redvox_gui" / "viewer" / "device_orientation_engine.py",
)
_ENF_MOD = _load_pure_module(
    "redvox_st_enf",
    REPO_ROOT / "redvox_gui" / "viewer" / "enf_engine.py",
)

DATE_FORMATS = {
    "DD-MM-YYYY-HHmmss": "%d-%m-%Y-%H%M%S",
    "DD-MM-YYYY HH:mm:ss": "%d-%m-%Y %H:%M:%S",
    "YYYY-MM-DD HH:mm:ss": "%Y-%m-%d %H:%M:%S",
    "ISO-8601 UTC": "%Y-%m-%dT%H:%M:%SZ",
}


def _format_epoch(epoch_us: float, fmt_label: str) -> str:
    if not epoch_us or epoch_us <= 0:
        return "N/A"
    epoch_s = epoch_us / 1e6 if epoch_us > 1e14 else (epoch_us / 1e3 if epoch_us > 1e11 else epoch_us)
    try:
        dt = datetime.fromtimestamp(epoch_s, tz=timezone.utc)
        return dt.strftime(DATE_FORMATS.get(fmt_label, "%d-%m-%Y-%H%M%S"))
    except Exception:  # noqa: BLE001
        return "N/A"


def _pcm16_wav_bytes(samples: np.ndarray, sample_rate_hz: float) -> Tuple[bytes, int]:
    """Build browser-playable 16-bit PCM WAV (auto-resamples <8 kHz infrasound to 16 kHz)."""
    arr = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz or 0.0)
    if arr.size == 0 or sr <= 0:
        return b"", 0
    out_sr = int(round(sr))
    if out_sr < 8000:
        out_sr = 16000
        new_n = max(1, int(round(arr.size * out_sr / sr)))
        arr = sp_signal.resample(arr, new_n)
    peak = float(np.max(np.abs(arr)))
    if peak > 0:
        arr = arr / peak
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(max(1, out_sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue(), out_sr


def _parse_redvox_packet(raw_bytes: bytes, filename: str, fmt_label: str, enf_nominal: Optional[float] = None) -> Dict[str, Any]:
    lower = filename.lower()
    result: Dict[str, Any] = {
        "filename": filename,
        "api_version": "API 1000" if lower.endswith(".rdvxm") else "API 900",
        "station_id": "unknown",
        "sample_rate_hz": 0.0,
        "duration_s": 0.0,
        "start_epoch_us": 0.0,
        "start_formatted": "N/A",
        "device_make": "",
        "device_model": "",
        "os_version": "",
        "latitude": None,
        "longitude": None,
        "altitude_m": None,
        "audio": np.array([], dtype=np.float32),
        "sensors": [],
        "orientation": {"available": False, "summary": {}},
        "enf": {"available": False, "detected": False, "summary": {}},
    }

    pkt_obj = None
    ml_sensor_data: Dict[str, Any] = {}

    if lower.endswith(".rdvxm"):
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

        pkt = WrappedRedvoxPacketM.from_compressed_bytes(raw_bytes)
        pkt_obj = pkt
        si = pkt.get_station_information()
        result["station_id"] = str(si.get_id() or "unknown")
        result["device_make"] = str(si.get_make() or "")
        result["device_model"] = str(si.get_model() or "")
        result["os_version"] = str(si.get_os_version() or "")

        ti = pkt.get_timing_information()
        start_us = float(ti.get_packet_start_mach_timestamp() or ti.get_packet_start_os_timestamp() or 0.0)
        result["start_epoch_us"] = start_us
        result["start_formatted"] = _format_epoch(start_us, fmt_label)

        def _vals(payload_obj: Any) -> np.ndarray:
            if payload_obj is None:
                return np.array([], dtype=np.float64)
            raw = payload_obj.get_values() if hasattr(payload_obj, "get_values") else payload_obj
            return np.asarray(raw, dtype=np.float64)

        sensors = pkt.get_sensors()
        if sensors.has_audio():
            aud = sensors.get_audio()
            sr = float(aud.get_sample_rate() or 0.0)
            samples = _vals(aud.get_samples()).astype(np.float32)
            result["sample_rate_hz"] = sr
            result["audio"] = samples
            result["duration_s"] = round(float(samples.size / sr), 3) if sr > 0 else 0.0
            result["sensors"].append({"Sensor": "Audio", "Samples": int(samples.size), "Rate (Hz)": round(sr, 2)})

        if sensors.has_location():
            loc = sensors.get_location()
            lats = _vals(loc.get_latitude_samples())
            lons = _vals(loc.get_longitude_samples())
            alts = _vals(loc.get_altitude_samples())
            if lats.size > 0 and lons.size > 0:
                result["latitude"] = float(np.nanmedian(lats))
                result["longitude"] = float(np.nanmedian(lons))
            if alts.size > 0:
                result["altitude_m"] = float(np.nanmedian(alts))
            result["sensors"].append({"Sensor": "Location (GPS)", "Samples": int(lats.size), "Rate (Hz)": "variable"})

        for label, checker, getter, sample_fn in [
            ("Pressure (Barometer)", sensors.has_pressure, sensors.get_pressure, lambda s: _vals(s.get_samples())),
            ("Accelerometer", sensors.has_accelerometer, sensors.get_accelerometer, lambda s: _vals(s.get_x_samples())),
            ("Gyroscope", sensors.has_gyroscope, sensors.get_gyroscope, lambda s: _vals(s.get_x_samples())),
            ("Magnetometer", sensors.has_magnetometer, sensors.get_magnetometer, lambda s: _vals(s.get_x_samples())),
            ("Ambient Light", sensors.has_light, sensors.get_light, lambda s: _vals(s.get_samples())),
            ("Ambient Temp", sensors.has_ambient_temperature, sensors.get_ambient_temperature, lambda s: _vals(s.get_samples())),
            ("Humidity", sensors.has_relative_humidity, sensors.get_relative_humidity, lambda s: _vals(s.get_samples())),
        ]:
            if checker():
                s_obj = getter()
                arr = sample_fn(s_obj)
                result["sensors"].append({"Sensor": label, "Samples": int(arr.size), "Rate (Hz)": "sampled"})
    else:
        from redvox.api900 import reader as api900_reader

        with tempfile.NamedTemporaryFile(suffix=".rdvxz", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = tf.name
        try:
            pkt900 = api900_reader.read_rdvxz_file(tmp_path)
            pkt_obj = pkt900
            result["station_id"] = str(pkt900.redvox_id() or "unknown")
            result["device_make"] = str(pkt900.device_make() or "")
            result["device_model"] = str(pkt900.device_model() or "")
            result["os_version"] = str(pkt900.device_os_version() or "")
            start_us = float(pkt900.app_file_start_timestamp_machine() or 0.0)
            result["start_epoch_us"] = start_us
            result["start_formatted"] = _format_epoch(start_us, fmt_label)
            if pkt900.has_microphone_sensor():
                mic = pkt900.microphone_sensor()
                sr = float(mic.sample_rate_hz() or 0.0)
                samples = np.asarray(mic.payload_values(), dtype=np.float32)
                result["sample_rate_hz"] = sr
                result["audio"] = samples
                result["duration_s"] = round(float(samples.size / sr), 3) if sr > 0 else 0.0
                result["sensors"].append({"Sensor": "Microphone", "Samples": int(samples.size), "Rate (Hz)": round(sr, 2)})
            if pkt900.has_location_sensor():
                loc = pkt900.location_sensor()
                lats = np.asarray(loc.payload_values_latitude(), dtype=np.float64)
                lons = np.asarray(loc.payload_values_longitude(), dtype=np.float64)
                if lats.size > 0 and lons.size > 0:
                    result["latitude"] = float(np.nanmedian(lats))
                    result["longitude"] = float(np.nanmedian(lons))
                result["sensors"].append({"Sensor": "Location (GPS)", "Samples": int(lats.size), "Rate (Hz)": "variable"})
            if pkt900.has_barometer_sensor():
                baro = pkt900.barometer_sensor()
                result["sensors"].append({"Sensor": "Barometer", "Samples": int(len(baro.payload_values())), "Rate (Hz)": "sampled"})
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # Infer 3D Device Orientation & Placement
    if _ORIENT_MOD is not None and pkt_obj is not None:
        try:
            result["orientation"] = _ORIENT_MOD.infer_device_orientation({
                "packet_obj": pkt_obj,
                "api_version": result["api_version"],
                "packet_start_epoch_us": result["start_epoch_us"],
                "duration_s": result["duration_s"],
                "ml_sensor_data": ml_sensor_data,
            })
        except Exception:  # noqa: BLE001
            pass

    # Extract 50/60 Hz Electric Network Frequency (ENF) Fluctuations
    if _ENF_MOD is not None and result["audio"].size > 0 and result["sample_rate_hz"] > 0:
        try:
            result["enf"] = _ENF_MOD.extract_enf_fluctuations(
                result["audio"], result["sample_rate_hz"], nominal_hz=enf_nominal
            )
        except Exception:  # noqa: BLE001
            pass

    return result


def _build_3d_phone_figure(roll_deg: float, pitch_deg: float, yaw_deg: float, title: str) -> go.Figure:
    """Build interactive rotatable Plotly 3D smartphone figure matching device_orientation_engine."""
    R = _ORIENT_MOD._euler_to_rotation_matrix(
        math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    )
    w, h, d = 0.38, 0.76, 0.055
    body = (R @ np.array([
        [-w, -h, -d], [w, -h, -d], [w, h, -d], [-w, h, -d],
        [-w, -h,  d], [w, -h,  d], [w, h,  d], [-w, h,  d],
    ], dtype=np.float64).T).T
    scr = (R @ np.array([
        [-0.33, -0.64, d + 0.005], [0.33, -0.64, d + 0.005],
        [0.33,  0.65, d + 0.005], [-0.33,  0.65, d + 0.005],
    ], dtype=np.float64).T).T
    mic_tip = R @ np.array([0.0, 1.1, 0.0])
    scr_tip = R @ np.array([0.0, 0.0, 0.78])

    ang = np.linspace(0, 2 * np.pi, 65)
    fig = go.Figure(data=[
        go.Mesh3d(
            x=body[:, 0], y=body[:, 1], z=body[:, 2],
            i=[0, 0, 4, 4, 0, 0, 2, 2, 1, 1, 0, 0],
            j=[1, 2, 5, 6, 1, 5, 3, 7, 2, 6, 3, 7],
            k=[2, 3, 6, 7, 5, 4, 7, 6, 6, 5, 7, 4],
            color="#334155", opacity=0.92, flatshading=True, name="Chassis",
        ),
        go.Mesh3d(
            x=scr[:, 0], y=scr[:, 1], z=scr[:, 2],
            i=[0, 0], j=[1, 2], k=[2, 3],
            color="#0ea5e9", opacity=0.96, flatshading=True, name="Screen",
        ),
        go.Scatter3d(
            x=[0, mic_tip[0]], y=[0, mic_tip[1]], z=[0, mic_tip[2]],
            mode="lines+markers+text", text=["", "MIC AXIS"],
            line=dict(color="#f43f5e", width=6), marker=dict(size=[2, 5], color="#f43f5e"),
            name="Mic Axis",
        ),
        go.Scatter3d(
            x=[0, scr_tip[0]], y=[0, scr_tip[1]], z=[0, scr_tip[2]],
            mode="lines+markers+text", text=["", "SCREEN"],
            line=dict(color="#38bdf8", width=6), marker=dict(size=[2, 5], color="#38bdf8"),
            name="Screen Normal",
        ),
        go.Scatter3d(
            x=0.95 * np.cos(ang), y=0.95 * np.sin(ang), z=np.full_like(ang, -0.88),
            mode="lines", line=dict(color="#475569", width=2, dash="dot"), showlegend=False,
        ),
        go.Scatter3d(
            x=[0, 1.08, 0, -1.08], y=[1.08, 0, -1.08, 0], z=[-0.88, -0.88, -0.88, -0.88],
            mode="text", text=["N", "E", "S", "W"], textfont=dict(color="#38bdf8", size=12), showlegend=False,
        ),
    ])
    fig.update_layout(
        title=dict(text=title, font=dict(size=12, color="#f8fafc")),
        paper_bgcolor="#0b1120", font=dict(color="#e2e8f0"),
        height=410, margin=dict(l=0, r=0, t=34, b=0), showlegend=False,
        scene=dict(
            aspectmode="cube",
            xaxis=dict(title="East (+X)", range=[-1.2, 1.2], backgroundcolor="#0f172a"),
            yaxis=dict(title="North (+Y)", range=[-1.2, 1.2], backgroundcolor="#0f172a"),
            zaxis=dict(title="Up (+Z)", range=[-1.0, 1.2], backgroundcolor="#0f172a"),
        ),
    )
    return fig


def _render_waveform_and_spectrogram(samples: np.ndarray, sr: float, title: str):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.0), dpi=120, facecolor="#0b1120")
    t = np.arange(samples.size, dtype=np.float64) / max(sr, 1.0)
    axes[0].set_facecolor("#111827")
    step = max(1, samples.size // 20000)
    axes[0].plot(t[::step], samples[::step], color="#38bdf8", linewidth=0.7)
    axes[0].set_title(f"Acoustic Waveform — {title}", color="#f8fafc", fontsize=11)
    axes[0].set_xlabel("Time (s)", color="#cbd5e1", fontsize=9)
    axes[0].set_ylabel("Amplitude", color="#cbd5e1", fontsize=9)
    axes[0].tick_params(colors="#94a3b8")
    axes[0].grid(alpha=0.2, color="#475569")

    axes[1].set_facecolor("#111827")
    if samples.size >= 64 and sr > 0:
        spec_in = samples[:480000].astype(np.float32)
        nperseg = min(512, max(64, spec_in.size // 32)) if spec_in.size > 4096 else min(256, max(32, spec_in.size // 4))
        f_sp, t_sp, sxx = sp_signal.spectrogram(spec_in, fs=sr, nperseg=nperseg)
        z_db = 10.0 * np.log10(sxx + 1e-12)
        axes[1].imshow(
            z_db, aspect="auto", origin="lower", cmap="magma", interpolation="bilinear",
            extent=[float(t_sp[0]) if t_sp.size else 0.0, float(t_sp[-1]) if t_sp.size else (spec_in.size / sr), float(f_sp[0]), float(f_sp[-1])],
        )
        axes[1].set_title("Power Spectrogram (dB)", color="#f8fafc", fontsize=11)
        axes[1].set_xlabel("Time (s)", color="#cbd5e1", fontsize=9)
        axes[1].set_ylabel("Frequency (Hz)", color="#cbd5e1", fontsize=9)
    else:
        axes[1].text(0.5, 0.5, "Packet too short for spectrogram", color="#94a3b8", ha="center", va="center")
    axes[1].tick_params(colors="#94a3b8")
    fig.tight_layout()
    return fig


def _fetch_json(base_url: str, path: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None) -> Tuple[bool, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        if method == "POST":
            r = requests.post(url, json=payload or {}, timeout=25)
        else:
            r = requests.get(url, timeout=20)
        if r.status_code == 200:
            return True, r.json()
        return False, f"HTTP {r.status_code}: {r.text[:250]}"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def main() -> None:
    st.set_page_config(
        page_title="RedVox Next-Gen Platform (3D Pose, ENF, ML & Railway)",
        page_icon="🎙️",
        layout="wide",
    )

    st.title("🎙️ RedVox Next-Gen Acoustic, 3D Orientation, ENF & ML Platform")
    st.caption(
        "Standalone RedVox SDK packet analyzer (Waveform, Spectrogram, 3D Smartphone Pose, 50/60 Hz ENF Forensics) "
        "paired live over HTTPS with your full Railway Django + Audio Enhancer + ONNX INT8 + Passive Auto-Ingest deployment."
    )

    with st.sidebar:
        st.header("⚙️ Display & ENF Preferences")
        fmt_label = st.selectbox("Date/Time Format", list(DATE_FORMATS.keys()), index=0)
        enf_choice = st.selectbox("ENF Mains Nominal", ["Auto (50/60 Hz)", "50 Hz", "60 Hz"], index=0)
        enf_nom = 50.0 if enf_choice == "50 Hz" else (60.0 if enf_choice == "60 Hz" else None)

        st.divider()
        st.header("🌐 Live Railway Backend (HTTPS)")
        railway_url = st.text_input("Railway App URL", value=DEFAULT_RAILWAY_URL).strip().rstrip("/")
        ok_info, info_data = _fetch_json(railway_url, "/api/info/")
        if ok_info:
            st.success("Connected over HTTPS")
            st.json({"status": "ok", "sdk_version": info_data.get("version", "live"), "url": railway_url})
        else:
            st.warning(f"Railway sleeping or unreachable: {info_data}")
            st.caption("Free-plan Railway instances wake automatically on first request.")

        st.divider()
        st.subheader("🚀 Launch Full HTTPS Studios")
        for label, route in [
            ("Main Dashboard", "/"),
            ("2D/3D Signal Analysis, Pose & ENF", "/analysis/"),
            ("Standalone Audio Enhancer (DSP)", "/audio-enhancer/"),
            ("Multi-Device Audio Sync", "/nextgen/"),
            ("Passive Auto-Ingest Master Log", "/passive-ingest/"),
            ("Selective / RedPandas / AI PDF", "/selective-studio/"),
            ("ML, Voice & Quantum Studio", "/ml-studio/"),
            ("3D Vector-Tile GIS Map", "/map/"),
            ("Cloud Connect & Multi-Lang SDK", "/cloud/"),
            ("OpenAPI / Swagger Docs", "/swagger/"),
        ]:
            st.link_button(label, f"{railway_url}{route}", use_container_width=True)

    tab_local, tab_railway, tab_ml, tab_deploy = st.tabs(
        [
            "🎧 Packet Studio (Audio, 3D Phone Pose & ENF)",
            "📡 Live Railway Catalog & Passive Ingest",
            "🧠 Live ONNX ML Router & Quantum QAOA",
            "🐳 Deployment Links & Architecture",
        ]
    )

    with tab_local:
        st.subheader("Inspect, Play, Model 3D Device Orientation & Analyze ENF Directly in Streamlit")
        col_up, col_sample = st.columns([2, 2])
        uploaded = col_up.file_uploader("Upload a RedVox packet (.rdvxm or .rdvxz)", type=["rdvxm", "rdvxz"])
        bundled: List[Path] = []
        if SAMPLE_DIR.exists():
            bundled = sorted(list(SAMPLE_DIR.glob("*.rdvxm")) + list(SAMPLE_DIR.glob("*.rdvxz")))
        sample_names = [p.name for p in bundled]
        chosen_sample = col_sample.selectbox(
            "Or choose a bundled RedVox test packet",
            options=sample_names if sample_names else ["(no bundled samples found)"],
        )

        raw_bytes = b""
        fname = ""
        if uploaded is not None:
            raw_bytes = uploaded.read()
            fname = uploaded.name
        elif bundled and chosen_sample in sample_names:
            sp = SAMPLE_DIR / chosen_sample
            raw_bytes = sp.read_bytes()
            fname = sp.name

        if raw_bytes:
            try:
                parsed = _parse_redvox_packet(raw_bytes, fname, fmt_label=fmt_label, enf_nominal=enf_nom)
                ori = parsed["orientation"]
                enf = parsed["enf"]

                c1, c2, c3, c4, c5, c6 = st.columns(6)
                c1.metric("Station ID", parsed["station_id"])
                c2.metric("Format", parsed["api_version"])
                c3.metric("Sample Rate", f"{parsed['sample_rate_hz']:.1f} Hz")
                c4.metric("Duration", f"{parsed['duration_s']:.2f} s")
                c5.metric("Device Pose", (ori.get("summary") or {}).get("dominant_placement", "N/A")[:18])
                c6.metric(
                    f"ENF ({(enf.get('summary') or {}).get('nominal_hz') or '—'} Hz)",
                    f"{(enf.get('summary') or {}).get('mean_hz')} Hz" if (enf.get("summary") or {}).get("mean_hz") else "Sub-Nyquist",
                )

                st.caption(
                    f"**File:** `{parsed['filename']}` | **Start ({fmt_label}):** `{parsed['start_formatted']}` | "
                    f"**Device:** {parsed['device_make']} {parsed['device_model']} {parsed['os_version']}"
                )

                audio = parsed["audio"]
                if audio.size > 0 and parsed["sample_rate_hz"] > 0:
                    wav_data, wav_sr = _pcm16_wav_bytes(audio, parsed["sample_rate_hz"])
                    if wav_data:
                        a_col, dl_col = st.columns([3, 1])
                        a_col.audio(wav_data, format="audio/wav")
                        dl_col.download_button(
                            f"⬇️ Download WAV ({wav_sr} Hz)",
                            data=wav_data,
                            file_name=f"{Path(fname).stem}.wav",
                            mime="audio/wav",
                            use_container_width=True,
                        )
                    fig = _render_waveform_and_spectrogram(audio, parsed["sample_rate_hz"], fname)
                    st.pyplot(fig, clear_figure=True)
                else:
                    st.info("This packet contains no microphone/audio samples.")

                # Interactive 3D Device Orientation & Placement Model
                st.divider()
                st.markdown("### 📱 3D Device Orientation & Placement Model (Gyroscope / Accel / Mag Fusion)")
                if ori.get("available") and ori.get("t"):
                    t_vals = ori["t"]
                    t_sel = st.slider(
                        "Scrub Time (s) to Inspect 3D Phone Orientation",
                        min_value=float(t_vals[0]),
                        max_value=float(max(t_vals[-1], t_vals[0] + 0.01)),
                        value=float(t_vals[len(t_vals) // 2]),
                        step=0.05,
                    )
                    idx_p = int(np.argmin(np.abs(np.asarray(t_vals) - t_sel)))
                    r_d, p_d, y_d = ori["roll_deg"][idx_p], ori["pitch_deg"][idx_p], ori["yaw_deg"][idx_p]
                    pl_now = ori["placement_series"][idx_p]
                    oc1, oc2 = st.columns(2)
                    with oc1:
                        st.plotly_chart(
                            _build_3d_phone_figure(r_d, p_d, y_d, f"{pl_now} @ t={t_vals[idx_p]:.2f}s (R:{r_d:.1f}° P:{p_d:.1f}° Y:{y_d:.1f}°)"),
                            use_container_width=True,
                        )
                    with oc2:
                        fig_eu = go.Figure()
                        fig_eu.add_trace(go.Scatter(x=t_vals, y=ori["roll_deg"], name="Roll (°)", line=dict(color="#38bdf8")))
                        fig_eu.add_trace(go.Scatter(x=t_vals, y=ori["pitch_deg"], name="Pitch (°)", line=dict(color="#4ade80")))
                        fig_eu.add_trace(go.Scatter(x=t_vals, y=ori["yaw_deg"], name="Yaw (°)", line=dict(color="#c084fc")))
                        fig_eu.add_trace(go.Scatter(x=t_vals, y=ori["tilt_deg"], name="Tilt (°)", line=dict(color="#fbbf24", dash="dash")))
                        fig_eu.add_vline(x=t_vals[idx_p], line_color="#f43f5e", line_dash="dot")
                        fig_eu.update_layout(
                            title="Euler Orientation Timeline (Roll / Pitch / Yaw / Tilt)",
                            paper_bgcolor="#0b1120", plot_bgcolor="#0f172a", font=dict(color="#e2e8f0"),
                            height=410, xaxis_title="Time (s)", yaxis_title="Degrees (°)",
                        )
                        st.plotly_chart(fig_eu, use_container_width=True)
                else:
                    st.info(ori.get("reason", "No inertial IMU sensors recorded in this packet."))

                # Electric Network Frequency (ENF) Fluctuation Analyzer
                st.divider()
                st.markdown("### ⚡ Electric Network Frequency (ENF) 50/60 Hz Fluctuations & Harmonic SNR")
                if enf.get("available") and enf.get("t"):
                    es = enf["summary"]
                    ec1, ec2, ec3, ec4 = st.columns(4)
                    ec1.metric("Mains Grid", f"{es['nominal_hz']} Hz")
                    ec2.metric("Mean ENF", f"{es['mean_hz']} Hz", f"σ {es['std_mhz']} mHz")
                    ec3.metric("Mean ENF SNR", f"{es['mean_snr_db']} dB", es["quality_grade"])
                    ec4.metric("Discontinuities", str(es["discontinuity_count"]))
                    fig_enf = go.Figure()
                    fig_enf.add_trace(go.Scatter(x=enf["t"], y=enf["enf_hz"], name="ENF (Hz)", line=dict(color="#38bdf8", width=2)))
                    fig_enf.add_hline(y=float(es["nominal_hz"]), line_color="#64748b", line_dash="dash")
                    fig_enf.update_layout(
                        title=f"ENF Fluctuations ({es['nominal_hz']} Hz Grid — {es['quality_grade']})",
                        paper_bgcolor="#0b1120", plot_bgcolor="#0f172a", font=dict(color="#e2e8f0"),
                        height=320, xaxis_title="Time (s)", yaxis_title="Frequency (Hz)",
                    )
                    st.plotly_chart(fig_enf, use_container_width=True)
                else:
                    st.info(enf.get("reason", "ENF analysis requires audio >= 110 Hz."))

                sc1, sc2 = st.columns([1.3, 1])
                with sc1:
                    st.markdown("**Holistic Sensor Summary**")
                    if parsed["sensors"]:
                        st.dataframe(pd.DataFrame(parsed["sensors"]), use_container_width=True, hide_index=True)
                    else:
                        st.write("No additional sensor channels recorded.")
                with sc2:
                    st.markdown("**Station Location**")
                    if parsed["latitude"] is not None and parsed["longitude"] is not None:
                        st.map(pd.DataFrame({"lat": [parsed["latitude"]], "lon": [parsed["longitude"]]}), zoom=10)
                    else:
                        st.info("No GPS coordinates present in this packet.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not parse `{fname}`: {exc}")

    with tab_railway:
        st.subheader("Live Data from Railway HTTPS Backend")
        if st.button("🔄 Refresh Railway Catalog & Passive Status"):
            st.rerun()

        col_cat, col_pas = st.columns([1.5, 1])
        with col_cat:
            st.markdown("#### Audio Catalog (`/api/audio/catalog/`)")
            ok_cat, cat_data = _fetch_json(railway_url, "/api/audio/catalog/")
            if ok_cat:
                items = cat_data.get("items", cat_data.get("tracks", []))
                st.caption(f"Total catalog items: **{len(items)}**")
                if items:
                    df_cat = pd.DataFrame(
                        [
                            {
                                "Station": it.get("station_id"),
                                "Filename": it.get("filename"),
                                "API": it.get("api_version"),
                                "Rate (Hz)": it.get("sample_rate_hz"),
                                "Duration (s)": it.get("duration_s"),
                                "Timestamp": it.get("display_datetime") or it.get("start_iso"),
                            }
                            for it in items[:50]
                        ]
                    )
                    st.dataframe(df_cat, use_container_width=True, hide_index=True)
            else:
                st.warning(f"Catalog unavailable: {cat_data}")

        with col_pas:
            st.markdown("#### Passive Auto-Ingest Daemon (`/api/passive/status/`)")
            ok_ps, ps_data = _fetch_json(railway_url, "/api/passive/status/")
            if ok_ps:
                st.json(ps_data)
            else:
                st.warning(f"Passive status unavailable: {ps_data}")

    with tab_ml:
        st.subheader("Live ONNX Runtime INT8 Routing & Quantum QAOA (via Railway HTTPS)")
        c_ml1, c_ml2 = st.columns(2)
        with c_ml1:
            st.markdown("#### ONNX Multi-Sensor Late-Fusion Test")
            p_val = st.slider("Barometric Pressure Mean (kPa)", 95.0, 105.0, 101.2, 0.1)
            if st.button("Run ONNX Route on Railway", use_container_width=True):
                ok_rt, rt_data = _fetch_json(
                    railway_url,
                    "/api/ml-studio/route/",
                    method="POST",
                    payload={
                        "task": "multi_sensor_fusion",
                        "enable_escalation": False,
                        "pressure": [p_val, p_val + 0.1, p_val - 0.05],
                        "accelerometer": [[0.1, 0.2, 9.8], [0.2, 0.1, 9.7]],
                    },
                )
                if ok_rt:
                    st.success(f"Runtime: `{rt_data.get('runtime')}` | Top Label: **{rt_data.get('top_label')}**")
                    st.json(rt_data)
                else:
                    st.error(rt_data)

        with c_ml2:
            st.markdown("#### Quantum QAOA Sensor Array Optimizer")
            budget_k = st.slider("Sensor Budget (k stations)", 2, 5, 3)
            if st.button("Run Quantum QAOA on Railway", use_container_width=True):
                ok_q, q_data = _fetch_json(
                    railway_url,
                    "/api/ml-studio/quantum/array_optimize/",
                    method="POST",
                    payload={"budget_k": budget_k, "p_layers": 1},
                )
                if ok_q:
                    st.success("QAOA optimization completed on Railway")
                    st.json(q_data)
                else:
                    st.error(q_data)

    with tab_deploy:
        st.subheader("Unified Multi-Platform RedVox Deployment")
        st.markdown(
            f"""
- **Live Full HTTPS Platform (Railway + OpenTelemetry Tracing):** [{railway_url}]({railway_url})
- **Zero-Install USB / Phone Auto-Sync (Android WebUSB ADB & Apple iOS):** [{railway_url}/devices/]({railway_url}/devices/)
- **Colour-Coded Device Calendar & Overlap Comparison:** [{railway_url}/calendar/]({railway_url}/calendar/)
- **GitHub Repository:** [https://github.com/JayM3141/redvox-python-sdk](https://github.com/JayM3141/redvox-python-sdk)
- **Docker Hub (Multi-Arch `linux/amd64`, `linux/arm64`):** `jaymcarthur510/redvox-python-sdk:latest`
- **GitHub Container Registry (GHCR):** `ghcr.io/jaym3141/redvox-python-sdk:latest`
- **Streamlit Community Cloud:** [https://share.streamlit.io/user/jaym3141](https://share.streamlit.io/user/jaym3141)
"""
        )
        st.code(
            "docker pull jaymcarthur510/redvox-python-sdk:latest\n"
            "docker run -d --name redvox -p 8000:8000 -v redvox_data:/data jaymcarthur510/redvox-python-sdk:latest",
            language="bash",
        )


if __name__ == "__main__":
    main()
