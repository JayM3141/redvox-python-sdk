"""
RedVox Next-Gen Acoustic, Sensor Array & ML Platform — Streamlit Cloud Frontend.

Works in two complementary modes:
  1. Standalone RedVox SDK Inspector: Upload any .rdvxm (API 1000) or .rdvxz (API 900)
     packet (or pick a bundled sample) to play audio, download WAV, view waveform +
     spectrogram, map GPS coordinates, and inspect all sensor telemetry natively.
  2. Live Railway Backend Console: Connects over HTTPS to the full unified RedVox
     Django + ONNX INT8 ML + Passive Auto-Ingest deployment on Railway
     (https://redvox-python-sdk-production.up.railway.app).
"""

from __future__ import annotations

import io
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
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = REPO_ROOT / "redvox" / "tests" / "test_data"
DEFAULT_RAILWAY_URL = os.getenv(
    "REDVOX_RAILWAY_URL",
    "https://redvox-python-sdk-production.up.railway.app",
).rstrip("/")


def _pcm16_wav_bytes(samples: np.ndarray, sample_rate_hz: float) -> bytes:
    arr = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    if arr.size == 0 or sample_rate_hz <= 0:
        return b""
    peak = float(np.max(np.abs(arr)))
    if peak > 0:
        arr = arr / peak
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(max(1, int(round(sample_rate_hz))))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _parse_redvox_packet(raw_bytes: bytes, filename: str) -> Dict[str, Any]:
    lower = filename.lower()
    result: Dict[str, Any] = {
        "filename": filename,
        "api_version": "API 1000" if lower.endswith(".rdvxm") else "API 900",
        "station_id": "unknown",
        "sample_rate_hz": 0.0,
        "duration_s": 0.0,
        "start_utc": "",
        "device_make": "",
        "device_model": "",
        "os_version": "",
        "latitude": None,
        "longitude": None,
        "altitude_m": None,
        "audio": np.array([], dtype=np.float32),
        "sensors": [],
    }

    if lower.endswith(".rdvxm"):
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

        pkt = WrappedRedvoxPacketM.from_compressed_bytes(raw_bytes)
        si = pkt.get_station_information()
        result["station_id"] = str(si.get_id() or "unknown")
        result["device_make"] = str(si.get_make() or "")
        result["device_model"] = str(si.get_model() or "")
        result["os_version"] = str(si.get_os_version() or "")

        ti = pkt.get_timing_information()
        start_us = float(ti.get_packet_start_mach_timestamp() or ti.get_packet_start_os_timestamp() or 0.0)
        if start_us > 0:
            result["start_utc"] = datetime.fromtimestamp(start_us / 1e6, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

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
            result["station_id"] = str(pkt900.redvox_id() or "unknown")
            result["device_make"] = str(pkt900.device_make() or "")
            result["device_model"] = str(pkt900.device_model() or "")
            result["os_version"] = str(pkt900.device_os_version() or "")
            start_us = float(pkt900.app_file_start_timestamp_machine() or 0.0)
            if start_us > 0:
                result["start_utc"] = datetime.fromtimestamp(start_us / 1e6, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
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

    return result


def _render_waveform_and_spectrogram(samples: np.ndarray, sr: float, title: str):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), dpi=120, facecolor="#0b1120")
    t = np.arange(samples.size, dtype=np.float64) / max(sr, 1.0)
    axes[0].set_facecolor("#111827")
    axes[0].plot(t, samples, color="#38bdf8", linewidth=0.7)
    axes[0].set_title(f"Acoustic Waveform — {title}", color="#f8fafc", fontsize=11)
    axes[0].set_xlabel("Time (s)", color="#cbd5e1", fontsize=9)
    axes[0].set_ylabel("Amplitude", color="#cbd5e1", fontsize=9)
    axes[0].tick_params(colors="#94a3b8")
    axes[0].grid(alpha=0.2, color="#475569")

    axes[1].set_facecolor("#111827")
    if samples.size >= 64 and sr > 0:
        nfft = min(512, max(64, 1 << int(np.floor(np.log2(samples.size // 2 or 64)))))
        axes[1].specgram(samples, NFFT=nfft, Fs=sr, noverlap=nfft // 2, cmap="magma")
        axes[1].set_title("Power Spectrogram", color="#f8fafc", fontsize=11)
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
        page_title="RedVox Next-Gen Platform (Streamlit + Railway)",
        page_icon="🎙️",
        layout="wide",
    )

    st.title("🎙️ RedVox Next-Gen Acoustic, Sensor Array & ML Platform")
    st.caption(
        "Standalone RedVox SDK packet inspector paired live over HTTPS with your full "
        "Railway Django + ONNX Runtime INT8 + Passive Auto-Ingest + Quantum deployment."
    )

    with st.sidebar:
        st.header("🌐 Live Railway Backend (HTTPS)")
        railway_url = st.text_input("Railway App URL", value=DEFAULT_RAILWAY_URL).strip().rstrip("/")
        ok_info, info_data = _fetch_json(railway_url, "/api/info/")
        if ok_info:
            st.success("Connected over HTTPS")
            st.json(
                {
                    "status": info_data.get("status", "ok"),
                    "sdk_version": info_data.get("sdk_version", info_data.get("version", "live")),
                    "url": railway_url,
                }
            )
        else:
            st.warning(f"Railway sleeping or unreachable: {info_data}")
            st.caption("Free-plan Railway instances wake automatically on first request.")

        st.divider()
        st.subheader("🚀 Launch Full HTTPS Studios")
        for label, route in [
            ("Main Dashboard", "/"),
            ("Multi-Device Audio Sync", "/nextgen/"),
            ("Passive Auto-Ingest", "/passive-ingest/"),
            ("Selective / RedPandas / PDF", "/selective-studio/"),
            ("ML, Voice & Quantum Studio", "/ml-studio/"),
            ("3D Vector-Tile GIS Map", "/map/"),
            ("RedVox Cloud Sync (2015–2026+)", "/cloud/"),
            ("OpenAPI / Swagger Docs", "/swagger/"),
        ]:
            st.link_button(label, f"{railway_url}{route}", use_container_width=True)

    tab_local, tab_railway, tab_ml, tab_deploy = st.tabs(
        [
            "🎧 Packet Inspector (.rdvxm / .rdvxz)",
            "📡 Live Railway Catalog & Passive Ingest",
            "🧠 Live ONNX ML Router & Quantum QAOA",
            "🐳 Deployment Links & Architecture",
        ]
    )

    with tab_local:
        st.subheader("Inspect & Play RedVox Packets Directly in Streamlit")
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
                parsed = _parse_redvox_packet(raw_bytes, fname)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Station ID", parsed["station_id"])
                c2.metric("Format", parsed["api_version"])
                c3.metric("Sample Rate", f"{parsed['sample_rate_hz']:.1f} Hz")
                c4.metric("Duration", f"{parsed['duration_s']:.2f} s")

                st.caption(
                    f"**File:** `{parsed['filename']}` | **Start:** {parsed['start_utc'] or 'N/A'} | "
                    f"**Device:** {parsed['device_make']} {parsed['device_model']} {parsed['os_version']}"
                )

                audio = parsed["audio"]
                if audio.size > 0 and parsed["sample_rate_hz"] > 0:
                    wav_data = _pcm16_wav_bytes(audio, parsed["sample_rate_hz"])
                    if wav_data:
                        a_col, dl_col = st.columns([3, 1])
                        a_col.audio(wav_data, format="audio/wav")
                        dl_col.download_button(
                            "⬇️ Download WAV",
                            data=wav_data,
                            file_name=f"{Path(fname).stem}.wav",
                            mime="audio/wav",
                            use_container_width=True,
                        )
                    fig = _render_waveform_and_spectrogram(audio, parsed["sample_rate_hz"], fname)
                    st.pyplot(fig, clear_figure=True)
                else:
                    st.info("This packet contains no microphone/audio samples.")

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
                                "UTC": it.get("start_iso") or it.get("start_utc"),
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
- **GitHub Repository:** [https://github.com/JayM3141/redvox-python-sdk](https://github.com/JayM3141/redvox-python-sdk)
- **Docker Hub (Multi-Arch `linux/amd64`, `linux/arm64`):** `jaymcarthur510/redvox-python-sdk:latest`
- **GitHub Container Registry (GHCR):** `ghcr.io/jaym3141/redvox-python-sdk:latest`
"""
        )
        st.code(
            "docker pull jaymcarthur510/redvox-python-sdk:latest\n"
            "docker run -d --name redvox -p 8000:8000 -v redvox_data:/data jaymcarthur510/redvox-python-sdk:latest",
            language="bash",
        )


if __name__ == "__main__":
    main()
