"""
Comprehensive Verification Suite for RedVox Platform Upgrades:
  1. Persistent UserAppProfile, Unified Single Login across pages, Multi-Station IDs & Custom Date Format
  2. Dynamic Data-Driven & Future-Proof Years (2026, 2028, 2030, 2040+)
  3. All 10 RedVox-Extensibility Audio Enhancement Plugins (EV Audio DSP, REPET, Order-16 LPC, FastICA/EASI, WWZ)
  4. Standalone Audio Enhancer Control Panel (A/B WAV, Sequential Merge, Isolated EnhancedAudioTranscript)
  5. Multi-Speaker (>2 Speakers) Diarization & Enrolled VoiceProfile Identity Tracking
  6. Interactive 2D/3D Signal Analysis Studio (Multi-file, 80 Hz Browser Playback, ZIP/Collage/Heatmap/PDF Exports)
  7. AI LLM NLP/NLU Executive Summary & Succinct 4-Page Customizable Holistic PDF Reports
  8. Date-Optional Cloud Sync Discovery & Interactive Multi-Language Swagger/SDK Explorer on /cloud/
"""

from __future__ import annotations

import io
import json
import tempfile
import wave
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from .ai_summary_engine import generate_ai_executive_summary
from .models import AudioTranscript, EnhancedAudioTranscript, MonitoredStation, UserAppProfile, VoiceProfile
from .plugin_engine import compute_enhancement_metrics, get_plugin_registry
from .profile_settings import (
    compute_data_driven_years,
    format_timestamp_with_pattern,
    get_or_create_profile,
    parse_user_datetime,
    save_cloud_auth_to_profile,
)
from .transcription_engine import diarize_segments
from .voice_intelligence import _extract_speaker_embedding_192, extract_non_accent_voice_profile


def _make_test_rdvxm(
    out_dir: Path,
    station_id: str,
    start_epoch_s: float,
    sr: float = 8000.0,
    duration_s: float = 2.0,
    f0: float = 220.0,
    include_sensors: bool = True,
    make: str = "Google",
    model: str = "Pixel 9 Pro",
) -> Path:
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(abs(hash((station_id, int(start_epoch_s)))) % (2 ** 31))
    sig = (
        0.35 * np.sin(2.0 * np.pi * f0 * t)
        + 0.18 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
        + 0.08 * np.sin(2.0 * np.pi * 637.0 * t)  # tonal fan interference
        + rng.normal(0.0, 0.03, size=n)
    ).astype(np.float32)

    start_us = start_epoch_s * 1e6
    pkt = WrappedRedvoxPacketM.new()
    pkt.set_api(1000.0)
    pkt.get_station_information().set_id(station_id).set_uuid(f"uuid-{station_id}").set_make(make).set_model(model)
    pkt.get_timing_information().set_packet_start_mach_timestamp(start_us)
    pkt.get_timing_information().set_packet_end_mach_timestamp((start_epoch_s + duration_s) * 1e6)

    sensors = pkt.get_sensors()
    aud = sensors.new_audio()
    aud.set_sample_rate(sr).set_first_sample_timestamp(start_us).set_sensor_description("Primary Mic")
    aud.get_samples().set_values(sig)

    if include_sensors:
        n_aux = max(10, int(duration_s * 10))
        ts_aux = (start_epoch_s + np.arange(n_aux) / 10.0) * 1e6
        baro = sensors.new_pressure()
        baro.set_sensor_description("Barometer")
        baro.get_timestamps().set_timestamps(ts_aux)
        baro.get_samples().set_values(101.3 + 0.02 * np.sin(np.linspace(0, 6, n_aux)))

        acc = sensors.new_accelerometer()
        acc.set_sensor_description("Accelerometer")
        acc.get_timestamps().set_timestamps(ts_aux)
        acc.get_x_samples().set_values(0.1 * np.cos(np.linspace(0, 6, n_aux)))
        acc.get_y_samples().set_values(0.05 * np.sin(np.linspace(0, 6, n_aux)))
        acc.get_z_samples().set_values(9.81 + 0.03 * np.sin(np.linspace(0, 6, n_aux)))

        loc = sensors.new_location()
        loc.set_sensor_description("GPS")
        loc.get_timestamps().set_timestamps(ts_aux[:5])
        loc.get_latitude_samples().set_values(np.linspace(21.296, 21.297, 5))
        loc.get_longitude_samples().set_values(np.linspace(-157.817, -157.816, 5))
        loc.get_altitude_samples().set_values(np.linspace(15.0, 18.0, 5))

    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{station_id}_{int(round(start_us))}.rdvxm"
    return Path(pkt.write_compressed_to_file(str(out_dir), filename=fname))


class RedVoxPlatformUpgradesTests(TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.media_dir = Path(self._tmp.name)
        self._override = override_settings(MEDIA_ROOT=self.media_dir)
        self._override.enable()

    def tearDown(self):
        self._override.disable()
        self._tmp.cleanup()

    def test_custom_date_formatting_and_redvox_unix_filename(self):
        # Exact user example: 1921929064_1791672447852734 -> DD-MM-YYYY-HHmmss
        formatted = format_timestamp_with_pattern("1921929064_1791672447852734", "DD-MM-YYYY-HHmmss")
        self.assertRegex(formatted, r"^\d{2}-\d{2}-\d{4}-\d{6}$")
        # Epoch 1791672447.852734 is 2026-10-10 22:47:27 UTC
        self.assertEqual(formatted, "10-10-2026-224727")
        parsed_s = parse_user_datetime(formatted, "DD-MM-YYYY-HHmmss")
        self.assertIsNotNone(parsed_s)
        self.assertAlmostEqual(parsed_s, 1791672447.0, delta=1.0)

        # API endpoint preview check
        resp = self.client.get(reverse("api_profile_format_timestamp"), {
            "value": "1921929064_1791672447852734",
            "date_format": "DD-MM-YYYY-HHmmss",
        })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["formatted"], "10-10-2026-224727")

    def test_persistent_profile_unified_auth_and_future_years(self):
        # Save custom profile settings, multi-station IDs, and custom report fields
        r_save = self.client.post(
            reverse("api_profile_settings"),
            json.dumps({
                "date_format": "DD-MM-YYYY-HHmmss",
                "station_ids": "1637681016, 1637681017, 1921929064",
                "custom_report_fields": {
                    "project_title": "Room Array Acoustic Study",
                    "analyst_name": "Dr. J. McArthur",
                    "extra_fields": [{"label": "Array Geometry", "value": "4-Corner 3D"}],
                },
            }),
            content_type="application/json",
        )
        self.assertEqual(r_save.status_code, 200)
        prof_data = r_save.json()["profile"]
        self.assertEqual(prof_data["station_ids"], ["1637681016", "1637681017", "1921929064"])
        self.assertEqual(prof_data["custom_report_fields"]["project_title"], "Room Array Acoustic Study")
        # All 3 saved stations auto-synced into MonitoredStation for passive auto-transcription
        self.assertEqual(MonitoredStation.objects.count(), 3)

        # Persist unified login + future years (2028, 2030, 2040)
        save_cloud_auth_to_profile(
            username="jay.mcarthur.01@gmail.com",
            password="secret-password",
            auth_token="v2.public.testtoken1234567890",
            host="redvox.io",
            station_ids=["1637681016", "1637681017"],
            discovered_years=[2026, 2028, 2030, 2040],
            is_connected=True,
        )
        # New client session automatically hydrates unified login via middleware!
        r_cat = self.client.get(reverse("api_audio_catalog"))
        self.assertEqual(r_cat.status_code, 200)
        d_cat = r_cat.json()
        self.assertTrue(d_cat["cloud_authenticated"])
        self.assertEqual(d_cat["cloud_username"], "jay.mcarthur.01@gmail.com")

        # Data-driven future-proof years reflect 2026, 2028, 2030, 2040 dynamically
        yrs = compute_data_driven_years()
        for fy in (2026, 2028, 2030, 2040):
            self.assertIn(fy, yrs["data_years"])
            self.assertIn(fy, yrs["selectable_years"])

        # Unified logout disconnects globally
        r_out = self.client.post(reverse("api_profile_logout"), "{}", content_type="application/json")
        self.assertEqual(r_out.status_code, 200)
        self.assertFalse(r_out.json()["profile"]["is_connected"])

    def test_all_extensibility_audio_enhancement_plugins(self):
        reg = get_plugin_registry()
        sr = 8000.0
        t = np.arange(int(sr * 2.0), dtype=np.float64) / sr
        rng = np.random.default_rng(7)
        sig = (
            0.35 * np.sin(2.0 * np.pi * 240.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t))
            + 0.15 * np.sin(2.0 * np.pi * 637.0 * t)
            + rng.normal(0.0, 0.06, size=t.size)
        ).astype(np.float32)

        transform_ids = [
            "ev_wiener_spectral_subtractor",
            "ev_multi_iter_speech_enhancer",
            "ev_wiener_vad_eq",
            "ev_tonal_repet_mmse_transient",
            "ev_dynamics_compression_eq",
            "ev_aggressive_lpc_extractor",
            "ev_memory_efficient_chunked",
            "ev_master_enhancer_chain",
            "fastica_easi_bss",
        ]
        for pid in transform_ids:
            plug = reg.get(pid)
            self.assertIsNotNone(plug, f"Plugin {pid} missing from registry")
            res = reg.run_pipeline(sig, sr, [{"plugin_id": pid, "params": {}}])
            out = res["processed_samples"]
            self.assertEqual(out.size, sig.size, f"Length mismatch for {pid}")
            self.assertTrue(np.all(np.isfinite(out)), f"Non-finite output for {pid}")
            self.assertTrue(res["provenance_sha256"])

        # Test EASI algorithm variant explicitly
        easi_res = reg.run_pipeline(sig, sr, [{"plugin_id": "fastica_easi_bss", "params": {"algorithm": "easi"}}])
        self.assertTrue(np.all(np.isfinite(easi_res["processed_samples"])))

        # Test Vibroacoustic & WWZ Feature Extractor
        feats = reg.run_feature_plugin("vibroacoustic_wwz_metrics", sig, sr)
        for key in ("rms_dbfs", "dba_relative", "spl_est_db", "sones_loudness", "crest_factor_db", "wwz_peak_hz"):
            self.assertIn(key, feats)

        # Verify enhancement comparison metrics
        m = compute_enhancement_metrics(sig, easi_res["processed_samples"], sr)
        self.assertIn("snr_delta_db", m)
        self.assertEqual(len(m["output_sha256"]), 64)

    def test_standalone_audio_enhancer_sequential_merge_and_isolated_transcript(self):
        # Verify Audio Enhancer page loads
        r_page = self.client.get(reverse("audio_enhancer"))
        self.assertEqual(r_page.status_code, 200)

        # Create 2 sequential .rdvxm files
        base_s = datetime(2026, 8, 12, 10, 0, 0, tzinfo=timezone.utc).timestamp()
        p1 = _make_test_rdvxm(self.media_dir / "src", "1637681016", base_s, sr=8000.0, duration_s=1.5)
        p2 = _make_test_rdvxm(self.media_dir / "src", "1637681016", base_s + 1.5, sr=8000.0, duration_s=1.5)

        u1 = SimpleUploadedFile(p1.name, p1.read_bytes(), content_type="application/octet-stream")
        u2 = SimpleUploadedFile(p2.name, p2.read_bytes(), content_type="application/octet-stream")

        r_proc = self.client.post(reverse("api_enhancer_process"), {
            "files": [u1, u2],
            "merge_sequential": "true",
            "gap_mode": "skip",
            "plugins_json": json.dumps([
                {"plugin_id": "ev_tonal_repet_mmse_transient", "enabled": True, "params": {"mmse_iterations": 1}},
                {"plugin_id": "ev_dynamics_compression_eq", "enabled": True, "params": {}},
            ]),
        })
        self.assertEqual(r_proc.status_code, 200, r_proc.content)
        d = r_proc.json()
        self.assertTrue(d["success"])
        self.assertTrue(d["is_merged"])
        self.assertEqual(d["file_count"], 2)
        self.assertAlmostEqual(d["duration_s"], 3.0, delta=0.25)

        # Export merged enhanced WAV and ZIP bundle
        uid = d["session_uid"]
        r_wav = self.client.get(reverse("api_enhancer_export", args=[uid, "wav"]))
        self.assertEqual(r_wav.status_code, 200)
        self.assertTrue(r_wav.content.startswith(b"RIFF"))

        r_zip = self.client.get(reverse("api_enhancer_export", args=[uid, "zip"]))
        self.assertEqual(r_zip.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            names = zf.namelist()
            self.assertIn("merged_enhanced.wav", names)
            self.assertIn("SHA256SUMS.txt", names)

        # Transcribe enhanced audio -> MUST save to EnhancedAudioTranscript and NEVER duplicate master AudioTranscript!
        master_before = AudioTranscript.objects.count()
        r_tr = self.client.post(
            reverse("api_enhancer_transcribe"),
            json.dumps({"session_uid": uid}),
            content_type="application/json",
        )
        self.assertEqual(r_tr.status_code, 200, r_tr.content)
        dt = r_tr.json()
        self.assertTrue(dt["success"])
        self.assertTrue(dt["isolated_from_master_log"])
        self.assertEqual(EnhancedAudioTranscript.objects.count(), 1)
        self.assertEqual(AudioTranscript.objects.count(), master_before)

    def test_multi_speaker_more_than_two_and_voice_profile_tracking(self):
        sr = 8000
        dur = 10.0
        t = np.arange(int(sr * dur), dtype=np.float64) / sr
        sig = np.zeros_like(t)

        def _synth_voice(t_vec, f0, f1, f2):
            env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 3.2 * t_vec)
            out = np.zeros_like(t_vec)
            for k in range(1, 14):
                fk = k * f0
                if fk >= 3600:
                    break
                g = np.exp(-0.5 * ((fk - f1) / 110.0) ** 2) + 0.6 * np.exp(-0.5 * ((fk - f2) / 180.0) ** 2)
                out += g * np.sin(2.0 * np.pi * fk * t_vec)
            return (0.65 * env * out / max(float(np.max(np.abs(out))), 1e-6)).astype(np.float32)

        # 4 distinctly different speakers (105 Hz, 175 Hz, 260 Hz, 355 Hz)
        specs = [
            (0.2, 2.0, 105.0, 420.0, 1050.0, "Alpha_Voice"),
            (2.5, 4.3, 175.0, 620.0, 1550.0, "Beta_Voice"),
            (4.8, 6.6, 260.0, 820.0, 2150.0, None),
            (7.1, 8.9, 355.0, 980.0, 2750.0, None),
        ]
        raw_segs = []
        for s0, s1, f0, f1, f2, prof_name in specs:
            i0, i1 = int(s0 * sr), int(s1 * sr)
            chunk = _synth_voice(t[i0:i1] - s0, f0, f1, f2)
            sig[i0:i1] = chunk
            raw_segs.append({"start_s": s0, "end_s": s1, "text": f"Utterance {f0}Hz", "confidence": 0.9})
            if prof_name:
                emb, eng = _extract_speaker_embedding_192(chunk, float(sr))
                fp = extract_non_accent_voice_profile(chunk, float(sr))
                VoiceProfile.objects.create(
                    profile_name=prof_name,
                    speaker_code=prof_name.upper(),
                    embedding_engine=eng,
                    embedding_json=[float(v) for v in emb],
                    forensic_profile_json=fp,
                )

        diar_segs, summaries, eng_name = diarize_segments(sig.astype(np.float32), sr, raw_segs, max_speakers=12)
        self.assertGreaterEqual(len(summaries), 3, f"Expected >=3 distinct speakers, got {summaries}")
        self.assertEqual(eng_name, "spectral_cluster+voice_profile_tracking")
        matched_names = {s.get("matched_profile_name") for s in summaries if s.get("matched_profile_name")}
        self.assertIn("Alpha_Voice", matched_names)
        self.assertIn("Beta_Voice", matched_names)

    def test_interactive_signal_analysis_80hz_playback_and_all_exports(self):
        # Create an 80 Hz infrasound .rdvxm AND an 8000 Hz multi-sensor .rdvxm
        base_s = datetime(2026, 9, 15, 14, 0, 0, tzinfo=timezone.utc).timestamp()
        p_80 = _make_test_rdvxm(self.media_dir / "src", "1921929064", base_s, sr=80.0, duration_s=3.0, f0=12.0)
        p_8k = _make_test_rdvxm(self.media_dir / "src", "1637681016", base_s + 1.0, sr=8000.0, duration_s=2.0, f0=440.0)

        u1 = SimpleUploadedFile(p_8k.name, p_8k.read_bytes(), content_type="application/octet-stream")
        u2 = SimpleUploadedFile(p_80.name, p_80.read_bytes(), content_type="application/octet-stream")

        r_an = self.client.post(reverse("api_analysis_interactive"), {"files": [u1, u2]})
        self.assertEqual(r_an.status_code, 200, r_an.content)
        data = r_an.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["file_count"], 2)
        sid = data["session_id"]

        # Verify browser-playable WAV rate is >= 8000 Hz even for the 80 Hz packet!
        f_80 = next(f for f in data["files"] if f["metadata"]["station_id"] == "1921929064")
        self.assertTrue(f_80["audio_url"].endswith(".wav"))
        self.assertGreaterEqual(f_80["metadata"]["wav_sample_rate_hz"], 8000)

        # Verify 2D/3D spectrogram, correlation heatmap, 3D spatial & ML events present
        f_8k = next(f for f in data["files"] if f["metadata"]["station_id"] == "1637681016")
        self.assertTrue(len(f_8k["spectrogram"]["z_db"]) > 0)
        self.assertGreaterEqual(len(f_8k["correlation"]["labels"]), 2)
        self.assertTrue(len(f_8k["spatial_3d"]) > 0)

        # Test all 4 visual/report exports: Heatmap PNG, ZIP of separate PNGs, Single Collage PNG, AI PDF Report
        r_hm = self.client.get(reverse("api_analysis_heatmap_png"), {"session_id": sid, "colorscale": "Plasma"})
        self.assertEqual(r_hm.status_code, 200)
        self.assertTrue(r_hm.content.startswith(b"\x89PNG"))

        r_zip = self.client.get(reverse("api_analysis_export_zip"), {"session_id": sid, "colorscale": "Viridis"})
        self.assertEqual(r_zip.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            names = zf.namelist()
            self.assertIn("01_waveform.png", names)
            self.assertIn("03_spectrogram_2d.png", names)
            self.assertIn("05_correlation_heatmap.png", names)

        r_col = self.client.get(reverse("api_analysis_export_collage"), {"session_id": sid, "colorscale": "Turbo"})
        self.assertEqual(r_col.status_code, 200)
        self.assertTrue(r_col.content.startswith(b"\x89PNG"))

        r_pdf = self.client.get(reverse("api_analysis_export_pdf"), {"session_id": sid, "colorscale": "Magma"})
        self.assertEqual(r_pdf.status_code, 200)
        self.assertTrue(r_pdf.content.startswith(b"%PDF-"))
        self.assertGreater(len(r_pdf.content), 8000)

    def test_ai_nlu_executive_summary_and_cloud_page_multilang_swagger(self):
        summary = generate_ai_executive_summary({
            "scope": "range",
            "file_count": 4,
            "stations": ["1637681016", "1637681017"],
            "devices": ["Google Pixel 9 Pro"],
            "total_duration_s": 120.5,
            "sample_rate_hz": 48000.0,
            "mean_rms_db": -24.3,
            "mean_dominant_freq_hz": 512.0,
            "sensor_types": ["audio", "pressure", "accelerometer"],
            "ml_event_frequencies": [{"label": "Speech", "occurrences": 14, "max_confidence": 0.94}],
            "strong_correlations": [{"sensor_a": "audio", "sensor_b": "accelerometer_z", "r": 0.78}],
            "speakers": [{"speaker": "Alpha (SPEAKER_01)", "turn_count": 5, "matched_profile_name": "Alpha"}],
            "geolocated_points": 4,
            "custom_fields": {"project_title": "Acoustic Profiling"},
        }, allow_external_llm=False)
        self.assertIn("Acoustic Profiling", summary["overview"])
        self.assertTrue(any("Speech" in b for b in summary["bullets"]))

        # Verify /cloud/ renders interactive Swagger UI & all required multi-language SDK tabs
        r_cloud = self.client.get(reverse("cloud"))
        self.assertEqual(r_cloud.status_code, 200)
        html = r_cloud.content.decode("utf-8")
        for kw in ("Swagger", "Python", "cURL", "Node.js", "Julia", "Go", "Rust", "Java", "C#", "text-align: center"):
            self.assertIn(kw, html)

    def test_date_optional_cloud_sync_discovers_bounds(self):
        from redvox.cloud.config import RedVoxConfig
        from .cloud_audio_sync import sync_cloud_audio

        pkt_path = _make_test_rdvxm(
            self.media_dir / "src", "20269001",
            datetime(2028, 3, 10, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
            sr=8000.0, duration_s=1.0,
        )
        pkt_bytes = pkt_path.read_bytes()

        fake_sess = SimpleNamespace(
            id="20269001",
            timing=SimpleNamespace(
                first_data_dt=lambda: datetime(2028, 3, 10, 12, 0, 0, tzinfo=timezone.utc),
                last_data_dt=lambda: datetime(2028, 3, 10, 12, 1, 0, tzinfo=timezone.utc),
            ),
        )
        mock_client = MagicMock()
        mock_client.request_session_models.return_value = SimpleNamespace(sessions=[fake_sess])
        mock_client.request_data_range.return_value = SimpleNamespace(
            signed_urls=[f"https://s3.amazonaws.com/rdvxdata/2028/03/10/{pkt_path.name}?X-Amz-Algorithm=AWS4"]
        )
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_client
        mock_cm.__exit__.return_value = False

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = pkt_bytes

        cfg = RedVoxConfig.from_auth_token("tok-123", protocol="https", host="redvox.io", port=8080)
        with patch("redvox.cloud.client.cloud_client", return_value=mock_cm), \
             patch("viewer.cloud_audio_sync.requests.get", return_value=mock_resp):
            # Call sync_cloud_audio with NO year, NO start, NO end!
            res = sync_cloud_audio(cfg, station_ids=["20269001"])
            self.assertEqual(res["downloaded_files"], 1)
            self.assertTrue(res["start_iso"].startswith("2028-03-10"))

    def test_device_orientation_3d_ahrs_fusion_posture_and_png(self):
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM
        from .device_orientation_engine import infer_device_orientation, render_3d_phone_matplotlib_png
        from .holistic_processor import extract_holistic_packet_data

        sr = 8000.0
        dur = 4.0
        start_s = datetime(2026, 10, 1, 9, 0, 0, tzinfo=timezone.utc).timestamp()
        start_us = start_s * 1e6
        n_imu = 80
        t_imu = np.linspace(0.0, dur, n_imu)
        ts_imu = (start_s + t_imu) * 1e6

        # Smooth rotation from Face-Up Flat (0..1.5s) -> Upright Portrait (2.5..4.0s)
        theta = np.clip((t_imu - 1.5) / 1.0, 0.0, 1.0) * (np.pi / 2.0)
        ax = np.zeros(n_imu)
        ay = 9.81 * np.sin(theta)
        az = 9.81 * np.cos(theta)
        wx = np.gradient(theta, t_imu)
        wy = np.zeros(n_imu)
        wz = np.zeros(n_imu)

        pkt = WrappedRedvoxPacketM.new()
        pkt.set_api(1000.0)
        pkt.get_station_information().set_id("20268801").set_uuid("uuid-ori").set_make("Google").set_model("Pixel 9 Pro")
        pkt.get_timing_information().set_packet_start_mach_timestamp(start_us)
        pkt.get_timing_information().set_packet_end_mach_timestamp((start_s + dur) * 1e6)
        s = pkt.get_sensors()
        aud = s.new_audio()
        aud.set_sample_rate(sr).set_first_sample_timestamp(start_us)
        aud.get_samples().set_values(np.zeros(int(sr * dur), dtype=np.float32))

        acc = s.new_accelerometer()
        acc.get_timestamps().set_timestamps(ts_imu)
        acc.get_x_samples().set_values(ax)
        acc.get_y_samples().set_values(ay)
        acc.get_z_samples().set_values(az)

        gyr = s.new_gyroscope()
        gyr.get_timestamps().set_timestamps(ts_imu)
        gyr.get_x_samples().set_values(wx)
        gyr.get_y_samples().set_values(wy)
        gyr.get_z_samples().set_values(wz)

        mag = s.new_magnetometer()
        mag.get_timestamps().set_timestamps(ts_imu)
        mag.get_x_samples().set_values(np.full(n_imu, 25.0))
        mag.get_y_samples().set_values(np.full(n_imu, 5.0))
        mag.get_z_samples().set_values(np.full(n_imu, -40.0))

        ori_dir = self.media_dir / "ori"
        ori_dir.mkdir(parents=True, exist_ok=True)
        out_p = Path(pkt.write_compressed_to_file(str(ori_dir), filename="20268801_ori.rdvxm"))
        hol = extract_holistic_packet_data(out_p)
        ori = infer_device_orientation(hol)
        self.assertTrue(ori["available"])
        self.assertIn("gyroscope", ori["sensors_used"])
        self.assertIn("accelerometer", ori["sensors_used"])
        self.assertIn("magnetometer", ori["sensors_used"])
        self.assertIn("Face-Up", ori["placement_series"][0])
        self.assertIn("Portrait", ori["placement_series"][-1])
        self.assertGreater(ori["tilt_deg"][-1] - ori["tilt_deg"][0], 55.0)
        self.assertGreaterEqual(ori["summary"]["handling_event_count"], 1)

        png = render_3d_phone_matplotlib_png(ori, time_s=2.0)
        self.assertTrue(png.startswith(b"\x89PNG"))

        # Feature plugin check
        reg = get_plugin_registry()
        feats = reg.run_feature_plugin("device_orientation_pose", hol["audio_samples"], sr, sensor_data=hol["ml_sensor_data"])
        self.assertEqual(feats["orientation_available"], 1.0)

    def test_enf_50hz_60hz_fluctuations_discontinuity_and_cross_file_correlation(self):
        from .enf_engine import compute_cross_file_enf_correlation, extract_enf_fluctuations

        sr = 8000.0
        dur = 10.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        rng = np.random.default_rng(123)

        # 50 Hz mains ENF drifting smoothly + sudden +130 mHz splice discontinuity at t = 5.0s
        f_inst_50 = 49.97 + 0.04 * np.sin(2.0 * np.pi * 0.12 * t) + np.where(t >= 5.0, 0.13, 0.0)
        phase_50 = 2.0 * np.pi * np.cumsum(f_inst_50) / sr
        sig_50 = (
            0.25 * np.sin(phase_50)
            + 0.15 * np.sin(2.0 * phase_50)
            + 0.08 * np.sin(3.0 * phase_50)
            + rng.normal(0.0, 0.04, size=n)
        ).astype(np.float32)

        res50 = extract_enf_fluctuations(sig_50, sr)
        self.assertTrue(res50["available"])
        self.assertTrue(res50["detected"])
        self.assertEqual(res50["nominal_hz"], 50)
        self.assertAlmostEqual(res50["summary"]["mean_hz"], 50.035, delta=0.06)
        self.assertGreaterEqual(res50["summary"]["peak_harmonic_snr_db"], 10.0)
        self.assertGreaterEqual(res50["summary"]["discontinuity_count"], 1)

        # Second device recording the exact same 50 Hz ENF trajectory (different background noise)
        sig_50_b = (
            0.22 * np.sin(phase_50 + 0.4)
            + 0.14 * np.sin(2.0 * phase_50 + 0.8)
            + rng.normal(0.0, 0.05, size=n)
        ).astype(np.float32)
        res50_b = extract_enf_fluctuations(sig_50_b, sr)
        xcorr = compute_cross_file_enf_correlation([
            {"filename": "devA.rdvxm", "metadata": {"station_id": "A"}, "enf": res50},
            {"filename": "devB.rdvxm", "metadata": {"station_id": "B"}, "enf": res50_b},
        ])
        self.assertEqual(len(xcorr), 1)
        self.assertGreaterEqual(xcorr[0]["pearson_r"], 0.75)

        # 60 Hz mains ENF auto-detection
        f_inst_60 = 60.02 - 0.03 * np.cos(2.0 * np.pi * 0.1 * t)
        phase_60 = 2.0 * np.pi * np.cumsum(f_inst_60) / sr
        sig_60 = (0.25 * np.sin(phase_60) + 0.12 * np.sin(2.0 * phase_60) + rng.normal(0.0, 0.03, size=n)).astype(np.float32)
        res60 = extract_enf_fluctuations(sig_60, sr)
        self.assertTrue(res60["detected"])
        self.assertEqual(res60["nominal_hz"], 60)

        # 80 Hz infrasound cleanly reports sub-Nyquist unavailability
        res80 = extract_enf_fluctuations(np.zeros(400, dtype=np.float32), 80.0)
        self.assertFalse(res80["available"])

        # Feature plugin check
        reg = get_plugin_registry()
        feats = reg.run_feature_plugin("enf_forensic_fluctuations", sig_50, sr)
        self.assertEqual(feats["enf_detected"], 1.0)
        self.assertEqual(feats["enf_nominal_hz"], 50.0)

    def test_signal_analysis_orientation_enf_exports_redpandas_and_pdf(self):
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM
        from .audio_engine import parse_packet_metadata
        from .redpandas_engine import build_redpandas_master_and_merged_sensors

        sr = 8000.0
        dur = 5.0
        start_s = datetime(2026, 10, 5, 11, 0, 0, tzinfo=timezone.utc).timestamp()
        start_us = start_s * 1e6
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        sig = (0.3 * np.sin(2.0 * np.pi * 50.02 * t) + 0.15 * np.sin(2.0 * np.pi * 100.04 * t) + 0.1 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

        pkt = WrappedRedvoxPacketM.new()
        pkt.set_api(1000.0)
        pkt.get_station_information().set_id("20267701").set_uuid("uuid-enf").set_make("Apple").set_model("iPhone 16")
        pkt.get_timing_information().set_packet_start_mach_timestamp(start_us)
        pkt.get_timing_information().set_packet_end_mach_timestamp((start_s + dur) * 1e6)
        s = pkt.get_sensors()
        aud = s.new_audio()
        aud.set_sample_rate(sr).set_first_sample_timestamp(start_us)
        aud.get_samples().set_values(sig)

        n_aux = 50
        ts_aux = (start_s + np.linspace(0, dur, n_aux)) * 1e6
        acc = s.new_accelerometer()
        acc.get_timestamps().set_timestamps(ts_aux)
        acc.get_x_samples().set_values(np.zeros(n_aux))
        acc.get_y_samples().set_values(np.full(n_aux, 0.2))
        acc.get_z_samples().set_values(np.full(n_aux, 9.8))
        gyr = s.new_gyroscope()
        gyr.get_timestamps().set_timestamps(ts_aux)
        gyr.get_x_samples().set_values(0.05 * np.sin(np.linspace(0, 4, n_aux)))
        gyr.get_y_samples().set_values(np.zeros(n_aux))
        gyr.get_z_samples().set_values(np.zeros(n_aux))
        baro = s.new_pressure()
        baro.get_timestamps().set_timestamps(ts_aux)
        baro.get_samples().set_values(101.3 + 0.01 * np.sin(np.linspace(0, 4, n_aux)))

        src_dir = self.media_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        p_file = Path(pkt.write_compressed_to_file(str(src_dir), filename="20267701_enf.rdvxm"))
        up = SimpleUploadedFile(p_file.name, p_file.read_bytes(), content_type="application/octet-stream")

        r_an = self.client.post(reverse("api_analysis_interactive"), {"files": [up]})
        self.assertEqual(r_an.status_code, 200, r_an.content)
        d = r_an.json()
        sid = d["session_id"]
        f0 = d["files"][0]
        self.assertTrue(f0["device_orientation"]["available"])
        self.assertTrue(f0["enf"]["available"])
        self.assertEqual(f0["enf"]["nominal_hz"], 50)

        # Standalone 3D Orientation PNG + ENF PNG + ZIP + 5-Page AI PDF exports
        r_ori = self.client.get(reverse("api_analysis_orientation_png"), {"session_id": sid, "time_s": "1.5"})
        self.assertEqual(r_ori.status_code, 200)
        self.assertTrue(r_ori.content.startswith(b"\x89PNG"))

        r_enf = self.client.get(reverse("api_analysis_enf_png"), {"session_id": sid})
        self.assertEqual(r_enf.status_code, 200)
        self.assertTrue(r_enf.content.startswith(b"\x89PNG"))

        r_zip = self.client.get(reverse("api_analysis_export_zip"), {"session_id": sid})
        self.assertEqual(r_zip.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            self.assertIn("07_device_orientation_3d.png", zf.namelist())
            self.assertIn("08_enf_fluctuations.png", zf.namelist())

        r_pdf = self.client.get(reverse("api_analysis_export_pdf"), {"session_id": sid})
        self.assertEqual(r_pdf.status_code, 200)
        self.assertTrue(r_pdf.content.startswith(b"%PDF-"))

        # RedPandas master & merged sensor DataFrames include Orientation & ENF columns
        meta = parse_packet_metadata(p_file)
        self.assertIsNotNone(meta)
        rp = build_redpandas_master_and_merged_sensors([meta], grid_hz=1.0, include_yamnet=False)
        for col in ("enf_nominal_hz", "enf_mean_hz", "enf_snr_db", "device_placement", "roll_deg_mean", "pitch_deg_mean", "tilt_deg_mean"):
            self.assertIn(col, rp["master_df"].columns)
        for col in ("roll_deg", "pitch_deg", "yaw_deg", "tilt_deg", "enf_hz", "enf_dev_mhz"):
            self.assertIn(col, rp["merged_sensors_df"].columns)

    def test_swagger_openapi_full_spec_no_basic_auth_and_working_login_route(self):
        # 1. Interactive Swagger UI renders cleanly without broken Django Login button
        r_ui = self.client.get("/swagger/")
        self.assertEqual(r_ui.status_code, 200)
        html = r_ui.content.decode("utf-8")
        self.assertIn("SwaggerUIBundle", html)
        self.assertIn("/swagger.json", html)
        self.assertNotIn("Django Login", html)

        # 2. OpenAPI 3.0.3 JSON exposes 60+ live operations & zero Basic Auth gate
        r_json = self.client.get("/swagger.json")
        self.assertEqual(r_json.status_code, 200)
        spec = r_json.json()
        self.assertEqual(spec["openapi"], "3.0.3")
        self.assertGreaterEqual(len(spec["paths"]), 60)
        self.assertEqual(spec.get("security"), [])
        self.assertIn("/api/analysis/interactive/", spec["paths"])
        self.assertIn("/api/settings/2fa/", spec["paths"])
        self.assertIn("/api/report/holistic_pdf/", spec["paths"])
        self.assertNotIn('"type": "basic"', r_json.content.decode("utf-8"))

        # 3. YAML schema, ReDoc & /accounts/login/ all return 200 (never 404!)
        r_yaml = self.client.get("/swagger.yaml")
        self.assertEqual(r_yaml.status_code, 200)
        self.assertIn("openapi: 3.0.3", r_yaml.content.decode("utf-8"))

        self.assertEqual(self.client.get("/redoc/").status_code, 200)
        self.assertEqual(self.client.get("/accounts/login/").status_code, 200)

    def test_settings_tab_account_password_reset_and_rfc6238_2fa(self):
        from .settings_catalog import compute_totp_code

        # Settings page renders with all 7 customisation tabs
        r_pg = self.client.get("/settings/")
        self.assertEqual(r_pg.status_code, 200)
        body = r_pg.content.decode("utf-8")
        for marker in ("User Profile", "2FA &amp; Security", "Appearance &amp; Colours", "PDF Report Customiser"):
            self.assertIn(marker, body)

        # Register local account, change password, request & confirm signed password reset
        r_reg = self.client.post(
            "/api/settings/account/",
            data=json.dumps({
                "action": "register",
                "username": "rv_tester",
                "email": "tester@redvox.test",
                "password": "InitialPassword123!",
                "display_name": "Dr. RedVox",
            }),
            content_type="application/json",
        )
        self.assertEqual(r_reg.status_code, 200, r_reg.content)

        r_chg = self.client.post(
            "/api/settings/password/change/",
            data=json.dumps({
                "current_password": "InitialPassword123!",
                "new_password": "ChangedPassword456!",
                "confirm_password": "ChangedPassword456!",
            }),
            content_type="application/json",
        )
        self.assertEqual(r_chg.status_code, 200, r_chg.content)

        r_req = self.client.post(
            "/api/settings/password/reset/",
            data=json.dumps({"step": "request", "email": "tester@redvox.test"}),
            content_type="application/json",
        )
        self.assertEqual(r_req.status_code, 200, r_req.content)
        reset_tok = r_req.json()["reset_token"]

        r_conf = self.client.post(
            "/api/settings/password/reset/",
            data=json.dumps({"step": "confirm", "reset_token": reset_tok, "new_password": "ResetPassword789!"}),
            content_type="application/json",
        )
        self.assertEqual(r_conf.status_code, 200, r_conf.content)

        # 2FA RFC 6238 TOTP Setup -> Verify -> Recovery Code Login -> Disable
        r_s2 = self.client.post("/api/settings/2fa/", data=json.dumps({"action": "setup"}), content_type="application/json")
        self.assertEqual(r_s2.status_code, 200)
        d2 = r_s2.json()
        secret_b32 = d2["secret_b32"]
        self.assertTrue(d2["otpauth_uri"].startswith("otpauth://totp/"))

        valid_code = compute_totp_code(secret_b32)
        r_v2 = self.client.post(
            "/api/settings/2fa/",
            data=json.dumps({"action": "verify", "code": valid_code}),
            content_type="application/json",
        )
        self.assertEqual(r_v2.status_code, 200, r_v2.content)
        rec_codes = r_v2.json()["recovery_codes"]
        self.assertEqual(len(rec_codes), 10)

        # Sign out then verify 2FA blocks login without code and succeeds with backup recovery code
        self.client.post("/api/settings/account/", data=json.dumps({"action": "logout"}), content_type="application/json")
        r_fail = self.client.post(
            "/api/settings/account/",
            data=json.dumps({"action": "login", "username": "rv_tester", "password": "ResetPassword789!", "totp_code": "000000"}),
            content_type="application/json",
        )
        self.assertEqual(r_fail.status_code, 401)

        r_ok = self.client.post(
            "/api/settings/account/",
            data=json.dumps({"action": "login", "username": "rv_tester", "password": "ResetPassword789!", "totp_code": rec_codes[0]}),
            content_type="application/json",
        )
        self.assertEqual(r_ok.status_code, 200, r_ok.content)
        self.assertEqual(r_ok.json()["profile"]["two_factor_recovery_remaining"], 9)

        # Disable 2FA cleanly
        r_dis = self.client.post(
            "/api/settings/2fa/",
            data=json.dumps({"action": "disable", "code": compute_totp_code(secret_b32)}),
            content_type="application/json",
        )
        self.assertEqual(r_dis.status_code, 200)
        self.assertFalse(r_dis.json()["two_factor_enabled"])

    def test_appearance_language_i18n_and_all_five_customizable_pdf_presets(self):
        # Save dark appearance + French UI language + custom forensic PDF template
        r_save = self.client.post(
            "/api/profile/settings/",
            data=json.dumps({
                "language_code": "fr",
                "appearance": {"theme_preset": "midnight", "accent_color": "#00e5ff", "dark_mode": True},
                "pdf_template": {
                    "preset_layout": "forensic_dossier",
                    "page_size": "a4",
                    "classification_banner": "RESTRICTED — LAB EVIDENCE",
                    "show_watermark": True,
                    "watermark_text": "LAB COPY",
                    "show_signature_block": True,
                    "prepared_by": "Dr. Tester",
                },
            }),
            content_type="application/json",
        )
        self.assertEqual(r_save.status_code, 200, r_save.content)

        # Verify dark theme CSS variables & French navigation appear across pages
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        home_html = r_home.content.decode("utf-8")
        self.assertIn("rv-dark-theme", home_html)
        self.assertIn("#00e5ff", home_html)
        self.assertIn("Paramètres &amp; Profil", home_html)

        # Verify live PNG preview + valid PDF output across ALL 5 distinct preset layouts
        for preset_id in ("executive_classic", "scientific_journal", "forensic_dossier", "minimalist_brief", "dark_telemetry"):
            r_png = self.client.get(f"/api/settings/pdf_preview/?format=png&preset_layout={preset_id}")
            self.assertEqual(r_png.status_code, 200, f"PNG preview failed for {preset_id}")
            self.assertTrue(r_png.content.startswith(b"\x89PNG"))

            r_pdf = self.client.get(f"/api/settings/pdf_preview/?format=pdf&preset_layout={preset_id}")
            self.assertEqual(r_pdf.status_code, 200, f"PDF preview failed for {preset_id}")
            self.assertTrue(r_pdf.content.startswith(b"%PDF-"))
            self.assertGreater(len(r_pdf.content), 8000)

        # Verify settings backup export & reset-to-defaults
        r_bk = self.client.get("/api/settings/backup/")
        self.assertEqual(r_bk.status_code, 200)
        self.assertTrue(r_bk.json()["success"])
        r_rst = self.client.post("/api/settings/backup/", data=json.dumps({"reset_defaults": True}), content_type="application/json")
        self.assertEqual(r_rst.status_code, 200)
        self.assertEqual(r_rst.json()["profile"]["language_code"], "en-GB")

    def test_specialised_ml_router_huggingface_local_models_and_self_rl(self):
        from unittest.mock import MagicMock

        # 1. Curated specialised model index is seeded with 18+ domain-specialised models
        r_idx = self.client.get("/api/ml-studio/routing/index/")
        self.assertEqual(r_idx.status_code, 200)
        d_idx = r_idx.json()
        self.assertGreaterEqual(d_idx["count"], 18)
        mids = {m["model_id"] for m in d_idx["models"]}
        self.assertIn("hf:MIT/ast-finetuned-audioset-10-10-0.4593", mids)
        self.assertIn("local:infrasound_cwt_cnn_onnx", mids)

        # 2. Save & verify HuggingFace token via mocked whoami-v2 endpoint (never leaks raw token)
        mock_whoami = MagicMock(status_code=200)
        mock_whoami.json.return_value = {"name": "redvox_researcher", "type": "user", "orgs": []}
        with patch("viewer.specialised_model_router.requests.get", return_value=mock_whoami):
            r_hf = self.client.post(
                "/api/ml-studio/routing/huggingface/config/",
                data=json.dumps({"token": "hf_test_secret_token_1234567890", "ml_routing_policy": "auto_rl"}),
                content_type="application/json",
            )
            self.assertEqual(r_hf.status_code, 200)
            dhf = r_hf.json()
            self.assertTrue(dhf["verified"])
            self.assertEqual(dhf["config"]["username"], "redvox_researcher")
            self.assertNotIn("hf_test_secret_token_1234567890", json.dumps(dhf))

        # 3. Register a local model & import a HuggingFace model (mocked metadata)
        local_onnx = self.media_dir / "custom_sensor.onnx"
        local_onnx.write_bytes(b"ONNX" + b"\x00" * 1024)
        r_loc = self.client.post(
            "/api/ml-studio/routing/local/register/",
            data=json.dumps({"local_path": str(local_onnx), "display_name": "Field Drone ONNX", "domain_specialty": "acoustic_event"}),
            content_type="application/json",
        )
        self.assertEqual(r_loc.status_code, 200)
        self.assertTrue(r_loc.json()["model"]["supports_offline"])

        mock_repo = MagicMock(status_code=200)
        mock_repo.json.return_value = {"id": "org/bio-whale-net", "pipeline_tag": "audio-classification", "downloads": 4200, "likes": 88, "tags": ["bioacoustics"]}
        with patch("viewer.specialised_model_router.requests.get", return_value=mock_repo):
            r_imp = self.client.post(
                "/api/ml-studio/routing/huggingface/import/",
                data=json.dumps({"repo_id": "org/bio-whale-net", "domain_specialty": "bioacoustics"}),
                content_type="application/json",
            )
            self.assertEqual(r_imp.status_code, 200)
            self.assertEqual(r_imp.json()["model"]["repo_id"], "org/bio-whale-net")

        # 4. Execute HF cloud-first route when remote API fails -> automatic local offline fallback + RL update
        with patch("viewer.specialised_model_router.requests.post", side_effect=OSError("offline simulated")):
            r_exec = self.client.post(
                "/api/ml-studio/routing/execute/",
                data=json.dumps({"task_domain": "acoustic_event", "policy": "huggingface_cloud", "query_text": "engine rumble drone"}),
                content_type="application/json",
            )
            self.assertEqual(r_exec.status_code, 200, r_exec.content)
            de = r_exec.json()
            self.assertTrue(de["success"])
            self.assertTrue(de["fallback_used"])
            self.assertTrue(de["memory_uid"].startswith("mem_"))
            dec_uid = de["decision_uid"]

        # 5. Human-in-the-loop RL feedback + experience replay
        r_fb = self.client.post(
            "/api/ml-studio/routing/feedback/",
            data=json.dumps({"decision_uid": dec_uid, "reward": 1.0, "note": "Great fallback accuracy"}),
            content_type="application/json",
        )
        self.assertEqual(r_fb.status_code, 200)
        self.assertEqual(r_fb.json()["decision"]["human_reward"], 1.0)

        r_rep = self.client.post("/api/ml-studio/routing/replay/", data=json.dumps({"limit": 50}), content_type="application/json")
        self.assertEqual(r_rep.status_code, 200)
        self.assertGreaterEqual(r_rep.json()["events_replayed"], 1)

    def test_hybrid_memory_interoperable_vectors_elastic_consolidation_and_cloud_sync(self):
        import hashlib
        import hmac
        from unittest.mock import MagicMock
        from .hybrid_memory_engine import (
            check_and_auto_sync_all,
            dequantize_int8,
            project_vector_interoperable,
            quantize_int8,
        )

        # 1. Cross-space deterministic JL projection (384-D & 1024-D -> 128-D) & INT8 quantization fidelity
        rng = np.random.default_rng(7)
        v384 = rng.standard_normal(384).astype(np.float32)
        p1 = project_vector_interoperable(v384, "BAAI/bge-small-en-v1.5", target_dim=128)
        p2 = project_vector_interoperable(v384, "BAAI/bge-small-en-v1.5", target_dim=128)
        self.assertEqual(p1.size, 128)
        self.assertTrue(np.allclose(p1, p2, atol=1e-6))
        qb64, qsc = quantize_int8(p1)
        p_rec = dequantize_int8(qb64, qsc)
        self.assertGreater(float(np.dot(p1, p_rec)), 0.995)

        # 2. Store memories locally offline (including a duplicate & a private full-text memory)
        r_m1 = self.client.post(
            "/api/ml-studio/memory/upsert/",
            data=json.dumps({"content_text": "SECRET_FIELD_NOTE: Volcanic infrasound spike at 1.4 Hz", "namespace": "acoustic_events", "reward_score": 0.9, "pinned": True}),
            content_type="application/json",
        )
        self.assertEqual(r_m1.status_code, 200)
        self.client.post(
            "/api/ml-studio/memory/upsert/",
            data=json.dumps({"content_text": "Routine ambient wind noise near sensor 2", "namespace": "memories", "reward_score": 0.1}),
            content_type="application/json",
        )
        self.client.post(
            "/api/ml-studio/memory/upsert/",
            data=json.dumps({"content_text": "Routine ambient wind noise near sensor 2", "namespace": "memories", "reward_score": 0.1}),
            content_type="application/json",
        )

        # 3. Semantic k-NN recall retrieves the volcanic infrasound note first
        r_q = self.client.post(
            "/api/ml-studio/memory/query/",
            data=json.dumps({"query_text": "volcanic infrasound spike 1.4 Hz", "top_k": 3}),
            content_type="application/json",
        )
        self.assertEqual(r_q.status_code, 200)
        hits = r_q.json()["results"]
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("Volcanic infrasound", hits[0]["content_text"])

        # 4. Elastic consolidation merges near-duplicate & enforces local watermark spillover to archive
        r_con = self.client.post(
            "/api/ml-studio/memory/consolidate/",
            data=json.dumps({"max_local_memories": 1, "dedup_threshold": 0.96}),
            content_type="application/json",
        )
        self.assertEqual(r_con.status_code, 200)
        d_con = r_con.json()
        self.assertGreaterEqual(d_con["merged_duplicates"], 1)
        self.assertGreaterEqual(d_con["offloaded_to_archive"], 1)

        # 5. vectors_only export strictly strips raw text while full_memory retains it; verify all 6 formats!
        r_vo = self.client.get("/api/ml-studio/memory/export/?format=rvx_json&sync_mode=vectors_only&vector_encoding=int8_quantized")
        self.assertEqual(r_vo.status_code, 200)
        self.assertNotIn("SECRET_FIELD_NOTE", r_vo.content.decode("utf-8"))
        vo_env = r_vo.json()
        self.assertEqual(vo_env["schema"], "rvx-vec/1.0")
        self.assertEqual(vo_env["items"][0]["vector_encoding"], "int8_quantized")

        for fmt in ("jsonl_gz", "parquet", "pinecone", "qdrant", "chroma"):
            rx = self.client.get(f"/api/ml-studio/memory/export/?format={fmt}&sync_mode=vectors_only")
            self.assertEqual(rx.status_code, 200, f"Export failed for {fmt}")
            self.assertGreater(len(rx.content), 20)

        # 6. Configure HMAC-signed middleware target, verify receiver HMAC check & offline->online auto-sync!
        r_t = self.client.post(
            "/api/ml-studio/memory/sync/targets/",
            data=json.dumps({
                "name": "CloudMiddleware",
                "provider": "generic_middleware_webhook",
                "ecosystem_mode": "separate_ecosystem",
                "uses_middleware": True,
                "endpoint_url": "https://sync.example.com/ingest",
                "hmac_secret": "super-secret-hmac",
                "sync_mode": "vectors_only",
                "sync_direction": "bidirectional",
                "vector_encoding": "int8_quantized",
            }),
            content_type="application/json",
        )
        self.assertEqual(r_t.status_code, 200)

        # Symmetric peer receiver rejects bad HMAC and accepts valid HMAC + returns pull_envelope
        body_bytes = json.dumps({"schema": "rvx-vec/1.0", "origin_ecosystem": "partner_app", "sync_mode": "vectors_only", "want_pull": True, "since_version": 0, "items": []}).encode("utf-8")
        r_bad = self.client.post("/api/ml-studio/memory/sync/receive/", data=body_bytes, content_type="application/json", HTTP_X_RVX_SIGNATURE="deadbeef")
        self.assertEqual(r_bad.status_code, 403)
        good_sig = hmac.new(b"super-secret-hmac", body_bytes, hashlib.sha256).hexdigest()
        r_good = self.client.post("/api/ml-studio/memory/sync/receive/", data=body_bytes, content_type="application/json", HTTP_X_RVX_SIGNATURE=good_sig)
        self.assertEqual(r_good.status_code, 200)
        self.assertIn("pull_envelope", r_good.json())

        # Offline -> Online auto-reconnect flush clears dirty queue cleanly
        mock_head = MagicMock(status_code=200)
        mock_post = MagicMock(status_code=200)
        mock_post.raise_for_status.return_value = None
        mock_post.json.return_value = {"success": True}
        with patch("viewer.hybrid_memory_engine.requests.head", return_value=mock_head), \
             patch("viewer.hybrid_memory_engine.requests.post", return_value=mock_post) as patched_post:
            runs = check_and_auto_sync_all(trigger="reconnect_online")
            self.assertEqual(len(runs), 1)
            self.assertTrue(runs[0]["success"])
            # Ensure HMAC header and vectors_only payload (NO secret text!) were sent
            sent_kwargs = patched_post.call_args.kwargs
            self.assertIn("X-RVX-Signature", sent_kwargs["headers"])
            self.assertNotIn(b"SECRET_FIELD_NOTE", sent_kwargs["data"])


    def test_mobile_device_usb_sync_android_ios_watch_folder_webusb_and_bridge(self):
        import os as _os
        import subprocess
        import time as _time
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM
        from .device_sync_engine import (
            build_device_folder_name,
            normalize_relative_remote_path,
            parse_adb_devices_output,
            render_host_bridge_script,
            sync_all_devices,
        )
        from .models import ConnectedMobileDevice, DeviceExtractedFile, ProcessedPacket

        # 1. Path normalization fixes the original unescaped regex bug (InfraSoundRecorder?) & blocks traversal
        self.assertEqual(
            normalize_relative_remote_path(
                "/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/2026/12/a.rdvxm",
                base_root="/sdcard/Android/data/io.redvox.InfraSoundRecorder",
            ),
            "files/2026/12/a.rdvxm",
        )
        self.assertEqual(
            normalize_relative_remote_path("/sdcard/Android/data/io.redvox.InfraSoundRecorder/../../etc/passwd"),
            "sdcard/Android/data/io.redvox.InfraSoundRecorder/etc/passwd",
        )
        self.assertEqual(build_device_folder_name("Google", "Pixel 9 Pro", "R5CT12345"), "Google_Pixel_9_Pro_R5CT12345")
        self.assertEqual(build_device_folder_name("Apple", "iPhone16,2", "00008110-ABCDEF1234567890", "ios"), build_device_folder_name("Apple", "iPhone16,2", "00008110-ABCDEF1234567890", "ios"))

        # 2. Multi-device adb devices -l parsing separates connected vs unauthorized vs offline
        adb_out = (
            "List of devices attached\n"
            "R5CT111111             device usb:1-1 product:caiman model:Pixel_9_Pro device:caiman transport_id:1\n"
            "R5CT222222             unauthorized usb:1-2 transport_id:2\n"
            "192.168.1.50:5555      device product:husky model:Pixel_8_Pro transport_id:3\n"
        )
        parsed = parse_adb_devices_output(adb_out)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0]["serial"], "R5CT111111")
        self.assertEqual(parsed[1]["state"], "unauthorized")
        self.assertEqual(parsed[2]["serial"], "192.168.1.50:5555")

        # 3. Generate real API 1000 packets for 2 Android phones (one fresh/active, one old) + 1 Apple iPhone
        src_dir = self.media_dir / "_src_pkts"
        p_a1 = _make_test_rdvxm(src_dir / "a1", "1637681001", 1791672400.0, duration_s=1.0, make="Google", model="Pixel 9")
        p_a1_active = _make_test_rdvxm(src_dir / "a1", "1637681001", 1791672500.0, duration_s=1.0, make="Google", model="Pixel 9")
        p_a2 = _make_test_rdvxm(src_dir / "a2", "1637681002", 1791672400.0, duration_s=1.0, make="Samsung", model="Galaxy S24")

        # Apple iPhone packet (auto-platform inference on zero-install upload!)
        iphone_dir = src_dir / "ios"
        iphone_dir.mkdir(parents=True, exist_ok=True)
        ipkt = WrappedRedvoxPacketM.new()
        ipkt.set_api(1000.0)
        ipkt.get_station_information().set_id("9990001111").set_uuid("uuid-ios-1").set_make("Apple").set_model("iPhone16,2")
        start_us = 1791672460.0 * 1e6
        ipkt.get_timing_information().set_packet_start_mach_timestamp(start_us)
        ipkt.get_timing_information().set_packet_end_mach_timestamp(start_us + 1e6)
        aud = ipkt.get_sensors().new_audio()
        aud.set_sample_rate(8000.0).set_first_sample_timestamp(start_us)
        aud.get_samples().set_values(np.zeros(8000, dtype=np.float32))
        p_ios = Path(ipkt.write_compressed_to_file(str(iphone_dir), filename=f"9990001111_{int(start_us)}.rdvxm"))

        old_mtime = int(_time.time()) - 300
        # Tuple: (local_path, is_active_fresh_file)
        remote_map = {
            ("SER_A1", f"/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/{p_a1.name}"): (p_a1, False),
            ("SER_A1", f"/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/{p_a1_active.name}"): (p_a1_active, True),
            ("SER_A2", f"/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/{p_a2.name}"): (p_a2, False),
        }
        deleted_calls = []

        def fake_run_adb(args, config=None, serial=None, timeout=20.0):
            if args[:2] == ["devices", "-l"]:
                return subprocess.CompletedProcess(args, 0, "List of devices attached\nSER_A1 device model:Pixel_9\nSER_A2 device model:Galaxy_S24\nSER_NORV device model:Other_Phone\n", "")
            if args[:3] == ["shell", "-T", "getprop"]:
                prop = args[3]
                vals = {
                    ("SER_A1", "ro.product.manufacturer"): "Google",
                    ("SER_A1", "ro.product.model"): "Pixel 9",
                    ("SER_A1", "ro.build.version.release"): "15",
                    ("SER_A2", "ro.product.manufacturer"): "Samsung",
                    ("SER_A2", "ro.product.model"): "Galaxy S24",
                    ("SER_A2", "ro.build.version.release"): "14",
                    ("SER_NORV", "ro.product.manufacturer"): "OnePlus",
                    ("SER_NORV", "ro.product.model"): "Nord",
                    ("SER_NORV", "ro.build.version.release"): "14",
                }
                return subprocess.CompletedProcess(args, 0, vals.get((serial, prop), "") + "\n", "")
            if args[:5] == ["shell", "-T", "pm", "list", "packages"]:
                if serial in ("SER_A1", "SER_A2"):
                    return subprocess.CompletedProcess(args, 0, "package:com.android.settings\npackage:io.redvox.InfraSoundRecorder\n", "")
                return subprocess.CompletedProcess(args, 0, "package:com.android.settings\npackage:com.whatsapp\n", "")
            if args[:2] == ["shell", "-T"] and "find " in args[2]:
                lines = []
                for (s, rp), (fp, is_fresh) in remote_map.items():
                    if s == serial and "/files'" in args[2]:
                        mt = (int(_time.time()) - 2) if is_fresh else old_mtime
                        lines.append(f"{fp.stat().st_size}|{mt}|{rp}")
                return subprocess.CompletedProcess(args, 0, "\n".join(lines) + ("\n" if lines else ""), "")
            if args[:2] == ["pull", "-a"]:
                rp, dst = args[2], Path(args[3])
                src_fp, _ = remote_map[(serial, rp)]
                dst.write_bytes(src_fp.read_bytes())
                return subprocess.CompletedProcess(args, 0, "1 file pulled\n", "")
            if args[:2] == ["shell", "-T"] and args[2].startswith("rm -f -- "):
                deleted_calls.append((serial, args[2]))
                return subprocess.CompletedProcess(args, 0, "", "")
            return subprocess.CompletedProcess(args, 0, "", "")

        # 4. Run multi-device ADB sync: default copy-only (NO delete), active file skipped, 2 distinct folders created!
        fake_caps = {
            "server_adb_usb_capable": True, "server_ios_usb_capable": False, "adb_available": True,
            "webusb_bundle_available": True, "watch_folders_count": 0, "deployment_mode": "local_native",
        }
        with patch("viewer.device_sync_engine.find_adb_binary", return_value="/usr/bin/adb"), \
             patch("viewer.device_sync_engine.detect_device_sync_capabilities", return_value=fake_caps), \
             patch("viewer.device_sync_engine._run_adb", side_effect=fake_run_adb):
            run1 = sync_all_devices(trigger="auto_connect")
            self.assertEqual(run1.files_pulled, 2)
            self.assertEqual(run1.files_ingested, 2)
            self.assertEqual(run1.files_skipped_active, 1)  # p_a1_active skipped because mtime is 2s ago!
            self.assertEqual(len(deleted_calls), 0)  # Copy-only by default!

            d1 = ConnectedMobileDevice.objects.get(device_uid="android:SER_A1")
            d2 = ConnectedMobileDevice.objects.get(device_uid="android:SER_A2")
            d_norv = ConnectedMobileDevice.objects.get(device_uid="android:SER_NORV")
            self.assertTrue(d1.redvox_installed)
            self.assertFalse(d_norv.redvox_installed)
            self.assertIn("not installed", d_norv.last_error.lower())
            self.assertNotEqual(d1.folder_name, d2.folder_name)
            self.assertTrue((self.media_dir / "usb_devices" / "android" / d1.folder_name / p_a1.name).is_file())
            self.assertTrue((self.media_dir / "usb_devices" / "android" / d2.folder_name / p_a2.name).is_file())

            # Re-running skips already-pulled packets with zero duplicates!
            run2 = sync_all_devices(trigger="manual_api")
            self.assertEqual(run2.files_pulled, 0)
            self.assertEqual(run2.files_skipped_duplicate, 2)
            self.assertEqual(ProcessedPacket.objects.count(), 2)

            # Now age the active file and enable explicit delete_after_verified_pull -> pulls & deletes ONLY verified file!
            rp_active = f"/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/{p_a1_active.name}"
            remote_map[("SER_A1", rp_active)] = (p_a1_active, False)
            run3 = sync_all_devices(trigger="manual_api", device_uid="android:SER_A1", delete_override=True)
            self.assertEqual(run3.files_pulled, 1)
            self.assertEqual(run3.files_deleted_remote, 1)
            self.assertEqual(len(deleted_calls), 1)
            self.assertTrue(DeviceExtractedFile.objects.get(device=d1, filename=p_a1_active.name).deleted_from_device)

        # 5. Zero-install Apple iOS Safari Files / Browser upload auto-detects Apple iPhone & returns verified SHA-256
        with open(p_ios, "rb") as fh:
            up_resp = self.client.post(
                "/api/devices/upload/",
                {"platform": "auto", "transport": "ios_files_upload", "files": SimpleUploadedFile(p_ios.name, fh.read())},
            )
        self.assertEqual(up_resp.status_code, 200)
        up_data = up_resp.json()
        self.assertEqual(up_data["ingested"], 1)
        self.assertTrue(up_data["files"][0]["safe_to_delete_remote"])
        self.assertEqual(up_data["devices"][0]["platform"], "ios")
        self.assertIn("Apple", up_data["devices"][0]["folder_name"])

        # Pre-transfer hash/filename check marks all 4 already-ingested packets as existing
        chk = self.client.post(
            "/api/devices/check_hashes/",
            data=json.dumps({
                "device_uid": "android:SER_A1",
                "items": [
                    {"remote_path": rp_active, "filename": p_a1_active.name, "size_bytes": p_a1_active.stat().st_size, "mtime_epoch": old_mtime},
                    {"remote_path": f"/ios/{p_ios.name}", "filename": p_ios.name, "size_bytes": p_ios.stat().st_size, "mtime_epoch": 0},
                    {"remote_path": "/new/unseen.rdvxm", "filename": "1111111111_1791999999000000.rdvxm", "size_bytes": 1234, "mtime_epoch": old_mtime},
                ],
            }),
            content_type="application/json",
        )
        self.assertEqual(chk.status_code, 200)
        self.assertEqual(chk.json()["existing"], 2)
        self.assertEqual(chk.json()["missing"], 1)

        # 6. Watch folder backend (e.g. iCloud Drive / Finder export)
        wf_dir = self.media_dir / "_icloud_watch"
        p_wf = _make_test_rdvxm(wf_dir, "1637681099", 1791672600.0, duration_s=1.0)
        _os.utime(p_wf, (old_mtime, old_mtime))
        self.client.post(
            "/api/devices/config/",
            data=json.dumps({"watch_folders": [str(wf_dir)]}),
            content_type="application/json",
        )
        with patch("viewer.device_sync_engine.detect_device_sync_capabilities", return_value={**fake_caps, "server_adb_usb_capable": False, "watch_folders_count": 1}):
            run_wf = sync_all_devices(trigger="manual_api")
            self.assertEqual(run_wf.files_ingested, 1)

        # 7. UI page, status API, per-device archive ZIP, OpenAPI spec & downloadable pure-Python host bridge syntax!
        self.assertEqual(self.client.get("/devices/").status_code, 200)
        st_resp = self.client.get("/api/devices/status/")
        self.assertEqual(st_resp.status_code, 200)
        self.assertGreaterEqual(st_resp.json()["totals"]["devices_total"], 4)

        d_ios = ConnectedMobileDevice.objects.get(platform="ios")
        zip_resp = self.client.get(f"/api/devices/item/{d_ios.id}/archive/")
        self.assertEqual(zip_resp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            self.assertIn(p_ios.name, zf.namelist())

        bridge_zip = self.client.get("/api/devices/agent/download/")
        self.assertEqual(bridge_zip.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(bridge_zip.content)) as zf:
            names = set(zf.namelist())
            self.assertTrue({"redvox_usb_agent.py", "launch_redvox_usb_sync.bat", "launch_redvox_usb_sync.sh"}.issubset(names))
            py_src = zf.read("redvox_usb_agent.py").decode("utf-8")
            compile(py_src, "redvox_usb_agent.py", "exec")
        compile(render_host_bridge_script("https://example.up.railway.app"), "bridge.py", "exec")

        sw = self.client.get("/swagger.json").json()
        self.assertIn("/api/devices/upload/", sw["paths"])
        self.assertIn("/api/devices/agent/download/", sw["paths"])


    def test_filesystem_move_scan_in_place_renamed_dedup_colors_calendar_and_autolaunch(self):
        import importlib.util
        import shutil as _shutil
        import subprocess
        from .audio_engine import audio_catalog
        from .models import ConnectedMobileDevice, ExternalLibrarySource, ProcessedPacket

        # 1. Auto-launch watcher script syntax & RedVox-only gate logic
        watcher_path = Path(__file__).resolve().parents[2] / "scripts" / "redvox_autolaunch_watcher.py"
        self.assertTrue(watcher_path.is_file())
        compile(watcher_path.read_text(encoding="utf-8"), str(watcher_path), "exec")
        spec = importlib.util.spec_from_file_location("rv_autolaunch_test", str(watcher_path))
        wmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wmod)

        def _mock_pm(cmd, **kw):
            ser = cmd[cmd.index("-s") + 1]
            if ser == "HAS_RV":
                return subprocess.CompletedProcess(cmd, 0, "package:io.redvox.InfraSoundRecorder\n", "")
            return subprocess.CompletedProcess(cmd, 0, "package:com.android.chrome\n", "")

        with patch.object(wmod.subprocess, "run", side_effect=_mock_pm):
            ok_rv, pkgs = wmod.device_has_redvox("adb", "HAS_RV")
            self.assertTrue(ok_rv)
            self.assertIn("io.redvox.InfraSoundRecorder", pkgs)
            ok_no, _ = wmod.device_has_redvox("adb", "NO_RV")
            self.assertFalse(ok_no)
            with patch.object(wmod, "launch_redvox_app") as mock_launch, \
                 patch.object(wmod, "trigger_device_sync") as mock_sync:
                wmod.handle_new_serial("adb", "NO_RV", mode="local", server_url="http://127.0.0.1:8000", open_browser=False, patterns=wmod.DEFAULT_REDVOX_PACKAGES, last_browser_open=[0.0])
                mock_launch.assert_not_called()
                mock_sync.assert_not_called()

        # 2. Create fake "G:\My Drive\RedVox" tree with nested folders, 2 overlapping devices, AND a RENAMED duplicate!
        gdrive = self.media_dir / "_fake_gdrive"
        # 2026-10-10 22:46:40 UTC
        p1 = _make_test_rdvxm(gdrive / "nested" / "sub1", "5550001001", 1791672400.0, duration_s=2.0, f0=300.0)
        p2 = _make_test_rdvxm(gdrive / "nested" / "sub2", "5550001002", 1791672400.0, duration_s=2.0, f0=300.0)
        # Renamed byte-identical duplicate of p1 (completely different filename!)
        p1_renamed_dup = gdrive / "nested" / "completely_different_name_copy.rdvxm"
        _shutil.copy2(str(p1), str(p1_renamed_dup))

        # Dry-run preview moves nothing and catches the renamed duplicate
        r_dry = self.client.post(
            "/api/devices/library/import/",
            data=json.dumps({"source_paths": [str(gdrive)], "mode": "move", "dry_run": True}),
            content_type="application/json",
        )
        self.assertEqual(r_dry.status_code, 200)
        dd = r_dry.json()
        self.assertEqual(dd["discovered"], 3)
        self.assertEqual(dd["new_count"], 2)
        self.assertEqual(dd["duplicate_sha256_count"], 1)
        self.assertTrue(p1.is_file() and p1_renamed_dup.is_file())

        # Execute MOVE (default delete_duplicate_sources=False keeps renamed dup untouched, moves p1 & p2 into <Device>/<YYYY>/<MM>/<DD>/<HH>/)
        r_mv = self.client.post(
            "/api/devices/library/import/",
            data=json.dumps({"source_paths": [str(gdrive)], "mode": "move", "dry_run": False, "auto_transcribe": False, "auto_sound_label": False}),
            content_type="application/json",
        )
        self.assertEqual(r_mv.status_code, 200)
        dm = r_mv.json()
        self.assertEqual(dm["moved_count"], 2)
        self.assertEqual(dm["duplicate_sha256_count"], 1)
        self.assertFalse(p1.exists())
        self.assertFalse(p2.exists())
        self.assertTrue(p1_renamed_dup.is_file())  # Preserved safely because delete_duplicate_sources=False
        self.assertEqual(ProcessedPacket.objects.count(), 2)
        pkt1 = ProcessedPacket.objects.get(station_id="5550001001")
        self.assertIn("/2026/10/10/22/", pkt1.rdvxm_relpath)
        self.assertIn("5550001001", pkt1.rdvxm_relpath)

        # 3. Scan-in-place leaves file untouched at external folder & registers ExternalLibrarySource
        inplace_dir = self.media_dir / "_external_inplace"
        p3 = _make_test_rdvxm(inplace_dir, "5550001001", 1791672410.0, duration_s=1.0)
        r_ip = self.client.post(
            "/api/devices/library/import/",
            data=json.dumps({"source_paths": [str(inplace_dir)], "mode": "scan_in_place", "auto_transcribe": False, "auto_sound_label": False}),
            content_type="application/json",
        )
        self.assertEqual(r_ip.status_code, 200)
        self.assertEqual(r_ip.json()["indexed_in_place_count"], 1)
        self.assertTrue(p3.is_file())
        self.assertTrue(ExternalLibrarySource.objects.filter(root_path=str(inplace_dir.resolve())).exists())
        pkt3 = ProcessedPacket.objects.get(station_id="5550001001", packet_start_epoch_us=1791672410 * 1_000_000)
        self.assertEqual(pkt3.rdvxm_relpath, "")
        self.assertEqual(Path(pkt3.external_source_path).resolve(), p3.resolve())
        # Artifact endpoint serves in-place file safely
        art = self.client.get(f"/api/passive/packets/{pkt3.id}/artifact/rdvxm/")
        self.assertEqual(art.status_code, 200)
        art.close()

        # 4. Fixed persistent device colours, custom rename, device-name filter & Calendar overlap view
        reg1 = self.client.get("/api/devices/registry/").json()["devices"]
        colors_first = {d["station_id"]: d["color_hex"] for d in reg1}
        self.assertTrue(colors_first["5550001001"].startswith("#"))
        self.assertNotEqual(colors_first["5550001001"], colors_first["5550001002"])
        # Re-querying keeps exact same fixed colours
        reg2 = self.client.get("/api/devices/registry/").json()["devices"]
        self.assertEqual({d["station_id"]: d["color_hex"] for d in reg2}, colors_first)

        # Rename & customize fixed colour
        d1_row = next(d for d in reg1 if d["station_id"] == "5550001001")
        self.client.patch(
            f"/api/devices/registry/{d1_row['id']}/",
            data=json.dumps({"friendly_name": "North Corner Roof", "color_hex": "#ff00aa"}),
            content_type="application/json",
        )
        # Filter passive packets & audio catalog by device_name
        pp = self.client.get("/api/passive/packets/?device_name=North%20Corner").json()
        self.assertEqual(pp["total"], 2)
        self.assertEqual(pp["packets"][0]["device_color"], "#ff00aa")

        # Calendar page & API show 2026-10-10 with 2 overlapping devices & fixed #ff00aa colour
        self.assertEqual(self.client.get("/calendar/").status_code, 200)
        cal = self.client.get("/api/calendar/data/?view=month&year=2026&month=10&date=2026-10-10").json()
        day10 = next(d for d in cal["days"] if d["date"] == "2026-10-10")
        self.assertEqual(day10["device_count"], 2)
        self.assertTrue(day10["has_overlap"])
        self.assertEqual(len(cal["selected_day"]["overlaps"]), 1)

        # 5. Side-by-side comparison with timestamp offset adjustment & auto-align
        audio_catalog.scan_catalog(force=True)
        cmp_r = self.client.post(
            "/api/calendar/compare/",
            data=json.dumps({
                "stations": ["5550001001", "5550001002"],
                "start_s": 1791672400.0,
                "end_s": 1791672402.0,
                "offsets_ms": {"5550001001": 0, "5550001002": 50},
                "auto_align": True,
            }),
            content_type="application/json",
        )
        self.assertEqual(cmp_r.status_code, 200)
        cd = cmp_r.json()
        self.assertTrue(cd["success"])
        self.assertEqual(len(cd["channels"]), 2)
        self.assertEqual(cd["channels"][0]["color_hex"], "#ff00aa")

    def test_unified_workspace_auto_render_clickable_bundle_and_server_loaders(self):
        """
        Verify /api/workspace/state/, /api/workspace/inspect_bundle/, server-side loaders on
        /api/analysis/interactive/ (GET & POST with latest/packet_ids/file_ids/date),
        /api/enhancer/process/ (packet_ids/latest), /inspect/?packet_id=... / auto-load,
        OpenAPI registration, and workspace_hub.js static asset + template wiring.
        """
        from .audio_engine import audio_catalog
        from .models import ProcessedPacket

        audio_catalog.scan_catalog(force=True)

        # 1. Empty-state safety: workspace state, inspect_bundle & latest analysis all return HTTP 200 cleanly
        st_empty = self.client.get("/api/workspace/state/").json()
        self.assertTrue(st_empty["success"])
        self.assertEqual(st_empty["total_files"], 0)
        rev_empty = st_empty["revision"]

        bd_empty = self.client.get("/api/workspace/inspect_bundle/?latest=1").json()
        self.assertTrue(bd_empty["success"])
        self.assertTrue(bd_empty["empty"])

        an_empty = self.client.get("/api/analysis/interactive/?latest=1").json()
        self.assertTrue(an_empty["success"])
        self.assertTrue(an_empty["empty"])

        # 2. Ingest two packets across 2 stations on 2026-10-12 via the live passive ingest endpoint
        with tempfile.TemporaryDirectory() as src_tmp:
            src_dir = Path(src_tmp)
            p1 = _make_test_rdvxm(src_dir, "7770001001", 1791763200.0, sr=8000.0, duration_s=1.5, f0=220.0)
            p2 = _make_test_rdvxm(src_dir, "7770001002", 1791763210.0, sr=8000.0, duration_s=1.5, f0=330.0)
            up1 = SimpleUploadedFile(p1.name, p1.read_bytes(), content_type="application/octet-stream")
            up2 = SimpleUploadedFile(p2.name, p2.read_bytes(), content_type="application/octet-stream")
            ing_r = self.client.post("/api/passive/ingest_local/", {"files": [up1, up2]})
            self.assertEqual(ing_r.status_code, 200)
            self.assertEqual(len(ing_r.json().get("processed") or []), 2)

        pkt1 = ProcessedPacket.objects.get(station_id="7770001001")
        pkt2 = ProcessedPacket.objects.get(station_id="7770001002")
        audio_catalog.scan_catalog(force=True)

        # 3. Workspace state revision MUST change and expose recent clickable files + deep links
        st_full = self.client.get("/api/workspace/state/?refresh=1").json()
        self.assertTrue(st_full["success"])
        self.assertNotEqual(st_full["revision"], rev_empty)
        self.assertEqual(st_full["total_files"], 2)
        self.assertEqual(len(st_full["recent_files"]), 2)
        self.assertIn("analysis", st_full["recent_files"][0]["links"])

        st_light = self.client.get("/api/workspace/state/?light=1").json()
        self.assertEqual(st_light["revision"], st_full["revision"])
        self.assertNotIn("recent_files", st_light)

        # 4. Inspect bundle by packet_ids, date range, and latest=2
        bd_pkt = self.client.get(f"/api/workspace/inspect_bundle/?packet_ids={pkt1.id}").json()
        self.assertTrue(bd_pkt["success"])
        self.assertFalse(bd_pkt["empty"])
        self.assertEqual(bd_pkt["returned_count"], 1)
        self.assertEqual(bd_pkt["files"][0]["station_id"], "7770001001")
        self.assertGreater(len(bd_pkt["files"][0]["sensors"]), 0)
        self.assertIn("pdf", bd_pkt["exports"])
        self.assertIn("csv", bd_pkt["exports"])

        bd_date = self.client.get("/api/workspace/inspect_bundle/?date=2026-10-12").json()
        self.assertTrue(bd_date["success"])
        self.assertEqual(bd_date["total_matched"], 2)
        self.assertIn("/api/audio/continuous/", bd_date["merged_stream_url"])

        # 5. Server-side interactive analysis (GET latest & POST packet_ids)
        an_latest = self.client.get("/api/analysis/interactive/?latest=1")
        self.assertEqual(an_latest.status_code, 200)
        an_lj = an_latest.json()
        self.assertTrue(an_lj["success"])
        self.assertEqual(an_lj["file_count"], 1)
        self.assertEqual(an_lj["total_matched"], 2)
        self.assertTrue(an_lj["truncated"])
        self.assertTrue(an_lj["files"][0]["metadata"].get("device_color", "").startswith("#"))

        an_multi = self.client.post(
            "/api/analysis/interactive/",
            data=json.dumps({"packet_ids": [pkt1.id, pkt2.id]}),
            content_type="application/json",
        )
        self.assertEqual(an_multi.status_code, 200)
        self.assertEqual(an_multi.json()["file_count"], 2)

        # 6. Server-side Audio Enhancer accepts packet_ids without upload
        enh_r = self.client.post(
            "/api/enhancer/process/",
            data=json.dumps({"packet_ids": [pkt1.id], "plugins": []}),
            content_type="application/json",
        )
        self.assertEqual(enh_r.status_code, 200)
        enh_j = enh_r.json()
        self.assertTrue(enh_j["success"])
        self.assertEqual(enh_j["file_count"], 1)

        # 7. /inspect/ auto-loads latest AND honours ?packet_id=
        insp_auto = self.client.get("/inspect/")
        self.assertEqual(insp_auto.status_code, 200)
        self.assertContains(insp_auto, "Auto-loaded latest")
        insp_pid = self.client.get(f"/inspect/?packet_id={pkt2.id}")
        self.assertEqual(insp_pid.status_code, 200)
        self.assertContains(insp_pid, "7770001002")

        # 8. Templates include workspace_hub.js & clickable link styling; OpenAPI lists new endpoints
        dash = self.client.get("/")
        self.assertEqual(dash.status_code, 200)
        self.assertContains(dash, "workspace_hub.js")
        self.assertContains(dash, "rvWorkspaceFilesPill")

        spec = self.client.get("/swagger.json").json()
        self.assertIn("/api/workspace/state/", spec["paths"])
        self.assertIn("/api/workspace/inspect_bundle/", spec["paths"])

    def test_forensic_kpa_to_db_spl_metrology_validation_and_legal_certificate(self):
        """
        Verify ISO 1683 / ISO 80000-8 / IEC 61672-1 / ANSI S1.1 / FRE 702 forensic kPa <-> dB SPL
        metrology engine, 8-point canonical benchmark proofs, 50-digit Decimal accuracy,
        bijective inverse round-trip, static-vs-dynamic pressure separation, detrending,
        API validator (JSON + PDF certificate), Signal Analysis / RedPandas / Workspace /
        Holistic PDF integration, and OpenAPI registration.
        """
        from .audio_engine import audio_catalog
        from .models import ProcessedPacket
        from .spl_metrology_engine import (
            analyze_pressure_kpa_to_spl,
            run_canonical_benchmark_suite,
            verify_single_conversion,
        )

        # 1. Automated 8-point canonical ISO/IEC benchmark suite
        bench = run_canonical_benchmark_suite()
        self.assertTrue(bench["all_passed"])
        self.assertEqual(bench["passed_count"], 8)
        self.assertEqual(bench["total_benchmarks"], 8)
        self.assertLess(bench["max_forward_error_db"], 1e-11)
        self.assertLess(bench["max_decimal_50_error_db"], 1e-11)
        self.assertLess(bench["max_offset_equivalence_error_db"], 1e-11)
        self.assertLess(bench["max_round_trip_rel_error"], 1e-12)

        # 2. Single-value conversions: 0.001 kPa (= 1 Pa = 93.9794 dB SPL), static 101.325 kPa advisory, & inverse 120 dB SPL -> 0.02 kPa
        v_1pa = verify_single_conversion(0.001, "kPa")
        conv = v_1pa["conversion"]
        self.assertAlmostEqual(conv["db_spl"], 93.9794, places=4)
        self.assertTrue(conv["inverse_verified"])
        self.assertLess(conv["error_vs_decimal_db"], 1e-11)
        self.assertLess(conv["round_trip_rel_error"], 1e-12)
        self.assertEqual(conv["forensic_advisory"], "")
        self.assertGreaterEqual(len(conv["worked_steps"]), 8)
        self.assertEqual(len(v_1pa["certificate"]["sha256_digest"]), 64)
        self.assertEqual(v_1pa["certificate"]["verification_status"], "MATHEMATICALLY_VERIFIED")

        v_atm = verify_single_conversion(101.325, "kPa")
        self.assertAlmostEqual(v_atm["conversion"]["db_spl"], 194.0937, places=3)
        self.assertIn("ANSI/ASA S1.1", v_atm["conversion"]["forensic_advisory"])

        v_inv = verify_single_conversion(120.0, "dB_SPL")
        self.assertAlmostEqual(v_inv["conversion"]["pressure_kpa"], 0.02, places=8)
        self.assertAlmostEqual(v_inv["conversion"]["pressure_pa"], 20.0, places=6)
        self.assertTrue(v_inv["conversion"]["inverse_verified"])

        # 3. Barometer time-series analysis: known 0.002 kPa (2 Pa peak => 1.4142 Pa RMS => 96.9897 dB SPL) sine + linear drift
        t = np.linspace(0.0, 10.0, 200, endpoint=False)
        p_kpa = 101.325 + 0.001 * (t - 5.0) + 0.002 * np.sin(2.0 * np.pi * 1.0 * t)
        ts_res = analyze_pressure_kpa_to_spl(p_kpa, sample_rate_hz=20.0, duration_s=10.0)
        self.assertTrue(ts_res["available"])
        s = ts_res["summary"]
        self.assertAlmostEqual(s["ambient_mean_kpa"], 101.325, places=3)
        self.assertGreater(s["db_spl_rms"], s["db_spl_rms_detrended"])  # drift increases un-detrended RMS
        self.assertAlmostEqual(s["db_spl_rms_detrended"], 96.99, delta=0.25)
        self.assertGreater(s["db_spl_peak"], s["db_spl_rms_detrended"])
        self.assertGreaterEqual(s["l10_db_spl"], s["l50_db_spl"])
        self.assertGreaterEqual(s["l50_db_spl"], s["l90_db_spl"])
        self.assertEqual(ts_res["certificate"]["verification_status"], "MATHEMATICALLY_VERIFIED")

        # 4. API validator endpoint: GET JSON, POST calibrated JSON, and standalone 2-page PDF certificate
        r_get = self.client.get("/api/analysis/spl_validate/?value=0.001&unit=kPa")
        self.assertEqual(r_get.status_code, 200)
        rj = r_get.json()
        self.assertTrue(rj["success"])
        self.assertTrue(rj["certificate"]["benchmark_suite"]["all_passed"])
        self.assertAlmostEqual(rj["conversion"]["db_spl"], 93.9794, places=4)

        r_post = self.client.post(
            "/api/analysis/spl_validate/",
            data=json.dumps({
                "value": 0.001,
                "unit": "kPa",
                "calibration_offset_db": 1.25,
                "expanded_uncertainty_db": 0.35,
                "calibrator_model": "B&K Type 4231 Class 1",
                "calibration_certificate_id": "NIST-CAL-2026-0042",
            }),
            content_type="application/json",
        )
        self.assertEqual(r_post.status_code, 200)
        rp = r_post.json()
        self.assertAlmostEqual(rp["conversion"]["db_spl_calibrated"], 95.2294, places=4)
        self.assertEqual(rp["certificate"]["admissibility"]["calibration_status"], "FIELD_CALIBRATED_TRACEABLE")
        self.assertEqual(rp["certificate"]["admissibility"]["expanded_uncertainty_k2_db"], 0.35)

        r_pdf = self.client.get("/api/analysis/spl_validate/?value=0.001&unit=kPa&format=pdf")
        self.assertEqual(r_pdf.status_code, 200)
        self.assertEqual(r_pdf["Content-Type"], "application/pdf")
        self.assertTrue(r_pdf.content.startswith(b"%PDF-"))
        self.assertGreater(len(r_pdf.content), 8000)

        # 5. End-to-end packet ingest -> Signal Analysis pressure_spl, PNG, PDF, RedPandas, Workspace Drawer, Holistic PDF
        with tempfile.TemporaryDirectory() as src_tmp:
            p1 = _make_test_rdvxm(Path(src_tmp), "8880001001", 1791849600.0, sr=8000.0, duration_s=2.0, include_sensors=True)
            up1 = SimpleUploadedFile(p1.name, p1.read_bytes(), content_type="application/octet-stream")
            ing_r = self.client.post("/api/passive/ingest_local/", {"files": [up1]})
            self.assertEqual(ing_r.status_code, 200)

        pkt = ProcessedPacket.objects.get(station_id="8880001001")
        audio_catalog.scan_catalog(force=True)

        # Interactive Signal Analysis returns pressure_spl + certificate + PNG + PDF
        an_r = self.client.get(f"/api/analysis/interactive/?packet_ids={pkt.id}")
        self.assertEqual(an_r.status_code, 200)
        an_j = an_r.json()
        self.assertTrue(an_j["success"])
        self.assertIn("spl_validation_certificate", an_j)
        f0 = an_j["files"][0]
        self.assertTrue(f0["pressure_spl"]["available"])
        self.assertIsNotNone(f0["pressure_spl"]["summary"]["db_spl_rms"])
        self.assertIsNotNone(f0["metadata"]["pressure_db_spl_rms"])

        sid = an_j["session_id"]
        png_r = self.client.get(f"/api/analysis/spl_png/?session_id={sid}&file_idx=0")
        self.assertEqual(png_r.status_code, 200)
        self.assertEqual(png_r["Content-Type"], "image/png")
        self.assertTrue(png_r.content.startswith(b"\x89PNG"))

        an_pdf = self.client.get(f"/api/analysis/export_pdf/?session_id={sid}")
        self.assertEqual(an_pdf.status_code, 200)
        self.assertTrue(an_pdf.content.startswith(b"%PDF-"))

        # RedPandas Master Table exposes pressure_db_spl_rms & pressure_db_spl_peak
        rp_master = self.client.get("/api/redpandas/master/?preset=all").json()
        self.assertTrue(rp_master["success"])
        self.assertGreaterEqual(len(rp_master["rows"]), 1)
        row0 = rp_master["rows"][0]
        self.assertIsNotNone(row0.get("pressure_db_spl_rms"))
        self.assertIsNotNone(row0.get("pressure_db_spl_peak"))

        # Unified Workspace inspect_bundle includes pressure_spl & sensor spl_metrics
        bd = self.client.get(f"/api/workspace/inspect_bundle/?packet_ids={pkt.id}").json()
        self.assertTrue(bd["success"])
        bf0 = bd["files"][0]
        self.assertIsNotNone(bf0.get("pressure_spl"))
        self.assertIsNotNone(bf0["pressure_spl"].get("db_spl_rms"))
        pres_sensor = next(sr for sr in bf0["sensors"] if sr["sensor_type"] == "pressure")
        self.assertIsNotNone(pres_sensor["spl_metrics"]["db_spl_rms"])

        # Holistic PDF report embeds forensic SPL validation attestation cleanly
        h_pdf = self.client.get("/api/report/holistic_pdf/?scope=overall")
        self.assertEqual(h_pdf.status_code, 200)
        self.assertTrue(h_pdf.content.startswith(b"%PDF-"))

        # OpenAPI spec documents new SPL metrology endpoints
        sw = self.client.get("/swagger.json").json()
        self.assertIn("/api/analysis/spl_validate/", sw["paths"])
        self.assertIn("/api/analysis/spl_png/", sw["paths"])

    def test_silent_adb_release_multi_android_per_device_isolation_and_one_click(self):
        """
        Verify:
          1. Silent ADB lock release/resume endpoints pause watcher & call `adb kill-server` cleanly
          2. Multiple simultaneous Android devices (2 identical Samsung models with RedVox + 1 non-RedVox phone)
             extract strictly into isolated per-device folders without mixing files
          3. Single-device targeted extraction affects only the selected serial
          4. Compiled WebUSB asset contains silent auto-recovery and NO user-facing 'USB interface is busy' blocker
          5. Auto-launch watcher script compiles cleanly with localhost CORS coordination helper
        """
        import os as _os
        import shutil as _shutil
        import subprocess
        from .device_sync_engine import device_sync_watcher, usb_devices_root
        from .models import ConnectedMobileDevice, DeviceExtractedFile, ProcessedPacket

        # 1. Silent ADB lock release & resume
        with patch("viewer.device_sync_engine.find_adb_binary", return_value="adb"), \
             patch("viewer.device_sync_engine.subprocess.run", return_value=subprocess.CompletedProcess(["adb", "kill-server"], 0, "", "")):
            r_rel = self.client.post("/api/devices/adb/release/", data=json.dumps({"pause_seconds": 60}), content_type="application/json")
            self.assertEqual(r_rel.status_code, 200)
            self.assertTrue(r_rel.json()["released"])
            self.assertTrue(device_sync_watcher.is_adb_paused())

            r_res = self.client.post("/api/devices/adb/resume/")
            self.assertEqual(r_res.status_code, 200)
            self.assertTrue(r_res.json()["resumed"])
            self.assertFalse(device_sync_watcher.is_adb_paused())

        # 2. Simulate 3 simultaneously connected Android phones:
        #    Phone A & Phone B are IDENTICAL models (Samsung SM-G991B) with RedVox & overlapping timestamps!
        #    Phone C has NO RedVox installed and must be silently skipped.
        src_a = self.media_dir / "_sim_phone_a"
        src_b = self.media_dir / "_sim_phone_b"
        fa1 = _make_test_rdvxm(src_a, "1110001001", 1791900000.0, sr=8000.0, duration_s=1.5, make="Samsung", model="SM-G991B")
        fa2 = _make_test_rdvxm(src_a, "1110001001", 1791900010.0, sr=8000.0, duration_s=1.5, make="Samsung", model="SM-G991B")
        fb1 = _make_test_rdvxm(src_b, "2220002002", 1791900000.0, sr=8000.0, duration_s=1.5, make="Samsung", model="SM-G991B")
        fb2 = _make_test_rdvxm(src_b, "2220002002", 1791900010.0, sr=8000.0, duration_s=1.5, make="Samsung", model="SM-G991B")
        old_mt = int(1791900000 - 3600)
        for fp in (fa1, fa2, fb1, fb2):
            _os.utime(fp, (old_mt, old_mt))

        remote_map = {
            ("R3CR_PHONE_A", f"/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/{fa1.name}"): fa1,
            ("R3CR_PHONE_A", f"/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/{fa2.name}"): fa2,
            ("R3CR_PHONE_B", f"/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/{fb1.name}"): fb1,
            ("R3CR_PHONE_B", f"/sdcard/Android/data/io.redvox.InfraSoundRecorder/files/{fb2.name}"): fb2,
        }

        fake_caps = {
            "os": "Windows", "in_docker": False, "on_railway": False, "deployment_mode": "local_native",
            "adb_available": True, "adb_path": "adb", "server_adb_usb_capable": True,
            "server_ios_usb_capable": False, "watch_folders_count": 0, "webusb_bundle_available": True,
        }

        fake_adb_devs = [
            {"serial": "R3CR_PHONE_A", "state": "device", "transport": "adb_usb", "manufacturer": "Samsung", "model": "SM-G991B", "os_version": "Android 14", "connection_state": "connected", "redvox_installed": True, "redvox_packages": ["io.redvox.InfraSoundRecorder"]},
            {"serial": "R3CR_PHONE_B", "state": "device", "transport": "adb_usb", "manufacturer": "Samsung", "model": "SM-G991B", "os_version": "Android 14", "connection_state": "connected", "redvox_installed": True, "redvox_packages": ["io.redvox.InfraSoundRecorder"]},
            {"serial": "NO_RV_PHONE_C", "state": "device", "transport": "adb_usb", "manufacturer": "Google", "model": "Pixel 8", "os_version": "Android 15", "connection_state": "connected", "redvox_installed": False, "redvox_packages": []},
        ]

        def _fake_run_adb(args, config=None, serial=None, timeout=20.0):
            if args and args[0] == "shell":
                cmd_str = " ".join(args)
                if "find " in cmd_str and "io.redvox.InfraSoundRecorder/files" in cmd_str:
                    lines = []
                    for (ser, rpath), local_p in remote_map.items():
                        if ser == serial:
                            lines.append(f"{local_p.stat().st_size}|{old_mt}|{rpath}")
                    return subprocess.CompletedProcess(args, 0, "\n".join(lines) + ("\n" if lines else ""), "")
                return subprocess.CompletedProcess(args, 0, "", "")
            if args and args[0] == "pull":
                rpath, dst = args[-2], args[-1]
                src_f = remote_map.get((serial, rpath))
                if src_f and src_f.is_file():
                    _shutil.copy2(str(src_f), dst)
                    return subprocess.CompletedProcess(args, 0, "1 file pulled", "")
                return subprocess.CompletedProcess(args, 1, "", "not found")
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch("viewer.device_sync_engine.detect_device_sync_capabilities", return_value=fake_caps), \
             patch("viewer.device_sync_engine.list_adb_devices", return_value=fake_adb_devs), \
             patch("viewer.device_sync_engine._run_adb", side_effect=_fake_run_adb), \
             patch("viewer.device_sync_engine.subprocess.run", return_value=subprocess.CompletedProcess(["adb", "start-server"], 0, "", "")):
            r_oc = self.client.post("/api/devices/one_click_extract/", data=json.dumps({}), content_type="application/json")
            self.assertEqual(r_oc.status_code, 200)
            od = r_oc.json()
            self.assertTrue(od["success"])
            self.assertEqual(od["redvox_devices_synced"], 2)
            self.assertEqual(od["non_redvox_skipped"], 1)
            self.assertEqual(od["run"]["files_pulled"], 4)
            self.assertEqual(od["run"]["files_ingested"], 4)

            dev_a = ConnectedMobileDevice.objects.get(device_uid="android:R3CR_PHONE_A")
            dev_b = ConnectedMobileDevice.objects.get(device_uid="android:R3CR_PHONE_B")
            self.assertNotEqual(dev_a.folder_name, dev_b.folder_name)
            self.assertNotEqual(dev_a.color_hex, dev_b.color_hex)

            dir_a = usb_devices_root() / "android" / dev_a.folder_name
            dir_b = usb_devices_root() / "android" / dev_b.folder_name
            files_a = sorted(p.name for p in dir_a.rglob("*.rdvxm"))
            files_b = sorted(p.name for p in dir_b.rglob("*.rdvxm"))
            self.assertEqual(files_a, sorted([fa1.name, fa2.name]))
            self.assertEqual(files_b, sorted([fb1.name, fb2.name]))
            # Strict per-device isolation proof: ZERO cross-contamination between Phone A and Phone B!
            self.assertTrue(set(files_a).isdisjoint(set(files_b)))
            self.assertEqual(ProcessedPacket.objects.filter(station_id="1110001001").count(), 2)
            self.assertEqual(ProcessedPacket.objects.filter(station_id="2220002002").count(), 2)

            # Single-device targeted extraction touches ONLY Phone A
            r_one = self.client.post("/api/devices/one_click_extract/", data=json.dumps({"serial": "R3CR_PHONE_A"}), content_type="application/json")
            self.assertEqual(r_one.status_code, 200)
            self.assertEqual(len(r_one.json()["per_device"]), 1)
            self.assertEqual(r_one.json()["per_device"][0]["serial"], "R3CR_PHONE_A")

        # 3. Verify compiled WebUSB JS bundle has silent conflict recovery, raw-device Map
        #    (preventing Vue 3 Proxy "Cannot read from private field" crash), & NO blocking busy error text
        bundle_p = Path(__file__).resolve().parent / "static" / "nextgen" / "assets" / "webusb-adb.js"
        self.assertTrue(bundle_p.is_file())
        b_txt = bundle_p.read_text(encoding="utf-8", errors="ignore")
        self.assertIn("/api/devices/adb/release/", b_txt)
        self.assertIn("/api/devices/one_click_extract/", b_txt)
        self.assertIn("_rawDevices", b_txt)
        self.assertIn("_toPlainDescriptor", b_txt)
        self.assertIn("_resolveRawDevice", b_txt)
        self.assertNotIn("USB interface is busy", b_txt)

        # 4. Verify updated auto-launch watcher script syntax & local CORS helper presence
        w_path = Path(__file__).resolve().parents[2] / "scripts" / "redvox_autolaunch_watcher.py"
        w_src = w_path.read_text(encoding="utf-8")
        compile(w_src, str(w_path), "exec")
        self.assertIn("_start_local_cors_helper", w_src)

    def test_ai_ml_specialised_audio_enhancer_rl_rollout_and_rlhf(self):
        """
        Verify AI/ML Specialised Audio Enhancement models (DeepFilterNet3, MetricGAN+, SepFormer,
        HTDemucs, VoiceFixer, Infrasound-UNet, WavLM Forensic), ONNX Runtime execution,
        Contextual LinUCB RL multi-candidate rollout, perceptual metrics, WAV/ZIP exports,
        and Human-in-the-Loop RLHF weight updates + Hybrid Vector Memory persistence.
        """
        from .models import ProcessedPacket, RoutingDecisionEvent, SpecialisedModelEntry, VectorMemoryRecord

        # 1. Seeded specialised neural enhancer models
        st = self.client.get("/api/enhancer/rl_status/")
        self.assertEqual(st.status_code, 200)
        sj = st.json()
        self.assertTrue(sj["success"])
        mids = {m["model_id"] for m in sj["models"]}
        self.assertTrue({
            "ml_enh:deepfilternet3_onnx",
            "ml_enh:metricgan_plus_perceptual",
            "ml_enh:sepformer_neural_separator",
            "ml_enh:htdemucs_stem_isolator",
            "ml_enh:voicefixer_bandwidth_restorer",
            "ml_enh:infrasound_unet_redvox",
            "ml_enh:wavlm_forensic_unmask",
        }.issubset(mids))

        # 2. Ingest a test .rdvxm and run AI/ML + RL enhancement
        with tempfile.TemporaryDirectory() as td:
            p1 = _make_test_rdvxm(Path(td), "9020001001", 1791920000.0, sr=8000.0, duration_s=2.0, f0=280.0)
            up = SimpleUploadedFile(p1.name, p1.read_bytes(), content_type="application/octet-stream")
            self.assertEqual(self.client.post("/api/passive/ingest_local/", {"files": [up]}).status_code, 200)
        pkt = ProcessedPacket.objects.get(station_id="9020001001")

        r_ai = self.client.post(
            "/api/enhancer/ai_enhance/",
            data=json.dumps({
                "packet_ids": [pkt.id],
                "goal_prompt": "Unmask quiet human voices in wind for court transcript while preserving 50 Hz ENF",
                "mission_profile": "forensic_speech_unmask",
                "rl_auto_optimize": True,
                "allow_hf_cloud": False,
            }),
            content_type="application/json",
        )
        self.assertEqual(r_ai.status_code, 200)
        aj = r_ai.json()
        self.assertTrue(aj["success"])
        self.assertEqual(aj["mode"], "ai_ml_rl")
        ai_rl = aj["ai_rl"]
        self.assertTrue(ai_rl["selected_model"]["onnx_used"])
        self.assertEqual(len(ai_rl["rollout_candidates"]), 2)
        self.assertGreaterEqual(len(ai_rl["reasoning_steps"]), 5)
        self.assertIn("intrinsic_reward", ai_rl["perceptual_metrics"])
        self.assertIn("pesq_proxy", ai_rl["perceptual_metrics"]["after"])
        self.assertIn("stoi_proxy", ai_rl["perceptual_metrics"]["after"])
        self.assertTrue(ai_rl["ai_goal"]["preserve_enf_and_infrasound"])

        # Export WAV & ZIP cleanly
        wav_r = self.client.get(aj["export_wav_url"])
        self.assertEqual(wav_r.status_code, 200)
        self.assertTrue(wav_r.content.startswith(b"RIFF"))
        zip_r = self.client.get(aj["export_zip_url"])
        self.assertEqual(zip_r.status_code, 200)

        # 3. Human-in-the-Loop RLHF feedback updates RoutingDecisionEvent & VectorMemoryRecord
        duid = ai_rl["decision_uid"]
        self.assertTrue(RoutingDecisionEvent.objects.filter(decision_uid=duid).exists())
        r_fb = self.client.post(
            "/api/enhancer/rl_feedback/",
            data=json.dumps({"decision_uid": duid, "reward": 1.0, "critique": "excellent_clarity"}),
            content_type="application/json",
        )
        self.assertEqual(r_fb.status_code, 200)
        self.assertTrue(r_fb.json()["success"])
        ev_row = RoutingDecisionEvent.objects.get(decision_uid=duid)
        self.assertAlmostEqual(ev_row.human_reward, 1.0, places=3)
        self.assertTrue(VectorMemoryRecord.objects.filter(namespace="rl_audio_enhancement").exists())

    def test_advanced_statistical_cross_correlation_r_julia_and_streamlined_ui(self):
        """
        Verify Advanced Multi-Stream Statistical & Cross-Correlation Analytics (Pearson/Spearman/
        Kendall + BH FDR + Time-Lagged CCF + Welch Coherence + Granger Causality + SVD PCA +
        CUSUM Change-Points + Mahalanobis Anomalies + Reproducible R & Julia Script Exports)
        AND Streamlined Unified Workspace Sidebar + Sub-Tab Navigation.
        """
        from .models import ProcessedPacket

        # 1. Runtime discovery endpoint
        rt = self.client.get("/api/analysis/statistical_runtimes/")
        self.assertEqual(rt.status_code, 200)
        self.assertTrue(rt.json()["runtimes"]["python_scipy"]["available"])

        # 2. Ingest 2 overlapping multi-sensor recordings across 2 stations
        with tempfile.TemporaryDirectory() as td:
            p1 = _make_test_rdvxm(Path(td), "9030001001", 1791940000.0, sr=8000.0, duration_s=2.5, f0=240.0, include_sensors=True)
            p2 = _make_test_rdvxm(Path(td), "9030001002", 1791940000.0, sr=8000.0, duration_s=2.5, f0=240.0, include_sensors=True)
            up1 = SimpleUploadedFile(p1.name, p1.read_bytes(), content_type="application/octet-stream")
            up2 = SimpleUploadedFile(p2.name, p2.read_bytes(), content_type="application/octet-stream")
            self.assertEqual(self.client.post("/api/passive/ingest_local/", {"files": [up1, up2]}).status_code, 200)

        p1_row = ProcessedPacket.objects.get(station_id="9030001001")
        p2_row = ProcessedPacket.objects.get(station_id="9030001002")

        # 3. Run Advanced Statistical Suite across both stations
        r_st = self.client.get(f"/api/analysis/statistical_suite/?packet_ids={p1_row.id},{p2_row.id}&engine=auto")
        self.assertEqual(r_st.status_code, 200)
        sd = r_st.json()
        self.assertTrue(sd["success"])
        self.assertTrue(sd["available"])
        self.assertGreaterEqual(len(sd["stream_names"]), 6)
        self.assertIn("pearson", sd["matrices"])
        self.assertIn("spearman", sd["matrices"])
        self.assertIn("kendall", sd["matrices"])
        self.assertGreater(len(sd["top_pairs"]), 0)
        self.assertIn("fdr_q", sd["top_pairs"][0])
        self.assertIn("optimal_lag_ms", sd["top_pairs"][0]["ccf"])
        self.assertIn("peak_coherence", sd["top_pairs"][0]["coherence"])
        self.assertGreater(len(sd["pca"]["components"]), 0)
        self.assertIn("threshold_99", sd["anomalies"])
        self.assertIn("executive_verdict", sd["structured_insights"])
        self.assertIn("cor.test", sd["reproducible_scripts"]["r_script"])
        self.assertIn("DelimitedFiles", sd["reproducible_scripts"]["julia_script"])

        # 4. Reproducible ZIP, .R, .jl & .csv exports
        r_zip = self.client.get(f"/api/analysis/statistical_suite/?packet_ids={p1_row.id}&export=zip")
        self.assertEqual(r_zip.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            names = set(zf.namelist())
            self.assertTrue({
                "redvox_synchronized_streams.csv",
                "redvox_statistical_analysis.R",
                "redvox_statistical_analysis.jl",
                "structured_analytical_insights.json",
            }.issubset(names))
        self.assertEqual(self.client.get(f"/api/analysis/statistical_suite/?packet_ids={p1_row.id}&export=r").status_code, 200)
        self.assertEqual(self.client.get(f"/api/analysis/statistical_suite/?packet_ids={p1_row.id}&export=julia").status_code, 200)
        self.assertEqual(self.client.get(f"/api/analysis/statistical_suite/?packet_ids={p1_row.id}&export=csv").status_code, 200)

        # 5. Streamlined Unified Workspace Sidebar & In-Page Sub-Tabs + OpenAPI coverage
        for url_path, expected_strip in (
            ("/devices/", "Ingest Hub"),
            ("/cloud/", "Ingest Hub"),
            ("/audio-enhancer/", "Audio &amp; AI Studio"),
            ("/nextgen/", "Audio &amp; AI Studio"),
            ("/analysis/", "Analytics Hub"),
            ("/selective-studio/", "Analytics Hub"),
        ):
            pg = self.client.get(url_path)
            self.assertEqual(pg.status_code, 200)
            self.assertContains(pg, "rv-ws-strip")
            self.assertContains(pg, expected_strip)

        sw = self.client.get("/swagger.json").json()
        for ep in (
            "/api/devices/one_click_extract/",
            "/api/devices/forensic_audit/",
            "/api/devices/adb/release/",
            "/api/devices/adb/resume/",
            "/api/enhancer/ai_enhance/",
            "/api/enhancer/rl_feedback/",
            "/api/enhancer/rl_status/",
            "/api/analysis/statistical_runtimes/",
            "/api/analysis/statistical_suite/",
        ):
            self.assertIn(ep, sw["paths"])

    def test_forensic_device_make_model_integrity_audit_and_cross_brand_reroute(self):
        """
        Forensic Hardware Attribution Guarantee:
        Prove that a Motorola `.rdvxm` packet can NEVER be assigned to a Samsung device folder
        or DB row (across both upload and ADB pull pathways), and that `/api/devices/forensic_audit/`
        verifies 100% protobuf Make/Model alignment AND detects any out-of-band tampering.
        """
        import shutil
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM
        from .device_sync_engine import (
            RemotePacketEntry,
            _upsert_device,
            get_or_create_device_sync_config,
            sync_adb_device,
            usb_devices_root,
        )
        from .models import ConnectedMobileDevice, DeviceExtractedFile

        def _make_branded_rdvxm(out_dir: Path, station_id: str, start_s: float, make: str, model: str) -> Path:
            p = _make_test_rdvxm(out_dir, station_id, start_s, sr=8000.0, duration_s=1.0, f0=210.0, include_sensors=False)
            pkt = WrappedRedvoxPacketM.from_compressed_path(str(p))
            pkt.get_station_information().set_make(make).set_model(model)
            return Path(pkt.write_compressed_to_file(str(out_dir), filename=p.name))

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            moto_pkt = _make_branded_rdvxm(tdir, "8800112233", 1791950000.0, "motorola", "moto g54 5G")
            moto_pkt_2 = _make_branded_rdvxm(tdir, "8800112233", 1791950060.0, "motorola", "moto g54 5G")
            sam_pkt = _make_branded_rdvxm(tdir, "9900445566", 1791950000.0, "samsung", "SM-G991B")

            # 1. Upload a MOTOROLA packet while mislabeling transport as SAMSUNG SM-G991B
            up_moto = SimpleUploadedFile(moto_pkt.name, moto_pkt.read_bytes(), content_type="application/octet-stream")
            r_up = self.client.post(
                "/api/devices/upload/",
                {
                    "platform": "android",
                    "serial": "R3CR40ZLG8A",
                    "transport": "webusb",
                    "manufacturer": "samsung",
                    "model": "SM-G991B",
                    "files": up_moto,
                },
            )
            self.assertEqual(r_up.status_code, 200)
            up_data = r_up.json()
            self.assertTrue(up_data["success"])
            f0 = up_data["files"][0]
            self.assertTrue(f0["forensic_verified"])
            self.assertTrue(f0["forensic_rerouted"])
            self.assertIn("motorola", f0["folder_name"].lower())
            self.assertNotIn("samsung", f0["folder_name"].lower())
            self.assertIn("motorola", f0["local_relpath"].lower())
            self.assertNotIn("samsung", f0["local_relpath"].lower())

            # Samsung device must have ZERO extracted files attributed to it for the Motorola packet
            sam_dev = ConnectedMobileDevice.objects.get(device_uid="android:R3CR40ZLG8A")
            self.assertEqual(DeviceExtractedFile.objects.filter(device=sam_dev).count(), 0)

            # 2. Simulate ADB pull on the Samsung SM-G991B transport yielding BOTH a real Samsung packet
            #    AND a stray Motorola packet -> Samsung stays in Samsung folder, Motorola isolated!
            cfg = get_or_create_device_sync_config()
            cfg.min_file_age_seconds = 0
            cfg.save(update_fields=["min_file_age_seconds"])

            entries = [
                RemotePacketEntry(
                    remote_path=f"/sdcard/RedVox/{sam_pkt.name}",
                    rel_path=sam_pkt.name,
                    filename=sam_pkt.name,
                    size_bytes=sam_pkt.stat().st_size,
                    mtime_epoch=1700000000,
                ),
                RemotePacketEntry(
                    remote_path=f"/sdcard/RedVox/{moto_pkt_2.name}",
                    rel_path=moto_pkt_2.name,
                    filename=moto_pkt_2.name,
                    size_bytes=moto_pkt_2.stat().st_size,
                    mtime_epoch=1700000000,
                ),
            ]
            src_lookup = {
                f"/sdcard/RedVox/{sam_pkt.name}": sam_pkt,
                f"/sdcard/RedVox/{moto_pkt_2.name}": moto_pkt_2,
            }

            def _fake_run_adb(args, config=None, serial=None, timeout=20.0):
                if args and args[0] == "pull":
                    src = src_lookup[args[2]]
                    shutil.copy2(str(src), args[3])
                    return SimpleNamespace(returncode=0, stdout="1 file pulled", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("viewer.device_sync_engine.scan_adb_device_files", return_value=entries), \
                 patch("viewer.device_sync_engine._run_adb", side_effect=_fake_run_adb):
                adb_stats = sync_adb_device(sam_dev, cfg)

            self.assertEqual(adb_stats["pulled"], 2)
            self.assertEqual(adb_stats["forensic_reroutes"], 1)
            self.assertEqual(DeviceExtractedFile.objects.filter(device=sam_dev).count(), 1)
            self.assertEqual(DeviceExtractedFile.objects.filter(device=sam_dev).first().filename, sam_pkt.name)

            # 3. Run live Forensic Audit API -> 100% VERIFIED_ZERO_MISMATCHES
            r_aud = self.client.get("/api/devices/forensic_audit/")
            self.assertEqual(r_aud.status_code, 200)
            aud = r_aud.json()
            self.assertEqual(aud["integrity_status"], "VERIFIED_ZERO_MISMATCHES")
            self.assertEqual(aud["mismatch_count"], 0)
            self.assertEqual(aud["files_on_disk_audited"], 3)
            self.assertEqual(aud["verified_on_disk"], 3)
            self.assertEqual(len(aud["audit_sha256"]), 64)

            # 4. Plant a deliberate out-of-band cross-brand contamination in Samsung's folder ->
            #    prove Forensic Audit catches it immediately!
            tamper_dest = usb_devices_root() / "android" / sam_dev.folder_name / "tamper_moto.rdvxm"
            shutil.copy2(str(moto_pkt), str(tamper_dest))
            r_tamper = self.client.get("/api/devices/forensic_audit/")
            self.assertEqual(r_tamper.status_code, 200)
            t_aud = r_tamper.json()
            self.assertEqual(t_aud["integrity_status"], "MISMATCHES_DETECTED")
            self.assertGreaterEqual(t_aud["mismatch_count"], 1)
            self.assertIn("motorola", t_aud["mismatches"][0]["packet_make"].lower())
            self.assertIn("samsung", t_aud["mismatches"][0]["declared_make"].lower())
            tamper_dest.unlink(missing_ok=True)

        # 5. Verify compiled WebUSB bundle has strict serial matching & ro.product.brand fallback
        bundle = Path(__file__).resolve().parent / "static" / "nextgen" / "assets" / "webusb-adb.js"
        js_txt = bundle.read_text(encoding="utf-8")
        self.assertIn("ro.product.brand", js_txt)
        self.assertIn("_rawDevices", js_txt)
        self.assertNotIn("USB interface is busy", js_txt)

    def test_uk_met_police_enf_iec61672_spl_fcht_vamp_cloud_gpu_chronos(self):
        """
        End-to-end validation of:
          1. UK Met Police (Cooper 2008/2009) / ENFSI / CrimPR Part 19 ENF accuracy & splice certificate (JSON + PDF)
          2. UK BS 4142 & IEC 61672-1 Table 3 Class 1 digital A/C/Z weighting + SPL certificate
          3. Autonomous Fan-Chirp Transform (FChT), QMUL Vamp-parity (pYIN/onsets/chroma) & Koopman VAMP
          4. Cloud GPU training backends (Modal Serverless GPU + DigitalOcean auto-destroy Droplet + ONNX callback)
          5. R dplyr tidyverse script generation + Amazon Chronos-Bolt (Apache-2.0) Split-Conformal Forecaster (PredictAI excluded)
        """
        import base64
        import hashlib
        from .enf_engine import match_enf_against_reference
        from .models import MLModelArtifact
        from .spl_metrology_engine import compute_weighted_acoustic_metrics, run_iec61672_weighting_validation

        # 1. UK Met Police / ENFSI ENF Validation API (JSON + PDF) & Reference Grid Matcher
        r_enf = self.client.get("/api/analysis/enf_validate/?nominal_hz=50")
        self.assertEqual(r_enf.status_code, 200)
        ecert = r_enf.json()["certificate"]
        self.assertEqual(ecert["verification_status"], "FORENSICALLY_VALIDATED")
        self.assertTrue(ecert["benchmark_suite"]["all_passed"])
        self.assertEqual(ecert["benchmark_suite"]["passed_count"], 6)
        self.assertEqual(len(ecert["sha256_digest"]), 64)
        self.assertTrue(any("Dlugosz" in x["rule"] for x in ecert["uk_legal_checklist"]))

        r_enf_pdf = self.client.get("/api/analysis/enf_validate/?nominal_hz=50&format=pdf")
        self.assertEqual(r_enf_pdf.status_code, 200)
        self.assertTrue(r_enf_pdf.content.startswith(b"%PDF-"))

        rng = np.random.default_rng(12345)
        ref_grid = 50.0 + np.cumsum(rng.normal(0.0, 0.008, size=180))
        q_trace = ref_grid[75:95] + rng.normal(0.0, 0.0005, size=20)
        mres = match_enf_against_reference(q_trace, ref_grid, step_seconds=1.0)
        self.assertTrue(mres["available"])
        self.assertEqual(mres["best_lag_index"], 75)
        self.assertGreater(mres["best_pearson_r"], 0.98)
        self.assertLess(mres["best_rmse_mhz"], 2.0)

        # 2. IEC 61672-1 Class 1 Digital A/C/Z Weighting & UK BS 4142 SPL Validation
        iec = run_iec61672_weighting_validation(48000.0)
        self.assertTrue(iec["all_passed"])
        self.assertLess(iec["max_deviation_db"], 1.1)
        t_sig = np.arange(48000) / 48000.0
        tone_1k = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t_sig)
        wmet = compute_weighted_acoustic_metrics(tone_1k, 48000.0, mic_calibration_offset_db=94.0)
        self.assertTrue(wmet["available"])
        # At 1 kHz, A-, C-, and Z-weighting must agree within 0.2 dB per IEC 61672-1!
        self.assertAlmostEqual(wmet["L_Aeq"], wmet["L_Zeq"], delta=0.25)
        self.assertAlmostEqual(wmet["L_Ceq"], wmet["L_Zeq"], delta=0.25)
        self.assertIn("bs4142", wmet)

        r_spl = self.client.get("/api/analysis/spl_validate/?value=0.001&unit=kPa")
        self.assertEqual(r_spl.status_code, 200)
        scert = r_spl.json()["certificate"]
        self.assertEqual(scert["certificate_version"], "RVX-SPL-METROLOGY-2.0-UK")
        self.assertTrue(scert["iec61672_weighting_validation"]["all_passed"])
        self.assertGreaterEqual(len(scert["admissibility"]["uk_crimpr19_fsr_checklist"]), 3)

        # 3. Autonomous FChT + Dual VAMP (QMUL Vamp + Koopman VAMP) + Fine-Tuning Feature Blocks
        sr = 8000.0
        tc = np.arange(int(sr * 1.5)) / sr
        f_inst = 220.0 + 260.0 * tc
        phi = 2.0 * np.pi * np.cumsum(f_inst) / sr
        chirp = (0.45 * np.sin(phi) + 0.22 * np.sin(2.0 * phi)).tolist()
        r_tfr = self.client.post(
            "/api/ml-studio/tfr_vamp/",
            data=json.dumps({"audio": chirp, "sample_rate": sr}),
            content_type="application/json",
        )
        self.assertEqual(r_tfr.status_code, 200)
        td = r_tfr.json()
        self.assertTrue(td["success"])
        self.assertTrue(td["fcht"]["available"])
        self.assertTrue(td["vamp"]["available"])
        self.assertTrue(td["koopman_vamp"]["available"])
        self.assertGreaterEqual(td["fcht"]["summary"]["sparsity_gain_over_stft"], 1.0)
        self.assertIn("primary_transform", td["autonomous_selection"])

        ft_cat = self.client.get("/api/ml-studio/finetune/catalog/").json()
        for blk in ("fcht_chirp_harmonics", "vamp_pyin_onsets", "koopman_vamp_modes"):
            self.assertIn(blk, ft_cat["feature_blocks"])

        # 4. Cloud GPU Training (Modal Serverless GPU + DigitalOcean Auto-Destroy + ONNX Callback)
        r_cfg = self.client.post(
            "/api/ml-studio/cloud_gpu/config/",
            data=json.dumps({
                "default_provider": "modal_serverless_gpu",
                "modal_endpoint_url": "https://example--redvox.modal.run",
                "do_api_token": "dop_v1_secret_test_token",
                "do_max_ttl_minutes": 60,
            }),
            content_type="application/json",
        )
        self.assertEqual(r_cfg.status_code, 200)
        cfg_pub = r_cfg.json()
        self.assertTrue(cfg_pub["digitalocean"]["has_api_token"])
        self.assertNotIn("dop_v1_secret_test_token", json.dumps(cfg_pub))

        r_m = self.client.post(
            "/api/ml-studio/cloud_gpu/launch/",
            data=json.dumps({"provider": "modal_serverless_gpu", "model_name": "Modal FChT Test", "gpu": "L4", "dry_run": True}),
            content_type="application/json",
        )
        self.assertEqual(r_m.status_code, 200)
        self.assertEqual(r_m.json()["job"]["status"], "dry_run_validated")
        self.assertIn("modal.App", r_m.json()["job"]["blueprint_script_preview"])

        r_do = self.client.post(
            "/api/ml-studio/cloud_gpu/launch/",
            data=json.dumps({"provider": "digitalocean_gpu_droplet", "model_name": "DO Watchdog Test", "dry_run": True}),
            content_type="application/json",
        )
        self.assertEqual(r_do.status_code, 200)
        self.assertIn("api.digitalocean.com/v2/droplets", r_do.json()["job"]["blueprint_script_preview"])

        r_bp = self.client.get("/api/ml-studio/cloud_gpu/blueprint/")
        self.assertEqual(r_bp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(r_bp.content)) as zf:
            self.assertIn("redvox_modal_trainer.py", zf.namelist())
            self.assertIn("redvox_digitalocean_gpu_cloud_init.yaml", zf.namelist())

        dummy_onnx = b"ONNX_TEST_BINARY_PAYLOAD_V1"
        r_cb = self.client.post(
            "/api/ml-studio/cloud_gpu/callback/",
            data=json.dumps({
                "job_id": "gpu_test_cb_01",
                "provider": "modal_serverless_gpu",
                "model_name": "Modal Callback Classifier",
                "classes": ["Ambient", "Drone"],
                "onnx_b64": base64.b64encode(dummy_onnx).decode("ascii"),
                "onnx_sha256": hashlib.sha256(dummy_onnx).hexdigest(),
                "metrics": {"train_accuracy": 0.96},
            }),
            content_type="application/json",
        )
        self.assertEqual(r_cb.status_code, 200)
        self.assertTrue(MLModelArtifact.objects.filter(model_id="cloud_gpu_gpu_test_cb_01").exists())

        # 5. Open-Weights Amazon Chronos-Bolt (Apache-2.0) Split-Conformal Forecaster (NO PredictAI) & R dplyr
        # Also verify GET /api/analysis/forecast/?horizon=10 (NumPy t_grid path!)
        r_fc_get = self.client.get("/api/analysis/forecast/?horizon=10")
        self.assertEqual(r_fc_get.status_code, 200)
        self.assertTrue(r_fc_get.json()["success"])
        series_t = np.linspace(0, 60, 64)
        series_y = (60.0 + 2.5 * np.sin(2.0 * np.pi * series_t / 12.0) + 0.05 * series_t).tolist()
        r_fc = self.client.post(
            "/api/analysis/forecast/",
            data=json.dumps({"values": series_y, "timestamps": series_t.tolist(), "stream": "barometer_db_spl", "unit": "dB SPL", "horizon": 12}),
            content_type="application/json",
        )
        self.assertEqual(r_fc.status_code, 200)
        fd = r_fc.json()
        self.assertTrue(fd["success"])
        self.assertTrue(fd["backends"]["predictai_excluded"])
        self.assertIn("Apache-2.0", fd["legal_and_scientific_profile"]["license"])
        self.assertEqual(fd["legal_and_scientific_profile"]["legal_recognition_status"], "NO_JUDICIAL_PRECEDENT_YET — CORROBORATIVE_ANALYTICAL_TOOL_ONLY")
        fc = fd["forecast"]
        self.assertEqual(len(fc["median"]), 12)
        for i in range(12):
            self.assertLessEqual(fc["lower_95"][i], fc["lower_80"][i])
            self.assertLessEqual(fc["lower_80"][i], fc["median"][i])
            self.assertLessEqual(fc["median"][i], fc["upper_80"][i])
            self.assertLessEqual(fc["upper_80"][i], fc["upper_95"][i])

        # Verify dplyr check in statistical_runtimes & Swagger coverage for all 7 new endpoints
        rt = self.client.get("/api/analysis/statistical_runtimes/").json()
        self.assertIn("dplyr_available", rt["runtimes"]["r_stats"])

        sw = self.client.get("/swagger.json").json()
        for ep in (
            "/api/analysis/enf_validate/",
            "/api/analysis/forecast/",
            "/api/ml-studio/tfr_vamp/",
            "/api/ml-studio/cloud_gpu/config/",
            "/api/ml-studio/cloud_gpu/launch/",
            "/api/ml-studio/cloud_gpu/blueprint/",
            "/api/ml-studio/cloud_gpu/callback/",
        ):
            self.assertIn(ep, sw["paths"])
