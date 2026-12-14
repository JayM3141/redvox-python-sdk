"""
Comprehensive unit and integration tests for:
- RedVox Next-Gen Audio Engine & SQLite catalog index
- All-years selection including 2026+
- Multi-file continuous chronological streaming (skip/pad gaps + HTTP 206 Range)
- Single-file download and Bulk Extraction & Download (ZIP WAV, ZIP Raw+WAV, Continuous WAV)
- Multi-file upload and mocked RedVox Cloud Server session query & packet sync
- Dual-device (2 phones) and Quad-device (4 room corners) multi-station integration:
  - Overlap window discovery
  - Side-by-side aligned waveforms, auxiliary telemetry, and cross-correlation delay estimation
  - Synchronized per-channel audio streaming with HTTP 206 Range
  - Holistic overlapping merged audio export (mono_mix, stereo_mix, multichannel,
    strict overlap enforcement, per-channel muting, RMS balancing, delay alignment, ZIP bundle)
"""

import io
import json
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import scipy.io.wavfile as wavfile
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from viewer.audio_engine import (
    audio_catalog,
    extract_wav_bytes,
    format_duration,
    get_waveform_peaks,
    selectable_years,
)
from viewer.multidevice_engine import (
    compute_strict_overlap,
    estimate_delay_ms,
    find_aligned_windows,
    generate_demo_room_array,
    merge_overlapping_audio,
)


def _make_synthetic_rdvxm(
    out_dir: Path,
    station_id: str,
    start_epoch_s: float,
    duration_s: float = 4.0,
    rate: float = 8000.0,
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
    delay_ms: float = 0.0,
    make: str = "TestMake",
    model: str = "PhoneModel",
    with_aux: bool = True,
) -> Path:
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

    n = int(round(duration_s * rate))
    t = np.arange(n, dtype=np.float64) / rate - (delay_ms / 1000.0)
    # Use a distinct broadband-ish impulse + tone so cross-correlation peaks cleanly
    sig = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    impulse_t = 1.5
    env = np.exp(-np.maximum(0.0, t - impulse_t) * 40.0) * (t >= impulse_t)
    sig += 0.4 * env * np.sin(2.0 * np.pi * 1100.0 * (t - impulse_t))
    sig = np.clip(sig, -0.95, 0.95).astype(np.float32)

    pkt = WrappedRedvoxPacketM.new()
    pkt.set_api(1000.0)
    pkt.get_station_information().set_id(station_id).set_uuid(f"uuid-{station_id}").set_make(make).set_model(model)
    pkt.get_timing_information().set_packet_start_mach_timestamp(start_epoch_s * 1e6)

    sensors = pkt.get_sensors()
    audio = sensors.new_audio()
    audio.set_sample_rate(rate).set_first_sample_timestamp(start_epoch_s * 1e6).set_sensor_description(f"Mic {station_id}")
    audio.get_samples().set_values(sig)

    if with_aux:
        ts_aux = (start_epoch_s + np.arange(10) * 0.1) * 1e6
        baro = sensors.new_pressure()
        baro.get_timestamps().set_timestamps(ts_aux)
        baro.get_samples().set_values(np.full(10, 101.32))

        acc = sensors.new_accelerometer()
        acc.get_timestamps().set_timestamps(ts_aux)
        acc.get_x_samples().set_values(np.zeros(10))
        acc.get_y_samples().set_values(np.zeros(10))
        acc.get_z_samples().set_values(np.full(10, 9.81))

    fname = f"{station_id}_{int(round(start_epoch_s * 1e6))}.rdvxm"
    return Path(pkt.write_compressed_to_file(str(out_dir), filename=fname))


def _ensure_ci_samples():
    """Ensure >=2 audio RedVox packets exist in MEDIA_ROOT/samples on clean CI/Docker checkouts."""
    import shutil
    from django.conf import settings as dj_settings

    samples_dir = Path(dj_settings.MEDIA_ROOT) / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    existing = list(samples_dir.glob("*.rdvxm")) + list(samples_dir.glob("*.rdvxz"))
    if len(existing) >= 2:
        return
    src_dir = Path(dj_settings.REPO_ROOT) / "redvox" / "tests" / "test_data"
    if src_dir.exists():
        for ext in ("*.rdvxm", "*.rdvxz"):
            for f in src_dir.glob(ext):
                dest = samples_dir / f.name
                if not dest.exists():
                    shutil.copy2(f, dest)
    existing = list(samples_dir.glob("*.rdvxm")) + list(samples_dir.glob("*.rdvxz"))
    if len(existing) < 2:
        base_s = datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc).timestamp()
        _make_synthetic_rdvxm(samples_dir, "20269001", base_s, duration_s=2.0)
        _make_synthetic_rdvxm(samples_dir, "20269001", base_s + 2.0, duration_s=2.0)


class RedvoxAudioEngineTestCase(TestCase):
    """Tests for RedvoxAudioCatalog indexing, year selection (2026+), and audio extraction."""

    def setUp(self):
        _ensure_ci_samples()
        self.catalog = audio_catalog

    def test_duration_formatting(self):
        self.assertEqual(format_duration(0), "00:00")
        self.assertEqual(format_duration(65), "01:05")
        self.assertEqual(format_duration(3665), "1h 01m 05s")

    def test_selectable_years_includes_2026_and_future(self):
        yrs = selectable_years([2018, 2020])
        self.assertIn(2015, yrs)
        self.assertIn(2025, yrs)
        self.assertIn(2026, yrs)
        self.assertIn(2027, yrs)
        self.assertNotIn(1999, yrs)

        # Future year present in data extends the range automatically
        yrs_future = selectable_years([2029])
        self.assertIn(2029, yrs_future)

        # Outlier 1970 included without flooding 1971..2014
        yrs_outlier = selectable_years([1970, 2020])
        self.assertIn(1970, yrs_outlier)
        self.assertNotIn(1985, yrs_outlier)
        self.assertIn(2026, yrs_outlier)

    def test_catalog_indexing(self):
        summary = self.catalog.scan_catalog(force=True)
        for key in (
            "total_files", "total_duration_seconds", "total_duration_formatted",
            "hierarchy", "tracks", "selectable_years", "station_details",
        ):
            self.assertIn(key, summary)

        self.assertGreater(summary["total_files"], 0)
        self.assertGreater(summary["total_duration_seconds"], 0)
        self.assertIn(2026, summary["selectable_years"])
        self.assertIn(2027, summary["selectable_years"])

        track = summary["tracks"][0]
        for field in ("id", "filename", "station_id", "api_version", "sample_rate_hz", "duration_s", "stream_url", "metadata_url", "download_url"):
            self.assertIn(field, track)

    def test_audio_extraction_and_resampling(self):
        summary = self.catalog.scan_catalog(force=False)
        track = summary["tracks"][0]
        meta = self.catalog.get_metadata(track["id"])
        self.assertIsNotNone(meta)

        wav_bytes, final_rate, num_samples = extract_wav_bytes(meta)
        self.assertIsInstance(wav_bytes, bytes)
        self.assertGreater(len(wav_bytes), 44)
        self.assertGreater(final_rate, 0)
        self.assertGreater(num_samples, 0)

        peaks = get_waveform_peaks(meta, num_points=120)
        self.assertIsInstance(peaks, list)
        self.assertEqual(len(peaks), 120)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in peaks))


class RedvoxAudioApiViewsTestCase(TestCase):
    """Tests for Django REST endpoints, continuous playback, and bulk extraction/download."""

    def setUp(self):
        _ensure_ci_samples()
        self.client = Client()
        summary = audio_catalog.scan_catalog(force=True)
        self.track = summary["tracks"][0] if summary["tracks"] else None

    def test_api_catalog_endpoint(self):
        url = reverse("api_audio_catalog")
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)

        data = json.loads(response.content)
        self.assertTrue(data.get("success"))
        self.assertIn("selectable_years", data)
        self.assertIn(2026, data["selectable_years"])
        self.assertIn("station_details", data)
        self.assertIn("overlap_windows_count", data)

    def test_api_stream_full(self):
        self.assertIsNotNone(self.track)
        url = reverse("api_audio_stream", args=[self.track["id"]])
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "audio/wav")
        self.assertEqual(response["Accept-Ranges"], "bytes")
        self.assertGreater(int(response["Content-Length"]), 0)

    def test_api_stream_partial_range(self):
        self.assertIsNotNone(self.track)
        url = reverse("api_audio_stream", args=[self.track["id"]])
        response = self.client.get(url, HTTP_RANGE="bytes=0-1023")
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response["Content-Type"], "audio/wav")
        self.assertIn("bytes 0-1023/", response["Content-Range"])
        self.assertEqual(len(b"".join(response.streaming_content)), 1024)

    def test_api_download_single_wav(self):
        self.assertIsNotNone(self.track)
        url = reverse("api_audio_download", args=[self.track["id"]])
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "audio/wav")
        self.assertIn("attachment;", response["Content-Disposition"])
        rate, data = wavfile.read(io.BytesIO(response.content))
        self.assertGreater(rate, 0)
        self.assertGreater(len(data), 0)

    def test_api_metadata_endpoint(self):
        self.assertIsNotNone(self.track)
        url = reverse("api_audio_metadata", args=[self.track["id"]])
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.content)
        self.assertTrue(data.get("success"))
        self.assertEqual(data["id"], self.track["id"])
        self.assertIn("waveform_peaks", data)

    def test_api_continuous_stream_and_range(self):
        summary = audio_catalog.scan_catalog(force=False)
        ids = ",".join(t["id"] for t in summary["tracks"][:2])
        url = reverse("api_audio_continuous")
        resp = self.client.get(url, {"track_ids": ids, "gap_mode": "skip"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp["Content-Type"], "audio/wav")
        self.assertEqual(resp["Accept-Ranges"], "bytes")
        body = b"".join(resp.streaming_content)
        rate, data = wavfile.read(io.BytesIO(body))
        self.assertGreaterEqual(rate, 8000)
        self.assertGreater(len(data), 0)

        # Partial byte-range request on continuous stream
        resp_206 = self.client.get(url, {"track_ids": ids, "gap_mode": "skip"}, HTTP_RANGE="bytes=0-511")
        self.assertEqual(resp_206.status_code, 206)
        self.assertEqual(len(b"".join(resp_206.streaming_content)), 512)

    def test_api_bulk_download_zip_and_concat(self):
        summary = audio_catalog.scan_catalog(force=False)
        ids = ",".join(t["id"] for t in summary["tracks"][:2])
        url = reverse("api_audio_bulk_download")

        # 1. ZIP of extracted WAVs + manifests
        resp_zip = self.client.get(url, {"mode": "zip_wav", "track_ids": ids})
        self.assertEqual(resp_zip.status_code, 200)
        self.assertEqual(resp_zip["Content-Type"], "application/zip")
        zip_raw = b"".join(resp_zip.streaming_content) if getattr(resp_zip, "streaming", False) else resp_zip.content
        resp_zip.close()
        with zipfile.ZipFile(io.BytesIO(zip_raw), "r") as zf:
            names = zf.namelist()
            self.assertIn("manifest.json", names)
            self.assertIn("manifest.csv", names)
            wav_files = [n for n in names if n.endswith(".wav")]
            self.assertEqual(len(wav_files), 2)
            # Validate WAV payload inside zip
            rate, arr = wavfile.read(io.BytesIO(zf.read(wav_files[0])))
            self.assertGreater(rate, 0)
            self.assertGreater(len(arr), 0)

        # 2. Single continuous chronological WAV bulk download
        resp_concat = self.client.get(url, {"mode": "concat_wav", "track_ids": ids})
        self.assertEqual(resp_concat.status_code, 200)
        self.assertEqual(resp_concat["Content-Type"], "audio/wav")
        self.assertIn("attachment;", resp_concat["Content-Disposition"])

    def test_nextgen_player_template_view(self):
        url = reverse("nextgen_player")
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Continuous Audio Playback")
        self.assertContains(response, "createApp")
        self.assertContains(response, "Multi-Device Array")

    def test_nextgen_spa_view(self):
        url = reverse("nextgen_spa")
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'id="app"')


class MultiDeviceAndCloudSyncTestCase(TestCase):
    """
    End-to-end tests using isolated temporary MEDIA_ROOT with synthetic 2026 dual-phone
    and 4-corner room RedVox sensor arrays, verifying:
    - Exact overlap discovery across stations
    - Side-by-side aligned telemetry + cross-correlation delay estimation
    - Synchronized per-channel streaming
    - Strictly overlapping holistic merged audio export (mono, stereo, multichannel,
      per-channel muting, delay alignment, ZIP bundle, non-overlap rejection)
    - RedVox Cloud Server session query & packet sync
    - Multi-file upload
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.media_dir = Path(self.tmp.name)
        (self.media_dir / "uploads").mkdir(parents=True, exist_ok=True)
        (self.media_dir / "cloud").mkdir(parents=True, exist_ok=True)
        self.override = override_settings(MEDIA_ROOT=str(self.media_dir))
        self.override.enable()
        self.client = Client()

        # Create 2 overlapping phones recorded in 2026:
        # Phone A (20260101): 12:00:00 .. 12:00:06 (6s)
        # Phone B (20260102): 12:00:02 .. 12:00:08 (6s, delayed acoustically by 10ms)
        # Exact overlap = 12:00:02 .. 12:00:06 (4.0s)!
        # Non-overlapping Phone C (20260199): 13:00:00 .. 13:00:04 (1 hour later)
        self.base_s = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp()
        _make_synthetic_rdvxm(
            self.media_dir / "uploads", "20260101", self.base_s, duration_s=6.0,
            freq_hz=300.0, amplitude=0.5, delay_ms=0.0, make="Google", model="Pixel 9",
        )
        _make_synthetic_rdvxm(
            self.media_dir / "uploads", "20260102", self.base_s + 2.0, duration_s=6.0,
            freq_hz=300.0, amplitude=0.35, delay_ms=0.0, make="Apple", model="iPhone 16",
        )
        _make_synthetic_rdvxm(
            self.media_dir / "uploads", "20260199", self.base_s + 3600.0, duration_s=4.0,
            freq_hz=500.0, amplitude=0.4, make="Samsung", model="Galaxy S25",
        )
        audio_catalog.scan_catalog(force=True)

    def tearDown(self):
        self.override.disable()
        audio_catalog.scan_catalog(force=True)
        self.tmp.cleanup()

    def test_2026_year_filtering_and_overlap_discovery(self):
        # Catalog query for 2026 finds all 3 synthetic 2026 packets
        resp = self.client.get(reverse("api_audio_catalog"), {"year": "2026"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["total_files"], 3)
        self.assertIn(2026, data["available_years"])
        self.assertEqual(data["overlap_windows_count"], 1)

        # Overlaps endpoint finds exact 4.0s intersection between 20260101 & 20260102
        ov_resp = self.client.get(reverse("api_multidevice_overlaps"), {"year": "2026"})
        self.assertEqual(ov_resp.status_code, 200)
        ov_data = ov_resp.json()
        self.assertEqual(ov_data["total_windows"], 1)
        w = ov_data["windows"][0]
        self.assertEqual(w["station_ids"], ["20260101", "20260102"])
        self.assertAlmostEqual(w["duration_s"], 4.0, delta=0.05)
        self.assertAlmostEqual(w["start_epoch_s"], self.base_s + 2.0, delta=0.05)
        self.assertAlmostEqual(w["end_epoch_s"], self.base_s + 6.0, delta=0.05)

    def test_side_by_side_aligned_data_and_channel_streams(self):
        resp = self.client.get(
            reverse("api_multidevice_aligned"),
            {"stations": "20260101,20260102"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["station_count"], 2)
        self.assertAlmostEqual(data["duration_s"], 8.0, delta=0.05)
        self.assertIsNotNone(data["strict_overlap"])
        self.assertAlmostEqual(data["strict_overlap"]["duration_s"], 4.0, delta=0.05)

        # Verify side-by-side waveform envelopes & auxiliary telemetry
        ch0, ch1 = data["channels"]
        self.assertEqual(len(ch0["waveform_peaks"]), 240)
        self.assertEqual(len(ch1["waveform_peaks"]), 240)
        self.assertIn("pressure_kpa", ch0["telemetry"])
        self.assertIn("accelerometer_m_s2", ch0["telemetry"])
        self.assertAlmostEqual(ch0["telemetry"]["pressure_kpa"]["mean"], 101.32, delta=0.05)

        # Verify synchronized per-channel audio stream works and supports HTTP 206 Range
        stream_resp = self.client.get(ch0["stream_url"])
        self.assertEqual(stream_resp.status_code, 200)
        self.assertEqual(stream_resp["Content-Type"], "audio/wav")
        raw_wav = b"".join(stream_resp.streaming_content)
        rate, samples = wavfile.read(io.BytesIO(raw_wav))
        self.assertEqual(rate, data["sample_rate_hz"])
        self.assertAlmostEqual(len(samples) / rate, 8.0, delta=0.05)

        range_resp = self.client.get(ch1["stream_url"], HTTP_RANGE="bytes=0-255")
        self.assertEqual(range_resp.status_code, 206)
        self.assertEqual(len(b"".join(range_resp.streaming_content)), 256)

    def test_holistic_merged_export_strict_overlap_modes_and_muting(self):
        url = reverse("api_multidevice_export_merged")

        # 1. Mono holistic blend strictly over the 4.0s overlap
        r_mono = self.client.post(
            url,
            json.dumps({
                "stations": ["20260101", "20260102"],
                "overlap_only": True,
                "mix_mode": "mono_mix",
                "norm": "rms_match",
            }),
            content_type="application/json",
        )
        self.assertEqual(r_mono.status_code, 200)
        self.assertEqual(r_mono["Content-Type"], "audio/wav")
        self.assertEqual(r_mono["X-RedVox-Channels"], "1")
        self.assertAlmostEqual(float(r_mono["X-RedVox-Duration-S"]), 4.0, delta=0.05)
        rate, arr_mono = wavfile.read(io.BytesIO(r_mono.content))
        self.assertEqual(arr_mono.ndim, 1)
        self.assertAlmostEqual(len(arr_mono) / rate, 4.0, delta=0.05)
        self.assertGreater(int(np.max(np.abs(arr_mono))), 1000)

        # 2. Spatial stereo mix honoring per-device pans
        r_stereo = self.client.post(
            url,
            json.dumps({
                "stations": ["20260101", "20260102"],
                "overlap_only": True,
                "mix_mode": "stereo_mix",
                "pans": {"20260101": -1.0, "20260102": 1.0},
            }),
            content_type="application/json",
        )
        self.assertEqual(r_stereo.status_code, 200)
        rate, arr_stereo = wavfile.read(io.BytesIO(r_stereo.content))
        self.assertEqual(arr_stereo.shape[1], 2)
        self.assertAlmostEqual(arr_stereo.shape[0] / rate, 4.0, delta=0.05)

        # 3. Multichannel WAV (2 discrete synced channels) + ZIP bundle with JSON profile
        r_bundle = self.client.post(
            url,
            json.dumps({
                "stations": ["20260101", "20260102"],
                "overlap_only": True,
                "mix_mode": "multichannel",
                "align_delay": True,
                "bundle_zip": True,
            }),
            content_type="application/json",
        )
        self.assertEqual(r_bundle.status_code, 200)
        self.assertEqual(r_bundle["Content-Type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(r_bundle.content), "r") as zf:
            self.assertIn("holistic_sound_profile.json", zf.namelist())
            profile = json.loads(zf.read("holistic_sound_profile.json"))
            self.assertEqual(profile["channels"], 2)
            self.assertEqual(profile["stations_included"], ["20260101", "20260102"])
            wav_name = [n for n in zf.namelist() if n.endswith(".wav")][0]
            _, arr_mc = wavfile.read(io.BytesIO(zf.read(wav_name)))
            self.assertEqual(arr_mc.shape[1], 2)

        # 4. Per-channel muting excludes muted device from merged output
        r_muted = self.client.post(
            url,
            json.dumps({
                "stations": ["20260101", "20260102"],
                "muted": ["20260102"],
                "overlap_only": True,
                "mix_mode": "multichannel",
            }),
            content_type="application/json",
        )
        self.assertEqual(r_muted.status_code, 200)
        self.assertEqual(r_muted["X-RedVox-Stations"], "20260101")
        self.assertEqual(r_muted["X-RedVox-Channels"], "1")

        # 5. Non-overlapping stations cleanly rejected with 400 when overlap_only=True
        r_no_ov = self.client.post(
            url,
            json.dumps({
                "stations": ["20260101", "20260199"],
                "overlap_only": True,
            }),
            content_type="application/json",
        )
        self.assertEqual(r_no_ov.status_code, 400)
        self.assertIn("No overlapping timestamps", r_no_ov.json()["error"])

    def test_four_corner_room_demo_array_and_quadraphonic_merge(self):
        # Trigger 4-corner 2026 demo room array endpoint
        r_demo = self.client.post(
            reverse("api_multidevice_demo_array"),
            json.dumps({"year": 2026}),
            content_type="application/json",
        )
        self.assertEqual(r_demo.status_code, 200)
        demo_data = r_demo.json()
        self.assertTrue(demo_data["success"])
        self.assertEqual(len(demo_data["station_ids"]), 4)

        # Export all 4 room corners as a single 4-channel synchronized overlapping WAV!
        r_quad = self.client.post(
            reverse("api_multidevice_export_merged"),
            json.dumps({
                "stations": demo_data["station_ids"],
                "overlap_only": True,
                "mix_mode": "multichannel",
                "norm": "rms_match",
                "align_delay": True,
            }),
            content_type="application/json",
        )
        self.assertEqual(r_quad.status_code, 200)
        self.assertEqual(r_quad["X-RedVox-Channels"], "4")
        rate, quad_arr = wavfile.read(io.BytesIO(r_quad.content))
        self.assertEqual(quad_arr.shape[1], 4)
        # Corners span [0..10], [1..11], [1.5..11], [0.5..11.5] -> exact strict overlap = [1.5 .. 10.0] = 8.5s!
        self.assertAlmostEqual(quad_arr.shape[0] / rate, 8.5, delta=0.1)

    def test_cross_correlation_delay_estimation(self):
        rate = 8000
        rng = np.random.default_rng(42)
        ref = rng.normal(0.0, 1.0, size=rate * 2).astype(np.float32)
        shift_samples = 80  # exactly +10.0 ms
        delayed = np.zeros_like(ref)
        delayed[shift_samples:] = ref[:-shift_samples]
        lag_ms, corr = estimate_delay_ms(ref, delayed, rate)
        self.assertAlmostEqual(lag_ms, 10.0, delta=0.5)
        self.assertGreater(corr, 0.9)

    def test_cloud_catalog_and_sync_ingests_server_audio(self):
        # Create a real packet bytes buffer to serve via mocked S3 signed URL download
        with tempfile.TemporaryDirectory() as src_tmp:
            pkt_path = _make_synthetic_rdvxm(
                Path(src_tmp), "20260777", self.base_s + 2.0, duration_s=4.0,
                make="CloudPhone", model="Pixel 9 Pro",
            )
            pkt_bytes = pkt_path.read_bytes()
            pkt_name = pkt_path.name

        fake_session = SimpleNamespace(
            id="20260777",
            uuid="u-777",
            desc="Cloud session",
            owner="user@example.com",
            make="CloudPhone",
            model="Pixel 9 Pro",
            api=1000,
            n_pkts=1,
            packet_dur=4.0,
            private=True,
            timing=SimpleNamespace(
                first_data_dt=lambda: datetime(2026, 7, 1, 12, 0, 2, tzinfo=timezone.utc),
                last_data_dt=lambda: datetime(2026, 7, 1, 12, 0, 6, tzinfo=timezone.utc),
            ),
            session_key=lambda: "20260777:u-777:1",
        )

        mock_client = MagicMock()
        mock_client.auth_token = "fake-token-xyz"
        mock_client.request_session_models.return_value = SimpleNamespace(sessions=[fake_session])
        mock_client.request_data_range.return_value = SimpleNamespace(
            signed_urls=[f"https://s3.amazonaws.com/rdvxdata/2026/07/01/{pkt_name}?X-Amz-Algorithm=AWS4"]
        )

        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_client
        mock_cm.__exit__.return_value = False

        mock_http_resp = MagicMock()
        mock_http_resp.status_code = 200
        mock_http_resp.content = pkt_bytes

        with patch("redvox.cloud.client.cloud_client", return_value=mock_cm), \
             patch("viewer.cloud_audio_sync.requests.get", return_value=mock_http_resp):
            # 1. Query remote sessions for 2026
            r_cat = self.client.post(
                reverse("api_audio_cloud_catalog"),
                json.dumps({"auth_token": "fake-token-xyz", "year": "2026"}),
                content_type="application/json",
            )
            self.assertEqual(r_cat.status_code, 200)
            cat_data = r_cat.json()
            self.assertEqual(cat_data["status"], "connected")
            self.assertEqual(cat_data["total_remote_sessions"], 1)
            self.assertIn(2026, cat_data["remote_years"])

            # 2. Sync & download audio packets from RedVox server
            r_sync = self.client.post(
                reverse("api_audio_cloud_sync"),
                json.dumps({"auth_token": "fake-token-xyz", "station_ids": ["20260777"], "year": "2026"}),
                content_type="application/json",
            )
            self.assertEqual(r_sync.status_code, 200)
            sync_data = r_sync.json()
            self.assertTrue(sync_data["success"])
            self.assertEqual(sync_data["downloaded_files"], 1)

        # Verify downloaded server packet is now indexed, tagged source='cloud', and overlapping with local phones!
        cat = self.client.get(reverse("api_audio_catalog"), {"year": "2026"}).json()
        cloud_tracks = [t for t in cat["tracks"] if t["station_id"] == "20260777"]
        self.assertEqual(len(cloud_tracks), 1)
        self.assertEqual(cloud_tracks[0]["source"], "cloud")

    def test_upload_local_packet_endpoint(self):
        with tempfile.TemporaryDirectory() as src_tmp:
            p = _make_synthetic_rdvxm(Path(src_tmp), "20260888", self.base_s, duration_s=2.0)
            upload = SimpleUploadedFile(p.name, p.read_bytes(), content_type="application/octet-stream")
            resp = self.client.post(reverse("api_audio_upload"), {"files": [upload]})
            self.assertEqual(resp.status_code, 200)
            d = resp.json()
            self.assertTrue(d["success"])
            self.assertIn(p.name, d["uploaded"])
