"""
End-to-End RedVox Cloud API Server Extraction & Full-Day Audio Merge Tests.

Spins up a REAL local HTTP RedVox Cloud API + S3 Signed-URL server implementing the
exact RedVox Cloud wire protocol (`redvox/cloud/routes.py`) and drives the UNMOCKED
Django application + UNMOCKED `redvox.cloud.client.cloud_client` from a completely empty
`MEDIA_ROOT` (RedVox API server alone — zero pre-existing local files!).

Verifies:
1. Full single-day series extraction of 600 `.rdvxm` files (spanning 00:00–23:59 UTC,
   surpassing the legacy 500-file cap) strictly filtered to that single day (`date=2026-07-15`).
2. Individual 16-bit PCM `.wav` extraction for EVERY `.rdvxm` file in the day.
3. Full chronological merged `.wav` joining ALL 600 files together via streaming disk-backed
   stitching (exact sample count, dominant-frequency verification at start/middle/end, zero
   truncation, Zip64 streaming archive, and HTTP 206 byte-range seeking).
4. Passive backend service multi-batch online pagination from the same HTTP RedVox API server
   with zero dropped packets across batch caps, aligned `.rdvxm`/`.wav`/transcript retention,
   and full continuous audio merge of passively ingested packets.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import threading
import time
import wave
import zipfile
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Tuple
from unittest.mock import patch

import numpy as np
from django.test import Client, TestCase, override_settings

from .audio_engine import audio_catalog
from .models import AudioTranscript, MonitoredStation, ProcessedPacket
from .passive_ingest import poll_station


def _make_rdvxm_packet_bytes(
    station_id: str,
    start_epoch_s: float,
    duration_s: float,
    sample_rate_hz: float,
    tone_hz: float,
    tmp_dir: Path,
) -> Tuple[str, bytes]:
    """Generate a real LZ4-compressed API 1000 (.rdvxm) packet with a distinct frequency tone."""
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

    n = int(round(duration_s * sample_rate_hz))
    t = np.arange(n, dtype=np.float64) / sample_rate_hz
    sig = (0.65 * np.sin(2.0 * np.pi * tone_hz * t)).astype(np.float32)

    start_us = start_epoch_s * 1e6
    pkt = WrappedRedvoxPacketM.new()
    pkt.set_api(1000.0)
    pkt.get_station_information().set_id(station_id).set_uuid(f"e2e-{station_id}").set_make("Google").set_model("Pixel 9 Pro")
    pkt.get_timing_information().set_packet_start_mach_timestamp(start_us)
    pkt.get_timing_information().set_packet_end_mach_timestamp((start_epoch_s + duration_s) * 1e6)

    sensors = pkt.get_sensors()
    audio = sensors.new_audio()
    audio.set_sample_rate(sample_rate_hz).set_first_sample_timestamp(start_us).set_sensor_description("Primary Mic")
    audio.get_samples().set_values(sig)

    dt = datetime.fromtimestamp(start_epoch_s, tz=timezone.utc)
    fname = f"{station_id}_{int(round(start_us))}.rdvxm"
    key = f"api1000/{dt.year:04d}/{dt.month:02d}/{dt.day:02d}/{fname}"
    written = Path(pkt.write_compressed_to_file(str(tmp_dir), filename=fname))
    raw = written.read_bytes()
    written.unlink()
    return key, raw


class _LocalRedVoxCloudServer:
    """
    Real HTTP server speaking the exact RedVox Cloud API v1/v3 JSON wire protocol +
    S3 signed-URL `.rdvxm` downloads, allowing 100% unmocked `CloudClient` E2E tests.
    """

    def __init__(self):
        # Stored packets: list of (station_id, start_epoch_s, end_epoch_s, s3_key, raw_bytes)
        self.packets: List[Tuple[str, float, float, str, bytes]] = []
        self.key_to_bytes: Dict[str, bytes] = {}
        self.valid_token = "e2e-live-redvox-token-2026"
        self.request_log: List[Tuple[str, str]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def add_packet(self, station_id: str, start_epoch_s: float, duration_s: float, s3_key: str, raw: bytes) -> None:
        self.packets.append((station_id, start_epoch_s, start_epoch_s + duration_s, s3_key, raw))
        self.key_to_bytes[s3_key] = raw

    def start(self) -> int:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_json(self, payload: dict, status: int = 200):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path_only = self.path.split("?", 1)[0]
                parent.request_log.append(("GET", path_only))
                if path_only in ("/", "/health"):
                    self._send_json({"status": "ok"})
                    return
                if path_only.startswith("/rdvxdata/"):
                    key = path_only[len("/rdvxdata/"):].lstrip("/")
                    raw = parent.key_to_bytes.get(key)
                    if raw is not None:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(raw)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

            def do_POST(self):
                path_only = self.path.split("?", 1)[0]
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw_body.decode("utf-8") or "{}")
                parent.request_log.append(("POST", path_only))

                # 1. User authentication
                if path_only == "/api/v1/auth":
                    if req.get("email") and req.get("password"):
                        self._send_json({
                            "status": 200,
                            "auth_token": parent.valid_token,
                            "claims": {
                                "aud": "redvox", "exp": "2099-01-01", "iat": "2026-01-01",
                                "iss": "redvox-e2e", "nbf": "2026-01-01", "sub": req["email"], "tier": "pro",
                            },
                        })
                    else:
                        self._send_json({"status": 401, "auth_token": None, "claims": None}, status=401)
                    return

                # 2. Token auth check for all protected endpoints
                if req.get("auth_token") != parent.valid_token:
                    self._send_json({"error": "unauthorized"}, status=401)
                    return

                # 3. Timing stats (used when correct_query_timing=True)
                if path_only == "/api/v1/metadata/stats":
                    self._send_json({"station_stats": []})
                    return

                # 4. Station online status timeline (used by passive_ingest.poll_station)
                if path_only == "/api/v1/metadata/timeline":
                    from redvox.cloud.metadata_api import StationStatus, StationStatusResp

                    req_ids = set(req.get("station_ids") or [])
                    statuses = []
                    for sid in sorted(req_ids):
                        matching = [p for p in parent.packets if p[0] == sid]
                        if matching:
                            latest = matching[-1]
                            statuses.append(
                                StationStatus(
                                    api="1000",
                                    sub_api="1000",
                                    recording_state="recording",
                                    app_start_timestamp=matching[0][1] * 1e6,
                                    timestamp=latest[1] * 1e6,
                                    synch_enabled=True,
                                    synch_latency=0.0,
                                    station_id=sid,
                                    station_uuid=f"e2e-{sid}",
                                    authenticated_user="researcher@redvox.io",
                                    private=False,
                                    sampling_rate=8000.0,
                                    bit_depth=16.0,
                                    sensor_name="Primary Mic",
                                    samples_per_packet=8000,
                                    additional_sensors=[],
                                    movement_detected=False,
                                    location_provider="GPS",
                                    latitude=21.2969,
                                    longitude=-157.8171,
                                    altitude=15.0,
                                    speed=0.0,
                                    make="Google",
                                    model="Pixel 9 Pro",
                                    os="Android",
                                    os_version="16",
                                    client_version="4.2.0",
                                    settings={},
                                    network_type="WIFI",
                                    power_state="CHARGING",
                                    screen_state="OFF",
                                    cell_service_state="GOOD",
                                    battery=95.0,
                                    temperature=25.0,
                                    network_strength=100.0,
                                    diffs=[],
                                )
                            )
                    self._send_json(StationStatusResp(statuses, []).to_dict())
                    return

                # 5. Session models discovery (/api/v3/session_models)
                if path_only == "/api/v3/session_models":
                    from redvox.cloud.session_model_api import (
                        FirstLastBufTimeSync,
                        Session,
                        SessionModelsResp,
                        Timing,
                    )

                    id_filter = set(req.get("id_uuids") or [])
                    start_us = req.get("start_ts")
                    end_us = req.get("end_ts")
                    by_sid: Dict[str, List[Tuple[float, float]]] = {}
                    for sid, s0, s1, _, _ in parent.packets:
                        if id_filter and sid not in id_filter:
                            continue
                        if start_us is not None and s1 * 1e6 <= start_us:
                            continue
                        if end_us is not None and s0 * 1e6 >= end_us:
                            continue
                        by_sid.setdefault(sid, []).append((s0, s1))

                    sessions = []
                    for sid, spans in sorted(by_sid.items()):
                        first_s = min(sp[0] for sp in spans)
                        last_s = max(sp[1] for sp in spans)
                        timing = Timing(
                            first_data_ts=first_s * 1e6,
                            last_data_ts=last_s * 1e6,
                            n_ex=len(spans),
                            mean_lat=0.0,
                            mean_off=0.0,
                            fst_lst=FirstLastBufTimeSync([], 0, [], 0),
                        )
                        sessions.append(
                            Session(
                                id=sid,
                                uuid=f"e2e-{sid}",
                                desc="Full Day E2E Recording",
                                start_ts=int(first_s * 1e6),
                                client="RedVox",
                                client_ver="4.2.0",
                                session_ver="1.0",
                                app="RedVox",
                                api=1000,
                                sub_api=1000,
                                make="Google",
                                model="Pixel 9 Pro",
                                app_ver="4.2.0",
                                owner="researcher@redvox.io",
                                private=False,
                                packet_dur=spans[0][1] - spans[0][0],
                                sensors=[],
                                n_pkts=len(spans),
                                timing=timing,
                                gnss_timing=timing,
                                sub=[],
                            )
                        )
                    self._send_json(SessionModelsResp(err=None, sessions=sessions).to_dict())
                    return

                # 6. API 900 data range (none for API 1000 test)
                if path_only == "/api/v1/data/range":
                    self._send_json({"signed_urls": []})
                    return

                # 7. API 1000 data range -> returns signed URLs matching [start_ts_s, end_ts_s)
                if path_only == "/api/v1/data/range/m":
                    s_req = float(req.get("start_ts_s", 0))
                    e_req = float(req.get("end_ts_s", 0))
                    req_ids = set(req.get("redvox_ids") or [])
                    urls = []
                    for sid, s0, s1, s3_key, _ in parent.packets:
                        if req_ids and sid not in req_ids:
                            continue
                        if s0 >= s_req and s0 < e_req:
                            urls.append(
                                f"http://127.0.0.1:{parent.port}/rdvxdata/{s3_key}?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=e2e"
                            )
                    self._send_json({"signed_urls": urls})
                    return

                self._send_json({"error": f"Unhandled route {path_only}"}, status=404)

        class _HighBacklogServer(ThreadingHTTPServer):
            request_queue_size = 128
            allow_reuse_address = True

        self._server = _HighBacklogServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class RedVoxApiServerEndToEndTests(TestCase):
    """
    Full end-to-end validation pulling a single-day `.rdvxm` series directly from a live
    HTTP RedVox Cloud API server alone (empty local MEDIA_ROOT), extracting every `.wav`,
    and joining all files into one verified continuous merged `.wav`.
    """

    def setUp(self):
        self.tmp_media = Path(tempfile.mkdtemp(prefix="rv_e2e_media_"))
        self.tmp_gen = Path(tempfile.mkdtemp(prefix="rv_e2e_gen_"))
        self.env_patch = patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        self.env_patch.start()
        self.media_override = override_settings(MEDIA_ROOT=self.tmp_media)
        self.media_override.enable()
        audio_catalog.search_paths = None
        audio_catalog._last_scan = 0
        self.server = _LocalRedVoxCloudServer()
        self.port = self.server.start()
        self.client = Client()

    def tearDown(self):
        self.server.stop()
        self.media_override.disable()
        self.env_patch.stop()
        audio_catalog.search_paths = None
        audio_catalog._last_scan = 0
        shutil.rmtree(self.tmp_media, ignore_errors=True)
        shutil.rmtree(self.tmp_gen, ignore_errors=True)

    def test_full_single_day_series_from_api_server_alone_rdvxm_wavs_and_merged_audio(self):
        """
        Seed the RedVox API server with 600 `.rdvxm` packets spanning an entire single UTC day
        (2026-07-15 00:00:00Z .. 23:57:36Z, surpassing the legacy 500-file cap) plus decoy
        packets on 2026-07-14 and 2026-07-16. Starting from an EMPTY local media directory,
        verify the Django app pulls ALL 600 `.rdvxm` files, converts ALL 600 `.wav` files,
        and joins ALL 600 files into one verified full merged `.wav`!
        """
        station_id = "20261111"
        day_start = datetime(2026, 7, 15, 0, 0, 0, tzinfo=timezone.utc).timestamp()
        rate = 8000.0
        pkt_dur_s = 0.5  # 4,000 samples per packet -> 600 packets = 300s (2.4M samples) fast & mathematically exact!
        n_day_packets = 600  # 25 packets/hour * 24 hours across the full UTC day (> old 500 cap!)
        step_s = 86400.0 / n_day_packets  # 144.0s between consecutive packets across the full 24h day

        # Pre-generate 3 distinct real `.rdvxm` templates (low/mid/high frequency) + unique timestamps
        # for start (440 Hz), middle (660 Hz), and end (880 Hz) so we can verify acoustic continuity!
        for i in range(n_day_packets):
            ts_s = day_start + i * step_s
            tone_hz = 440.0 if i < 200 else (660.0 if i < 400 else 880.0)
            key, raw = _make_rdvxm_packet_bytes(station_id, ts_s, pkt_dur_s, rate, tone_hz, self.tmp_gen)
            self.server.add_packet(station_id, ts_s, pkt_dur_s, key, raw)

        # Add decoy packets on previous day (2026-07-14) and next day (2026-07-16) — MUST NOT be pulled!
        for decoy_ts in (day_start - 3600.0, day_start + 86400.0 + 3600.0):
            key, raw = _make_rdvxm_packet_bytes(station_id, decoy_ts, pkt_dur_s, rate, 1200.0, self.tmp_gen)
            self.server.add_packet(station_id, decoy_ts, pkt_dur_s, key, raw)

        # Confirm MEDIA_ROOT starts completely empty (0 local files!)
        self.assertEqual(list(self.tmp_media.rglob("*.rdvxm")), [])

        # 1. Authenticate via real HTTP /api/v1/auth & discover day session via /api/v3/session_models
        cat_resp = self.client.post(
            "/api/audio/cloud/catalog/",
            data=json.dumps({
                "host": "127.0.0.1",
                "port": self.port,
                "protocol": "http",
                "username": "researcher@redvox.io",
                "password": "demo-password",
                "station_ids": [station_id],
                "date": "2026-07-15",
            }),
            content_type="application/json",
        )
        self.assertEqual(cat_resp.status_code, 200, cat_resp.content)
        cat_json = cat_resp.json()
        self.assertEqual(cat_json["status"], "connected")
        self.assertEqual(cat_json["remote_stations"], [station_id])
        self.assertEqual(cat_json["total_remote_packets"], n_day_packets)

        # 2. Sync the FULL single day of 600 `.rdvxm` files directly from the RedVox API server alone
        sync_resp = self.client.post(
            "/api/audio/cloud/sync/",
            data=json.dumps({
                "station_ids": [station_id],
                "date": "2026-07-15",
                "api_type": "API_1000",
                "correct_query_timing": True,
            }),
            content_type="application/json",
        )
        self.assertEqual(sync_resp.status_code, 200, sync_resp.content)
        sync_json = sync_resp.json()
        self.assertTrue(sync_json["success"])
        self.assertEqual(sync_json["chunks_queried"], 24)  # 24 x 1-hour chunks
        self.assertEqual(sync_json["total_signed_urls_available"], n_day_packets)
        self.assertEqual(sync_json["signed_urls_found"], n_day_packets)
        self.assertFalse(sync_json["truncated"])
        self.assertEqual(sync_json["downloaded_files"], n_day_packets)
        self.assertEqual(sync_json["failed_files"], 0)
        self.assertEqual(sync_json["catalog_total_files"], n_day_packets)

        # Verify all 600 `.rdvxm` files physically landed on disk under MEDIA_ROOT/cloud/ (and ZERO decoys!)
        disk_rdvxms = sorted((self.tmp_media / "cloud").rglob("*.rdvxm"))
        self.assertEqual(len(disk_rdvxms), n_day_packets)
        self.assertTrue(all("2026/07/15" in p.as_posix() for p in disk_rdvxms))

        # 3. Query /api/audio/catalog/ filtered by date=2026-07-15
        local_cat = self.client.get(f"/api/audio/catalog/?stations={station_id}&date=2026-07-15")
        self.assertEqual(local_cat.status_code, 200)
        local_cat_json = local_cat.json()
        self.assertEqual(local_cat_json["total_files"], n_day_packets)
        self.assertEqual(local_cat_json["tracks"][0]["source"], "cloud")
        self.assertEqual(local_cat_json["tracks"][0]["formatted_date"], "2026-07-15")
        self.assertEqual(local_cat_json["tracks"][-1]["formatted_date"], "2026-07-15")

        # 4. Bulk download ZIP64 containing ALL 600 `.rdvxm` + ALL 600 `.wav` + FULL MERGED CONTINUOUS `.wav`
        bulk_resp = self.client.get(
            f"/api/audio/bulk_download/?stations={station_id}&date=2026-07-15&mode=zip_both&include_continuous=1&gap_mode=skip"
        )
        self.assertEqual(bulk_resp.status_code, 200)
        self.assertEqual(bulk_resp["Content-Type"], "application/zip")
        self.assertEqual(bulk_resp["X-RedVox-File-Count"], str(n_day_packets))
        zip_bytes = b"".join(bulk_resp.streaming_content)
        bulk_resp.close()

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = zf.namelist()
            raw_entries = sorted(n for n in names if n.startswith("raw/") and n.endswith(".rdvxm"))
            wav_entries = sorted(n for n in names if n.startswith("wav/") and n.endswith(".wav"))
            cont_entries = [n for n in names if n.startswith("continuous/") and n.endswith(".wav")]

            self.assertEqual(len(raw_entries), n_day_packets)
            self.assertEqual(len(wav_entries), n_day_packets)
            self.assertEqual(cont_entries, [f"continuous/station_{station_id}_continuous.wav"])
            self.assertIn("manifest.json", names)
            self.assertIn("manifest.csv", names)

            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            self.assertEqual(manifest["file_count"], n_day_packets)
            self.assertEqual(manifest["continuous"][station_id]["packet_count"], n_day_packets)
            self.assertEqual(manifest["continuous"][station_id]["packets_included"], n_day_packets)
            self.assertFalse(manifest["continuous"][station_id]["truncated"])

            # Verify individual WAV files (first, middle, last) are valid 16-bit PCM with expected frequencies
            for idx, expected_hz in ((0, 440.0), (300, 660.0), (599, 880.0)):
                with wave.open(io.BytesIO(zf.read(wav_entries[idx])), "rb") as wf:
                    self.assertEqual(wf.getnchannels(), 1)
                    self.assertEqual(wf.getsampwidth(), 2)
                    self.assertEqual(wf.getframerate(), int(rate))
                    self.assertEqual(wf.getnframes(), int(round(pkt_dur_s * rate)))
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64)
                    spec = np.abs(np.fft.rfft(pcm))
                    freqs = np.fft.rfftfreq(pcm.size, d=1.0 / rate)
                    dom_hz = freqs[int(np.argmax(spec))]
                    self.assertAlmostEqual(dom_hz, expected_hz, delta=5.0)

            # Verify the FULL MERGED CONTINUOUS WAV joining ALL 600 files chronologically!
            merged_bytes = zf.read(cont_entries[0])
            with wave.open(io.BytesIO(merged_bytes), "rb") as mwf:
                self.assertEqual(mwf.getnchannels(), 1)
                self.assertEqual(mwf.getsampwidth(), 2)
                self.assertEqual(mwf.getframerate(), int(rate))
                fade_samples = max(4, min(int(round(rate * 0.005)), 128))  # 40 samples @ 8 kHz
                expected_frames = n_day_packets * int(round(pkt_dur_s * rate)) - (n_day_packets - 1) * fade_samples
                self.assertEqual(mwf.getnframes(), expected_frames)

                all_pcm = np.frombuffer(mwf.readframes(mwf.getnframes()), dtype=np.int16).astype(np.float64)
                # Confirm start (440 Hz), middle (660 Hz), and end (880 Hz) of the single merged WAV!
                for sample_offset, expected_hz in (
                    (200, 440.0),
                    (expected_frames // 2, 660.0),
                    (expected_frames - 3500, 880.0),
                ):
                    seg = all_pcm[sample_offset : sample_offset + 2048]
                    spec = np.abs(np.fft.rfft(seg))
                    freqs = np.fft.rfftfreq(seg.size, d=1.0 / rate)
                    dom_hz = freqs[int(np.argmax(spec))]
                    self.assertAlmostEqual(dom_hz, expected_hz, delta=8.0)

        # 5. Also verify direct /api/audio/continuous/ HTTP 206 byte-range stream + direct concat_wav download
        cont_range = self.client.get(
            f"/api/audio/continuous/?stations={station_id}&date=2026-07-15&gap_mode=skip",
            HTTP_RANGE="bytes=0-4095",
        )
        self.assertEqual(cont_range.status_code, 206)
        self.assertEqual(cont_range["X-RedVox-Packet-Count"], str(n_day_packets))
        self.assertEqual(len(b"".join(cont_range.streaming_content)), 4096)
        cont_range.close()

        concat_dl = self.client.get(
            f"/api/audio/bulk_download/?stations={station_id}&date=2026-07-15&mode=concat_wav&gap_mode=skip"
        )
        self.assertEqual(concat_dl.status_code, 200)
        self.assertEqual(concat_dl["X-RedVox-Packet-Count"], str(n_day_packets))
        concat_raw = b"".join(concat_dl.streaming_content)
        concat_dl.close()
        with wave.open(io.BytesIO(concat_raw), "rb") as cwf:
            self.assertEqual(cwf.getnframes(), expected_frames)

    def test_passive_backend_multi_batch_pagination_and_full_day_merge_from_api_server_alone(self):
        """
        Verify the Passive Always-On Backend Service pulling a series of 25 `.rdvxm` files
        directly from the HTTP RedVox API server across multiple batch-capped polls
        (`max_packets_per_poll=10`) with ZERO dropped packets, full aligned `.rdvxm`/`.wav`/
        transcript retention, and full joined merged audio via `/api/audio/continuous/`.
        """
        station_id = "20262222"
        now_s = int(time.time())
        base_s = now_s - 1800  # Last 30 minutes (within initial_lookback_seconds=3600)
        rate = 8000.0
        pkt_dur_s = 1.0
        total_pkts = 25

        for i in range(total_pkts):
            ts_s = base_s + i * 60.0
            key, raw = _make_rdvxm_packet_bytes(station_id, ts_s, pkt_dur_s, rate, 300.0 + i * 20.0, self.tmp_gen)
            self.server.add_packet(station_id, ts_s, pkt_dur_s, key, raw)

        station = MonitoredStation.objects.create(
            station_id=station_id,
            label="Live HTTP API Passive Station",
            is_active=True,
            cloud_host="127.0.0.1",
            cloud_port=self.port,
            cloud_protocol="http",
            cloud_auth_token=self.server.valid_token,
            api_type="API_1000",
            initial_lookback_seconds=3600,
        )

        # Poll 1: capped at 10 -> processes 10, sets has_more=True, does NOT skip packets 11..25!
        r1 = poll_station(station, max_packets_per_poll=10)
        self.assertTrue(r1["online"], f"r1={r1}")
        self.assertEqual(r1["processed"], 10, f"r1={r1}")
        self.assertTrue(r1["has_more"], f"r1={r1}")
        self.assertEqual(ProcessedPacket.objects.filter(station_id=station_id).count(), 10)

        # Poll 2: picks up packets 11..20 seamlessly!
        station.refresh_from_db()
        r2 = poll_station(station, max_packets_per_poll=10)
        self.assertEqual(r2["processed"], 10, f"r1={r1}, r2={r2}")
        self.assertTrue(r2["has_more"], f"r2={r2}")
        self.assertEqual(ProcessedPacket.objects.filter(station_id=station_id).count(), 20)

        # Poll 3: picks up final packets 21..25 and finishes cleanly (`has_more=False`)!
        station.refresh_from_db()
        r3 = poll_station(station, max_packets_per_poll=10)
        self.assertEqual(r3["processed"], 5, f"r3={r3}")
        self.assertFalse(r3["has_more"], f"r3={r3}")
        self.assertEqual(ProcessedPacket.objects.filter(station_id=station_id).count(), total_pkts)
        self.assertEqual(AudioTranscript.objects.filter(station_id=station_id).count(), total_pkts)

        # Poll 4: strictly idempotent — 0 new packets processed!
        station.refresh_from_db()
        r4 = poll_station(station, max_packets_per_poll=10)
        self.assertEqual(r4["processed"], 0, f"r4={r4}")

        # Verify ALL 25 `.rdvxm` + ALL 25 `.wav` + transcripts exist on disk with aligned canonical stems
        for pkt in ProcessedPacket.objects.filter(station_id=station_id):
            rdvxm_p = self.tmp_media / pkt.rdvxm_relpath
            wav_p = self.tmp_media / pkt.wav_relpath
            txt_p = self.tmp_media / pkt.transcript_txt_relpath
            self.assertTrue(rdvxm_p.exists() and rdvxm_p.name.startswith(pkt.canonical_stem))
            self.assertTrue(wav_p.exists() and wav_p.name.startswith(pkt.canonical_stem))
            self.assertTrue(txt_p.exists() and txt_p.name.startswith(pkt.canonical_stem))

        # Refresh catalog & extract the FULL MERGED CONTINUOUS WAV of all 25 passively ingested files!
        audio_catalog.scan_catalog(force=True)
        cont_resp = self.client.get(
            f"/api/audio/continuous/?stations={station_id}&source=passive&gap_mode=skip&download=1"
        )
        self.assertEqual(cont_resp.status_code, 200)
        self.assertEqual(cont_resp["X-RedVox-Packet-Count"], str(total_pkts))
        merged_raw = b"".join(cont_resp.streaming_content)
        cont_resp.close()

        with wave.open(io.BytesIO(merged_raw), "rb") as wf:
            fade_samples = max(4, min(int(round(rate * 0.005)), 128))
            expected_frames = total_pkts * int(round(pkt_dur_s * rate)) - (total_pkts - 1) * fade_samples
            self.assertEqual(wf.getnframes(), expected_frames)
            self.assertEqual(wf.getframerate(), int(rate))
