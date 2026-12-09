"""
Comprehensive automated tests for the Passive Always-On RedVox Backend Service:
- Holistic sensor extraction across all RedVox API 1000/M & API 900 channels + SensorEventClassifier
- Correlated retention of BOTH .rdvxm and .wav alongside .sensors.json, .transcript.json, .transcript.txt
  sharing identical aligned canonical_stem filenames
- Native RedVox ML EventStream ("inference") + custom EventStream + Acoustic DSP sound event annotations
- Automatic audio transcription + acoustic speaker diarization (2 distinct speakers across 3 turns!)
  + full metadata headers (file info, UTC date/time, location, audio metrics, duration, speakers, sound labels)
- Strict idempotency / deduplication (SHA-256 + (station_id, packet_start_epoch_us) + source_data_key)
- Online vs Offline RedVox Cloud API station polling & incremental watermark progression
- Local inbox watch folder passive pickup
- Management CLI command (`run_passive_ingest --once`), Celery task (`passive_ingest_poll_task`),
  and singleton `PassiveIngestDaemon` lifecycle
- All `/api/passive/*` REST endpoints, artifact streaming (including HTTP 206 Range on WAV), and Web UI view
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from django.core.management import call_command
from django.test import Client, TestCase, override_settings

from .models import (
    AudioTranscript,
    IngestRun,
    MonitoredStation,
    ProcessedPacket,
    SensorReadingRecord,
    SoundEventAnnotation,
)
from .passive_ingest import (
    generate_demo_passive_packet,
    passive_inbox_root,
    poll_all_active_stations,
    poll_local_inbox,
    poll_station,
    process_redvox_packet_file,
)
from .passive_worker import PassiveIngestDaemon
from .tasks import passive_ingest_poll_task


class _FakeCloudClient:
    """Deterministic mock of redvox.cloud.client.CloudClient for online/offline & incremental poll tests."""

    def __init__(self, online: bool = True, signed_urls=None, recording_state: str = "recording"):
        self.online = online
        self.signed_urls = list(signed_urls or [])
        self.recording_state = recording_state
        self.auth_token = "mock-token-123"
        self.data_range_calls = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def request_station_statuses(self, start_ts_s, end_ts_s, station_ids):
        if not self.online:
            return SimpleNamespace(station_statuses=[])
        return SimpleNamespace(
            station_statuses=[
                SimpleNamespace(
                    recording_state=self.recording_state,
                    make="Google",
                    model="Pixel 9 Pro",
                    os="Android 16",
                )
            ]
        )

    def request_session_models(self, id_uuids, start_ts, end_ts):
        if not self.online:
            return SimpleNamespace(sessions=[])
        return SimpleNamespace(sessions=[SimpleNamespace(id=id_uuids[0])])

    def request_data_range(self, start_ts_s, end_ts_s, station_ids, req_type=None, correct_query_timing=True):
        self.data_range_calls.append((start_ts_s, end_ts_s, list(station_ids)))
        return SimpleNamespace(signed_urls=list(self.signed_urls))


class PassiveIngestPipelineTests(TestCase):
    """End-to-end validation of holistic extraction, aligned artifacts, diarization, sound labels & DB."""

    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="rv_test_passive_"))
        self.media_override = override_settings(MEDIA_ROOT=self.tmp_dir)
        self.media_override.enable()

    def tearDown(self):
        self.media_override.disable()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_holistic_pipeline_aligned_files_diarization_and_redvox_ml_labels(self):
        src_dir = self.tmp_dir / "src"
        pkt_path = generate_demo_passive_packet(src_dir, station_id="20269901", year=2026)
        self.assertTrue(pkt_path.exists())

        station = MonitoredStation.objects.create(
            station_id="20269901",
            label="Room Array North",
            is_active=True,
        )

        pkt, was_skipped = process_redvox_packet_file(
            pkt_path,
            monitored_station=station,
            source="cloud_api",
            source_data_key="api1000/2026/12/08/20269901_demo.rdvxm",
        )
        self.assertFalse(was_skipped)
        self.assertEqual(pkt.station_id, "20269901")
        self.assertEqual(pkt.year, 2026)
        self.assertEqual(pkt.device_make, "Google")
        self.assertEqual(pkt.device_model, "Pixel 9 Pro")
        self.assertAlmostEqual(pkt.duration_s, 8.0, delta=0.25)
        self.assertAlmostEqual(pkt.latitude, 21.2969, places=3)
        self.assertAlmostEqual(pkt.longitude, -157.8171, places=3)
        self.assertAlmostEqual(pkt.altitude_m, 15.4, places=1)

        # 1. Verify BOTH .rdvxm and .wav + .sensors.json + .transcript.json + .transcript.txt retained & aligned!
        rdvxm_file = self.tmp_dir / pkt.rdvxm_relpath
        wav_file = self.tmp_dir / pkt.wav_relpath
        sensors_file = self.tmp_dir / pkt.sensors_json_relpath
        t_json_file = self.tmp_dir / pkt.transcript_json_relpath
        t_txt_file = self.tmp_dir / pkt.transcript_txt_relpath

        for f in (rdvxm_file, wav_file, sensors_file, t_json_file, t_txt_file):
            self.assertTrue(f.exists(), f"Missing aligned artifact: {f}")
            self.assertTrue(f.name.startswith(pkt.canonical_stem), f"{f.name} does not start with {pkt.canonical_stem}")

        # Verify WAV is valid 16-bit PCM
        with wave.open(str(wav_file), "rb") as wf:
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertGreaterEqual(wf.getframerate(), 8000)
            self.assertGreater(wf.getnframes(), 0)

        # 2. Verify ALL holistic sensor channels extracted & saved in DB
        sensor_types = set(pkt.sensor_records.values_list("sensor_type", flat=True))
        for expected in ("audio", "pressure", "accelerometer", "gyroscope", "magnetometer", "light", "location"):
            self.assertIn(expected, sensor_types, f"Expected sensor '{expected}' in {sensor_types}")

        # 3. Verify existing RedVox Sound Event Annotation extraction (native ML EventStream + custom EventStream + DSP)
        sources = set(pkt.sound_annotations.values_list("source", flat=True))
        self.assertIn("redvox_ml_inference", sources, f"Native RedVox ML inference stream missing; got {sources}")
        self.assertIn("redvox_event_stream", sources, f"Custom RedVox EventStream missing; got {sources}")
        labels = set(pkt.sound_annotations.values_list("label", flat=True))
        self.assertIn("Speech", labels)
        self.assertIn("Conversation", labels)
        self.assertIn("Speaker Transition", labels)

        # 4. Verify Transcript + Speaker Diarization (2 distinct speakers across 3 turns, Turn 1 & Turn 3 same speaker!)
        transcript = AudioTranscript.objects.get(packet=pkt)
        self.assertEqual(transcript.canonical_stem, pkt.canonical_stem)
        self.assertEqual(transcript.rdvxm_filename, rdvxm_file.name)
        self.assertEqual(transcript.wav_filename, wav_file.name)
        self.assertGreaterEqual(len(transcript.segments_json), 3, f"Expected >=3 speech turns, got {transcript.segments_json}")
        self.assertEqual(
            transcript.speaker_count,
            2,
            f"Expected 2 diarized speakers for synthetic 2-speaker conversation; got {transcript.speakers_json}",
        )
        # First and last turn should be clustered as the same speaker (SPEAKER_01), middle turn as SPEAKER_02
        segs = transcript.segments_json
        self.assertEqual(segs[0]["speaker"], "SPEAKER_01")
        self.assertEqual(segs[-1]["speaker"], "SPEAKER_01")
        middle_speakers = {s["speaker"] for s in segs[1:-1]}
        self.assertIn("SPEAKER_02", middle_speakers)

        # Every segment should have correlated RedVox sound labels attached
        self.assertTrue(any(seg.get("sound_labels") for seg in segs))

        # 5. Verify formatted .transcript.txt contains all required file/date/time/location/audio/duration/speaker/label metadata
        txt_content = t_txt_file.read_text(encoding="utf-8")
        for needle in (
            pkt.canonical_stem,
            rdvxm_file.name,
            wav_file.name,
            "20269901",
            "Google Pixel 9 Pro",
            "2026-12-08",
            "21.2969",
            "-157.8171",
            "8000",
            "SPEAKER_01",
            "SPEAKER_02",
            "Speech",
        ):
            self.assertIn(needle, txt_content, f"Transcript text missing expected metadata '{needle}'")

        # Verify JSON transcript matches DB
        t_json = json.loads(t_json_file.read_text(encoding="utf-8"))
        self.assertEqual(t_json["correlation"]["canonical_stem"], pkt.canonical_stem)
        self.assertEqual(t_json["correlation"]["rdvxm_filename"], rdvxm_file.name)
        self.assertEqual(t_json["correlation"]["wav_filename"], wav_file.name)
        self.assertEqual(t_json["timing"]["recorded_date"], "2026-12-08")
        self.assertEqual(t_json["diarization"]["speaker_count"], 2)

        # 6. Verify STRICT idempotency (re-processing same file skips cleanly with 0 duplicates)
        pkt_dup, was_skipped_2 = process_redvox_packet_file(pkt_path, monitored_station=station)
        self.assertTrue(was_skipped_2)
        self.assertEqual(pkt_dup.id, pkt.id)
        self.assertEqual(ProcessedPacket.objects.count(), 1)
        self.assertEqual(AudioTranscript.objects.count(), 1)

        # Verify MonitoredStation watermark & counters updated
        station.refresh_from_db()
        self.assertEqual(station.total_packets_processed, 1)
        self.assertIsNotNone(station.last_synced_epoch_s)

    def test_online_and_offline_polling_with_incremental_deduplication(self):
        src_dir = self.tmp_dir / "cloud_packets"
        pkt1 = generate_demo_passive_packet(src_dir, station_id="20269902", year=2026, offset_seconds=0.0)
        pkt2 = generate_demo_passive_packet(src_dir, station_id="20269902", year=2026, offset_seconds=15.0)

        station = MonitoredStation.objects.create(
            station_id="20269902",
            label="Remote Station Alpha",
            is_active=True,
            cloud_auth_token="test-bearer-token",
        )

        # Case A: Station OFFLINE -> marks offline and does NOT call request_data_range!
        offline_client = _FakeCloudClient(online=False)
        with patch("redvox.cloud.client.cloud_client", return_value=offline_client):
            res_off = poll_station(station, force=False)
        self.assertFalse(res_off["online"])
        self.assertEqual(res_off["processed"], 0)
        self.assertEqual(len(offline_client.data_range_calls), 0)
        station.refresh_from_db()
        self.assertEqual(station.online_status, MonitoredStation.STATUS_OFFLINE)

        # Case B: Station comes ONLINE with pkt1 -> downloads & processes pkt1 ONLY
        url1 = f"https://s3.amazonaws.com/rdvxdata/api1000/2026/12/08/{pkt1.name}?X-Amz-Algorithm=AWS4"
        url2 = f"https://s3.amazonaws.com/rdvxdata/api1000/2026/12/08/{pkt2.name}?X-Amz-Algorithm=AWS4"
        url_to_file = {url1: pkt1, url2: pkt2}

        def fake_download(url, dest_dir):
            src = url_to_file[url]
            out = Path(dest_dir) / src.name
            shutil.copy2(src, out)
            return src.name, out.stat().st_size, False

        online_client_1 = _FakeCloudClient(online=True, signed_urls=[url1])
        with (
            patch("redvox.cloud.client.cloud_client", return_value=online_client_1),
            patch("viewer.passive_ingest._download_signed_url", side_effect=fake_download) as dl_mock,
        ):
            res_on_1 = poll_station(station, force=False)
        self.assertTrue(res_on_1["online"])
        self.assertEqual(res_on_1["processed"], 1)
        self.assertEqual(res_on_1["skipped"], 0)
        self.assertEqual(dl_mock.call_count, 1)
        station.refresh_from_db()
        self.assertEqual(station.online_status, MonitoredStation.STATUS_ONLINE)
        self.assertEqual(station.total_packets_processed, 1)

        # Case C: Second poll sees url1 (already ingested) AND url2 (brand new) -> skips url1 BEFORE download, processes ONLY url2!
        online_client_2 = _FakeCloudClient(online=True, signed_urls=[url1, url2])
        with (
            patch("redvox.cloud.client.cloud_client", return_value=online_client_2),
            patch("viewer.passive_ingest._download_signed_url", side_effect=fake_download) as dl_mock_2,
        ):
            res_on_2 = poll_station(station, force=False)
        self.assertEqual(res_on_2["discovered"], 2)
        self.assertEqual(res_on_2["processed"], 1)
        self.assertEqual(res_on_2["skipped"], 1)
        # Critical check: url1 was filtered out by source_data_key BEFORE calling download!
        self.assertEqual(dl_mock_2.call_count, 1)
        self.assertEqual(ProcessedPacket.objects.filter(station_id="20269902").count(), 2)

    def test_local_inbox_watch_and_management_command_and_celery_task(self):
        inbox = passive_inbox_root()
        pkt_path = generate_demo_passive_packet(inbox, station_id="20269903", year=2026)
        self.assertTrue(pkt_path.exists())

        # Run Django management command `--once`
        call_command("run_passive_ingest", "--once")
        self.assertEqual(ProcessedPacket.objects.filter(station_id="20269903").count(), 1)
        self.assertGreaterEqual(IngestRun.objects.count(), 1)

        # Running Celery periodic task immediately after must skip the already-processed inbox file!
        task_res = passive_ingest_poll_task(force=False)
        self.assertEqual(task_res["packets_processed"], 0)
        self.assertGreaterEqual(task_res["packets_skipped_duplicate"], 1)

        # Local inbox direct poll also reports skipped
        inbox_res = poll_local_inbox()
        self.assertEqual(inbox_res["processed"], 0)
        self.assertEqual(inbox_res["skipped"], 1)

    def test_passive_daemon_lifecycle(self):
        daemon = PassiveIngestDaemon()
        self.assertFalse(daemon.is_running)
        self.assertTrue(daemon.start(interval_seconds=10))
        self.assertTrue(daemon.is_running)
        st = daemon.status()
        self.assertTrue(st["running"])
        self.assertEqual(st["poll_interval_seconds"], 10)
        daemon.set_interval(15)
        self.assertEqual(daemon.status()["poll_interval_seconds"], 15)
        self.assertTrue(daemon.stop())
        self.assertFalse(daemon.is_running)


class PassiveIngestApiAndViewTests(TestCase):
    """Test all Passive Ingest REST APIs, artifact streaming (incl. HTTP 206 Range), and Web UI."""

    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="rv_test_passive_api_"))
        self.media_override = override_settings(MEDIA_ROOT=self.tmp_dir)
        self.media_override.enable()
        self.client = Client()

    def tearDown(self):
        self.media_override.disable()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_passive_page_and_full_api_workflow(self):
        # 1. Web UI page renders cleanly
        page_resp = self.client.get("/passive-ingest/")
        self.assertEqual(page_resp.status_code, 200)
        self.assertContains(page_resp, "Passive RedVox Sensor")

        # 2. Register a monitored station via POST /api/passive/stations/
        create_resp = self.client.post(
            "/api/passive/stations/",
            data=json.dumps({
                "station_id": "20269955",
                "label": "Studio Corner A",
                "cloud_auth_token": "secret-token-should-not-leak",
                "poll_interval_seconds": 30,
            }),
            content_type="application/json",
        )
        self.assertEqual(create_resp.status_code, 201)
        st_data = create_resp.json()["station"]
        self.assertEqual(st_data["station_id"], "20269955")
        self.assertTrue(st_data["has_auth_token"])
        self.assertNotIn("cloud_auth_token", st_data)

        # Toggle station via PATCH
        patch_resp = self.client.patch(
            "/api/passive/stations/20269955/",
            data=json.dumps({"is_active": False, "label": "Studio Corner A (Paused)"}),
            content_type="application/json",
        )
        self.assertEqual(patch_resp.status_code, 200)
        self.assertFalse(patch_resp.json()["station"]["is_active"])

        # 3. Trigger demo passive ingestion via POST /api/passive/ingest_local/
        demo_resp = self.client.post(
            "/api/passive/ingest_local/",
            data=json.dumps({"demo": True, "station_id": "20269901", "year": 2026}),
            content_type="application/json",
        )
        self.assertEqual(demo_resp.status_code, 201)
        demo_json = demo_resp.json()
        self.assertFalse(demo_json["was_skipped_duplicate"])
        pkt_id = demo_json["packet"]["id"]
        stem = demo_json["packet"]["canonical_stem"]
        self.assertEqual(demo_json["packet"]["transcript"]["speaker_count"], 2)

        # Repeating exact same demo packet must return skipped_duplicate=True (HTTP 200)
        demo_dup_resp = self.client.post(
            "/api/passive/ingest_local/",
            data=json.dumps({"demo": True, "station_id": "20269901", "year": 2026}),
            content_type="application/json",
        )
        self.assertEqual(demo_dup_resp.status_code, 200)
        self.assertTrue(demo_dup_resp.json()["was_skipped_duplicate"])

        # 4. Query /api/passive/status/
        status_resp = self.client.get("/api/passive/status/")
        self.assertEqual(status_resp.status_code, 200)
        st_json = status_resp.json()
        self.assertEqual(st_json["totals"]["processed_packets"], 1)
        self.assertEqual(st_json["totals"]["transcripts"], 1)
        self.assertGreaterEqual(st_json["totals"]["sensor_records"], 7)
        self.assertGreater(st_json["totals"]["sound_annotations"], 0)
        self.assertIn(2026, st_json["available_years"])

        # 5. Filter packets by station, year=2026, sound_label=Speech, and speaker=SPEAKER_02
        pkt_list_resp = self.client.get("/api/passive/packets/?station_id=20269901&year=2026&sound_label=Speech&speaker=SPEAKER_02")
        self.assertEqual(pkt_list_resp.status_code, 200)
        self.assertEqual(pkt_list_resp.json()["total"], 1)

        # 6. Inspect packet detail
        detail_resp = self.client.get(f"/api/passive/packets/{pkt_id}/")
        self.assertEqual(detail_resp.status_code, 200)
        detail = detail_resp.json()["packet"]
        self.assertEqual(detail["canonical_stem"], stem)
        self.assertGreaterEqual(len(detail["sensors"]), 7)
        self.assertGreater(len(detail["sound_annotations"]), 0)
        self.assertIn("SPEAKER_01", detail["transcript_txt_preview"])
        self.assertIn("SPEAKER_02", detail["transcript_txt_preview"])

        # 7. Verify ALL 5 correlated artifacts download/stream cleanly (including HTTP 206 Range on WAV!)
        for kind in ("rdvxm", "wav", "sensors_json", "transcript_json", "transcript_txt"):
            art_resp = self.client.get(f"/api/passive/packets/{pkt_id}/artifact/{kind}/")
            self.assertEqual(art_resp.status_code, 200, f"Artifact {kind} failed")
            self.assertEqual(art_resp["X-RedVox-Canonical-Stem"], stem)
            # Consume streaming content cleanly so Windows closes file handles
            if getattr(art_resp, "streaming", False):
                body = b"".join(art_resp.streaming_content)
            else:
                body = art_resp.content
            self.assertGreater(len(body), 0)
            art_resp.close()

        # Verify HTTP 206 Partial Content Range request on WAV
        range_resp = self.client.get(
            f"/api/passive/packets/{pkt_id}/artifact/wav/",
            HTTP_RANGE="bytes=0-1023",
        )
        self.assertEqual(range_resp.status_code, 206)
        self.assertTrue(range_resp["Content-Range"].startswith("bytes 0-1023/"))
        chunk = b"".join(range_resp.streaming_content)
        self.assertEqual(len(chunk), 1024)
        range_resp.close()

        # 8. Verify /api/passive/runs/ & DELETE station
        runs_resp = self.client.get("/api/passive/runs/")
        self.assertEqual(runs_resp.status_code, 200)
        self.assertGreaterEqual(runs_resp.json()["count"], 1)

        del_resp = self.client.delete("/api/passive/stations/20269955/")
        self.assertEqual(del_resp.status_code, 200)
        self.assertFalse(MonitoredStation.objects.filter(station_id="20269955").exists())

    def test_upload_control_and_env_station_bootstrap(self):
        import os
        from .passive_ingest import bootstrap_env_stations

        # 1. Test REDVOX_MONITORED_STATIONS auto-bootstrap
        with patch.dict(os.environ, {"REDVOX_MONITORED_STATIONS": "20260111, 20260222"}):
            created = bootstrap_env_stations()
        self.assertEqual(len(created), 2)
        self.assertTrue(MonitoredStation.objects.filter(station_id="20260111").exists())
        self.assertTrue(MonitoredStation.objects.filter(station_id="20260222").exists())

        # 2. Test multipart file upload to /api/passive/ingest_local/ + duplicate skip on re-upload
        src_dir = self.tmp_dir / "upload_src"
        pkt_file = generate_demo_passive_packet(src_dir, station_id="20269977", year=2026, offset_seconds=30.0)
        with open(pkt_file, "rb") as fh:
            up1 = self.client.post("/api/passive/ingest_local/", {"files": fh})
        self.assertEqual(up1.status_code, 200)
        up1_j = up1.json()
        self.assertEqual(len(up1_j["processed"]), 1)
        self.assertEqual(len(up1_j["skipped_duplicates"]), 0)

        with open(pkt_file, "rb") as fh:
            up2 = self.client.post("/api/passive/ingest_local/", {"files": fh})
        self.assertEqual(up2.status_code, 200)
        up2_j = up2.json()
        self.assertEqual(len(up2_j["processed"]), 0)
        self.assertEqual(len(up2_j["skipped_duplicates"]), 1)

        # 3. Test daemon control API (start -> set_interval -> poll_now -> stop)
        start_r = self.client.post(
            "/api/passive/control/",
            data=json.dumps({"action": "start", "interval_seconds": 25}),
            content_type="application/json",
        )
        self.assertEqual(start_r.status_code, 200)
        self.assertTrue(start_r.json()["daemon"]["running"])

        iv_r = self.client.post(
            "/api/passive/control/",
            data=json.dumps({"action": "set_interval", "interval_seconds": 45}),
            content_type="application/json",
        )
        self.assertEqual(iv_r.status_code, 200)
        self.assertEqual(iv_r.json()["daemon"]["poll_interval_seconds"], 45)

        stop_r = self.client.post(
            "/api/passive/control/",
            data=json.dumps({"action": "stop"}),
            content_type="application/json",
        )
        self.assertEqual(stop_r.status_code, 200)
        self.assertFalse(stop_r.json()["daemon"]["running"])

    def test_api900_rdvxz_sample_passive_processing(self):
        # Verify legacy API 900 (.rdvxz) real sample file from the repository also processes end-to-end
        repo_samples = list(Path(__file__).resolve().parents[2].glob("**/test_data/*.rdvxz"))
        if not repo_samples:
            self.skipTest("No sample .rdvxz file found in repo")
        sample_rdvxz = repo_samples[0]
        pkt, was_skipped = process_redvox_packet_file(sample_rdvxz, source="manual_upload")
        self.assertFalse(was_skipped)
        self.assertEqual(pkt.api_version, "API 900")
        self.assertTrue((self.tmp_dir / pkt.rdvxm_relpath).exists())
        if pkt.has_audio:
            self.assertTrue((self.tmp_dir / pkt.wav_relpath).exists())
            self.assertTrue((self.tmp_dir / pkt.transcript_txt_relpath).exists())
            self.assertTrue((self.tmp_dir / pkt.transcript_json_relpath).exists())
        self.assertGreaterEqual(pkt.sensor_records.count(), 1)
