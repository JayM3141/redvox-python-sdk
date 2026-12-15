"""
Comprehensive End-to-End Tests for:
- Selective Remote RedVox Cloud Discovery (browse before download) + Selective Pull
- Selective Date-Range Presets (12h, 1d, 3d, 7d, 1m, all, custom)
- Single Merged Audio + Merged Multi-Sensor Data + Single Unified Merged Audio Transcript
- Complete 521-Class YAMNet AudioSet Ontology & Waveform ML Classification Overlay
- RedPandas Master Table + CSV, Multi-Sheet Excel (.xlsx), Parquet, and JSON Exports
- Professionally Formatted Holistic Multi-Page PDF Reports (overall / range / individual file)
- Holistic Selective Bundle ZIP64 (individual + merged + RedPandas + heatmap + PDF)
- Sensor & Cross-Sensor Correlation Heatmapping (Pearson & Spearman, Sensor & Cross-Station)
- Interactive GIS Spatial Filtering, Freeform Polygon & N-Point Star Selection, KML/KMZ/GMZ
  Import & Export round-trips, and 3D Spatial Visualization
"""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings

from .audio_engine import audio_catalog
from .ml_integration import YAMNetClassifier
from .passive_ingest import generate_demo_passive_packet
from .tests_cloud_e2e import _LocalRedVoxCloudServer, _make_rdvxm_packet_bytes
from .yamnet_classes import YAMNET_CLASSES


def _create_rich_multisensor_packet(
    out_dir: Path,
    station_id: str,
    start_dt: datetime,
    lat: float,
    lon: float,
    alt_m: float,
    tone_hz: float,
    dur_s: float = 6.0,
) -> Path:
    """Create a realistic API 1000 (.rdvxm) with varying audio, barometer, accel, gyro, mag, light & GPS."""
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

    out_dir.mkdir(parents=True, exist_ok=True)
    rate = 8000.0
    n = int(rate * dur_s)
    t = np.arange(n, dtype=np.float64) / rate
    # Modulated vocal-like harmonic envelope correlated with pressure/light variations
    env = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.5 * t))
    sig = (0.55 * env * (np.sin(2.0 * np.pi * tone_hz * t) + 0.4 * np.sin(2.0 * np.pi * (2.0 * tone_hz) * t))).astype(np.float32)

    start_s = start_dt.timestamp()
    start_us = start_s * 1e6

    pkt = WrappedRedvoxPacketM.new()
    pkt.set_api(1000.0)
    pkt.get_station_information().set_id(station_id).set_uuid(f"sel-{station_id}").set_make("Google").set_model("Pixel 9 Pro")
    pkt.get_timing_information().set_packet_start_mach_timestamp(start_us)
    pkt.get_timing_information().set_packet_end_mach_timestamp((start_s + dur_s) * 1e6)

    s = pkt.get_sensors()
    au = s.new_audio()
    au.set_sample_rate(rate).set_first_sample_timestamp(start_us).set_sensor_description("Primary Mic")
    au.get_samples().set_values(sig)

    n_aux = int(dur_s * 10)
    t_aux = np.arange(n_aux, dtype=np.float64) / 10.0
    ts_aux = (start_s + t_aux) * 1e6

    baro = s.new_pressure()
    baro.set_sensor_description("Barometer")
    baro.get_timestamps().set_timestamps(ts_aux)
    baro.get_samples().set_values(101.30 + 0.08 * np.sin(2.0 * np.pi * 0.5 * t_aux))

    acc = s.new_accelerometer()
    acc.set_sensor_description("Accelerometer")
    acc.get_timestamps().set_timestamps(ts_aux)
    acc.get_x_samples().set_values(0.2 * np.sin(2.0 * np.pi * 0.5 * t_aux))
    acc.get_y_samples().set_values(0.15 * np.cos(2.0 * np.pi * 0.5 * t_aux))
    acc.get_z_samples().set_values(9.81 + 0.35 * np.sin(2.0 * np.pi * 0.5 * t_aux))

    gyr = s.new_gyroscope()
    gyr.set_sensor_description("Gyroscope")
    gyr.get_timestamps().set_timestamps(ts_aux)
    gyr.get_x_samples().set_values(0.05 * np.sin(2.0 * np.pi * 0.5 * t_aux))
    gyr.get_y_samples().set_values(0.03 * np.cos(2.0 * np.pi * 0.5 * t_aux))
    gyr.get_z_samples().set_values(0.04 * np.sin(2.0 * np.pi * 0.25 * t_aux))

    mag = s.new_magnetometer()
    mag.set_sensor_description("Magnetometer")
    mag.get_timestamps().set_timestamps(ts_aux)
    mag.get_x_samples().set_values(22.0 + 0.5 * np.sin(2.0 * np.pi * 0.5 * t_aux))
    mag.get_y_samples().set_values(-5.0 + 0.3 * np.cos(2.0 * np.pi * 0.5 * t_aux))
    mag.get_z_samples().set_values(41.5 + 0.2 * np.sin(2.0 * np.pi * 0.5 * t_aux))

    light = s.new_light()
    light.set_sensor_description("Light")
    light.get_timestamps().set_timestamps(ts_aux)
    light.get_samples().set_values(300.0 + 50.0 * np.sin(2.0 * np.pi * 0.5 * t_aux))

    n_loc = int(dur_s)
    ts_loc = (start_s + np.arange(n_loc)) * 1e6
    loc = s.new_location()
    loc.set_sensor_description("GPS")
    loc.get_timestamps().set_timestamps(ts_loc)
    loc.get_latitude_samples().set_values(np.full(n_loc, lat))
    loc.get_longitude_samples().set_values(np.full(n_loc, lon))
    loc.get_altitude_samples().set_values(np.full(n_loc, alt_m))

    fname = f"{station_id}_{int(round(start_us))}.rdvxm"
    return Path(pkt.write_compressed_to_file(str(out_dir), filename=fname))


class SelectiveRedPandasYamnetGisTests(TestCase):
    """End-to-end validation of Selective Extraction, RedPandas, YAMNet-521, Holistic PDF & Spatial GIS."""

    def setUp(self):
        self.tmp_media = Path(tempfile.mkdtemp(prefix="rv_sel_media_"))
        self.tmp_gen = Path(tempfile.mkdtemp(prefix="rv_sel_gen_"))
        self.env_patch = patch.dict(
            os.environ,
            {
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
                "REDVOX_DISABLE_LIVE_YAMNET": "1",
            },
        )
        self.env_patch.start()
        self.media_override = override_settings(MEDIA_ROOT=self.tmp_media)
        self.media_override.enable()
        audio_catalog.search_paths = None
        audio_catalog._last_scan = 0
        self.client = Client()

    def tearDown(self):
        self.media_override.disable()
        self.env_patch.stop()
        audio_catalog.search_paths = None
        audio_catalog._last_scan = 0
        shutil.rmtree(self.tmp_media, ignore_errors=True)
        shutil.rmtree(self.tmp_gen, ignore_errors=True)

    def _seed_multi_range_archive(self):
        """Seed 6 packets spanning 35 days across 2 stations at distinct GPS locations."""
        up_dir = self.tmp_media / "uploads"
        anchor = datetime(2026, 8, 20, 18, 0, 0, tzinfo=timezone.utc)
        specs = [
            # Inside last 12h (2 packets, 2 stations in Honolulu)
            ("20268001", anchor - timedelta(hours=2), 21.2969, -157.8171, 15.0, 260.0),
            ("20268002", anchor - timedelta(hours=2), 21.3010, -157.8120, 22.0, 440.0),
            # Inside 1d (same UTC day 2026-08-20, 14h before anchor -> outside 12h, inside 1d!)
            ("20268001", anchor - timedelta(hours=14), 21.2980, -157.8150, 18.0, 320.0),
            # Inside 3d (2 days before anchor)
            ("20268001", anchor - timedelta(days=2), 21.3050, -157.8200, 30.0, 520.0),
            # Inside 1m (15 days before anchor, same August 2026 month, far away in Maui!)
            ("20268002", anchor - timedelta(days=15), 20.7984, -156.3319, 120.0, 660.0),
            # Outside 1m (previous month July 2026)
            ("20268001", datetime(2026, 7, 10, 12, 0, 0, tzinfo=timezone.utc), 21.2950, -157.8100, 12.0, 880.0),
        ]
        paths = []
        for sid, dt, lat, lon, alt, hz in specs:
            paths.append(_create_rich_multisensor_packet(up_dir, sid, dt, lat, lon, alt, hz, dur_s=5.0))
        audio_catalog.scan_catalog(force=True)
        return paths

    def test_yamnet_521_classes_and_waveform_overlay(self):
        self.assertEqual(len(YAMNET_CLASSES), 521)
        self.assertEqual(len(set(YAMNET_CLASSES)), 521)
        ym_clf = YAMNetClassifier()
        self.assertEqual(len(ym_clf.class_names), 521)

        self._seed_multi_range_archive()
        all_tracks = audio_catalog.all_items()
        first_id = all_tracks[0].file_id

        # Single-file YAMNet 521 waveform
        r_file = self.client.get(f"/api/ml/waveform_yamnet/?file_id={first_id}")
        self.assertEqual(r_file.status_code, 200)
        d_file = r_file.json()
        self.assertTrue(d_file["success"])
        self.assertEqual(d_file["total_yamnet_classes"], 521)
        self.assertGreater(len(d_file["waveform_peaks_pos"]), 40)
        self.assertGreater(len(d_file["bands"]), 0)
        self.assertGreater(len(d_file["top_classes"]), 0)

        # Merged date-range YAMNet 521 waveform
        r_merged = self.client.get("/api/ml/waveform_yamnet/?preset=3d")
        self.assertEqual(r_merged.status_code, 200)
        d_merged = r_merged.json()
        self.assertEqual(d_merged["scope"], "merged")
        self.assertEqual(d_merged["total_yamnet_classes"], 521)
        self.assertEqual(d_merged["file_count"], 4)

    def test_selective_remote_discovery_without_download_then_pull_only_chosen(self):
        """Browse remote RedVox Cloud API files first (0 downloaded), then selectively pull ONLY 3 of 8!"""
        srv = _LocalRedVoxCloudServer()
        port = srv.start()
        try:
            day0 = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
            for i in range(8):
                ts_s = day0 + i * 3600.0
                key, raw = _make_rdvxm_packet_bytes("20267701", ts_s, 1.0, 8000.0, 300.0 + i * 50.0, self.tmp_gen)
                srv.add_packet("20267701", ts_s, 1.0, key, raw)

            # 1. Discover remote files BEFORE downloading anything
            disc_resp = self.client.post(
                "/api/selective/discover/",
                data=json.dumps({
                    "mode": "remote",
                    "host": "127.0.0.1",
                    "port": port,
                    "protocol": "http",
                    "auth_token": srv.valid_token,
                    "station_ids": ["20267701"],
                    "date": "2026-09-01",
                    "api_type": "API_1000",
                }),
                content_type="application/json",
            )
            self.assertEqual(disc_resp.status_code, 200, disc_resp.content)
            disc = disc_resp.json()
            self.assertEqual(disc["total_available"], 8)
            self.assertEqual(disc["already_local_count"], 0)
            # Confirm ZERO .rdvxm files downloaded to disk during discovery!
            self.assertEqual(list((self.tmp_media / "cloud").rglob("*.rdvxm")), [])

            # 2. Selectively pull ONLY 3 chosen remote files (indices 0, 3, 7)
            chosen_urls = [disc["files"][i]["signed_url"] for i in (0, 3, 7)]
            pull_resp = self.client.post(
                "/api/selective/pull_remote/",
                data=json.dumps({"signed_urls": chosen_urls}),
                content_type="application/json",
            )
            self.assertEqual(pull_resp.status_code, 200, pull_resp.content)
            pull = pull_resp.json()
            self.assertEqual(pull["downloaded"], 3)
            self.assertEqual(len(list((self.tmp_media / "cloud").rglob("*.rdvxm"))), 3)
        finally:
            srv.stop()

    def test_date_range_presets_merged_transcript_redpandas_exports_pdf_and_bundle(self):
        self._seed_multi_range_archive()

        # Verify UI page renders cleanly
        page = self.client.get("/selective-studio/")
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "Selective Extraction")

        # 1. Verify ALL selective date-range presets return exact expected counts!
        expected_counts = {"12h": 2, "1d": 3, "3d": 4, "1m": 5, "all": 6}
        for preset, exp_n in expected_counts.items():
            r = self.client.get(f"/api/selective/discover/?mode=local&preset={preset}")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["total_available"], exp_n, f"Preset {preset} returned wrong file count")

        # 2. Verify single merged audio + single unified merged transcript with source boundaries!
        tr_resp = self.client.get("/api/selective/merged_transcript/?preset=3d")
        self.assertEqual(tr_resp.status_code, 200)
        tr_json = tr_resp.json()
        self.assertTrue(tr_json["success"])
        self.assertEqual(tr_json["continuous_info"]["packet_count"], 4)
        self.assertEqual(len(tr_json["boundaries"]), 4)
        self.assertIn("MERGED SOURCE PACKET BOUNDARIES", tr_json["transcript_txt"])

        # Download merged transcript .txt directly
        txt_dl = self.client.get("/api/selective/merged_transcript/?preset=3d&format=txt")
        self.assertEqual(txt_dl.status_code, 200)
        self.assertIn(b"MERGED SOURCE PACKET BOUNDARIES", txt_dl.content)

        # 3. Verify RedPandas Master Table JSON + ALL 4 Export Formats (CSV, Excel .xlsx, Parquet, JSON)
        rp_resp = self.client.get("/api/redpandas/master/?preset=all")
        self.assertEqual(rp_resp.status_code, 200)
        rp_json = rp_resp.json()
        self.assertEqual(rp_json["row_count"], 6)
        self.assertGreater(rp_json["merged_sensor_rows"], 10)

        for dataset in ("master", "merged_sensors"):
            for fmt in ("csv", "xlsx", "parquet", "json"):
                ex = self.client.get(f"/api/redpandas/export/?preset=3d&dataset={dataset}&format={fmt}")
                self.assertEqual(ex.status_code, 200, f"Export {dataset}/{fmt} failed: {ex.content[:200]}")
                self.assertGreater(len(ex.content), 100)
                if fmt == "parquet":
                    df_back = pd.read_parquet(io.BytesIO(ex.content))
                    self.assertGreater(len(df_back), 0)
                elif fmt == "xlsx":
                    with zipfile.ZipFile(io.BytesIO(ex.content), "r") as zf:
                        self.assertIn("xl/workbook.xml", zf.namelist())
                elif fmt == "json":
                    j = json.loads(ex.content.decode("utf-8"))
                    self.assertGreater(j["row_count"], 0)

        # 4. Verify Holistic Multi-Page PDF Reports across ALL 3 Scopes (overall, range, individual file)!
        first_id = audio_catalog.all_items()[0].file_id
        for qs in ("scope=overall", "scope=range&preset=3d", f"scope=file&file_id={first_id}"):
            pdf_r = self.client.get(f"/api/report/holistic_pdf/?{qs}")
            self.assertEqual(pdf_r.status_code, 200, f"PDF failed for {qs}")
            self.assertEqual(pdf_r["Content-Type"], "application/pdf")
            self.assertTrue(pdf_r.content.startswith(b"%PDF-"), f"Invalid PDF header for {qs}")
            self.assertGreater(len(pdf_r.content), 15000)

        # Also verify legacy /api/report/export/pdf/ now produces real PDF bytes!
        legacy_pdf = self.client.get("/api/report/export/pdf/")
        self.assertEqual(legacy_pdf.status_code, 200)
        self.assertTrue(legacy_pdf.content.startswith(b"%PDF-"))

        # 5. Verify Sensor & Cross-Sensor Correlation Heatmap (Pearson + Spearman, Sensor + Cross-Station + PNG)
        for mode in ("sensor", "cross_station"):
            hm = self.client.get(f"/api/analytics/correlation_heatmap/?preset=12h&mode={mode}&method=pearson")
            self.assertEqual(hm.status_code, 200)
            hm_j = hm.json()
            self.assertTrue(hm_j["available"], f"Heatmap unavailable for mode={mode}: {hm_j}")
            self.assertGreaterEqual(len(hm_j["channels"]), 4)
            self.assertGreater(len(hm_j["heatmap_png_b64"]), 500)

        hm_png = self.client.get("/api/analytics/correlation_heatmap/?preset=12h&format=png&method=spearman")
        self.assertEqual(hm_png.status_code, 200)
        self.assertTrue(hm_png.content.startswith(b"\x89PNG"))

        # 6. Verify Complete Holistic Bundle ZIP64 (individual + merged audio/sensors/transcript + RedPandas + heatmap + PDF)
        bun = self.client.get("/api/selective/bundle/?preset=12h")
        self.assertEqual(bun.status_code, 200)
        bun_bytes = b"".join(bun.streaming_content)
        bun.close()
        with zipfile.ZipFile(io.BytesIO(bun_bytes), "r") as zf:
            names = zf.namelist()
            self.assertEqual(len([n for n in names if n.startswith("individual/raw/") and n.endswith(".rdvxm")]), 2)
            self.assertEqual(len([n for n in names if n.startswith("individual/wav/") and n.endswith(".wav")]), 2)
            self.assertEqual(len([n for n in names if n.startswith("individual/sensors/") and n.endswith(".sensors.json")]), 2)
            self.assertTrue(any(n.startswith("merged/") and n.endswith(".wav") for n in names))
            self.assertTrue(any(n.startswith("merged/") and n.endswith(".transcript.txt") for n in names))
            self.assertTrue(any(n.startswith("merged/") and n.endswith(".transcript.json") for n in names))
            self.assertIn("merged/merged_sensors.parquet", names)
            self.assertIn("redpandas/redpandas_master_table.xlsx", names)
            self.assertIn("redpandas/redpandas_master_table.parquet", names)
            self.assertIn("analytics/sensor_correlation_heatmap.png", names)
            self.assertIn("report/redvox_holistic_report.pdf", names)
            self.assertTrue(zf.read("report/redvox_holistic_report.pdf").startswith(b"%PDF-"))

    def test_gis_vector_map_star_polygon_kml_kmz_gmz_and_3d_spatial(self):
        self._seed_multi_range_archive()

        # 1. Interactive Vector-Tile Map UI renders cleanly
        map_page = self.client.get("/map/")
        self.assertEqual(map_page.status_code, 200)
        self.assertContains(map_page, "maplibregl")

        # 2. Spatial data API with 3D PNG + event metadata
        sp_r = self.client.get("/api/gis/spatial_data/?preset=all&include_3d_png=1")
        self.assertEqual(sp_r.status_code, 200)
        sp_j = sp_r.json()
        self.assertEqual(sp_j["total_points"], 6)
        self.assertEqual(sp_j["total_tracks"], 2)
        self.assertGreater(len(sp_j["plot_3d_png_b64"]), 500)

        # 3. N-Point Star Spatial Selection around Honolulu (excludes far-away Maui point!)
        star_r = self.client.post(
            "/api/gis/star_polygon/",
            data=json.dumps({
                "center_lat": 21.298,
                "center_lon": -157.815,
                "outer_radius_km": 10.0,
                "inner_radius_km": 5.0,
                "points": 5,
            }),
            content_type="application/json",
        )
        self.assertEqual(star_r.status_code, 200)
        star_j = star_r.json()
        self.assertEqual(star_j["star_feature"]["properties"]["points"], 5)
        self.assertEqual(star_j["matched_count"], 5)  # 5 Honolulu packets matched; 1 Maui packet excluded!

        # 4. KML, KMZ, AND GMZ Export + Round-Trip Import!
        for fmt in ("kml", "kmz", "gmz"):
            exp_r = self.client.get(f"/api/gis/kml_export/?preset=all&format={fmt}")
            self.assertEqual(exp_r.status_code, 200)
            raw = exp_r.content
            if fmt == "kml":
                self.assertIn(b"<kml", raw)
                self.assertIn(b"20268001", raw)
            elif fmt == "kmz":
                with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                    self.assertIn("doc.kml", zf.namelist())
            elif fmt == "gmz":
                self.assertIn(b"<kml", gzip.decompress(raw))

            # Round-trip upload back into /api/gis/kml_import/
            up_file = SimpleUploadedFile(f"test_export.{fmt}", raw)
            imp_r = self.client.post("/api/gis/kml_import/", {"file": up_file})
            self.assertEqual(imp_r.status_code, 200, f"KML import failed for {fmt}: {imp_r.content}")
            self.assertGreaterEqual(imp_r.json()["imported"]["feature_count"], 6)

        # 5. Polygon KML import spatially filters Honolulu packets only!
        poly_kml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark><name>Oahu Box</name>
        <Polygon><outerBoundaryIs><LinearRing><coordinates>
        -158.0,21.2,0 -157.6,21.2,0 -157.6,21.4,0 -158.0,21.4,0 -158.0,21.2,0
        </coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark></Document></kml>"""
        imp_poly = self.client.post("/api/gis/kml_import/", {"file": SimpleUploadedFile("oahu.gmz", gzip.compress(poly_kml))})
        self.assertEqual(imp_poly.status_code, 200)
        self.assertTrue(imp_poly.json()["imported"]["has_polygons"])
        self.assertEqual(imp_poly.json()["matched_count"], 5)  # Excludes Maui!

    def test_short_and_empty_audio_waveform_yamnet_regression(self):
        """Ensure packets with < 60 audio samples (e.g. legacy test packets) never crash waveform envelope extraction."""
        from .yamnet_classes import classify_waveform_yamnet

        short_res = classify_waveform_yamnet(np.array([0.1, -0.2, 0.3, -0.1, 0.05], dtype=np.float32), 80.0)
        self.assertEqual(short_res["total_yamnet_classes"], 521)
        self.assertEqual(len(short_res["waveform_peaks_pos"]), 5)
        self.assertEqual(len(short_res["waveform_peaks_neg"]), 5)

        empty_res = classify_waveform_yamnet(np.array([], dtype=np.float32), 80.0)
        self.assertEqual(empty_res["waveform_peaks_pos"], [])
        self.assertEqual(empty_res["waveform_peaks_neg"], [])
