"""
Views & REST API Endpoints for:
1. Selective File Discovery & Date-Range Extraction Studio (`/selective-studio/`):
   - Remote RedVox Cloud file listing BEFORE downloading + selective pull of chosen files
   - Local/catalog selective browsing across presets (`12h`, `1d`, `3d`, `7d`, `1m`, `all`, `custom`)
   - Merged continuous audio + Merged multi-sensor data + Single unified merged audio transcript
   - Holistic Zip64 bundle (ALL individual files + ALL merged files + PDF report)
2. RedPandas Master Table & Multi-Format Scientific Exports (CSV, Excel `.xlsx`, Parquet, JSON)
3. Audio Waveform + RedVox ML YAMNet (521 AudioSet Classes) Classification Overlay API
4. Holistic Professionally Formatted PDF Report Export (`overall` / `range` / `file`)
5. Sensor & Cross-Sensor Correlation Heatmap API (Pearson / Spearman, Sensor / Cross-Station)
6. Interactive Spatial GIS, KML/KMZ/GMZ Import & Export, Star/Polygon Selection & 3D Visualization APIs
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from django.http import HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .audio_engine import audio_catalog, selectable_years
from .cloud_audio_sync import build_redvox_config, resolve_cloud_credentials
from .gis_spatial_engine import (
    build_spatial_dataset,
    build_star_polygon,
    export_kml_kmz_gmz,
    parse_kml_kmz_gmz,
    render_3d_spatial_png,
)
from .holistic_pdf_report import generate_holistic_pdf_report
from .holistic_processor import extract_holistic_packet_data
from .redpandas_engine import (
    DATE_RANGE_PRESETS,
    build_redpandas_master_and_merged_sensors,
    compute_sensor_correlation_heatmap,
    export_dataframe_bytes,
    redpandas_available,
)
from .selective_engine import (
    build_holistic_selective_bundle_zip_file,
    build_merged_audio_and_transcript,
    discover_remote_cloud_files,
    pull_selected_remote_files,
    select_catalog_items,
)
from .views_audio import _as_bool, _as_list, _parse_json_or_query, _stream_wav_file_with_range
from .yamnet_classes import YAMNET_CLASSES, classify_waveform_yamnet

logger = logging.getLogger(__name__)


def _select_items(params: Dict[str, Any]):
    return select_catalog_items(
        file_ids=_as_list(params.get("file_ids") or params.get("track_ids")) or None,
        stations=_as_list(params.get("stations") or params.get("station_ids")) or None,
        preset=str(params.get("preset") or "all"),
        start=params.get("start"),
        end=params.get("end"),
        date=params.get("date"),
        year=params.get("year"),
        month=params.get("month"),
        day=params.get("day"),
        api=params.get("api"),
        source=params.get("source"),
    )


# ---------------------------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------------------------


def selective_studio_view(request):
    """Render the Selective Extraction, RedPandas Master Table, YAMNet-521 Waveform & Holistic PDF Studio."""
    import redvox

    audio_catalog.ensure_scanned()
    summary = audio_catalog.get_summary()
    return render(
        request,
        "viewer/selective_studio.html",
        {
            "sdk_version": redvox.VERSION,
            "selectable_years": selectable_years(summary.get("available_years", [])),
            "redpandas_available": redpandas_available(),
            "yamnet_class_count": len(YAMNET_CLASSES),
            "presets": [{"key": k, "label": v[0]} for k, v in DATE_RANGE_PRESETS.items() if k not in ("24h", "month")],
        },
    )


# ---------------------------------------------------------------------------------------------
# 1. Selective File Discovery (Remote Cloud & Local) + Selective Pull
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_selective_discover(request):
    """
    List ALL files available for selective extraction WITHOUT downloading them:
    - ``mode='remote'``: Queries RedVox Cloud API (`request_data_range`) and returns every
      available remote `.rdvxm`/`.rdvxz` file with its timestamp, station, and local status.
    - ``mode='local'`` (default): Lists matching local/synced catalog files across date-range
      presets (`12h`, `1d`, `3d`, `7d`, `1m`, `all`, `custom`).
    """
    params = _parse_json_or_query(request)
    mode = str(params.get("mode") or "local").strip().lower()

    if mode == "remote":
        creds = resolve_cloud_credentials(request, params)
        try:
            cfg = build_redvox_config(creds, request=request)
        except Exception as e:  # noqa: BLE001
            return JsonResponse({"success": False, "error": f"Cloud authentication failed: {e}"}, status=401)
        if cfg is None:
            return JsonResponse(
                {"success": False, "error": "Provide RedVox Cloud Auth Token or email/password to browse remote server files."},
                status=401,
            )
        station_ids = _as_list(params.get("station_ids") or params.get("stations"))
        try:
            res = discover_remote_cloud_files(
                cfg,
                station_ids=station_ids,
                preset=str(params.get("preset") or "1d"),
                start=params.get("start"),
                end=params.get("end"),
                date=params.get("date"),
                year=params.get("year"),
                month=params.get("month"),
                day=params.get("day"),
                api_type=str(params.get("api_type") or "API_900_1000"),
                correct_query_timing=_as_bool(params.get("correct_query_timing"), default=True),
            )
            return JsonResponse({"success": True, "mode": "remote", **res})
        except ValueError as e:
            return JsonResponse({"success": False, "error": str(e)}, status=400)
        except Exception as e:  # noqa: BLE001
            return JsonResponse({"success": False, "error": f"Remote discovery failed: {e}"}, status=500)

    # Local/catalog selective discovery
    if _as_bool(params.get("refresh"), default=False):
        audio_catalog.scan_catalog(force=True)
    items, range_label, start_s, end_s = _select_items(params)
    all_items = audio_catalog.all_items()
    return JsonResponse({
        "success": True,
        "mode": "local",
        "range_label": range_label,
        "start_iso": datetime.fromtimestamp(start_s, tz=timezone.utc).isoformat() if start_s else None,
        "end_iso": datetime.fromtimestamp(end_s, tz=timezone.utc).isoformat() if end_s else None,
        "total_available": len(items),
        "total_duration_s": round(sum(m.duration_s for m in items), 3),
        "stations": sorted({m.station_id for m in all_items}),
        "years": selectable_years([m.year for m in all_items]),
        "files": [m.to_dict() for m in items],
    })


@csrf_exempt
@require_POST
def api_selective_pull_remote(request):
    """Download ONLY the user-selected remote RedVox Cloud signed URLs into `MEDIA_ROOT/cloud/`."""
    params = _parse_json_or_query(request)
    raw_urls = params.get("signed_urls") or []
    if isinstance(raw_urls, str):
        raw_urls = [u.strip() for u in raw_urls.splitlines() if u.strip()]
    try:
        res = pull_selected_remote_files(raw_urls)
        return JsonResponse({"success": True, **res})
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)
    except Exception as e:  # noqa: BLE001
        return JsonResponse({"success": False, "error": f"Selective download failed: {e}"}, status=500)


# ---------------------------------------------------------------------------------------------
# 2. Merged Audio + Single Merged Transcript + Merged Sensor Summary + Holistic Bundle ZIP
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_selective_merged_transcript(request):
    """
    Join all selected RedVox files (by `file_ids` OR date-range preset `12h`/`1d`/`3d`/`7d`/
    `1m`/`all`/`custom`) into ONE continuous merged audio stream, classify it with YAMNet-521,
    and generate ONE unified diarized transcript with source `.rdvxm` file boundary markers!
    """
    params = _parse_json_or_query(request)
    items, range_label, _, _ = _select_items(params)
    if not items:
        return JsonResponse({"success": False, "error": "No audio files matched the selected range."}, status=404)

    gap_mode = str(params.get("gap_mode") or "skip").lower()
    norm = str(params.get("norm") or "file").lower()
    enable_diar = _as_bool(params.get("diarize"), default=True)
    fmt = str(params.get("format") or "json").lower()

    try:
        merged = build_merged_audio_and_transcript(
            items, range_label=range_label, gap_mode=gap_mode, norm=norm, enable_diarization=enable_diar
        )
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    if fmt == "txt":
        resp = HttpResponse(merged["transcript_txt"], content_type="text/plain; charset=utf-8")
        resp["Content-Disposition"] = f'attachment; filename="{merged["merged_stem"]}.transcript.txt"'
        return resp

    if fmt == "wav":
        return _stream_wav_file_with_range(
            request,
            merged["wav_path"],
            download_name=f"{merged['merged_stem']}.wav",
            attachment=_as_bool(params.get("download"), default=False),
            extra_headers={"X-RedVox-Packet-Count": str(len(items))},
        )

    return JsonResponse({
        "success": True,
        "range_label": range_label,
        "merged_stem": merged["merged_stem"],
        "continuous_info": merged["continuous_info"],
        "boundaries": merged["boundaries"],
        "yamnet_waveform": merged["yamnet_waveform"],
        "transcript": merged["transcript"],
        "transcript_txt": merged["transcript_txt"],
    })


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_selective_bundle_download(request):
    """
    Stream a Zip64 Holistic Bundle containing ALL individual files (`.rdvxm`, `.wav`,
    `.sensors.json`) AND ALL merged outputs (merged `.wav`, merged `.transcript.txt/.json`,
    merged multi-sensor CSV/Parquet/JSON, RedPandas CSV/Excel/Parquet/JSON, correlation
    heatmap PNG, and holistic PDF report) for the selected files / date range!
    """
    params = _parse_json_or_query(request)
    items, range_label, _, _ = _select_items(params)
    if not items:
        return JsonResponse({"success": False, "error": "No files matched the selection for bundle download."}, status=404)

    try:
        zip_path, manifest = build_holistic_selective_bundle_zip_file(
            items,
            range_label=range_label,
            gap_mode=str(params.get("gap_mode") or "skip").lower(),
            norm=str(params.get("norm") or "file").lower(),
            include_individual_raw=_as_bool(params.get("include_individual_raw"), default=True),
            include_individual_wav=_as_bool(params.get("include_individual_wav"), default=True),
            include_individual_sensors=_as_bool(params.get("include_individual_sensors"), default=True),
            include_merged_audio=_as_bool(params.get("include_merged_audio"), default=True),
            include_merged_sensors=_as_bool(params.get("include_merged_sensors"), default=True),
            include_merged_transcript=_as_bool(params.get("include_merged_transcript"), default=True),
            include_redpandas_exports=_as_bool(params.get("include_redpandas_exports"), default=True),
            include_pdf_report=_as_bool(params.get("include_pdf_report"), default=True),
        )
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    zip_size = zip_path.stat().st_size
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    def _stream_and_unlink(p: Path, chunk_size: int = 131072):
        try:
            with open(p, "rb") as fh:
                while True:
                    c = fh.read(chunk_size)
                    if not c:
                        break
                    yield c
        finally:
            try:
                p.unlink()
            except OSError:
                pass

    resp = StreamingHttpResponse(_stream_and_unlink(zip_path), content_type="application/zip")
    resp["Content-Disposition"] = f'attachment; filename="redvox_holistic_bundle_{stamp}.zip"'
    resp["Content-Length"] = str(zip_size)
    resp["X-RedVox-File-Count"] = str(manifest["file_count"])
    return resp


# ---------------------------------------------------------------------------------------------
# 3. RedPandas Master Table, Merged Sensors & Multi-Format Export (CSV/Excel/Parquet/JSON)
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_redpandas_master_table(request):
    """Return the RedPandas Master Table + Merged Sensor summary as JSON for the interactive web table."""
    params = _parse_json_or_query(request)
    items, range_label, _, _ = _select_items(params)
    include_yamnet = _as_bool(params.get("include_yamnet"), default=True)
    rp = build_redpandas_master_and_merged_sensors(items, grid_hz=1.0, include_yamnet=include_yamnet)
    master_df = rp["master_df"]
    merged_df = rp["merged_sensors_df"]
    yamnet_df = rp["yamnet_df"]

    return JsonResponse({
        "success": True,
        "redpandas_available": rp["redpandas_available"],
        "range_label": range_label,
        "row_count": int(len(master_df)),
        "merged_sensor_rows": int(len(merged_df)),
        "yamnet_event_rows": int(len(yamnet_df)),
        "columns": list(master_df.columns),
        "rows": json.loads(master_df.to_json(orient="records", date_format="iso")) if not master_df.empty else [],
        "merged_sensor_columns": list(merged_df.columns),
        "merged_sensor_preview": json.loads(merged_df.head(200).to_json(orient="records", date_format="iso")) if not merged_df.empty else [],
    })


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_redpandas_export(request):
    """
    Export the RedPandas Master Table OR Merged Sensor Data in ``csv``, ``xlsx`` (multi-sheet
    Excel), ``parquet`` (native RedPandas), or ``json`` for any date range or file selection!
    """
    params = _parse_json_or_query(request)
    items, range_label, _, _ = _select_items(params)
    if not items:
        return JsonResponse({"success": False, "error": "No files matched the selection for export."}, status=404)

    dataset = str(params.get("dataset") or "master").strip().lower()
    fmt = str(params.get("format") or "csv").strip().lower()
    rp = build_redpandas_master_and_merged_sensors(items, grid_hz=1.0, include_yamnet=True)

    if dataset == "merged_sensors":
        primary_df = rp["merged_sensors_df"]
        extra_sheets = {"Master_RedPandas": rp["master_df"]} if fmt == "xlsx" else None
        fname_base = "redvox_merged_sensors"
    elif dataset == "yamnet_events":
        primary_df = rp["yamnet_df"]
        extra_sheets = {"Master_RedPandas": rp["master_df"]} if fmt == "xlsx" else None
        fname_base = "redvox_yamnet521_events"
    else:
        primary_df = rp["master_df"]
        extra_sheets = {
            "Merged_Sensors": rp["merged_sensors_df"],
            "YAMNet_521_Events": rp["yamnet_df"],
        } if fmt in ("xlsx", "json") else None
        fname_base = "redvox_redpandas_master"

    try:
        payload, content_type, ext = export_dataframe_bytes(
            primary_df, fmt=fmt, extra_sheets=extra_sheets, metadata={"range_label": range_label, "file_count": len(items)}
        )
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    resp = HttpResponse(payload, content_type=content_type)
    resp["Content-Disposition"] = f'attachment; filename="{fname_base}_{stamp}.{ext}"'
    resp["Content-Length"] = str(len(payload))
    return resp


# ---------------------------------------------------------------------------------------------
# 4. Audio Waveform + YAMNet (521-Class) Classification Overlay API
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_waveform_yamnet(request):
    """
    Return synchronized audio waveform peaks + RedVox ML YAMNet (521-class) classification
    bands & top classes for either a single ``file_id`` OR the merged audio across a date range!
    """
    params = _parse_json_or_query(request)
    file_id = (params.get("file_id") or "").strip()

    if file_id:
        meta = audio_catalog.get_metadata_by_id(file_id)
        if not meta or not meta.file_path.exists():
            return JsonResponse({"success": False, "error": f"File '{file_id}' not found."}, status=404)
        ext = extract_holistic_packet_data(meta.file_path)
        ym = classify_waveform_yamnet(
            ext["audio_samples"],
            ext["sample_rate_hz"],
            packet_obj=ext["packet_obj"],
            api_version=ext["api_version"],
            packet_start_epoch_us=int(ext["packet_start_epoch_us"]),
            num_waveform_points=int(params.get("points") or 360),
        )
        return JsonResponse({
            "success": True,
            "scope": "file",
            "file": meta.to_dict(),
            **ym,
        })

    items, range_label, _, _ = _select_items(params)
    if not items:
        return JsonResponse({"success": False, "error": "No audio files matched the requested scope."}, status=404)
    merged = build_merged_audio_and_transcript(items, range_label=range_label, enable_diarization=False)
    return JsonResponse({
        "success": True,
        "scope": "merged",
        "range_label": range_label,
        "file_count": len(items),
        "merged_stem": merged["merged_stem"],
        "boundaries": merged["boundaries"],
        **merged["yamnet_waveform"],
    })


# ---------------------------------------------------------------------------------------------
# 5. Holistic Professionally Formatted PDF Report (Overall / Date Range / Individual File)
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_holistic_pdf_report(request):
    """
    Generate & download a professionally formatted 4-page RedVox Holistic PDF Report:
    - ``scope='overall'``: Entire archive
    - ``scope='range'``: Selected date range (`12h`, `1d`, `3d`, `7d`, `1m`, `custom`)
    - ``scope='file'``: Individual file (`file_id=...`)
    """
    params = _parse_json_or_query(request)
    scope = str(params.get("scope") or "range").strip().lower()
    if scope == "overall":
        items, range_label, _, _ = select_catalog_items(preset="all")
        range_label = "Overall RedVox Archive"
    elif scope == "file" and params.get("file_id"):
        items, range_label, _, _ = select_catalog_items(file_ids=[params["file_id"]])
        if items:
            range_label = f"Individual File: {items[0].filename}"
    else:
        items, range_label, _, _ = _select_items(params)

    if not items:
        return JsonResponse({"success": False, "error": "No RedVox files available for the selected PDF report scope."}, status=404)

    preset_layout = str(params.get("preset_layout") or "").strip() or None
    try:
        pdf_bytes = generate_holistic_pdf_report(
            items,
            scope=scope,
            range_label=range_label,
            title=params.get("title") or None,
            preset_layout=preset_layout,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("Holistic PDF generation failed")
        return JsonResponse({"success": False, "error": f"PDF generation failed: {e}"}, status=500)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    resp = HttpResponse(pdf_bytes, content_type="application/pdf")
    resp["Content-Disposition"] = f'attachment; filename="redvox_holistic_report_{scope}_{stamp}.pdf"'
    resp["Content-Length"] = str(len(pdf_bytes))
    return resp


# ---------------------------------------------------------------------------------------------
# 6. Sensor & Cross-Sensor Correlation Heatmap API
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_sensor_correlation_heatmap(request):
    """Compute Pearson/Spearman Sensor & Cross-Sensor Correlation Matrix + PNG Heatmap."""
    params = _parse_json_or_query(request)
    items, range_label, _, _ = _select_items(params)
    if not items:
        return JsonResponse({"success": False, "error": "No files matched for correlation analysis."}, status=404)

    method = str(params.get("method") or "pearson").lower()
    mode = str(params.get("mode") or "sensor").lower()
    fmt = str(params.get("format") or "json").lower()

    rp = build_redpandas_master_and_merged_sensors(items, grid_hz=1.0, include_yamnet=False)
    corr = compute_sensor_correlation_heatmap(
        rp["merged_sensors_df"], master_df=rp["master_df"], method=method, mode=mode
    )

    if fmt == "png":
        if not corr.get("heatmap_png_bytes"):
            return JsonResponse({"success": False, "error": corr.get("note", "Heatmap unavailable")}, status=400)
        resp = HttpResponse(corr["heatmap_png_bytes"], content_type="image/png")
        resp["Content-Disposition"] = f'inline; filename="redvox_correlation_{mode}_{method}.png"'
        return resp

    payload = {k: v for k, v in corr.items() if k != "heatmap_png_bytes"}
    return JsonResponse({"success": True, "range_label": range_label, "file_count": len(items), **payload})


# ---------------------------------------------------------------------------------------------
# 7. Interactive GIS Spatial Data, Star/Polygon Filter, KML/KMZ/GMZ Import & Export, 3D Spatial
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_gis_spatial_data(request):
    """
    Return filtered GeoJSON (markers + station tracks), 3D spatial point cloud, and optional
    server-rendered 3D PNG, supporting date-range presets, YAMNet 521 class filter, sensor
    event filter, min RMS dB, Freeform Polygon, AND N-Point Star spatial selection!
    """
    params = _parse_json_or_query(request)
    items, range_label, _, _ = _select_items(params)

    region_geojson = params.get("region_geojson") or params.get("geometry")
    if isinstance(region_geojson, str) and region_geojson.strip():
        try:
            region_geojson = json.loads(region_geojson)
        except Exception:  # noqa: BLE001
            region_geojson = None

    # Support Star spatial selection parameters directly
    star_feature = None
    if _as_bool(params.get("use_star"), default=False) or (params.get("star_lat") is not None and params.get("star_lon") is not None):
        star_feature = build_star_polygon(
            center_lon=float(params["star_lon"]),
            center_lat=float(params["star_lat"]),
            outer_radius_km=float(params.get("star_outer_km") or 5.0),
            inner_radius_km=float(params["star_inner_km"]) if params.get("star_inner_km") not in (None, "") else None,
            points=int(params.get("star_points") or 5),
            rotation_deg=float(params.get("star_rotation_deg") or 0.0),
        )
        region_geojson = star_feature

    min_rms = float(params["min_rms_db"]) if params.get("min_rms_db") not in (None, "") else None
    spatial = build_spatial_dataset(
        items,
        yamnet_class=str(params.get("yamnet_class") or ""),
        sensor_event=str(params.get("sensor_event") or ""),
        min_rms_db=min_rms,
        speaker=str(params.get("speaker") or ""),
        region_geojson=region_geojson if isinstance(region_geojson, dict) else None,
    )
    if _as_bool(params.get("include_3d_png"), default=False):
        spatial["plot_3d_png_b64"] = render_3d_spatial_png(
            spatial["points_3d"], color_by=str(params.get("color_by") or "audio_rms_db")
        )
    return JsonResponse({
        "success": True,
        "range_label": range_label,
        "star_polygon": star_feature,
        **spatial,
    })


@csrf_exempt
@require_POST
def api_gis_star_polygon(request):
    """Generate a GeoJSON N-point Star polygon and optionally filter current RedVox stations inside it."""
    params = _parse_json_or_query(request)
    try:
        star = build_star_polygon(
            center_lon=float(params["center_lon"]),
            center_lat=float(params["center_lat"]),
            outer_radius_km=float(params.get("outer_radius_km") or 5.0),
            inner_radius_km=float(params["inner_radius_km"]) if params.get("inner_radius_km") not in (None, "") else None,
            points=int(params.get("points") or 5),
            rotation_deg=float(params.get("rotation_deg") or 0.0),
        )
    except (KeyError, TypeError, ValueError) as e:
        return JsonResponse({"success": False, "error": f"Invalid star parameters: {e}"}, status=400)

    items, _, _, _ = _select_items(params)
    spatial = build_spatial_dataset(items, region_geojson=star)
    return JsonResponse({
        "success": True,
        "star_feature": star,
        "matched_count": spatial["total_points"],
        "matched_file_ids": spatial["matched_file_ids"],
        "matched_stations": sorted({p["station_id"] for p in spatial["points_3d"]}),
        "points_3d": spatial["points_3d"],
    })


@csrf_exempt
@require_POST
def api_gis_kml_import(request):
    """Import `.kml`, `.kmz`, or `.gmz` file, return GeoJSON features & spatially matched RedVox packets."""
    up = request.FILES.get("file") or request.FILES.get("kml_file")
    if not up:
        return JsonResponse({"success": False, "error": "Upload a .kml, .kmz, or .gmz file."}, status=400)
    try:
        parsed = parse_kml_kmz_gmz(up.read(), filename=up.name)
    except Exception as e:  # noqa: BLE001
        return JsonResponse({"success": False, "error": f"Failed to parse KML/KMZ/GMZ: {e}"}, status=400)

    matched_file_ids: List[str] = []
    matched_count = 0
    if parsed["has_polygons"]:
        items, _, _, _ = select_catalog_items(preset="all")
        sp = build_spatial_dataset(items, region_geojson=parsed)
        matched_file_ids = sp["matched_file_ids"]
        matched_count = sp["total_points"]

    return JsonResponse({
        "success": True,
        "imported": parsed,
        "matched_count": matched_count,
        "matched_file_ids": matched_file_ids,
    })


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_gis_kml_export(request):
    """Export filtered RedVox stations, GPS trajectories & events as `.kml`, `.kmz`, or `.gmz`."""
    params = _parse_json_or_query(request)
    fmt = str(params.get("format") or "kml").strip().lower()
    items, range_label, _, _ = _select_items(params)

    region_geojson = params.get("region_geojson")
    if isinstance(region_geojson, str) and region_geojson.strip():
        try:
            region_geojson = json.loads(region_geojson)
        except Exception:  # noqa: BLE001
            region_geojson = None

    spatial = build_spatial_dataset(
        items,
        yamnet_class=str(params.get("yamnet_class") or ""),
        sensor_event=str(params.get("sensor_event") or ""),
        region_geojson=region_geojson if isinstance(region_geojson, dict) else None,
    )
    raw_bytes, content_type, ext = export_kml_kmz_gmz(
        spatial["geojson"],
        fmt=fmt,
        title=f"RedVox Spatial Export ({range_label})",
        selection_region=region_geojson if isinstance(region_geojson, dict) else None,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    resp = HttpResponse(raw_bytes, content_type=content_type)
    resp["Content-Disposition"] = f'attachment; filename="redvox_spatial_{stamp}.{ext}"'
    resp["Content-Length"] = str(len(raw_bytes))
    return resp
