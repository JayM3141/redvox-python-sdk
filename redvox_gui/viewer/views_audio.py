"""
Views and REST API endpoints for RedVox Next-Gen Continuous Chronological Audio Playback,
Bulk Extraction & Download, RedVox Cloud Server Sync, and Multi-Device Sensor Array
Alignment / Simultaneous Multi-Stream Playback / Holistic Merged Audio Export.
"""

from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from django.conf import settings
from django.http import (
    Http404,
    HttpResponse,
    JsonResponse,
    StreamingHttpResponse,
)
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .audio_engine import (
    audio_cache_dir,
    audio_catalog,
    extract_wav_bytes,
    get_waveform_peaks,
    media_root,
    packet_wav_bytes,
    parse_time_param,
    selectable_years,
)
from .cloud_audio_sync import (
    build_redvox_config,
    query_cloud_sessions,
    resolve_cloud_credentials,
    sync_cloud_audio,
)
from .multidevice_engine import (
    build_bulk_export_zip,
    build_bulk_export_zip_file,
    choose_common_sample_rate,
    compute_strict_overlap,
    extract_side_by_side_telemetry,
    find_aligned_windows,
    generate_demo_room_array,
    merge_overlapping_audio,
    render_continuous_chronological_wav,
    render_station_channel_wav,
)

logger = logging.getLogger(__name__)


def _parse_json_or_query(request) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    for k in request.GET:
        vals = request.GET.getlist(k)
        data[k] = vals if len(vals) > 1 else vals[0]
    if request.method in ("POST", "PUT", "PATCH"):
        if request.content_type and "application/json" in request.content_type and request.body:
            try:
                parsed = json.loads(request.body.decode("utf-8"))
                if isinstance(parsed, dict):
                    data.update(parsed)
            except Exception:  # noqa: BLE001
                pass
        else:
            for k in request.POST:
                vals = request.POST.getlist(k)
                data[k] = vals if len(vals) > 1 else vals[0]
    return data


def _as_list(val: Any) -> List[str]:
    if val is None or val == "":
        return []
    if isinstance(val, (list, tuple, set)):
        out: List[str] = []
        for item in val:
            out.extend(s.strip() for s in str(item).split(",") if s.strip())
        return out
    return [s.strip() for s in str(val).split(",") if s.strip()]


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _as_float_dict(val: Any) -> Dict[str, float]:
    if not val:
        return {}
    if isinstance(val, str):
        try:
            val = json.loads(val)
        except Exception:  # noqa: BLE001
            return {}
    if isinstance(val, dict):
        out: Dict[str, float] = {}
        for k, v in val.items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
        return out
    return {}


def _as_str_dict(val: Any) -> Dict[str, str]:
    if not val:
        return {}
    if isinstance(val, str):
        try:
            val = json.loads(val)
        except Exception:  # noqa: BLE001
            return {}
    if isinstance(val, dict):
        return {str(k): str(v) for k, v in val.items()}
    return {}


def file_iterator(file_path: Path, offset: int = 0, length: Optional[int] = None, chunk_size: int = 65536):
    """Generator to stream a file in chunks for HTTP Range requests."""
    with open(file_path, "rb") as f:
        f.seek(offset)
        remaining = length
        while True:
            read_size = chunk_size if remaining is None else min(chunk_size, remaining)
            if read_size <= 0:
                break
            chunk = f.read(read_size)
            if not chunk:
                break
            if remaining is not None:
                remaining -= len(chunk)
            yield chunk


def _stream_wav_file_with_range(
    request,
    wav_path: Path,
    download_name: str,
    attachment: bool = False,
    extra_headers: Optional[Dict[str, str]] = None,
):
    """Serve a WAV file on disk with full RFC 7233 HTTP 206 Partial Content Range support."""
    if not wav_path.exists():
        raise Http404(f"Audio file {download_name} not found.")

    file_size = wav_path.stat().st_size
    content_type = "audio/wav"
    range_header = request.META.get("HTTP_RANGE", "").strip()
    range_match = re.match(r"^bytes=(\d+)-(\d*)$", range_header)

    if range_match:
        first_byte = int(range_match.group(1))
        last_byte = int(range_match.group(2)) if range_match.group(2) else file_size - 1
        if first_byte >= file_size or last_byte >= file_size or first_byte > last_byte:
            resp = HttpResponse(status=416)
            resp["Content-Range"] = f"bytes */{file_size}"
            return resp
        content_length = last_byte - first_byte + 1
        resp = StreamingHttpResponse(
            file_iterator(wav_path, offset=first_byte, length=content_length),
            status=206,
            content_type=content_type,
        )
        resp["Content-Range"] = f"bytes {first_byte}-{last_byte}/{file_size}"
        resp["Content-Length"] = str(content_length)
    else:
        resp = StreamingHttpResponse(
            file_iterator(wav_path, offset=0, length=file_size),
            content_type=content_type,
        )
        resp["Content-Length"] = str(file_size)

    disp = "attachment" if attachment else "inline"
    resp["Accept-Ranges"] = "bytes"
    resp["Cache-Control"] = "public, max-age=86400"
    resp["Content-Disposition"] = f'{disp}; filename="{download_name}"'
    for k, v in (extra_headers or {}).items():
        resp[k] = str(v)
    return resp


def _select_items_from_params(params: Dict[str, Any]):
    track_ids = _as_list(params.get("track_ids"))
    if track_ids:
        items = []
        for tid in track_ids:
            meta = audio_catalog.get_metadata_by_id(tid)
            if meta:
                items.append(meta)
        items.sort(key=lambda m: (m.epoch_s, m.station_id))
        return items

    return audio_catalog.query(
        stations=_as_list(params.get("stations")) or None,
        year=params.get("year"),
        month=params.get("month"),
        day=params.get("day"),
        date=params.get("date"),
        start=params.get("start"),
        end=params.get("end"),
        api=params.get("api"),
        source=params.get("source"),
    )


# ---------------------------------------------------------------------------------------------
# Catalog, Single-Track Streaming & Download
# ---------------------------------------------------------------------------------------------


@require_GET
def api_audio_catalog(request):
    """
    Returns the full (or filtered) catalog of audio packets accessible via server/local storage:
    - total_files, total_duration_seconds, total_duration_formatted
    - stations, station_details (per-device summaries)
    - available_years & selectable_years (always covering 2015..2026/2027+ dynamically)
    - overlap_windows_count (detected multi-device aligned overlap intervals)
    - hierarchy (Year -> Month -> Day -> Tracks)
    - tracks (flat chronologically sorted array for continuous playlist playback)
    """
    force = request.GET.get("refresh", "0") == "1"
    audio_catalog.scan_catalog(force=force)

    has_filter = any(
        request.GET.get(k) not in (None, "", "ALL")
        for k in ("year", "month", "day", "date", "stations", "start", "end", "api", "source")
    )
    if has_filter:
        items = audio_catalog.query(
            stations=_as_list(request.GET.get("stations")) or None,
            year=request.GET.get("year"),
            month=request.GET.get("month"),
            day=request.GET.get("day"),
            date=request.GET.get("date"),
            start=request.GET.get("start"),
            end=request.GET.get("end"),
            api=request.GET.get("api"),
            source=request.GET.get("source"),
        )
        summary = audio_catalog.get_summary(items=items)
    else:
        items = audio_catalog.all_items()
        summary = audio_catalog.get_summary()

    from .device_calendar_engine import build_station_color_map, get_unified_device_registry
    from .profile_settings import compute_data_driven_years, get_or_create_profile, serialize_profile

    dev_name_q = (request.GET.get("device_name") or "").strip().lower()
    if dev_name_q:
        cmap_tmp = build_station_color_map()
        items = [
            m for m in items
            if dev_name_q in " ".join([
                m.station_id, m.make or "", m.model or "",
                cmap_tmp.get(m.station_id, {}).get("display_name", ""),
                cmap_tmp.get(m.station_id, {}).get("friendly_name", ""),
            ]).lower()
        ]
        summary = audio_catalog.get_summary(items=items)

    registry = get_unified_device_registry(ensure_all=False)
    cmap = build_station_color_map()
    for sd in summary.get("station_details") or []:
        info = cmap.get(sd["station_id"])
        if info:
            sd["color_hex"] = info["color_hex"]
            sd["display_name"] = info["display_name"]
            sd["friendly_name"] = info["friendly_name"]
            sd["device_id"] = info["id"]
    for tr in summary.get("tracks") or []:
        info = cmap.get(tr["station_id"])
        if info:
            tr["color_hex"] = info["color_hex"]
            tr["device_display_name"] = info["display_name"]
    summary["device_registry"] = registry

    prof = get_or_create_profile()
    prof_data = serialize_profile(prof)
    years_info = compute_data_driven_years(station_ids=prof_data.get("station_ids") or None)

    overlaps = find_aligned_windows(items, min_devices=2)
    summary["overlap_windows_count"] = len(overlaps)
    summary["data_years"] = years_info["data_years"]
    summary["dynamic_years"] = years_info["selectable_years"]
    summary["saved_station_ids"] = prof_data.get("station_ids", [])
    summary["date_format"] = prof_data.get("date_format", "DD-MM-YYYY-HHmmss")
    summary["cloud_authenticated"] = bool(request.session.get("rv_auth_token") or prof_data.get("is_connected"))
    summary["cloud_username"] = request.session.get("rv_username") or prof_data.get("cloud_username", "")
    return JsonResponse({"success": True, **summary})


@require_GET
def api_audio_metadata(request, file_id: str):
    """Returns detailed metadata and waveform peaks for a specific audio packet."""
    meta = audio_catalog.get_metadata_by_id(file_id)
    if not meta:
        return JsonResponse({"success": False, "error": f"File with ID {file_id} not found."}, status=404)

    peaks = get_waveform_peaks(meta, num_points=240)
    data = meta.to_dict()
    data["waveform_peaks"] = peaks
    data["success"] = True
    return JsonResponse(data)


@require_GET
def api_audio_stream(request, file_id: str):
    """Streams a single audio packet as WAV with RFC 7233 HTTP 206 byte-range support."""
    meta = audio_catalog.get_metadata_by_id(file_id)
    if not meta:
        raise Http404(f"Audio file {file_id} not found.")

    cache_file = audio_cache_dir() / f"{meta.file_id}.wav"
    if not cache_file.exists():
        extract_wav_bytes(meta)

    return _stream_wav_file_with_range(
        request,
        cache_file,
        download_name=f"{meta.filename}.wav",
        attachment=False,
    )


@require_GET
def api_audio_download(request, file_id: str):
    """Downloads a single RedVox packet extracted as 16-bit PCM WAV."""
    meta = audio_catalog.get_metadata_by_id(file_id)
    if not meta:
        raise Http404(f"Audio file {file_id} not found.")

    norm = request.GET.get("norm", "file")
    rate_raw = request.GET.get("rate")
    rate = float(rate_raw) if rate_raw else None
    wav_bytes = packet_wav_bytes(meta, norm=norm, rate=rate)
    ts_prefix = meta.dt.strftime("%Y-%m-%d_%H%M%S")
    fname = f"{ts_prefix}_st-{meta.station_id}_{Path(meta.filename).stem}.wav"
    resp = HttpResponse(wav_bytes, content_type="audio/wav")
    resp["Content-Disposition"] = f'attachment; filename="{fname}"'
    resp["Content-Length"] = str(len(wav_bytes))
    return resp


@require_GET
def api_audio_continuous(request):
    """
    Continuous chronological multi-file WAV stream (or download) stitching all matching
    RedVox packets in strict chronological order across multiple files.

    Query params:
    - ``track_ids`` (comma-separated) OR filters ``stations``, ``year``, ``month``, ``day``,
      ``start``, ``end``, ``api``, ``source``
    - ``gap_mode``: ``skip`` (default, seamless chronological join) | ``pad`` (real-time silence)
    - ``norm``: ``file`` | ``global`` | ``none``
    - ``rate``: optional target sample rate in Hz
    - ``download``: ``1`` for attachment download, ``0`` (default) for inline HTTP 206 streaming
    """
    params = _parse_json_or_query(request)
    audio_catalog.ensure_scanned()
    items = _select_items_from_params(params)
    if not items:
        return JsonResponse(
            {"success": False, "error": "No audio files matched the requested filters."},
            status=404,
        )

    gap_mode = str(params.get("gap_mode", "skip")).lower()
    norm = str(params.get("norm", "file")).lower()
    rate = int(float(params["rate"])) if params.get("rate") else None
    download = _as_bool(params.get("download"), default=False)

    try:
        wav_path, info = render_continuous_chronological_wav(
            items, target_rate=rate, gap_mode=gap_mode, norm=norm
        )
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return _stream_wav_file_with_range(
        request,
        wav_path,
        download_name=f"redvox_continuous_{tag}.wav",
        attachment=download,
        extra_headers={
            "X-RedVox-Packet-Count": str(info["packet_count"]),
            "X-RedVox-Duration-S": str(info["duration_s"]),
            "X-RedVox-Sample-Rate": str(info["sample_rate_hz"]),
            "X-RedVox-Gap-Mode": info["gap_mode"],
        },
    )


# ---------------------------------------------------------------------------------------------
# Multi-File Local Upload directly into Catalog
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_POST
def api_audio_upload(request):
    """Upload one or multiple .rdvxm / .rdvxz files directly into the audio catalog."""
    uploaded_files = request.FILES.getlist("files") or request.FILES.getlist("file")
    if not uploaded_files:
        return JsonResponse({"success": False, "error": "No files provided."}, status=400)

    upload_dir = media_root() / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    rejected = []

    for f in uploaded_files:
        safe_name = Path(f.name).name
        if Path(safe_name).suffix.lower() not in (".rdvxm", ".rdvxz"):
            rejected.append(safe_name)
            continue
        dest = upload_dir / safe_name
        with open(dest, "wb+") as out:
            for chunk in f.chunks():
                out.write(chunk)
        saved.append(safe_name)

    summary = audio_catalog.scan_catalog(force=True)
    return JsonResponse({
        "success": True,
        "uploaded": saved,
        "rejected": rejected,
        "total_files": summary["total_files"],
        "total_stations": summary["total_stations"],
    })


# ---------------------------------------------------------------------------------------------
# RedVox Cloud Server Catalog & Audio Packet Sync
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_POST
def api_audio_cloud_catalog(request):
    """
    Authenticate and query the RedVox Cloud Server for remote recording sessions across
    all selectable years (including 2026+), identifying remote stations and simultaneous
    multi-device overlapping sessions.
    """
    body = _parse_json_or_query(request)
    creds = resolve_cloud_credentials(request, body)

    try:
        cfg = build_redvox_config(creds, request=request)
    except Exception as e:  # noqa: BLE001
        return JsonResponse(
            {"status": "error", "message": f"Cloud authentication failed: {e}", "cloud_configured": False},
            status=401,
        )

    if cfg is None:
        return JsonResponse({
            "status": "unauthenticated",
            "message": "Not authenticated with RedVox Cloud API. Sign in with your RedVox email/password or Auth Token.",
            "cloud_configured": False,
        })

    try:
        result = query_cloud_sessions(
            cfg,
            station_ids=_as_list(body.get("station_ids")) or None,
            owner=body.get("owner") or None,
            year=body.get("year"),
            month=body.get("month"),
            day=body.get("day"),
            date=body.get("date"),
            start=body.get("start"),
            end=body.get("end"),
            include_public=_as_bool(body.get("include_public"), default=False),
        )
        return JsonResponse(result)
    except Exception as e:  # noqa: BLE001
        return JsonResponse(
            {"status": "error", "message": f"Cloud API request failed: {e}", "cloud_configured": True},
            status=500,
        )


@csrf_exempt
@require_POST
def api_audio_cloud_sync(request):
    """
    Download and ingest RedVox audio packets directly from the RedVox Cloud Server for
    one or multiple stations/devices across any year (including 2026+) or UTC range so
    they are immediately available for continuous chronological playback, multi-device
    aligned playback, and bulk extraction/download.
    """
    body = _parse_json_or_query(request)
    creds = resolve_cloud_credentials(request, body)

    try:
        cfg = build_redvox_config(creds, request=request)
    except Exception as e:  # noqa: BLE001
        return JsonResponse({"success": False, "error": f"Cloud authentication failed: {e}"}, status=401)

    if cfg is None:
        return JsonResponse(
            {"success": False, "error": "Please sign in with RedVox Cloud credentials or an Auth Token first."},
            status=401,
        )

    station_ids = _as_list(body.get("station_ids") or body.get("stations"))
    max_files_raw = body.get("max_files")
    max_files_val = int(max_files_raw) if max_files_raw not in (None, "") else 10000
    max_chunk_raw = body.get("max_chunk_s")
    max_chunk_val = int(max_chunk_raw) if max_chunk_raw not in (None, "") else 3600
    try:
        res = sync_cloud_audio(
            cfg,
            station_ids=station_ids,
            start=body.get("start"),
            end=body.get("end"),
            year=body.get("year"),
            month=body.get("month"),
            day=body.get("day"),
            date=body.get("date"),
            api_type=str(body.get("api_type", "API_900_1000")),
            correct_query_timing=_as_bool(body.get("correct_query_timing"), default=True),
            max_chunk_s=max_chunk_val,
            max_files=max_files_val,
        )
        return JsonResponse({"success": True, **res})
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)
    except Exception as e:  # noqa: BLE001
        return JsonResponse({"success": False, "error": f"Cloud audio sync failed: {e}"}, status=500)


# ---------------------------------------------------------------------------------------------
# Bulk Extraction (Server Pre-Cache) & Bulk Download (ZIP / Continuous WAV)
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_POST
def api_audio_bulk_extract(request):
    """
    Triggers background Celery task (or synchronous local fallback) to pre-extract and
    cache RedVox audio packets into 16-bit PCM WAV.
    """
    params = _parse_json_or_query(request)
    has_filter = any(
        params.get(k) not in (None, "", "ALL")
        for k in ("track_ids", "stations", "year", "month", "day", "start", "end", "api", "source")
    )

    if not has_filter and getattr(settings, "CELERY_ENABLED", False):
        try:
            from .tasks import bulk_cache_audio_task

            task = bulk_cache_audio_task.delay()
            if hasattr(task, "id"):
                return JsonResponse({
                    "status": "started",
                    "task_id": task.id,
                    "message": "Background audio extraction task initiated via Celery.",
                })
        except Exception:  # noqa: BLE001
            pass

    audio_catalog.scan_catalog()
    items = _select_items_from_params(params) if has_filter else audio_catalog.all_items()
    cached_count = 0
    for meta in items:
        extract_wav_bytes(meta)
        cached_count += 1

    return JsonResponse({
        "status": "completed",
        "cached_count": cached_count,
        "message": f"Extracted and cached {cached_count} audio files locally.",
    })


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_audio_bulk_download(request):
    """
    Bulk extraction and download of multiple RedVox audio files:
    - ``mode=zip_wav`` (default): ZIP archive of chronologically named WAV files + manifest JSON/CSV
    - ``mode=zip_raw``: ZIP archive of raw .rdvxm/.rdvxz files + manifest
    - ``mode=zip_both``: ZIP archive of both extracted WAVs and raw RedVox packets + manifest
    - ``mode=concat_wav``: Single continuous chronological WAV combining all matching files
    """
    params = _parse_json_or_query(request)
    audio_catalog.ensure_scanned()
    items = _select_items_from_params(params)
    if not items:
        return JsonResponse(
            {"success": False, "error": "No audio files matched the requested filters for bulk download."},
            status=404,
        )

    mode = str(params.get("mode", "zip_wav")).lower().strip()
    norm = str(params.get("norm", "file")).lower().strip()
    gap_mode = str(params.get("gap_mode", "skip")).lower().strip()
    rate = int(float(params["rate"])) if params.get("rate") else None
    include_continuous = _as_bool(params.get("include_continuous"), default=False)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    try:
        if mode == "concat_wav":
            wav_path, info = render_continuous_chronological_wav(
                items, target_rate=rate, gap_mode=gap_mode, norm=norm
            )
            return _stream_wav_file_with_range(
                request,
                wav_path,
                download_name=f"redvox_bulk_continuous_{stamp}.wav",
                attachment=True,
                extra_headers={
                    "X-RedVox-Packet-Count": str(info["packet_count"]),
                    "X-RedVox-Duration-S": str(info["duration_s"]),
                },
            )

        zip_path, info = build_bulk_export_zip_file(
            items,
            mode=mode,
            norm=norm,
            target_rate=rate,
            include_continuous=include_continuous,
            gap_mode=gap_mode,
        )
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    zip_size = zip_path.stat().st_size

    def _stream_and_cleanup(path: Path, chunk_size: int = 131072):
        try:
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
        finally:
            try:
                path.unlink()
            except OSError:
                pass

    resp = StreamingHttpResponse(_stream_and_cleanup(zip_path), content_type="application/zip")
    resp["Content-Disposition"] = f'attachment; filename="redvox_bulk_{mode}_{stamp}.zip"'
    resp["Content-Length"] = str(zip_size)
    resp["X-RedVox-File-Count"] = str(info["file_count"])
    return resp


# ---------------------------------------------------------------------------------------------
# Dual & Multi-Device Array Synchronization, Side-by-Side Data & Holistic Merged Export
# ---------------------------------------------------------------------------------------------


@require_GET
def api_multidevice_overlaps(request):
    """
    Discover all timestamp-aligned overlap windows across 2 or more RedVox devices/stations.
    """
    audio_catalog.ensure_scanned()
    stations = _as_list(request.GET.get("stations")) or None
    year = request.GET.get("year")
    start = request.GET.get("start")
    end = request.GET.get("end")
    min_devices = max(2, int(request.GET.get("min_devices", 2)))
    gap_tol = float(request.GET.get("gap_tolerance", 5.0))

    items = audio_catalog.query(stations=stations, year=year, start=start, end=end)
    windows = find_aligned_windows(
        items,
        stations=stations,
        min_devices=min_devices,
        gap_tolerance_s=gap_tol,
        start=start,
        end=end,
    )
    return JsonResponse({
        "success": True,
        "total_windows": len(windows),
        "station_details": audio_catalog.station_details(items),
        "selectable_years": selectable_years([m.year for m in audio_catalog.all_items()]),
        "windows": windows,
    })


@require_GET
def api_multidevice_aligned(request):
    """
    Return side-by-side aligned multi-device data for 2+ stations on a shared UTC master clock:
    - Aligned waveform envelopes per station
    - Coverage timeline spans + strict common overlap interval
    - Acoustic metrics (RMS dB, peak, dominant frequency)
    - Auxiliary sensor telemetry (barometer, accelerometer, gyroscope, magnetometer, light, GPS)
    - Cross-correlation acoustic time delays (lags in ms)
    - Synchronized per-channel stream URLs for simultaneous multi-stream playback
    """
    audio_catalog.ensure_scanned()
    stations = _as_list(request.GET.get("stations"))
    if not stations:
        # Auto-pick stations from the most recent multi-device overlap window if available
        windows = find_aligned_windows(audio_catalog.all_items(), min_devices=2)
        if windows:
            latest = windows[-1]
            stations = latest["station_ids"]
            start_s = latest["union_start_epoch_s"]
            end_s = latest["union_end_epoch_s"]
        else:
            return JsonResponse({
                "success": False,
                "error": "No overlapping multi-device recordings found yet. Select stations, upload/sync multi-device files, or load the 4-corner room demo array.",
            }, status=404)
    else:
        start_s = parse_time_param(request.GET.get("start"))
        end_s = parse_time_param(request.GET.get("end"))

    matching = audio_catalog.query(stations=stations, start=start_s, end=end_s)
    if not matching:
        return JsonResponse(
            {"success": False, "error": "No packets found for the selected stations/time range."},
            status=404,
        )

    strict_only = _as_bool(request.GET.get("strict_only"), default=False)
    if strict_only or (start_s is None and end_s is None):
        strict = compute_strict_overlap(matching, stations, start=start_s, end=end_s)
        if strict and (strict_only or len(stations) >= 2):
            if strict_only:
                start_s, end_s = strict
            else:
                # Use union span around the strict overlap window so users see both aligned overlap and edge availability
                ov_s, ov_e = strict
                near_pkts = [m for m in matching if m.end_epoch_s > ov_s and m.epoch_s < ov_e]
                start_s = min(m.epoch_s for m in near_pkts) if near_pkts else ov_s
                end_s = max(m.end_epoch_s for m in near_pkts) if near_pkts else ov_e
        else:
            start_s = start_s if start_s is not None else min(m.epoch_s for m in matching)
            end_s = end_s if end_s is not None else max(m.end_epoch_s for m in matching)
    else:
        start_s = start_s if start_s is not None else min(m.epoch_s for m in matching)
        end_s = end_s if end_s is not None else max(m.end_epoch_s for m in matching)

    waveform_points = max(60, min(600, int(request.GET.get("points", 240))))
    rate = int(float(request.GET["rate"])) if request.GET.get("rate") else None

    try:
        payload = extract_side_by_side_telemetry(
            matching,
            stations=stations,
            start_epoch_s=float(start_s),
            end_epoch_s=float(end_s),
            waveform_points=waveform_points,
            target_rate=rate,
        )
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    return JsonResponse({"success": True, **payload})


@require_GET
def api_multidevice_channel_stream(request):
    """
    Time-aligned WAV stream for a single station/device spanning the exact UTC window
    ``[start, end]`` at ``rate`` Hz (with HTTP 206 Range support), enabling sample-accurate
    simultaneous multi-stream playback across N devices with per-channel muting/solo/gain/pan.
    """
    station_id = str(request.GET.get("station_id", "")).strip()
    start_s = parse_time_param(request.GET.get("start"))
    end_s = parse_time_param(request.GET.get("end"))
    if not station_id or start_s is None or end_s is None or end_s <= start_s:
        return JsonResponse(
            {"success": False, "error": "Provide station_id, start, and end (end > start)."},
            status=400,
        )

    audio_catalog.ensure_scanned()
    packets = audio_catalog.query(stations=[station_id], start=start_s, end=end_s)
    rate_raw = request.GET.get("rate")
    rate = choose_common_sample_rate(
        packets,
        requested_rate=float(rate_raw) if rate_raw else None,
        browser_safe=True,
    )
    norm = str(request.GET.get("norm", "channel")).lower()

    try:
        wav_path, info = render_station_channel_wav(
            packets, start_epoch_s=float(start_s), end_epoch_s=float(end_s), target_rate=rate, norm=norm
        )
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    return _stream_wav_file_with_range(
        request,
        wav_path,
        download_name=f"redvox_aligned_st-{station_id}.wav",
        attachment=False,
        extra_headers={
            "X-RedVox-Station": station_id,
            "X-RedVox-Sample-Rate": str(info["sample_rate_hz"]),
            "X-RedVox-Coverage": str(info["coverage_ratio"]),
        },
    )


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_multidevice_export_merged(request):
    """
    Export overlapping timestamps across multiple RedVox devices/channels as a single
    merged holistic audio file (or ZIP bundle with acoustic profile metadata JSON).

    Default ``overlap_only=true`` strictly extracts ONLY timestamps where all active
    (unmuted) devices recorded simultaneously!
    """
    params = _parse_json_or_query(request)
    stations = _as_list(params.get("stations"))
    if not stations:
        return JsonResponse(
            {"success": False, "error": "Provide at least one station in 'stations'."},
            status=400,
        )

    audio_catalog.ensure_scanned()
    overlap_only = _as_bool(params.get("overlap_only"), default=True)
    mix_mode = str(params.get("mix_mode", "mono_mix")).lower().strip()
    norm = str(params.get("norm", "peak")).lower().strip()
    align_delay = _as_bool(params.get("align_delay"), default=False)
    bundle_zip = _as_bool(params.get("bundle_zip"), default=False)
    rate = int(float(params["rate"])) if params.get("rate") else None

    gains = _as_float_dict(params.get("gains"))
    pans = _as_float_dict(params.get("pans"))
    muted = _as_list(params.get("muted"))
    labels = _as_str_dict(params.get("channel_labels"))

    try:
        wav_bytes, meta = merge_overlapping_audio(
            audio_catalog.all_items(),
            stations=stations,
            start=params.get("start"),
            end=params.get("end"),
            overlap_only=overlap_only,
            mix_mode=mix_mode,
            gains=gains,
            pans=pans,
            muted=muted,
            target_rate=rate,
            norm=norm,
            align_delay=align_delay,
            channel_labels=labels,
        )
    except ValueError as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    common_headers = {
        "X-RedVox-Overlap-Start": meta["overlap_start_iso"],
        "X-RedVox-Overlap-End": meta["overlap_end_iso"],
        "X-RedVox-Duration-S": str(meta["duration_s"]),
        "X-RedVox-Stations": ",".join(meta["stations_included"]),
        "X-RedVox-Channels": str(meta["channels"]),
        "X-RedVox-Sample-Rate": str(meta["sample_rate_hz"]),
        "X-RedVox-Mix-Mode": meta["mix_mode"],
    }

    if bundle_zip:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(meta["filename"], wav_bytes)
            zf.writestr("holistic_sound_profile.json", json.dumps(meta, indent=2))
        zbytes = buf.getvalue()
        zname = Path(meta["filename"]).stem + "_bundle.zip"
        resp = HttpResponse(zbytes, content_type="application/zip")
        resp["Content-Disposition"] = f'attachment; filename="{zname}"'
        resp["Content-Length"] = str(len(zbytes))
        for k, v in common_headers.items():
            resp[k] = v
        return resp

    resp = HttpResponse(wav_bytes, content_type="audio/wav")
    resp["Content-Disposition"] = f'attachment; filename="{meta["filename"]}"'
    resp["Content-Length"] = str(len(wav_bytes))
    for k, v in common_headers.items():
        resp[k] = v
    return resp


@csrf_exempt
@require_POST
def api_multidevice_demo_array(request):
    """
    Generate a realistic 4-corner 2026 Room Sensor Array demo recording (4 overlapping
    API 1000 .rdvxm stations with audio + barometer + accelerometer + GPS) inside
    ``MEDIA_ROOT/uploads/demo_array_2026/`` so users can immediately test multi-device
    simultaneous playback, per-channel muting, and holistic merged audio export.
    """
    params = _parse_json_or_query(request)
    year = int(params.get("year", 2026))
    demo_dir = media_root() / "uploads" / f"demo_array_{year}"
    created = generate_demo_room_array(demo_dir, year=year)
    summary = audio_catalog.scan_catalog(force=True)
    windows = find_aligned_windows(audio_catalog.query(year=year), min_devices=2)
    return JsonResponse({
        "success": True,
        "year": year,
        "created_files": [p.name for p in created],
        "station_ids": ["20260001", "20260002", "20260003", "20260004"],
        "overlap_windows": windows,
        "total_files": summary["total_files"],
        "message": f"Loaded 4-corner {year} room sensor array demo ({len(created)} overlapping RedVox stations).",
    })


# ---------------------------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------------------------


def nextgen_player_view(request):
    """Renders the Next-Gen RedVox Continuous Audio & Multi-Device Array Suite."""
    summary = audio_catalog.scan_catalog()
    context = {
        "summary": summary,
        "total_files": summary["total_files"],
        "total_duration": summary["total_duration_formatted"],
        "stations_count": summary["total_stations"],
    }
    return render(request, "viewer/nextgen_player.html", context)


def nextgen_spa_view(request):
    """Serves the compiled Vue 3 + Vite Next-Gen SPA (falling back to Django template view)."""
    spa_index = Path(settings.BASE_DIR) / "viewer" / "static" / "nextgen" / "index.html"
    if spa_index.exists():
        return HttpResponse(spa_index.read_text(encoding="utf-8"), content_type="text/html")
    return nextgen_player_view(request)
