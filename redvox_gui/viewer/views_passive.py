"""
Views and REST API endpoints for the Passive Always-On RedVox Backend Service:
- Live daemon & Celery Beat status and controls (start / stop / poll_now / set_interval)
- Monitored RedVox Station ID management (online status, watermarks, per-station toggles)
- Correlated ProcessedPacket explorer (search by station, year, speaker, sound label, transcript text)
- Full packet detail (holistic sensor readings, diarized transcript, RedVox sound event annotations)
- Correlated artifact streaming & download (.rdvxm/.rdvxz, .wav with HTTP 206 Range, .sensors.json,
  .transcript.json, .transcript.txt) all sharing the identical aligned canonical_stem filename.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from django.conf import settings
from django.db.models import Count, Q, Sum
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.urls import reverse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .audio_engine import audio_catalog, media_root, selectable_years
from .cloud_audio_sync import build_redvox_config, resolve_cloud_credentials
from .models import (
    AudioTranscript,
    IngestRun,
    MonitoredStation,
    ProcessedPacket,
    SensorReadingRecord,
    SoundEventAnnotation,
)
from .passive_ingest import (
    bootstrap_env_stations,
    generate_demo_passive_packet,
    poll_all_active_stations,
    process_redvox_packet_file,
)
from .passive_worker import passive_daemon
from .views_audio import _as_bool, _as_list, _parse_json_or_query, _stream_wav_file_with_range

logger = logging.getLogger(__name__)


def _parse_body_any(request) -> Dict[str, Any]:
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
        elif request.method == "POST":
            for k in request.POST:
                vals = request.POST.getlist(k)
                data[k] = vals if len(vals) > 1 else vals[0]
    return data


def _artifact_urls(pkt: ProcessedPacket) -> Dict[str, str]:
    urls: Dict[str, str] = {}
    mapping = {
        "rdvxm": pkt.rdvxm_relpath,
        "wav": pkt.wav_relpath,
        "sensors_json": pkt.sensors_json_relpath,
        "transcript_json": pkt.transcript_json_relpath,
        "transcript_txt": pkt.transcript_txt_relpath,
    }
    for kind, rel in mapping.items():
        if rel:
            urls[kind] = reverse("api_passive_packet_artifact", args=[pkt.id, kind])
        else:
            urls[kind] = ""
    return urls


def _serialize_station(st: MonitoredStation) -> Dict[str, Any]:
    return {
        "id": st.id,
        "station_id": st.station_id,
        "label": st.label,
        "is_active": st.is_active,
        "cloud_host": st.cloud_host,
        "cloud_port": st.cloud_port,
        "cloud_protocol": st.cloud_protocol,
        "cloud_username": st.cloud_username,
        "has_auth_token": bool(st.cloud_auth_token),
        "api_type": st.api_type,
        "poll_interval_seconds": st.poll_interval_seconds,
        "initial_lookback_seconds": st.initial_lookback_seconds,
        "auto_convert_wav": st.auto_convert_wav,
        "auto_transcribe": st.auto_transcribe,
        "auto_diarize": st.auto_diarize,
        "auto_sound_label": st.auto_sound_label,
        "online_status": st.online_status,
        "recording_state": st.recording_state,
        "device_make": st.device_make,
        "device_model": st.device_model,
        "device_os": st.device_os,
        "last_checked_at": st.last_checked_at.isoformat() if st.last_checked_at else None,
        "last_seen_online_at": st.last_seen_online_at.isoformat() if st.last_seen_online_at else None,
        "last_synced_epoch_s": st.last_synced_epoch_s,
        "total_packets_processed": st.total_packets_processed,
        "last_error": st.last_error,
        "created_at": st.created_at.isoformat(),
        "updated_at": st.updated_at.isoformat(),
    }


def _serialize_run(run: IngestRun) -> Dict[str, Any]:
    return {
        "id": run.id,
        "trigger": run.trigger,
        "status": run.status,
        "started_at": run.started_at.isoformat(),
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        "stations_checked": run.stations_checked,
        "stations_online": run.stations_online,
        "packets_discovered": run.packets_discovered,
        "packets_processed": run.packets_processed,
        "packets_skipped_duplicate": run.packets_skipped_duplicate,
        "packets_failed": run.packets_failed,
        "details": run.details,
        "error_message": run.error_message,
    }


def _serialize_packet_summary(pkt: ProcessedPacket) -> Dict[str, Any]:
    transcript_obj: Optional[AudioTranscript] = getattr(pkt, "transcript", None)
    artifact_urls = _artifact_urls(pkt)
    return {
        "id": pkt.id,
        "canonical_stem": pkt.canonical_stem,
        "sha256_hash": pkt.sha256_hash,
        "source": pkt.source,
        "source_data_key": pkt.source_data_key,
        "original_filename": pkt.original_filename,
        "station_id": pkt.station_id,
        "station_uuid": pkt.station_uuid,
        "device_make": pkt.device_make,
        "device_model": pkt.device_model,
        "device_os": pkt.device_os,
        "api_version": pkt.api_version,
        "packet_start_epoch_us": pkt.packet_start_epoch_us,
        "packet_start_utc": pkt.packet_start_utc.isoformat(),
        "packet_end_utc": pkt.packet_end_utc.isoformat(),
        "duration_s": round(float(pkt.duration_s), 3),
        "year": pkt.year,
        "month": pkt.month,
        "day": pkt.day,
        "location": {
            "latitude": pkt.latitude,
            "longitude": pkt.longitude,
            "altitude_m": pkt.altitude_m,
            "provider": pkt.location_provider,
        },
        "audio": {
            "has_audio": pkt.has_audio,
            "sample_rate_hz": pkt.sample_rate_hz,
            "wav_sample_rate_hz": pkt.wav_sample_rate_hz,
            "num_samples": pkt.num_audio_samples,
            "rms_db": pkt.audio_rms_db,
            "peak": pkt.audio_peak,
            "dominant_freq_hz": pkt.dominant_freq_hz,
            "sensor_description": pkt.audio_sensor_description,
        },
        "sensor_count": pkt.sensor_count,
        "sensor_types": sorted(list((pkt.sensor_summary or {}).keys())),
        "device_orientation": (pkt.hardware_metadata or {}).get("device_orientation_summary") or {},
        "enf": (pkt.hardware_metadata or {}).get("enf_summary") or {},
        "sound_events_summary": pkt.sound_events_summary or {},
        "files": {
            "rdvxm": Path(pkt.rdvxm_relpath).name if pkt.rdvxm_relpath else "",
            "wav": Path(pkt.wav_relpath).name if pkt.wav_relpath else "",
            "sensors_json": Path(pkt.sensors_json_relpath).name if pkt.sensors_json_relpath else "",
            "transcript_json": Path(pkt.transcript_json_relpath).name if pkt.transcript_json_relpath else "",
            "transcript_txt": Path(pkt.transcript_txt_relpath).name if pkt.transcript_txt_relpath else "",
        },
        "artifact_urls": artifact_urls,
        "transcript": {
            "id": transcript_obj.id,
            "engine": transcript_obj.engine,
            "diarization_engine": transcript_obj.diarization_engine,
            "language": transcript_obj.language,
            "full_text": transcript_obj.full_text,
            "word_count": transcript_obj.word_count,
            "confidence": transcript_obj.confidence,
            "speaker_count": transcript_obj.speaker_count,
            "speakers": transcript_obj.speakers_json,
            "top_sound_labels": transcript_obj.sound_labels_json,
        } if transcript_obj else None,
        "processing_status": pkt.processing_status,
        "processed_at": pkt.processed_at.isoformat(),
    }


def _serialize_packet_detail(pkt: ProcessedPacket) -> Dict[str, Any]:
    data = _serialize_packet_summary(pkt)
    data["hardware_metadata"] = pkt.hardware_metadata or {}
    data["sensor_summary"] = pkt.sensor_summary or {}
    data["sensors"] = [
        {
            "id": s.id,
            "sensor_type": s.sensor_type,
            "sensor_description": s.sensor_description,
            "unit": s.unit,
            "sample_rate_hz": s.sample_rate_hz,
            "sample_count": s.sample_count,
            "first_timestamp_us": s.first_timestamp_us,
            "last_timestamp_us": s.last_timestamp_us,
            "stats": s.stats_json,
            "events": s.events_json,
        }
        for s in pkt.sensor_records.all().order_by("sensor_type")
    ]
    data["sound_annotations"] = [
        {
            "id": a.id,
            "source": a.source,
            "model_name": a.model_name,
            "label": a.label,
            "confidence": a.confidence,
            "start_s": a.start_s,
            "end_s": a.end_s,
            "timestamp_utc": a.timestamp_utc.isoformat() if a.timestamp_utc else None,
            "speaker": a.speaker,
            "metadata": a.metadata_json,
        }
        for a in pkt.sound_annotations.all().order_by("start_s", "-confidence")
    ]
    transcript_obj: Optional[AudioTranscript] = getattr(pkt, "transcript", None)
    if transcript_obj is not None:
        data["transcript"]["segments"] = transcript_obj.segments_json
        data["transcript"]["audio_metadata"] = transcript_obj.audio_metadata_json
        data["transcript"]["rdvxm_filename"] = transcript_obj.rdvxm_filename
        data["transcript"]["wav_filename"] = transcript_obj.wav_filename
        data["transcript"]["transcript_filename"] = transcript_obj.transcript_filename
        data["transcript"]["recorded_utc"] = transcript_obj.recorded_utc.isoformat()
        data["transcript"]["location"] = {
            "latitude": transcript_obj.latitude,
            "longitude": transcript_obj.longitude,
            "altitude_m": transcript_obj.altitude_m,
        }

    # Include formatted .transcript.txt preview if on disk
    txt_preview = ""
    if pkt.transcript_txt_relpath:
        txt_path = (media_root() / pkt.transcript_txt_relpath).resolve()
        try:
            txt_path.relative_to(media_root().resolve())
            if txt_path.exists():
                txt_preview = txt_path.read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    data["transcript_txt_preview"] = txt_preview
    return data


# ---------------------------------------------------------------------------------------------
# Page View
# ---------------------------------------------------------------------------------------------


def passive_ingest_view(request):
    """Render the Passive Auto-Ingest, Holistic Sensor DB & Transcription/Diarization Console."""
    import redvox

    db_years = list(
        ProcessedPacket.objects.values_list("year", flat=True).distinct().order_by("-year")
    )
    all_years = selectable_years(db_years)
    return render(
        request,
        "viewer/passive_ingest.html",
        {
            "sdk_version": redvox.VERSION,
            "selectable_years": all_years,
            "celery_enabled": getattr(settings, "CELERY_ENABLED", False),
        },
    )


# ---------------------------------------------------------------------------------------------
# Service Status & Daemon Control APIs
# ---------------------------------------------------------------------------------------------


@require_GET
def api_passive_status(request):
    """Return live passive daemon status, DB totals, available filter dimensions, and recent runs."""
    bootstrap_env_stations()
    stations_qs = MonitoredStation.objects.all()
    packets_qs = ProcessedPacket.objects.all()
    agg = packets_qs.aggregate(total_dur=Sum("duration_s"))
    db_years = list(packets_qs.values_list("year", flat=True).distinct())
    top_labels = list(
        SoundEventAnnotation.objects.values("label")
        .annotate(cnt=Count("id"))
        .order_by("-cnt", "label")[:40]
    )
    recent_runs = [_serialize_run(r) for r in IngestRun.objects.all()[:15]]

    from .profile_settings import compute_data_driven_years, get_or_create_profile, serialize_profile
    prof = get_or_create_profile()
    prof_data = serialize_profile(prof)
    years_info = compute_data_driven_years(station_ids=prof_data.get("station_ids") or None)

    return JsonResponse(
        {
            "daemon": passive_daemon.status(),
            "celery_enabled": bool(getattr(settings, "CELERY_ENABLED", False)),
            "passive_autostart_env": bool(getattr(settings, "PASSIVE_INGEST_ENABLED", False)),
            "auto_transcribe_on_startup": bool(prof_data.get("auto_transcribe_on_startup", True)),
            "profile_connected": bool(prof_data.get("is_connected", False)),
            "saved_station_ids": prof_data.get("station_ids", []),
            "date_format": prof_data.get("date_format", "DD-MM-YYYY-HHmmss"),
            "totals": {
                "monitored_stations": stations_qs.count(),
                "active_stations": stations_qs.filter(is_active=True).count(),
                "online_stations": stations_qs.filter(online_status=MonitoredStation.STATUS_ONLINE).count(),
                "processed_packets": packets_qs.count(),
                "sensor_records": SensorReadingRecord.objects.count(),
                "transcripts": AudioTranscript.objects.count(),
                "sound_annotations": SoundEventAnnotation.objects.count(),
                "total_audio_duration_s": round(float(agg["total_dur"] or 0.0), 2),
            },
            "data_years": years_info["data_years"],
            "available_years": years_info["selectable_years"],
            "available_sound_labels": [row["label"] for row in top_labels],
            "recent_runs": recent_runs,
        }
    )


@csrf_exempt
@require_POST
def api_passive_control(request):
    """Control the passive backend daemon (`start`, `stop`, `set_interval`) or trigger `poll_now`."""
    body = _parse_json_or_query(request)
    action = str(body.get("action") or "").strip().lower()

    if action == "start":
        interval = body.get("interval_seconds")
        started = passive_daemon.start(interval_seconds=int(interval) if interval else None)
        return JsonResponse({"status": "ok", "started": started, "daemon": passive_daemon.status()})

    if action == "stop":
        stopped = passive_daemon.stop()
        return JsonResponse({"status": "ok", "stopped": stopped, "daemon": passive_daemon.status()})

    if action == "set_interval":
        try:
            interval_s = max(10, int(body.get("interval_seconds", 60)))
        except (TypeError, ValueError):
            return JsonResponse({"error": "Invalid interval_seconds"}, status=400)
        passive_daemon.set_interval(interval_s)
        return JsonResponse({"status": "ok", "daemon": passive_daemon.status()})

    if action == "poll_now":
        force = _as_bool(body.get("force"), default=False)
        station_ids = _as_list(body.get("station_ids")) or None
        watch_inbox = _as_bool(body.get("watch_local_inbox"), default=True)
        session_creds = resolve_cloud_credentials(request, body)
        run = poll_all_active_stations(
            trigger="manual_api",
            force=force,
            station_ids=station_ids,
            watch_local_inbox=watch_inbox,
            session_creds=session_creds,
        )
        return JsonResponse(
            {
                "status": "ok",
                "run": _serialize_run(run),
                "daemon": passive_daemon.status(),
            }
        )

    return JsonResponse(
        {"error": "Unsupported action. Use 'start', 'stop', 'set_interval', or 'poll_now'."},
        status=400,
    )


# ---------------------------------------------------------------------------------------------
# Monitored RedVox Station CRUD APIs
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_passive_stations(request):
    """List or register/update a MonitoredStation for passive automatic RedVox polling."""
    if request.method == "GET":
        bootstrap_env_stations()
        stations = [_serialize_station(s) for s in MonitoredStation.objects.all()]
        return JsonResponse({"count": len(stations), "stations": stations})

    body = _parse_body_any(request)
    station_id = str(body.get("station_id") or "").strip()
    if not station_id:
        return JsonResponse({"error": "station_id is required."}, status=400)

    # Resolve optional credentials / exchange username+password for auth_token if supplied
    auth_token = str(body.get("cloud_auth_token") or body.get("auth_token") or "").strip()
    username = str(body.get("cloud_username") or body.get("username") or "").strip()
    password = str(body.get("cloud_password") or body.get("password") or "").strip()
    host = str(body.get("cloud_host") or body.get("host") or "redvox.io").strip()
    port = int(body.get("cloud_port") or body.get("port") or 8080)
    protocol = str(body.get("cloud_protocol") or body.get("protocol") or "https").strip()

    if not auth_token and username and password:
        try:
            cfg = build_redvox_config(
                {
                    "host": host,
                    "port": port,
                    "protocol": protocol,
                    "username": username,
                    "password": password,
                    "auth_token": "",
                },
                request=request,
            )
            auth_token = getattr(cfg, "auth_token", "") or ""
        except Exception as e:  # noqa: BLE001
            return JsonResponse({"error": f"RedVox Cloud authentication failed: {e}"}, status=401)
    elif not auth_token and request.session.get("rv_auth_token"):
        auth_token = str(request.session.get("rv_auth_token"))

    defaults: Dict[str, Any] = {
        "label": str(body.get("label") or f"Station {station_id}").strip(),
        "is_active": _as_bool(body.get("is_active"), default=True),
        "cloud_host": host,
        "cloud_port": port,
        "cloud_protocol": protocol,
        "cloud_username": username,
        "api_type": str(body.get("api_type") or "API_900_1000").strip().upper(),
        "poll_interval_seconds": max(10, int(body.get("poll_interval_seconds") or 60)),
        "initial_lookback_seconds": max(60, int(body.get("initial_lookback_seconds") or 3600)),
        "auto_convert_wav": _as_bool(body.get("auto_convert_wav"), default=True),
        "auto_transcribe": _as_bool(body.get("auto_transcribe"), default=True),
        "auto_diarize": _as_bool(body.get("auto_diarize"), default=True),
        "auto_sound_label": _as_bool(body.get("auto_sound_label"), default=True),
    }
    if auth_token:
        defaults["cloud_auth_token"] = auth_token

    st, created = MonitoredStation.objects.update_or_create(
        station_id=station_id,
        defaults=defaults,
    )
    if passive_daemon.is_running:
        passive_daemon.trigger_wake()
    return JsonResponse(
        {"status": "created" if created else "updated", "station": _serialize_station(st)},
        status=201 if created else 200,
    )


@csrf_exempt
@require_http_methods(["GET", "PATCH", "PUT", "DELETE"])
def api_passive_station_detail(request, station_id: str):
    """Retrieve, update, toggle, reset watermark, or remove a monitored station."""
    st = get_object_or_404(MonitoredStation, station_id=station_id)

    if request.method == "GET":
        return JsonResponse({"station": _serialize_station(st)})

    if request.method == "DELETE":
        st.delete()
        return JsonResponse({"status": "deleted", "station_id": station_id})

    body = _parse_body_any(request)
    if "label" in body:
        st.label = str(body["label"]).strip()
    if "is_active" in body:
        st.is_active = _as_bool(body["is_active"], default=st.is_active)
    if "cloud_host" in body:
        st.cloud_host = str(body["cloud_host"]).strip()
    if "cloud_port" in body:
        st.cloud_port = int(body["cloud_port"])
    if "cloud_protocol" in body:
        st.cloud_protocol = str(body["cloud_protocol"]).strip()
    if "cloud_username" in body:
        st.cloud_username = str(body["cloud_username"]).strip()
    if "cloud_auth_token" in body and body["cloud_auth_token"]:
        st.cloud_auth_token = str(body["cloud_auth_token"]).strip()
    if "api_type" in body:
        st.api_type = str(body["api_type"]).strip().upper()
    if "poll_interval_seconds" in body:
        st.poll_interval_seconds = max(10, int(body["poll_interval_seconds"]))
    if "initial_lookback_seconds" in body:
        st.initial_lookback_seconds = max(60, int(body["initial_lookback_seconds"]))
    for flag in ("auto_convert_wav", "auto_transcribe", "auto_diarize", "auto_sound_label"):
        if flag in body:
            setattr(st, flag, _as_bool(body[flag], default=getattr(st, flag)))
    if _as_bool(body.get("reset_watermark"), default=False):
        st.last_synced_epoch_s = None
    st.save()
    return JsonResponse({"status": "updated", "station": _serialize_station(st)})


# ---------------------------------------------------------------------------------------------
# Direct Local / Demo Passive Pipeline Ingestion
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_POST
def api_passive_ingest_local(request):
    """
    Process uploaded `.rdvxm`/`.rdvxz` packet(s) OR generate a realistic 2-speaker 2026
    demo `.rdvxm` packet (`demo=true`) through the exact same passive holistic sensor +
    WAV retention + transcription + speaker diarization + RedVox sound labeling pipeline.
    """
    body = _parse_json_or_query(request)
    if _as_bool(body.get("demo"), default=False):
        station_id = str(body.get("station_id") or "20269901").strip()
        year = int(body.get("year") or 2026)
        offset_s = float(body.get("offset_seconds") or 0.0)
        st, _ = MonitoredStation.objects.get_or_create(
            station_id=station_id,
            defaults={
                "label": f"Demo Multi-Sensor Station {station_id}",
                "is_active": True,
                "online_status": MonitoredStation.STATUS_ONLINE,
                "recording_state": "recording",
                "device_make": "Google",
                "device_model": "Pixel 9 Pro",
            },
        )
        run = IngestRun.objects.create(trigger="demo", status="running", stations_checked=1, stations_online=1)
        with tempfile.TemporaryDirectory(prefix="rv_passive_demo_") as tmpd:
            demo_file = generate_demo_passive_packet(
                Path(tmpd),
                station_id=station_id,
                year=year,
                offset_seconds=offset_s,
            )
            pkt, was_skipped = process_redvox_packet_file(
                demo_file,
                monitored_station=st,
                ingest_run=run,
                source="demo",
                source_data_key=f"demo/{demo_file.name}",
            )
        run.packets_discovered = 1
        run.packets_processed = 0 if was_skipped else 1
        run.packets_skipped_duplicate = 1 if was_skipped else 0
        run.status = "completed"
        run.save()
        try:
            audio_catalog.scan_catalog(force=True)
        except Exception:  # noqa: BLE001
            pass
        return JsonResponse(
            {
                "status": "skipped_duplicate" if was_skipped else "processed",
                "was_skipped_duplicate": was_skipped,
                "packet": _serialize_packet_detail(pkt),
                "run": _serialize_run(run),
            },
            status=200 if was_skipped else 201,
        )

    files = request.FILES.getlist("files") or ([request.FILES["file"]] if "file" in request.FILES else [])
    if not files:
        return JsonResponse({"error": "No .rdvxm / .rdvxz files uploaded (or pass demo=true)."}, status=400)

    run = IngestRun.objects.create(trigger="manual_upload", status="running")
    processed_packets: List[Dict[str, Any]] = []
    skipped_packets: List[Dict[str, Any]] = []
    errors: List[str] = []

    with tempfile.TemporaryDirectory(prefix="rv_passive_up_") as tmpd:
        tmp_dir = Path(tmpd)
        for uf in files:
            safe_name = Path(uf.name).name
            if not safe_name.lower().endswith((".rdvxm", ".rdvxz")):
                errors.append(f"Unsupported extension: {safe_name}")
                continue
            dest = tmp_dir / safe_name
            with open(dest, "wb") as out:
                for chunk in uf.chunks():
                    out.write(chunk)
            try:
                pkt, was_skipped = process_redvox_packet_file(
                    dest,
                    ingest_run=run,
                    source="manual_upload",
                    source_data_key=f"upload/{safe_name}",
                )
                if was_skipped:
                    skipped_packets.append(_serialize_packet_summary(pkt))
                else:
                    processed_packets.append(_serialize_packet_summary(pkt))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{safe_name}: {e}")

    run.packets_discovered = len(files)
    run.packets_processed = len(processed_packets)
    run.packets_skipped_duplicate = len(skipped_packets)
    run.packets_failed = len(errors)
    run.error_message = "; ".join(errors)
    run.status = "completed_with_errors" if errors else "completed"
    run.save()

    if processed_packets:
        try:
            audio_catalog.scan_catalog(force=True)
        except Exception:  # noqa: BLE001
            pass

    return JsonResponse(
        {
            "status": run.status,
            "processed": processed_packets,
            "skipped_duplicates": skipped_packets,
            "errors": errors,
            "run": _serialize_run(run),
        }
    )


# ---------------------------------------------------------------------------------------------
# Correlated Packet, Transcript & Sound Annotation Query APIs
# ---------------------------------------------------------------------------------------------


@require_GET
def api_passive_packets(request):
    """Query correlated processed packets with filters by station, year, sound label, speaker, and full-text."""
    qs = ProcessedPacket.objects.select_related("transcript", "monitored_station").all()

    station_id = (request.GET.get("station_id") or "").strip()
    if station_id:
        qs = qs.filter(station_id=station_id)

    device_name = (request.GET.get("device_name") or "").strip()
    if device_name:
        from .device_calendar_engine import get_unified_device_registry
        dq = device_name.lower()
        matched_sids = []
        for dev in get_unified_device_registry(ensure_all=False):
            hay = f"{dev['display_name']} {dev['friendly_name']} {dev['manufacturer']} {dev['model']} {dev['station_id']}".lower()
            if dq in hay:
                matched_sids.extend(dev["station_ids"] or [dev["station_id"]])
        qs = qs.filter(
            Q(device_make__icontains=device_name)
            | Q(device_model__icontains=device_name)
            | Q(station_id__in=matched_sids)
        )

    year_raw = (request.GET.get("year") or "").strip()
    if year_raw and year_raw.lower() != "all":
        try:
            qs = qs.filter(year=int(year_raw))
        except ValueError:
            pass

    sound_label = (request.GET.get("sound_label") or "").strip()
    if sound_label:
        qs = qs.filter(sound_annotations__label__icontains=sound_label).distinct()

    speaker = (request.GET.get("speaker") or "").strip()
    if speaker:
        qs = qs.filter(transcript__speakers_json__icontains=speaker).distinct()

    q = (request.GET.get("q") or "").strip()
    if q:
        qs = qs.filter(
            Q(canonical_stem__icontains=q)
            | Q(station_id__icontains=q)
            | Q(device_make__icontains=q)
            | Q(device_model__icontains=q)
            | Q(transcript__full_text__icontains=q)
            | Q(sound_annotations__label__icontains=q)
        ).distinct()

    total = qs.count()
    try:
        offset = max(0, int(request.GET.get("offset", 0)))
        limit = min(500, max(1, int(request.GET.get("limit", 50))))
    except ValueError:
        offset, limit = 0, 50

    from .device_calendar_engine import build_station_color_map, get_unified_device_registry
    cmap = build_station_color_map()
    items = [_serialize_packet_summary(p) for p in qs[offset : offset + limit]]
    for it in items:
        info = cmap.get(it["station_id"])
        it["device_color"] = info["color_hex"] if info else "#64748b"
        it["device_display_name"] = info["display_name"] if info else f"Station {it['station_id']}"
    all_stations = list(ProcessedPacket.objects.values_list("station_id", flat=True).distinct().order_by("station_id"))
    all_years = selectable_years(list(ProcessedPacket.objects.values_list("year", flat=True).distinct()))
    top_labels = list(
        SoundEventAnnotation.objects.values("label")
        .annotate(cnt=Count("id"))
        .order_by("-cnt", "label")[:40]
    )

    return JsonResponse(
        {
            "total": total,
            "count": len(items),
            "offset": offset,
            "limit": limit,
            "packets": items,
            "stations": all_stations,
            "device_registry": get_unified_device_registry(ensure_all=False),
            "years": all_years,
            "sound_labels": [row["label"] for row in top_labels],
        }
    )


@require_GET
def api_passive_packet_detail(request, packet_id: int):
    """Return full correlated packet detail: sensors, transcript with speaker diarization, sound labels & artifacts."""
    pkt = get_object_or_404(
        ProcessedPacket.objects.select_related("transcript", "monitored_station"),
        pk=packet_id,
    )
    return JsonResponse({"packet": _serialize_packet_detail(pkt)})


@require_GET
def api_passive_packet_artifact(request, packet_id: int, kind: str):
    """
    Stream or download any correlated artifact sharing the exact canonical_stem filename:
    `rdvxm`, `wav` (with HTTP 206 Range seeking), `sensors_json`, `transcript_json`, or `transcript_txt`.
    """
    pkt = get_object_or_404(ProcessedPacket, pk=packet_id)
    rel_map = {
        "rdvxm": (pkt.rdvxm_relpath, "application/octet-stream", True),
        "wav": (pkt.wav_relpath, "audio/wav", False),
        "sensors_json": (pkt.sensors_json_relpath, "application/json; charset=utf-8", False),
        "transcript_json": (pkt.transcript_json_relpath, "application/json; charset=utf-8", False),
        "transcript_txt": (pkt.transcript_txt_relpath, "text/plain; charset=utf-8", False),
    }
    if kind not in rel_map:
        return JsonResponse({"error": f"Unknown artifact kind '{kind}'."}, status=400)

    rel_path, content_type, default_attachment = rel_map[kind]
    full_path: Optional[Path] = None
    if rel_path:
        m_root = media_root().resolve()
        candidate = (m_root / rel_path).resolve()
        try:
            candidate.relative_to(m_root)
            full_path = candidate
        except ValueError:
            raise Http404("Invalid artifact path.")
    elif kind == "rdvxm" and getattr(pkt, "external_source_path", ""):
        from .models import ExternalLibrarySource

        ext_cand = Path(pkt.external_source_path).resolve()
        allowed_roots = [
            Path(rp).resolve()
            for rp in ExternalLibrarySource.objects.filter(enabled=True).values_list("root_path", flat=True)
            if rp
        ]
        if any(ext_cand == r or r in ext_cand.parents for r in allowed_roots):
            full_path = ext_cand
        else:
            raise Http404("External in-place artifact is outside registered library sources.")
    else:
        raise Http404(f"Artifact '{kind}' not available for packet {pkt.canonical_stem}.")
    if not full_path.exists():
        raise Http404(f"Artifact file missing on disk: {full_path.name}")

    download = _as_bool(request.GET.get("download"), default=default_attachment)
    extra_headers = {
        "X-RedVox-Canonical-Stem": pkt.canonical_stem,
        "X-RedVox-Station-Id": pkt.station_id,
    }

    if kind == "wav":
        return _stream_wav_file_with_range(
            request,
            full_path,
            download_name=full_path.name,
            attachment=download,
            extra_headers=extra_headers,
        )

    resp = FileResponse(open(full_path, "rb"), content_type=content_type)
    disp = "attachment" if download else "inline"
    resp["Content-Disposition"] = f'{disp}; filename="{full_path.name}"'
    for hk, hv in extra_headers.items():
        resp[hk] = hv
    return resp


@require_GET
def api_passive_runs(request):
    """List recent passive ingestion poll runs for auditing."""
    try:
        limit = min(200, max(1, int(request.GET.get("limit", 30))))
    except ValueError:
        limit = 30
    runs = [_serialize_run(r) for r in IngestRun.objects.all()[:limit]]
    return JsonResponse({"count": len(runs), "runs": runs})
