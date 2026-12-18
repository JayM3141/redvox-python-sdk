"""
Passive Backend Ingestion Service for RedVox Stations.

Automatically monitors configured RedVox Station IDs via the RedVox Cloud API,
detects when each station is online with new data, pulls ONLY unseen/new packets
via incremental watermarks + SHA-256 / (station_id, timestamp) deduplication,
retains correlated raw ``.rdvxm``/``.rdvxz`` and converted ``.wav`` files with
aligned canonical filenames, runs the holistic sensor extraction suite, executes
transcription + speaker diarization + RedVox sound event labeling, and persists
every correlated record in the Django database (PostgreSQL / SQLite).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone as dt_tz
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from django.db import IntegrityError, transaction
from django.utils import timezone as dj_tz

from .audio_engine import audio_catalog, media_root
from .cloud_audio_sync import _download_signed_url
from .holistic_processor import (
    compute_sha256,
    convert_samples_to_wav_bytes,
    extract_holistic_packet_data,
    extract_redvox_sound_annotations,
)
from .models import (
    AudioTranscript,
    IngestRun,
    MonitoredStation,
    ProcessedPacket,
    SensorReadingRecord,
    SoundEventAnnotation,
)
from .transcription_engine import transcribe_and_diarize

logger = logging.getLogger(__name__)


def passive_ingest_root() -> Path:
    d = media_root() / "passive_ingest"
    d.mkdir(parents=True, exist_ok=True)
    return d


def passive_inbox_root() -> Path:
    d = media_root() / "inbox"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bootstrap_env_stations() -> List[MonitoredStation]:
    """
    Auto-register RedVox Station IDs configured via ``REDVOX_MONITORED_STATIONS`` AND
    from the persistent ``UserAppProfile`` so saved stations & credentials resume
    passive auto-transcription automatically across sessions and restarts.
    """
    try:
        from .profile_settings import sync_profile_stations_to_passive_monitor
        sync_profile_stations_to_passive_monitor()
    except Exception:  # noqa: BLE001
        pass

    raw = os.getenv("REDVOX_MONITORED_STATIONS", "").strip()
    if not raw:
        return list(MonitoredStation.objects.all())
    host = os.getenv("REDVOX_CLOUD_HOST") or os.getenv("REDVOX_HOST") or "redvox.io"
    port = int(os.getenv("REDVOX_CLOUD_PORT") or os.getenv("REDVOX_PORT") or 8080)
    protocol = os.getenv("REDVOX_CLOUD_PROTOCOL") or os.getenv("REDVOX_PROTOCOL") or "https"
    token = os.getenv("REDVOX_AUTH_TOKEN", "").strip()
    username = os.getenv("REDVOX_USERNAME", "").strip()
    poll_s = int(os.getenv("REDVOX_PASSIVE_POLL_SECONDS", "60"))

    created_or_existing: List[MonitoredStation] = []
    for sid in (s.strip() for s in raw.replace(" ", ",").split(",") if s.strip()):
        obj, _ = MonitoredStation.objects.get_or_create(
            station_id=sid,
            defaults={
                "label": f"Auto-Monitored Station {sid}",
                "is_active": True,
                "cloud_host": host,
                "cloud_port": port,
                "cloud_protocol": protocol,
                "cloud_username": username,
                "cloud_auth_token": token,
                "poll_interval_seconds": poll_s,
            },
        )
        created_or_existing.append(obj)
    return created_or_existing


def _resolve_station_cloud_config(station: MonitoredStation, session_creds: Optional[Dict[str, Any]] = None):
    """Build a RedVoxConfig for a monitored station using station DB fields -> UserAppProfile -> session -> env."""
    from redvox.cloud.client import cloud_client
    from redvox.cloud.config import RedVoxConfig
    from .profile_settings import decode_secret, get_or_create_profile

    session_creds = session_creds or {}
    prof = get_or_create_profile()
    prof_connected = bool(prof and prof.is_connected)

    host = (
        station.cloud_host
        or session_creds.get("host")
        or (prof.cloud_host if prof else None)
        or os.getenv("REDVOX_CLOUD_HOST")
        or os.getenv("REDVOX_HOST")
        or "redvox.io"
    )
    port = int(
        station.cloud_port
        or session_creds.get("port")
        or (prof.cloud_port if prof else None)
        or os.getenv("REDVOX_CLOUD_PORT")
        or os.getenv("REDVOX_PORT")
        or 8080
    )
    protocol = (
        station.cloud_protocol
        or session_creds.get("protocol")
        or (prof.cloud_protocol if prof else None)
        or os.getenv("REDVOX_CLOUD_PROTOCOL")
        or os.getenv("REDVOX_PROTOCOL")
        or "https"
    )
    auth_token = (
        station.cloud_auth_token
        or session_creds.get("auth_token")
        or (prof.cloud_auth_token if prof_connected else None)
        or os.getenv("REDVOX_AUTH_TOKEN")
        or ""
    ).strip()

    if not auth_token:
        username = (
            station.cloud_username
            or session_creds.get("username")
            or (prof.cloud_username if prof_connected else None)
            or os.getenv("REDVOX_USERNAME")
            or ""
        ).strip()
        password = (
            session_creds.get("password")
            or (decode_secret(prof.cloud_password_stored) if (prof_connected and prof.cloud_password_stored) else "")
            or os.getenv("REDVOX_PASSWORD")
            or ""
        ).strip()
        if username and password:
            cfg = RedVoxConfig(username=username, password=password, protocol=protocol, host=host, port=port)
            with cloud_client(cfg, timeout=15.0) as client:
                auth_token = client.auth_token
            if auth_token:
                station.cloud_auth_token = auth_token
                station.save(update_fields=["cloud_auth_token", "updated_at"])

    if not auth_token:
        return None

    return RedVoxConfig.from_auth_token(auth_token=auth_token, protocol=protocol, host=host, port=port)


# ---------------------------------------------------------------------------------------------
# Core Holistic Single-Packet Processing Pipeline (Idempotent & Correlated)
# ---------------------------------------------------------------------------------------------


def process_redvox_packet_file(
    source_path: Path,
    monitored_station: Optional[MonitoredStation] = None,
    ingest_run: Optional[IngestRun] = None,
    source: str = "cloud_api",
    source_data_key: str = "",
    auto_convert_wav: bool = True,
    auto_transcribe: bool = True,
    auto_diarize: bool = True,
    auto_sound_label: bool = True,
    asr_engine_preference: Optional[str] = None,
    custom_target_dir: Optional[Path] = None,
    keep_source_in_place: bool = False,
) -> Tuple[ProcessedPacket, bool]:
    """
    Run the complete passive processing pipeline on a single ``.rdvxm`` or ``.rdvxz`` file:
    1. Deduplicate by SHA-256 and ``(station_id, packet_start_epoch_us)`` so already-processed
       packets are NEVER reprocessed.
    2. Extract holistic metadata & all 20+ RedVox sensor channels + ``SensorEventClassifier``.
    3. Retain original ``.rdvxm``/``.rdvxz`` AND converted ``.wav`` with identical aligned
       ``canonical_stem`` filenames.
    4. Extract RedVox sound event annotations (native ML EventStreams + EventStreams +
       YAMNet + acoustic DSP + sensor events).
    5. Transcribe audio with speaker diarization & correlated RedVox sound labels, writing
       both ``.transcript.json`` and ``.transcript.txt`` alongside ``.sensors.json``.
    6. Persist all relational records atomically in the database.

    Returns ``(ProcessedPacket, was_skipped_duplicate)``.
    """
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"RedVox packet not found: {source_path}")

    file_hash = compute_sha256(source_path)
    existing = ProcessedPacket.objects.filter(sha256_hash=file_hash).first()
    if existing is not None:
        return existing, True

    extracted = extract_holistic_packet_data(source_path)
    station_id = extracted["station_id"]
    start_us = int(extracted["packet_start_epoch_us"])

    existing_st = ProcessedPacket.objects.filter(
        station_id=station_id, packet_start_epoch_us=start_us
    ).first()
    if existing_st is not None:
        return existing_st, True

    canonical_stem = extracted["canonical_stem"]
    # Guard against rare stem collision on distinct files
    if ProcessedPacket.objects.filter(canonical_stem=canonical_stem).exists():
        canonical_stem = f"{canonical_stem}_{file_hash[:8]}"

    start_s = start_us / 1e6
    start_dt = datetime.fromtimestamp(start_s, tz=dt_tz.utc)
    duration_s = float(extracted["duration_s"])
    end_dt = start_dt + timedelta(seconds=max(0.0, duration_s))

    # Build aligned output directory: MEDIA_ROOT/passive_ingest/<station_id>/<YYYY>/<MM>/<DD>/
    # (or caller-supplied per-device chronological hierarchy such as <device_folder>/<YYYY>/<MM>/<DD>/<HH>/)
    m_root = media_root().resolve()
    if custom_target_dir is not None:
        target_dir = Path(custom_target_dir).resolve()
        target_dir.relative_to(m_root)
    else:
        target_dir = (
            passive_ingest_root()
            / station_id
            / f"{start_dt.year:04d}"
            / f"{start_dt.month:02d}"
            / f"{start_dt.day:02d}"
        )
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Retain original .rdvxm / .rdvxz with aligned canonical filename (or reference in-place)
    ext = source_path.suffix.lower()
    external_src_str = ""
    if keep_source_in_place:
        rdvxm_dest = source_path.resolve()
        rdvxm_rel = ""
        external_src_str = str(rdvxm_dest)
    else:
        src_resolved = source_path.resolve()
        if custom_target_dir is not None and src_resolved.parent == target_dir:
            # Already moved/placed directly inside the chronological target folder — avoid second copy
            rdvxm_dest = src_resolved
        else:
            rdvxm_dest = target_dir / f"{canonical_stem}{ext}"
            if src_resolved != rdvxm_dest.resolve():
                shutil.copy2(str(source_path), str(rdvxm_dest))
        rdvxm_rel = rdvxm_dest.resolve().relative_to(m_root).as_posix()

    # 2. Convert audio to 16-bit PCM WAV with identical aligned canonical filename
    wav_rel = ""
    wav_dest: Optional[Path] = None
    wav_rate = 0
    if auto_convert_wav and extracted["has_audio"] and extracted["audio_samples"].size > 0:
        wav_bytes, wav_rate = convert_samples_to_wav_bytes(
            extracted["audio_samples"], extracted["sample_rate_hz"]
        )
        wav_dest = target_dir / f"{canonical_stem}.wav"
        wav_dest.write_bytes(wav_bytes)
        wav_rel = wav_dest.resolve().relative_to(m_root).as_posix()

    # 3. Extract RedVox Sound Event Annotations (Native ML + EventStream + YAMNet + DSP + Sensor)
    sound_bundle = {"redvox_native_ml": None, "total_annotations": 0, "top_labels": [], "annotations": []}
    if auto_sound_label:
        sound_bundle = extract_redvox_sound_annotations(
            packet_obj=extracted["packet_obj"],
            api_version=extracted["api_version"],
            audio_samples=extracted["audio_samples"],
            sample_rate_hz=extracted["sample_rate_hz"],
            packet_start_epoch_us=start_us,
            duration_s=duration_s,
            sensor_events=extracted["sensor_events"],
        )

    # 4. Write correlated holistic sensor JSON (<canonical_stem>.sensors.json)
    sensors_dest = target_dir / f"{canonical_stem}.sensors.json"
    sensor_summary_map = {
        rec["sensor_type"]: {
            "sample_rate_hz": rec["sample_rate_hz"],
            "sample_count": rec["sample_count"],
            "unit": rec["unit"],
            "events": rec["events"],
        }
        for rec in extracted["sensor_records"]
    }
    extracted["hardware_metadata"]["device_orientation_summary"] = (extracted.get("device_orientation") or {}).get("summary") or {}
    extracted["hardware_metadata"]["enf_summary"] = (extracted.get("enf") or {}).get("summary") or {}
    sensors_payload = {
        "canonical_stem": canonical_stem,
        "sha256_hash": file_hash,
        "station_id": station_id,
        "station_uuid": extracted["station_uuid"],
        "device_make": extracted["device_make"],
        "device_model": extracted["device_model"],
        "api_version": extracted["api_version"],
        "packet_start_utc": start_dt.isoformat(),
        "packet_end_utc": end_dt.isoformat(),
        "duration_s": round(duration_s, 3),
        "location": {
            "latitude": extracted["latitude"],
            "longitude": extracted["longitude"],
            "altitude_m": extracted["altitude_m"],
            "provider": extracted["location_provider"],
        },
        "correlated_files": {
            "rdvxm": rdvxm_dest.name,
            "wav": wav_dest.name if wav_dest else "",
            "sensors_json": sensors_dest.name,
            "transcript_json": f"{canonical_stem}.transcript.json" if (auto_transcribe and wav_dest) else "",
            "transcript_txt": f"{canonical_stem}.transcript.txt" if (auto_transcribe and wav_dest) else "",
        },
        "hardware_metadata": extracted["hardware_metadata"],
        "sensors": extracted["sensor_records"],
        "sound_events": sound_bundle,
        "device_orientation_summary": (extracted.get("device_orientation") or {}).get("summary") or {},
        "enf_summary": (extracted.get("enf") or {}).get("summary") or {},
    }
    sensors_dest.write_text(json.dumps(sensors_payload, indent=2), encoding="utf-8")
    sensors_rel = sensors_dest.resolve().relative_to(m_root).as_posix()

    # 5. Transcribe + Speaker Diarization + Sound Labeling -> .transcript.json & .transcript.txt
    transcript_data: Optional[Dict[str, Any]] = None
    transcript_json_rel = ""
    transcript_txt_rel = ""
    device_label = " ".join(
        p for p in (extracted["device_make"], extracted["device_model"]) if p and p.lower() != "n/a"
    ) or "RedVox Device"
    audio_metrics = extracted["audio_metrics"]

    if auto_transcribe and wav_dest is not None and wav_dest.exists():
        t_json_dest = target_dir / f"{canonical_stem}.transcript.json"
        t_txt_dest = target_dir / f"{canonical_stem}.transcript.txt"
        pkt_meta_for_transcript = {
            "canonical_stem": canonical_stem,
            "sha256_hash": file_hash,
            "station_id": station_id,
            "station_uuid": extracted["station_uuid"],
            "device_label": device_label,
            "device_make": extracted["device_make"],
            "device_model": extracted["device_model"],
            "api_version": extracted["api_version"],
            "rdvxm_filename": rdvxm_dest.name,
            "wav_filename": wav_dest.name,
            "sensors_filename": sensors_dest.name,
            "transcript_json_filename": t_json_dest.name,
            "transcript_txt_filename": t_txt_dest.name,
            "packet_start_epoch_us": start_us,
            "duration_s": duration_s,
            "latitude": extracted["latitude"],
            "longitude": extracted["longitude"],
            "altitude_m": extracted["altitude_m"],
            "location_provider": extracted["location_provider"],
            "sample_rate_hz": extracted["sample_rate_hz"],
            "num_audio_samples": int(extracted["audio_samples"].size),
            "audio_rms_db": audio_metrics["rms_db"],
            "audio_peak": audio_metrics["peak"],
            "dominant_freq_hz": audio_metrics["dominant_freq_hz"],
            "audio_sensor_description": extracted["audio_sensor_description"],
        }
        transcript_data = transcribe_and_diarize(
            wav_path=wav_dest,
            packet_metadata=pkt_meta_for_transcript,
            sound_annotations=sound_bundle["annotations"],
            enable_diarization=auto_diarize,
            asr_engine_preference=asr_engine_preference,
        )
        txt_body = transcript_data.pop("formatted_txt", "")
        t_json_dest.write_text(json.dumps(transcript_data, indent=2), encoding="utf-8")
        t_txt_dest.write_text(txt_body, encoding="utf-8")
        transcript_json_rel = t_json_dest.resolve().relative_to(m_root).as_posix()
        transcript_txt_rel = t_txt_dest.resolve().relative_to(m_root).as_posix()

    # 6. Persist all correlated rows atomically in Django ORM database
    try:
        with transaction.atomic():
            packet_row = ProcessedPacket.objects.create(
                monitored_station=monitored_station,
                ingest_run=ingest_run,
                canonical_stem=canonical_stem,
                sha256_hash=file_hash,
                source=source,
                source_data_key=source_data_key,
                original_filename=source_path.name,
                station_id=station_id,
                station_uuid=extracted["station_uuid"],
                device_make=extracted["device_make"],
                device_model=extracted["device_model"],
                device_os=extracted["device_os"],
                app_version=extracted["app_version"],
                api_version=extracted["api_version"],
                packet_start_epoch_us=start_us,
                packet_start_utc=start_dt,
                packet_end_utc=end_dt,
                duration_s=duration_s,
                year=start_dt.year,
                month=start_dt.month,
                day=start_dt.day,
                latitude=extracted["latitude"],
                longitude=extracted["longitude"],
                altitude_m=extracted["altitude_m"],
                location_provider=extracted["location_provider"],
                has_audio=extracted["has_audio"],
                sample_rate_hz=extracted["sample_rate_hz"],
                wav_sample_rate_hz=wav_rate,
                num_audio_samples=int(extracted["audio_samples"].size),
                audio_rms_db=audio_metrics["rms_db"],
                audio_peak=audio_metrics["peak"],
                dominant_freq_hz=audio_metrics["dominant_freq_hz"],
                audio_sensor_description=extracted["audio_sensor_description"],
                rdvxm_relpath=rdvxm_rel,
                external_source_path=external_src_str,
                wav_relpath=wav_rel,
                sensors_json_relpath=sensors_rel,
                transcript_json_relpath=transcript_json_rel,
                transcript_txt_relpath=transcript_txt_rel,
                sensor_count=len(extracted["sensor_records"]),
                hardware_metadata=extracted["hardware_metadata"],
                sensor_summary=sensor_summary_map,
                sound_events_summary={
                    "redvox_native_ml": sound_bundle["redvox_native_ml"],
                    "total_annotations": sound_bundle["total_annotations"],
                    "top_labels": sound_bundle["top_labels"],
                },
                processing_status="completed",
            )

            # Persist holistic SensorReadingRecord rows
            SensorReadingRecord.objects.bulk_create([
                SensorReadingRecord(
                    packet=packet_row,
                    sensor_type=rec["sensor_type"],
                    sensor_description=rec["sensor_description"],
                    unit=rec["unit"],
                    sample_rate_hz=rec["sample_rate_hz"],
                    sample_count=rec["sample_count"],
                    first_timestamp_us=rec["first_timestamp_us"],
                    last_timestamp_us=rec["last_timestamp_us"],
                    stats_json=rec["stats"],
                    events_json=rec["events"],
                )
                for rec in extracted["sensor_records"]
            ])

            # Map speaker labels onto overlapping sound annotations when diarization ran
            diar_segments = transcript_data["diarization"]["segments"] if transcript_data else []

            def _speaker_for_window(s0: float, s1: float) -> str:
                for seg in diar_segments:
                    if seg["end_s"] >= s0 and seg["start_s"] <= s1:
                        return seg["speaker"]
                return ""

            # Persist indexed SoundEventAnnotation rows
            SoundEventAnnotation.objects.bulk_create([
                SoundEventAnnotation(
                    packet=packet_row,
                    station_id=station_id,
                    source=ann["source"],
                    model_name=ann.get("model_name", ""),
                    label=ann["label"],
                    confidence=ann["confidence"],
                    start_s=ann["start_s"],
                    end_s=ann["end_s"],
                    timestamp_utc=datetime.fromisoformat(ann["timestamp_utc"]) if ann.get("timestamp_utc") else start_dt,
                    speaker=_speaker_for_window(ann["start_s"], ann["end_s"]),
                    metadata_json=ann.get("metadata", {}),
                )
                for ann in sound_bundle["annotations"]
            ])

            # Persist correlated AudioTranscript record
            if transcript_data is not None:
                AudioTranscript.objects.create(
                    packet=packet_row,
                    canonical_stem=canonical_stem,
                    station_id=station_id,
                    device_label=device_label,
                    rdvxm_filename=rdvxm_dest.name,
                    wav_filename=wav_dest.name if wav_dest else "",
                    transcript_filename=f"{canonical_stem}.transcript.txt",
                    recorded_utc=start_dt,
                    duration_s=duration_s,
                    sample_rate_hz=extracted["sample_rate_hz"],
                    latitude=extracted["latitude"],
                    longitude=extracted["longitude"],
                    altitude_m=extracted["altitude_m"],
                    audio_metadata_json=transcript_data["audio"],
                    engine=transcript_data["transcription"]["engine"],
                    diarization_engine=transcript_data["diarization"]["engine"],
                    language=transcript_data["transcription"]["language"],
                    full_text=transcript_data["transcription"]["full_text"],
                    word_count=transcript_data["transcription"]["word_count"],
                    confidence=transcript_data["transcription"]["confidence"],
                    speaker_count=transcript_data["diarization"]["speaker_count"],
                    speakers_json=transcript_data["diarization"]["speakers"],
                    segments_json=transcript_data["diarization"]["segments"],
                    sound_labels_json=transcript_data["sound_labeling"]["top_labels"],
                )
    except IntegrityError:
        # Concurrent worker race — fetch already-inserted record cleanly
        existing_race = (
            ProcessedPacket.objects.filter(sha256_hash=file_hash).first()
            or ProcessedPacket.objects.filter(station_id=station_id, packet_start_epoch_us=start_us).first()
        )
        if existing_race is not None:
            return existing_race, True
        raise

    # Update MonitoredStation watermark & counters
    if monitored_station is not None:
        pkt_end_epoch_s = end_dt.timestamp()
        if monitored_station.last_synced_epoch_s is None or pkt_end_epoch_s > monitored_station.last_synced_epoch_s:
            monitored_station.last_synced_epoch_s = pkt_end_epoch_s
        monitored_station.total_packets_processed = ProcessedPacket.objects.filter(
            station_id=monitored_station.station_id
        ).count()
        if extracted["device_make"] and not monitored_station.device_make:
            monitored_station.device_make = extracted["device_make"]
        if extracted["device_model"] and not monitored_station.device_model:
            monitored_station.device_model = extracted["device_model"]
        monitored_station.save(update_fields=[
            "last_synced_epoch_s", "total_packets_processed",
            "device_make", "device_model", "updated_at",
        ])

    return packet_row, False


# ---------------------------------------------------------------------------------------------
# Online Station Polling & Incremental Cloud API Ingestion
# ---------------------------------------------------------------------------------------------


def _extract_data_key_from_url(url: str) -> str:
    from redvox.cloud.data_io import find_between

    if "/rdvxdata/" in url:
        return find_between("/rdvxdata/", "?X-Amz-Algorithm=", url).lstrip("/\\")
    if "/rdvxdata.s3.amazonaws.com/" in url:
        return find_between("/rdvxdata.s3.amazonaws.com/", "?AWSAccessKeyId=", url).lstrip("/\\")
    return url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]


def poll_station(
    station: MonitoredStation,
    ingest_run: Optional[IngestRun] = None,
    force: bool = False,
    session_creds: Optional[Dict[str, Any]] = None,
    max_packets_per_poll: int = 2000,
) -> Dict[str, Any]:
    """
    Poll a single ``MonitoredStation`` via the RedVox Cloud API:
    1. Check whether the station is currently online (via ``request_station_statuses`` +
       recent session availability).
    2. If online (or ``force=True``), request ONLY new packet URLs since
       ``station.last_synced_epoch_s``, skip any already-ingested ``source_data_key``s,
       download new packets, and run the complete holistic + WAV + transcription +
       diarization + RedVox sound-labeling pipeline on each new packet.
    """
    from redvox.cloud.client import chunk_time_range, cloud_client
    from redvox.cloud.data_api import DataRangeReqType

    now_dt = dj_tz.now()
    now_s = int(time.time())
    station.last_checked_at = now_dt

    cfg = _resolve_station_cloud_config(station, session_creds=session_creds)
    if cfg is None:
        station.online_status = MonitoredStation.STATUS_ERROR
        station.last_error = "Missing RedVox Cloud credentials (provide Auth Token or username/password)."
        station.save(update_fields=["online_status", "last_checked_at", "last_error", "updated_at"])
        return {
            "station_id": station.station_id,
            "online": False,
            "discovered": 0,
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "error": station.last_error,
        }

    # Determine incremental start watermark (never re-scans old history!)
    if station.last_synced_epoch_s is not None and station.last_synced_epoch_s > 0:
        # Small 5-second overlap safety margin; deduplication prevents double processing
        start_s = max(0, int(station.last_synced_epoch_s) - 5)
    else:
        start_s = max(0, now_s - int(station.initial_lookback_seconds or 3600))

    if start_s >= now_s:
        start_s = max(0, now_s - 60)

    req_type_map = {
        "API_900": DataRangeReqType.API_900,
        "API_1000": DataRangeReqType.API_1000,
        "API_900_1000": DataRangeReqType.API_900_1000,
    }
    req_type = req_type_map.get((station.api_type or "API_900_1000").upper(), DataRangeReqType.API_900_1000)

    is_online = False
    signed_urls: List[str] = []

    try:
        with cloud_client(cfg, timeout=25.0) as client:
            # 1. Check real-time station online status via RedVox Cloud API
            status_window_start = max(0, now_s - max(300, int(station.poll_interval_seconds or 60) * 5))
            try:
                status_resp = client.request_station_statuses(
                    start_ts_s=status_window_start,
                    end_ts_s=now_s,
                    station_ids=[station.station_id],
                )
                statuses = getattr(status_resp, "station_statuses", None) if status_resp else None
                if statuses:
                    latest_st = statuses[-1]
                    is_online = True
                    station.online_status = MonitoredStation.STATUS_ONLINE
                    station.last_seen_online_at = now_dt
                    station.recording_state = str(getattr(latest_st, "recording_state", "") or "recording")
                    if getattr(latest_st, "make", ""):
                        station.device_make = latest_st.make
                    if getattr(latest_st, "model", ""):
                        station.device_model = latest_st.model
                    if getattr(latest_st, "os", ""):
                        station.device_os = latest_st.os
            except Exception as e:  # noqa: BLE001
                logger.debug("request_station_statuses check for %s returned note: %s", station.station_id, e)

            # 2. Secondary availability check via session models after watermark
            if not is_online:
                try:
                    sess_resp = client.request_session_models(
                        id_uuids=[station.station_id],
                        start_ts=start_s * 1_000_000,
                        end_ts=now_s * 1_000_000,
                    )
                    sessions = getattr(sess_resp, "sessions", None) if sess_resp else None
                    if sessions:
                        is_online = True
                        station.online_status = MonitoredStation.STATUS_ONLINE
                        station.last_seen_online_at = now_dt
                        station.recording_state = "active_session"
                except Exception as e:  # noqa: BLE001
                    logger.debug("request_session_models check for %s note: %s", station.station_id, e)

            if not is_online and not force:
                station.online_status = MonitoredStation.STATUS_OFFLINE
                station.last_error = ""
                station.save(update_fields=[
                    "online_status", "last_checked_at", "last_error", "updated_at",
                ])
                return {
                    "station_id": station.station_id,
                    "online": False,
                    "discovered": 0,
                    "processed": 0,
                    "skipped": 0,
                    "failed": 0,
                    "error": "",
                }

            # 3. Station is ONLINE (or force-polled): fetch signed URLs for ONLY new data since watermark
            seen_keys = set()
            all_url_pairs: List[Tuple[str, str]] = []
            chunks = chunk_time_range(start_s, now_s, 3600)
            for c_start, c_end in chunks:
                resp = client.request_data_range(
                    start_ts_s=c_start,
                    end_ts_s=c_end,
                    station_ids=[station.station_id],
                    req_type=req_type,
                    correct_query_timing=True,
                )
                for url in (getattr(resp, "signed_urls", None) or []):
                    dk = _extract_data_key_from_url(url)
                    if dk not in seen_keys:
                        seen_keys.add(dk)
                        all_url_pairs.append((dk, url))
            # Sort chronologically by data key so pagination strictly advances in time
            all_url_pairs.sort(key=lambda pair: pair[0])
            signed_urls = [u for _, u in all_url_pairs]
    except Exception as e:  # noqa: BLE001
        station.online_status = MonitoredStation.STATUS_ERROR
        station.last_error = str(e)
        station.save(update_fields=["online_status", "last_checked_at", "last_error", "updated_at"])
        return {
            "station_id": station.station_id,
            "online": False,
            "discovered": 0,
            "processed": 0,
            "skipped": 0,
            "failed": 1,
            "error": str(e),
        }

    # Filter out already-ingested S3 data keys BEFORE downloading!
    url_pairs = [(_extract_data_key_from_url(u), u) for u in signed_urls]
    existing_keys = set(
        ProcessedPacket.objects.filter(
            source_data_key__in=[dk for dk, _ in url_pairs]
        ).values_list("source_data_key", flat=True)
    )
    unseen_pairs = [(dk, u) for dk, u in url_pairs if dk not in existing_keys]
    hit_cap = bool(max_packets_per_poll and len(unseen_pairs) > max_packets_per_poll)
    new_pairs = unseen_pairs[:max_packets_per_poll] if hit_cap else unseen_pairs
    skipped = len(url_pairs) - len(unseen_pairs)
    processed = 0
    failed = 0
    failure_reasons: List[str] = []

    if new_pairs:
        import requests as _requests
        with tempfile.TemporaryDirectory(prefix="rv_passive_dl_") as tmp_dl:
            dl_root = Path(tmp_dl)
            downloaded_files: List[Tuple[str, Path]] = []
            pool_workers = min(6, len(new_pairs))
            is_real_downloader = getattr(_download_signed_url, "__module__", "") == "viewer.cloud_audio_sync"
            use_pooled_session = (
                is_real_downloader
                and getattr(_requests.get, "__module__", "").startswith("requests")
            )
            dl_session = _requests.Session() if use_pooled_session else None
            try:
                if dl_session is not None:
                    adapter = _requests.adapters.HTTPAdapter(
                        pool_connections=pool_workers,
                        pool_maxsize=pool_workers,
                    )
                    dl_session.mount("http://", adapter)
                    dl_session.mount("https://", adapter)
                with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                    if dl_session is not None:
                        futs = {
                            pool.submit(_download_signed_url, u, dl_root, 3, dl_session): dk
                            for dk, u in new_pairs
                        }
                    else:
                        futs = {
                            pool.submit(_download_signed_url, u, dl_root): dk
                            for dk, u in new_pairs
                        }
                    for fut in as_completed(futs):
                        dk = futs[fut]
                        try:
                            rel_key, nbytes, _ = fut.result()
                            if nbytes > 0:
                                fpath = Path(os.path.abspath(os.path.join(str(dl_root), *rel_key.split("/"))))
                                if fpath.exists():
                                    downloaded_files.append((dk, fpath))
                                else:
                                    msg = f"Downloaded file missing on disk for {dk}: {fpath}"
                                    logger.warning(msg)
                                    failure_reasons.append(msg)
                                    failed += 1
                            else:
                                msg = f"Download returned 0 bytes for {dk} (rel_key={rel_key})"
                                logger.warning(msg)
                                failure_reasons.append(msg)
                                failed += 1
                        except Exception as e:  # noqa: BLE001
                            msg = f"Download thread failed for {dk}: {type(e).__name__}: {e}"
                            logger.warning(msg)
                            failure_reasons.append(msg)
                            failed += 1
            finally:
                if dl_session is not None:
                    dl_session.close()

            # Sort chronologically by filename/key before processing
            downloaded_files.sort(key=lambda pair: pair[0])
            for dk, fpath in downloaded_files:
                try:
                    _, was_dup = process_redvox_packet_file(
                        fpath,
                        monitored_station=station,
                        ingest_run=ingest_run,
                        source="cloud_api",
                        source_data_key=dk,
                        auto_convert_wav=station.auto_convert_wav,
                        auto_transcribe=station.auto_transcribe,
                        auto_diarize=station.auto_diarize,
                        auto_sound_label=station.auto_sound_label,
                    )
                    if was_dup:
                        skipped += 1
                    else:
                        processed += 1
                except Exception as e:  # noqa: BLE001
                    msg = f"Passive packet processing failed for {dk}: {type(e).__name__}: {e}"
                    logger.warning(msg)
                    failure_reasons.append(msg)
                    failed += 1

    # Advance watermark to now_s ONLY when all unseen packets in the window were ingested
    # (when hit_cap is True, process_redvox_packet_file already advanced last_synced_epoch_s
    # to the latest processed packet's timestamp so the next poll picks up seamlessly with zero data loss!)
    if failed == 0 and not hit_cap:
        station.last_synced_epoch_s = max(float(station.last_synced_epoch_s or 0.0), float(now_s))
    station.last_error = "; ".join(failure_reasons[:3]) if failure_reasons else ""
    station.save(update_fields=[
        "online_status", "recording_state", "last_checked_at", "last_seen_online_at",
        "last_synced_epoch_s", "device_make", "device_model", "device_os",
        "total_packets_processed", "last_error", "updated_at",
    ])

    return {
        "station_id": station.station_id,
        "online": is_online,
        "discovered": len(url_pairs),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "has_more": hit_cap,
        "error": "; ".join(failure_reasons[:3]) if failure_reasons else "",
        "failure_reasons": failure_reasons,
    }


def poll_local_inbox(ingest_run: Optional[IngestRun] = None, include_synced_cloud_dir: bool = True, max_new_cloud: int = 40) -> Dict[str, int]:
    """
    Passively watch ``MEDIA_ROOT/inbox/`` (and optionally any newly synced but not-yet-transcribed
    ``.rdvxm``/``.rdvxz`` files in ``MEDIA_ROOT/cloud/``) and process ONLY unseen files
    automatically through the holistic + master transcription pipeline (never duplicating
    already-processed files).
    """
    inbox = passive_inbox_root()
    discovered = processed = skipped = failed = 0
    for ext in ("*.rdvxm", "*.rdvxz"):
        for fpath in sorted(inbox.rglob(ext)):
            discovered += 1
            try:
                _, was_dup = process_redvox_packet_file(
                    fpath,
                    monitored_station=None,
                    ingest_run=ingest_run,
                    source="local_watch",
                    source_data_key=f"inbox/{fpath.name}",
                )
                if was_dup:
                    skipped += 1
                else:
                    processed += 1
            except Exception as e:  # noqa: BLE001
                logger.warning("Inbox processing failed for %s: %s", fpath, e)
                failed += 1

    # Also auto-transcribe any newly synced/unprocessed Cloud files from previous or current sessions
    if include_synced_cloud_dir:
        cloud_dir = media_root() / "cloud"
        if cloud_dir.exists():
            new_cloud_count = 0
            for ext in ("*.rdvxm", "*.rdvxz"):
                for fpath in sorted(cloud_dir.rglob(ext)):
                    if new_cloud_count >= max_new_cloud:
                        break
                    rel_dk = f"cloud/{fpath.relative_to(cloud_dir).as_posix()}"
                    if ProcessedPacket.objects.filter(source_data_key=rel_dk).exists():
                        continue
                    discovered += 1
                    try:
                        _, was_dup = process_redvox_packet_file(
                            fpath,
                            monitored_station=None,
                            ingest_run=ingest_run,
                            source="cloud_api",
                            source_data_key=rel_dk,
                        )
                        if was_dup:
                            skipped += 1
                        else:
                            processed += 1
                            new_cloud_count += 1
                    except Exception as e:  # noqa: BLE001
                        logger.warning("Unprocessed cloud file auto-ingest failed for %s: %s", fpath, e)
                        failed += 1
    return {"discovered": discovered, "processed": processed, "skipped": skipped, "failed": failed}


def poll_all_active_stations(
    trigger: str = "passive_daemon",
    force: bool = False,
    station_ids: Optional[Sequence[str]] = None,
    watch_local_inbox: bool = True,
    session_creds: Optional[Dict[str, Any]] = None,
) -> IngestRun:
    """
    Execute one full passive backend ingestion cycle across all active monitored RedVox
    stations (plus optional local inbox watch folder) and record an ``IngestRun`` audit row.
    """
    from .telemetry import start_span

    with start_span(
        "passive_ingest.poll_all_active_stations",
        kind="internal",
        attributes={"passive.trigger": trigger, "passive.force": bool(force)},
    ) as cycle_span:
        bootstrap_env_stations()

        run = IngestRun.objects.create(trigger=trigger, status="running")
        qs = MonitoredStation.objects.filter(is_active=True)
        if station_ids:
            qs = qs.filter(station_id__in=[str(s).strip() for s in station_ids])
        stations = list(qs)

        per_station_results: List[Dict[str, Any]] = []
        online_count = 0
        total_disc = total_proc = total_skip = total_fail = 0
        errors: List[str] = []

        for st in stations:
            with start_span(
                "passive_ingest.poll_station",
                kind="internal",
                attributes={"redvox.station_id": str(st.station_id), "passive.force": bool(force)},
            ) as st_span:
                res = poll_station(st, ingest_run=run, force=force, session_creds=session_creds)
                st_span.set_attribute("redvox.online", bool(res.get("online", False)))
                st_span.set_attribute("redvox.discovered_count", int(res.get("discovered", 0)))
                st_span.set_attribute("redvox.processed_count", int(res.get("processed", 0)))
            per_station_results.append(res)
            if res["online"]:
                online_count += 1
            total_disc += res["discovered"]
            total_proc += res["processed"]
            total_skip += res["skipped"]
            total_fail += res["failed"]
            if res.get("error"):
                errors.append(f"{st.station_id}: {res['error']}")

        inbox_stats = {"discovered": 0, "processed": 0, "skipped": 0, "failed": 0}
        if watch_local_inbox:
            inbox_stats = poll_local_inbox(ingest_run=run)
            total_disc += inbox_stats["discovered"]
            total_proc += inbox_stats["processed"]
            total_skip += inbox_stats["skipped"]
            total_fail += inbox_stats["failed"]

        if total_proc > 0:
            try:
                audio_catalog.scan_catalog(force=True)
            except Exception:  # noqa: BLE001
                pass

        run.stations_checked = len(stations)
        run.stations_online = online_count
        run.packets_discovered = total_disc
        run.packets_processed = total_proc
        run.packets_skipped_duplicate = total_skip
        run.packets_failed = total_fail
        run.details = {"stations": per_station_results, "inbox": inbox_stats}
        run.error_message = "; ".join(errors)
        run.status = "completed_with_errors" if (errors or total_fail > 0) else "completed"
        run.completed_at = dj_tz.now()
        run.save()
        cycle_span.set_attribute("passive.stations_checked", len(stations))
        cycle_span.set_attribute("passive.packets_processed", total_proc)
        cycle_span.set_attribute("passive.status", run.status)
        return run


# ---------------------------------------------------------------------------------------------
# Realistic 2-Speaker + Native RedVox ML EventStream Demo Packet Generator
# ---------------------------------------------------------------------------------------------


def generate_demo_passive_packet(
    output_dir: Path,
    station_id: str = "20269901",
    year: int = 2026,
    offset_seconds: float = 0.0,
) -> Path:
    """
    Generate a rich synthetic API 1000 (.rdvxm) packet containing:
    - 2 acoustically distinct speakers across 3 turns (Speaker 1: 125 Hz male-register
      formants at 0.4–2.3s & 5.4–7.2s; Speaker 2: 260 Hz female-register formants at
      2.9–4.8s) so acoustic VAD + speaker diarization cluster cleanly into 2 speakers.
    - Embedded **native RedVox ML `"inference"` EventStream** (YAMNet-format labels
      ``class_0="Speech"``, ``score_0=0.92``, ``class_1="Conversation"``, etc.) readable
      directly via ``redvox.api1000.wrapped_redvox_packet.ml.extract_ml_from_packet()``.
    - Embedded custom RedVox non-ML ``EventStream`` (``"sound_annotations"``).
    - Full multi-sensor suite: Barometer, Accelerometer, Gyroscope, Magnetometer, Light & GPS.
    """
    from redvox.api1000.proto.redvox_api_m_pb2 import RedvoxPacketM
    from redvox.api1000.wrapped_redvox_packet.event_streams import Event, EventStream
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rate = 8000.0
    dur_s = 8.0
    n = int(rate * dur_s)
    t = np.arange(n, dtype=np.float64) / rate
    rng = np.random.default_rng(int(station_id[-4:]) + int(offset_seconds))
    sig = rng.normal(0.0, 0.002, size=n)

    def _voice_burst(t_arr, t0, t1, f0, f1, f2):
        mask = (t_arr >= t0) & (t_arr <= t1)
        lt = t_arr[mask] - t0
        # Syllabic amplitude modulation (3.5 Hz) + harmonic glottal pulse train filtered near formants
        env = np.sin(np.pi * lt / (t1 - t0)) ** 0.35 * (0.55 + 0.45 * np.sin(2.0 * np.pi * 3.5 * lt))
        burst = np.zeros_like(lt)
        for k in range(1, 14):
            fk = k * f0
            if fk >= 3600:
                break
            # Gaussian formant gain around f1 and f2
            g = (
                0.7 * np.exp(-0.5 * ((fk - f1) / 140.0) ** 2)
                + 0.45 * np.exp(-0.5 * ((fk - f2) / 220.0) ** 2)
                + 0.12 / k
            )
            burst += g * np.sin(2.0 * np.pi * fk * lt)
        burst = burst / max(float(np.max(np.abs(burst))), 1e-6)
        sig[mask] += 0.55 * env * burst

    # Turn 1 (Speaker 1 — lower F0 125 Hz, lower formants 480/1150 Hz)
    _voice_burst(t, 0.4, 2.3, f0=125.0, f1=480.0, f2=1150.0)
    # Turn 2 (Speaker 2 — higher F0 260 Hz, higher formants 780/2250 Hz)
    _voice_burst(t, 2.9, 4.8, f0=260.0, f1=780.0, f2=2250.0)
    # Turn 3 (Speaker 1 returns — same vocal tract profile as Turn 1!)
    _voice_burst(t, 5.4, 7.3, f0=126.0, f1=485.0, f2=1160.0)

    sig = np.clip(sig, -0.95, 0.95).astype(np.float32)

    base_epoch_s = datetime(year, 12, 8, 14, 30, 0, tzinfo=dt_tz.utc).timestamp() + offset_seconds
    start_us = base_epoch_s * 1e6

    pkt = WrappedRedvoxPacketM.new()
    pkt.set_api(1000.0)
    pkt.get_station_information().set_id(station_id).set_uuid(f"passive-{station_id}").set_make("Google").set_model("Pixel 9 Pro")
    pkt.get_timing_information().set_packet_start_mach_timestamp(start_us)
    pkt.get_timing_information().set_packet_end_mach_timestamp((base_epoch_s + dur_s) * 1e6)

    sensors = pkt.get_sensors()
    audio = sensors.new_audio()
    audio.set_sample_rate(rate).set_first_sample_timestamp(start_us).set_sensor_description("Pixel 9 Pro Primary Mic")
    audio.get_samples().set_values(sig)

    n_aux = int(dur_s * 10)
    ts_aux = (base_epoch_s + np.arange(n_aux) / 10.0) * 1e6

    baro = sensors.new_pressure()
    baro.set_sensor_description("Barometer")
    baro.get_timestamps().set_timestamps(ts_aux)
    baro.get_samples().set_values(101.35 + rng.normal(0.0, 0.002, size=n_aux))

    acc = sensors.new_accelerometer()
    acc.set_sensor_description("Accelerometer")
    acc.get_timestamps().set_timestamps(ts_aux)
    acc.get_x_samples().set_values(rng.normal(0.01, 0.02, size=n_aux))
    acc.get_y_samples().set_values(rng.normal(-0.01, 0.02, size=n_aux))
    acc.get_z_samples().set_values(9.81 + rng.normal(0.0, 0.02, size=n_aux))

    gyro = sensors.new_gyroscope()
    gyro.set_sensor_description("Gyroscope")
    gyro.get_timestamps().set_timestamps(ts_aux)
    gyro.get_x_samples().set_values(rng.normal(0.0, 0.005, size=n_aux))
    gyro.get_y_samples().set_values(rng.normal(0.0, 0.005, size=n_aux))
    gyro.get_z_samples().set_values(rng.normal(0.0, 0.005, size=n_aux))

    mag = sensors.new_magnetometer()
    mag.set_sensor_description("Magnetometer")
    mag.get_timestamps().set_timestamps(ts_aux)
    mag.get_x_samples().set_values(np.full(n_aux, 22.5))
    mag.get_y_samples().set_values(np.full(n_aux, -5.2))
    mag.get_z_samples().set_values(np.full(n_aux, 41.8))

    light = sensors.new_light()
    light.set_sensor_description("Ambient Light")
    light.get_timestamps().set_timestamps(ts_aux)
    light.get_samples().set_values(np.full(n_aux, 320.0))

    n_loc = int(dur_s)
    ts_loc = (base_epoch_s + np.arange(n_loc)) * 1e6
    loc = sensors.new_location()
    loc.set_sensor_description("Fused GPS")
    loc.get_timestamps().set_timestamps(ts_loc)
    loc.get_latitude_samples().set_values(np.full(n_loc, 21.2969))
    loc.get_longitude_samples().set_values(np.full(n_loc, -157.8171))
    loc.get_altitude_samples().set_values(np.full(n_loc, 15.4))

    # Embed Native RedVox ML "inference" EventStream (exact RedVox SDK ml.py schema!)
    ml_proto = RedvoxPacketM.EventStream()
    ml_stream = EventStream(ml_proto)
    ml_stream.set_name("inference")
    ml_stream.get_metadata().set_metadata({
        "model_version": "1.0",
        "input_samples_per_hop": "7680",
        "input_sample_rate": "16000",
        "input_samples_per_window": "15360",
    })
    ml_windows = [
        (0.5, [("Speech", 0.92), ("Conversation", 0.74), ("Inside, small room", 0.41)]),
        (3.0, [("Speech", 0.89), ("Female speech", 0.78), ("Conversation", 0.65)]),
        (5.5, [("Speech", 0.94), ("Male speech", 0.81), ("Inside, small room", 0.39)]),
    ]
    ml_ts = np.array([(base_epoch_s + off) * 1e6 for off, _ in ml_windows], dtype=np.float64)
    ml_stream.get_timestamps().set_timestamps(ml_ts)
    ml_events = []
    for _, lbls in ml_windows:
        ev_proto = RedvoxPacketM.EventStream.Event()
        ev = Event(ev_proto)
        ev.set_description("YAMNet")
        ev.get_string_payload().set_metadata({f"class_{i}": name for i, (name, _) in enumerate(lbls)})
        ev.get_numeric_payload().set_metadata({f"score_{i}": float(score) for i, (_, score) in enumerate(lbls)})
        ml_events.append(ev)
    ml_stream.get_events().append_values(ml_events)

    # Also embed a custom RedVox non-ML EventStream annotation
    custom_proto = RedvoxPacketM.EventStream()
    custom_stream = EventStream(custom_proto)
    custom_stream.set_name("room_sound_annotations")
    custom_stream.get_timestamps().set_timestamps(np.array([(base_epoch_s + 2.8) * 1e6], dtype=np.float64))
    c_ev = Event(RedvoxPacketM.EventStream.Event())
    c_ev.set_description("Speaker Turn Transition")
    c_ev.get_string_payload().set_metadata({"label": "Speaker Transition", "zone": "Room Center"})
    c_ev.get_numeric_payload().set_metadata({"confidence": 0.95, "duration_s": 0.5})
    custom_stream.get_events().append_values([c_ev])

    pkt.get_event_streams().append_values([ml_stream, custom_stream])

    fname = f"{station_id}_{int(round(start_us))}.rdvxm"
    return Path(pkt.write_compressed_to_file(str(output_dir), filename=fname))
