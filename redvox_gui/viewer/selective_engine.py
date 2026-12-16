"""
Selective RedVox Data Discovery, Range-Based Extraction, Merged Audio + Merged Sensor +
Merged Audio Transcription, and Holistic Bundle Export Engine.

Allows users to browse ALL available files (both remote RedVox Cloud API packets BEFORE
downloading AND local/synced packets) across flexible date-range presets (12h, 1d, 3d, 7d,
1 month, all overall, custom UTC range), selectively pull/process ONLY chosen files, and
produce:
  - All individual files (.rdvxm, .wav, individual .sensors.json)
  - A single merged continuous audio file (.wav)
  - A single merged multi-sensor dataset (.csv / .parquet / .xlsx / .json)
  - A single unified transcript (.transcript.txt & .transcript.json) for all merged audio
    with speaker diarization, YAMNet 521 sound labels, and source-file boundary mapping
  - RedPandas master tables & professionally formatted holistic PDF reports.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from .audio_engine import (
    AudioPacketMetadata,
    MIN_BROWSER_AUDIO_SAMPLE_RATE,
    TARGET_RESAMPLE_RATE,
    audio_cache_dir,
    audio_catalog,
    cloud_data_dir,
    format_duration,
    packet_wav_bytes,
)
from .cloud_audio_sync import _download_signed_url
from .multidevice_engine import choose_common_sample_rate, render_continuous_chronological_wav
from .redpandas_engine import (
    build_redpandas_master_and_merged_sensors,
    compute_sensor_correlation_heatmap,
    export_dataframe_bytes,
    resolve_date_range,
)
from .transcription_engine import transcribe_and_diarize
from .yamnet_classes import classify_waveform_yamnet

logger = logging.getLogger(__name__)


def _parse_remote_key_metadata(url: str) -> Dict[str, Any]:
    """Extract station ID, API version, timestamp & relative key from a RedVox signed S3 URL."""
    from redvox.cloud.data_io import find_between

    if "/rdvxdata/" in url:
        data_key = find_between("/rdvxdata/", "?X-Amz-Algorithm=", url).lstrip("/\\")
    elif "/rdvxdata.s3.amazonaws.com/" in url:
        data_key = find_between("/rdvxdata.s3.amazonaws.com/", "?AWSAccessKeyId=", url).lstrip("/\\")
    else:
        data_key = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]

    fname = Path(data_key).name
    api_ver = "API 1000" if fname.lower().endswith(".rdvxm") else "API 900"
    station_id = "Unknown"
    epoch_s: Optional[float] = None

    # Typical RedVox filename: <station_id>_<epoch_us>.rdvxm  or <station_id>_<epoch_ms>.rdvxz
    m = re.match(r"^([A-Za-z0-9\-]+)_(\d{10,19})\.(rdvxm|rdvxz)$", fname, re.IGNORECASE)
    if m:
        station_id = m.group(1)
        raw_ts = int(m.group(2))
        if raw_ts > 1e14:
            epoch_s = raw_ts / 1e6
        elif raw_ts > 1e11:
            epoch_s = raw_ts / 1e3
        else:
            epoch_s = float(raw_ts)

    dt_iso = datetime.fromtimestamp(epoch_s, tz=timezone.utc).isoformat() if epoch_s else ""
    out_dir = cloud_data_dir()
    local_target = (out_dir / data_key).resolve()
    already_local = local_target.exists() and local_target.stat().st_size > 0

    return {
        "data_key": data_key,
        "filename": fname,
        "station_id": station_id,
        "api_version": api_ver,
        "epoch_s": epoch_s,
        "timestamp_utc": dt_iso,
        "already_local": already_local,
        "signed_url": url,
    }


def discover_remote_cloud_files(
    cfg,
    station_ids: Sequence[str],
    preset: str = "1d",
    start: Any = None,
    end: Any = None,
    date: Any = None,
    year: Any = None,
    month: Any = None,
    day: Any = None,
    api_type: str = "API_900_1000",
    correct_query_timing: bool = True,
    max_chunk_s: int = 3600,
) -> Dict[str, Any]:
    """
    Query the RedVox Cloud API to list ALL available remote `.rdvxm`/`.rdvxz` files
    for the requested station(s) and date range WITHOUT downloading any files yet.
    Users can inspect the full file inventory and selectively pull only desired files.
    """
    from redvox.cloud.client import chunk_time_range, cloud_client
    from redvox.cloud.data_api import DataRangeReqType

    from .profile_settings import get_or_create_profile, parse_station_ids

    clean_stations = parse_station_ids(station_ids)
    if not clean_stations:
        prof = get_or_create_profile()
        if prof is not None:
            clean_stations = parse_station_ids(prof.station_ids_json)
    if not clean_stations:
        raise ValueError("Provide at least one RedVox Station ID (or save Station IDs in your Profile) to discover remote files.")

    start_s, end_s, range_label = resolve_date_range(
        preset=preset, start=start, end=end, date=date, year=year, month=month, day=day
    )
    if start_s is None or end_s is None:
        # Dates are NOT a prerequisite: discover exact session bounds across ALL available data first!
        disc_min: Optional[float] = None
        disc_max: Optional[float] = None
        try:
            with cloud_client(cfg, timeout=20.0) as disc_client:
                sess_resp = disc_client.request_session_models(id_uuids=clean_stations)
                for s_obj in (getattr(sess_resp, "sessions", None) or []):
                    timing = getattr(s_obj, "timing", None)
                    if timing is not None:
                        try:
                            t0 = timing.first_data_dt().timestamp()
                            t1 = timing.last_data_dt().timestamp()
                            disc_min = t0 if disc_min is None else min(disc_min, t0)
                            disc_max = t1 if disc_max is None else max(disc_max, t1)
                        except Exception:  # noqa: BLE001
                            pass
        except Exception:  # noqa: BLE001
            pass

        now_s = datetime.now(timezone.utc).timestamp()
        if disc_min is not None and disc_max is not None:
            start_s = start_s if start_s is not None else disc_min
            end_s = end_s if end_s is not None else (disc_max + 60.0)
            range_label = "All Available Cloud Data"
        else:
            start_s = start_s if start_s is not None else now_s - 30 * 86400
            end_s = end_s if end_s is not None else now_s
            range_label = "Remote Cloud Discovery (Last 30 Days)"

    req_type_map = {
        "API_900": DataRangeReqType.API_900,
        "API_1000": DataRangeReqType.API_1000,
        "API_900_1000": DataRangeReqType.API_900_1000,
    }
    req_type = req_type_map.get((api_type or "API_900_1000").upper(), DataRangeReqType.API_900_1000)

    chunks = chunk_time_range(int(start_s), int(end_s), max(60, int(max_chunk_s)))
    seen: set = set()
    files: List[Dict[str, Any]] = []

    with cloud_client(cfg, timeout=30.0) as client:
        for c_start, c_end in chunks:
            resp = client.request_data_range(
                start_ts_s=c_start,
                end_ts_s=c_end,
                station_ids=clean_stations,
                req_type=req_type,
                correct_query_timing=correct_query_timing,
            )
            for url in (getattr(resp, "signed_urls", None) or []):
                dedup = url.split("?", 1)[0]
                if dedup in seen:
                    continue
                seen.add(dedup)
                files.append(_parse_remote_key_metadata(url))

    files.sort(key=lambda f: (f["epoch_s"] or 0.0, f["filename"]))
    already_local_count = sum(1 for f in files if f["already_local"])

    return {
        "status": "discovered",
        "range_label": range_label,
        "start_iso": datetime.fromtimestamp(start_s, tz=timezone.utc).isoformat(),
        "end_iso": datetime.fromtimestamp(end_s, tz=timezone.utc).isoformat(),
        "station_ids": clean_stations,
        "chunks_queried": len(chunks),
        "total_available": len(files),
        "already_local_count": already_local_count,
        "remote_only_count": len(files) - already_local_count,
        "files": files,
    }


def pull_selected_remote_files(signed_urls: Sequence[str], max_workers: int = 8) -> Dict[str, Any]:
    """Download ONLY the user-selected remote signed URLs into ``MEDIA_ROOT/cloud/`` and refresh catalog."""
    urls = [str(u).strip() for u in signed_urls if str(u).strip()]
    if not urls:
        raise ValueError("No remote file URLs selected for download.")

    out_dir = cloud_data_dir()
    downloaded = skipped = failed = total_bytes = 0
    downloaded_keys: List[str] = []

    pool_workers = min(max_workers, len(urls))
    use_session = getattr(requests.get, "__module__", "").startswith("requests")
    dl_session = requests.Session() if use_session else None
    try:
        if dl_session is not None:
            adapter = requests.adapters.HTTPAdapter(pool_connections=pool_workers, pool_maxsize=pool_workers)
            dl_session.mount("http://", adapter)
            dl_session.mount("https://", adapter)
        with ThreadPoolExecutor(max_workers=pool_workers) as pool:
            futs = [pool.submit(_download_signed_url, u, out_dir, 3, dl_session) for u in urls]
            for fut in as_completed(futs):
                key, nbytes, was_skipped = fut.result()
                if was_skipped:
                    skipped += 1
                    total_bytes += nbytes
                    downloaded_keys.append(key)
                elif nbytes > 0:
                    downloaded += 1
                    total_bytes += nbytes
                    downloaded_keys.append(key)
                else:
                    failed += 1
    finally:
        if dl_session is not None:
            dl_session.close()

    summary = audio_catalog.scan_catalog(force=True)
    return {
        "status": "extracted",
        "requested": len(urls),
        "downloaded": downloaded,
        "skipped_existing": skipped,
        "failed": failed,
        "total_bytes": total_bytes,
        "keys": sorted(downloaded_keys),
        "catalog_total_files": summary["total_files"],
    }


def select_catalog_items(
    file_ids: Optional[Sequence[str]] = None,
    stations: Optional[Sequence[str]] = None,
    preset: str = "all",
    start: Any = None,
    end: Any = None,
    date: Any = None,
    year: Any = None,
    month: Any = None,
    day: Any = None,
    api: Optional[str] = None,
    source: Optional[str] = None,
) -> Tuple[List[AudioPacketMetadata], str, Optional[float], Optional[float]]:
    """
    Resolve either an explicit list of ``file_ids`` OR a selective date-range preset
    (``12h``, ``1d``, ``3d``, ``7d``, ``1m``, ``all``, ``custom``) + station/API filters
    into chronologically sorted ``AudioPacketMetadata`` items.
    """
    audio_catalog.ensure_scanned()

    if file_ids:
        chosen = []
        for fid in file_ids:
            m = audio_catalog.get_metadata_by_id(str(fid).strip())
            if m:
                chosen.append(m)
        chosen.sort(key=lambda m: (m.epoch_s, m.station_id))
        if chosen:
            return chosen, f"Selected {len(chosen)} File(s)", chosen[0].epoch_s, chosen[-1].end_epoch_s
        return [], "Selected 0 Files", None, None

    # Anchor relative presets (12h, 1d, 3d, 7d, 1m) to the latest matching packet timestamp when no date is given!
    base_pool = audio_catalog.query(stations=stations, api=api, source=source)
    anchor_s = max((m.end_epoch_s for m in base_pool), default=datetime.now(timezone.utc).timestamp())

    start_s, end_s, range_label = resolve_date_range(
        preset=preset,
        start=start,
        end=end,
        date=date,
        year=year,
        month=month,
        day=day,
        anchor_epoch_s=anchor_s,
    )

    items = [
        m for m in base_pool
        if (start_s is None or m.end_epoch_s > start_s)
        and (end_s is None or m.epoch_s < end_s)
    ]
    items.sort(key=lambda m: (m.epoch_s, m.station_id))
    return items, range_label, start_s, end_s


def build_merged_audio_and_transcript(
    items: Sequence[AudioPacketMetadata],
    range_label: str = "",
    gap_mode: str = "skip",
    norm: str = "file",
    target_rate: Optional[int] = None,
    enable_diarization: bool = True,
) -> Dict[str, Any]:
    """
    Join all selected RedVox files into ONE continuous merged WAV file, run YAMNet 521
    waveform classification on the merged stream, and produce ONE unified diarized
    transcript covering the entire merged date range with exact source `.rdvxm` file
    boundary markers!
    """
    ordered = sorted((m for m in items if m.duration_s > 0), key=lambda m: (m.epoch_s, m.station_id))
    if not ordered:
        raise ValueError("No audio packets matched the selected range to merge and transcribe.")

    wav_path, cont_info = render_continuous_chronological_wav(
        ordered, target_rate=target_rate, gap_mode=gap_mode, norm=norm
    )
    rate = int(cont_info["sample_rate_hz"])
    fade_s = max(4, min(int(round(rate * 0.005)), 128)) / float(rate)

    # Track exact timestamp boundary of every original .rdvxm file inside the merged stream
    boundaries: List[Dict[str, Any]] = []
    cursor_s = 0.0
    prev_end_s: Optional[float] = None
    for idx, pkt in enumerate(ordered):
        if prev_end_s is not None and gap_mode == "pad":
            gap = max(0.0, pkt.epoch_s - prev_end_s)
            if gap > 0.02:
                cursor_s += min(gap, 30.0)
        b_start = cursor_s
        eff_dur = pkt.duration_s - (fade_s if (idx > 0 and gap_mode != "pad" and pkt.duration_s > fade_s) else 0.0)
        b_end = b_start + max(0.0, eff_dur)
        boundaries.append({
            "index": idx + 1,
            "file_id": pkt.file_id,
            "filename": pkt.filename,
            "station_id": pkt.station_id,
            "device": " ".join(x for x in (pkt.make, pkt.model) if x and x != "n/a") or "RedVox",
            "original_start_utc": datetime.fromtimestamp(pkt.epoch_s, tz=timezone.utc).isoformat(),
            "original_end_utc": datetime.fromtimestamp(pkt.end_epoch_s, tz=timezone.utc).isoformat(),
            "merged_start_s": round(b_start, 3),
            "merged_end_s": round(b_end, 3),
            "duration_s": round(pkt.duration_s, 3),
        })
        cursor_s = b_end
        prev_end_s = max(prev_end_s or pkt.end_epoch_s, pkt.end_epoch_s)

    # Read merged WAV (cap read for YAMNet/transcript analysis at 20M samples ~ 20 min @ 16kHz to stay responsive;
    # full WAV on disk remains 100% intact for download/streaming!)
    with wave.open(str(wav_path), "rb") as wf:
        n_frames = wf.getnframes()
        wav_rate = wf.getframerate()
        read_frames = min(n_frames, 20_000_000)
        raw_pcm = np.frombuffer(wf.readframes(read_frames), dtype=np.int16).astype(np.float32) / 32768.0

    # YAMNet 521-class waveform analysis across merged audio
    yamnet_waveform = classify_waveform_yamnet(
        raw_pcm,
        float(wav_rate),
        num_waveform_points=360,
    )

    # Build sound annotations from YAMNet 521 bands for transcript alignment
    first_epoch_s = ordered[0].epoch_s
    sound_anns = [
        {
            "source": b["source"],
            "model_name": f"YAMNet-521 (#{b['class_index']})" if b["class_index"] >= 0 else "YAMNet-521",
            "label": b["label"],
            "confidence": b["confidence"],
            "start_s": b["start_s"],
            "end_s": b["end_s"],
            "timestamp_utc": datetime.fromtimestamp(first_epoch_s + b["start_s"], tz=timezone.utc).isoformat(),
        }
        for b in yamnet_waveform["bands"]
    ]

    stations_list = sorted({m.station_id for m in ordered})
    devices_list = sorted({" ".join(x for x in (m.make, m.model) if x and x != "n/a") for m in ordered} - {""})
    first_dt = datetime.fromtimestamp(ordered[0].epoch_s, tz=timezone.utc)
    last_dt = datetime.fromtimestamp(ordered[-1].end_epoch_s, tz=timezone.utc)
    stem_sig = hashlib.sha256(",".join(m.file_id for m in ordered).encode("utf-8")).hexdigest()[:10]
    merged_stem = f"merged_{first_dt.strftime('%Y-%m-%d_%H%M%S')}_to_{last_dt.strftime('%Y-%m-%d_%H%M%S')}__n{len(ordered)}__{stem_sig}"

    rms_val = float(np.sqrt(np.mean(raw_pcm.astype(np.float64) ** 2))) if raw_pcm.size else 0.0
    rms_db = round(20.0 * float(np.log10(max(rms_val, 1e-7))), 2)
    peak_val = round(float(np.max(np.abs(raw_pcm))), 5) if raw_pcm.size else 0.0

    # Try getting average GPS location from first packet with location
    lat = lon = alt = None
    try:
        from .holistic_processor import extract_holistic_packet_data

        for m in ordered[:10]:
            ex = extract_holistic_packet_data(m.file_path)
            if ex["latitude"] is not None and ex["longitude"] is not None:
                lat, lon, alt = ex["latitude"], ex["longitude"], ex["altitude_m"]
                break
    except Exception:  # noqa: BLE001
        pass

    merged_meta = {
        "canonical_stem": merged_stem,
        "sha256_hash": hashlib.sha256(wav_path.read_bytes()[:1048576]).hexdigest(),
        "station_id": ",".join(stations_list),
        "station_uuid": f"merged-{len(ordered)}-files",
        "device_label": ", ".join(devices_list) or "RedVox Sensor Array",
        "device_make": ordered[0].make or "RedVox",
        "device_model": f"{len(ordered)} Merged Files ({range_label or 'Selected Range'})",
        "api_version": ",".join(sorted({m.api_version for m in ordered})),
        "rdvxm_filename": f"{len(ordered)} source packets ({ordered[0].filename} .. {ordered[-1].filename})",
        "wav_filename": f"{merged_stem}.wav",
        "sensors_filename": f"{merged_stem}.sensors.parquet",
        "transcript_json_filename": f"{merged_stem}.transcript.json",
        "transcript_txt_filename": f"{merged_stem}.transcript.txt",
        "packet_start_epoch_us": int(round(ordered[0].epoch_s * 1e6)),
        "duration_s": float(cont_info["duration_s"]),
        "latitude": lat,
        "longitude": lon,
        "altitude_m": alt,
        "location_provider": "Merged RedVox GPS" if lat is not None else "",
        "sample_rate_hz": float(wav_rate),
        "num_audio_samples": int(n_frames),
        "audio_rms_db": rms_db,
        "audio_peak": peak_val,
        "dominant_freq_hz": None,
        "audio_sensor_description": f"Merged Continuous Audio ({len(ordered)} packets, gap_mode={gap_mode})",
    }

    transcript_data = transcribe_and_diarize(
        wav_path=wav_path,
        packet_metadata=merged_meta,
        sound_annotations=sound_anns,
        enable_diarization=enable_diarization,
    )

    # Tag every diarized transcript segment with the exact original source `.rdvxm` file(s)!
    def _source_files_for(s0: float, s1: float) -> List[str]:
        hits = [b["filename"] for b in boundaries if b["merged_end_s"] >= s0 and b["merged_start_s"] <= s1]
        return hits[:4]

    for seg in transcript_data["diarization"]["segments"]:
        seg["source_files"] = _source_files_for(seg["start_s"], seg["end_s"])

    # Append Source File Boundary Map to formatted plain-text transcript
    boundary_lines = [
        "",
        "================================================================================",
        f"MERGED SOURCE PACKET BOUNDARIES ({len(boundaries)} FILES IN RANGE: {range_label or 'Selected'})",
        "================================================================================",
    ]
    for b in boundaries[:200]:
        boundary_lines.append(
            f"  #{b['index']:03d} [{b['merged_start_s']:07.2f}s - {b['merged_end_s']:07.2f}s] "
            f"Station {b['station_id']} | {b['original_start_utc']} | {b['filename']}"
        )
    if len(boundaries) > 200:
        boundary_lines.append(f"  ... ({len(boundaries) - 200} additional source packets omitted from text preview; see JSON manifest)")

    transcript_txt = transcript_data.pop("formatted_txt", "") + "\n" + "\n".join(boundary_lines) + "\n"
    transcript_data["merged_range"] = {
        "range_label": range_label,
        "file_count": len(ordered),
        "stations": stations_list,
        "first_utc": first_dt.isoformat(),
        "last_utc": last_dt.isoformat(),
        "gap_mode": gap_mode,
        "source_boundaries": boundaries,
    }

    # Cache merged transcript artifacts alongside the continuous WAV
    t_txt_path = audio_cache_dir() / f"{merged_stem}.transcript.txt"
    t_json_path = audio_cache_dir() / f"{merged_stem}.transcript.json"
    t_txt_path.write_text(transcript_txt, encoding="utf-8")
    t_json_path.write_text(json.dumps(transcript_data, indent=2), encoding="utf-8")

    return {
        "merged_stem": merged_stem,
        "wav_path": wav_path,
        "continuous_info": cont_info,
        "boundaries": boundaries,
        "yamnet_waveform": yamnet_waveform,
        "transcript": transcript_data,
        "transcript_txt": transcript_txt,
        "transcript_txt_path": t_txt_path,
        "transcript_json_path": t_json_path,
    }


def build_holistic_selective_bundle_zip_file(
    items: Sequence[AudioPacketMetadata],
    range_label: str = "",
    gap_mode: str = "skip",
    norm: str = "file",
    include_individual_raw: bool = True,
    include_individual_wav: bool = True,
    include_individual_sensors: bool = True,
    include_merged_audio: bool = True,
    include_merged_sensors: bool = True,
    include_merged_transcript: bool = True,
    include_redpandas_exports: bool = True,
    include_pdf_report: bool = True,
) -> Tuple[Path, Dict[str, Any]]:
    """
    Build a comprehensive disk-backed Zip64 bundle for ANY selective file set / date range
    containing BOTH all individual files AND all merged datasets (merged audio, merged sensor
    data, merged transcription, RedPandas CSV/Excel/Parquet/JSON exports, correlation heatmap,
    and holistic PDF report).
    """
    from .holistic_pdf_report import generate_holistic_pdf_report

    ordered = sorted((m for m in items if m.duration_s > 0), key=lambda m: (m.epoch_s, m.station_id))
    if not ordered:
        raise ValueError("No files matched the selection for holistic bundle export.")

    rp_bundle = build_redpandas_master_and_merged_sensors(ordered, grid_hz=1.0, include_yamnet=True)
    corr_bundle = compute_sensor_correlation_heatmap(
        rp_bundle["merged_sensors_df"], master_df=rp_bundle["master_df"], method="pearson", mode="sensor"
    )
    merged_bundle = None
    if include_merged_audio or include_merged_transcript or include_pdf_report:
        merged_bundle = build_merged_audio_and_transcript(
            ordered, range_label=range_label, gap_mode=gap_mode, norm=norm
        )

    fd, tmp_zip = tempfile.mkstemp(prefix="rv_holistic_bundle_", suffix=".zip", dir=str(audio_cache_dir()))
    os.close(fd)
    zip_path = Path(tmp_zip)

    with zipfile.ZipFile(str(zip_path), mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        # 1. Individual raw .rdvxm/.rdvxz + individual .wav
        for idx, meta in enumerate(ordered, start=1):
            ts_prefix = meta.dt.strftime("%Y-%m-%d_%H%M%S")
            base = f"{idx:04d}_{ts_prefix}_st-{meta.station_id}_{Path(meta.filename).stem}"
            if include_individual_raw and meta.file_path.exists():
                zf.write(str(meta.file_path), arcname=f"individual/raw/{meta.filename}")
            if include_individual_wav:
                rate = TARGET_RESAMPLE_RATE if meta.sample_rate_hz < MIN_BROWSER_AUDIO_SAMPLE_RATE else None
                zf.writestr(f"individual/wav/{base}.wav", packet_wav_bytes(meta, norm=norm, rate=rate))

        # 2. Individual per-file holistic sensor JSONs
        if include_individual_sensors:
            for ind in rp_bundle["individual_sensors"]:
                zf.writestr(
                    f"individual/sensors/{ind['canonical_stem']}.sensors.json",
                    json.dumps(ind, indent=2).encode("utf-8"),
                )

        # 3. Merged continuous audio + single unified merged transcript
        if merged_bundle is not None:
            if include_merged_audio:
                zf.write(str(merged_bundle["wav_path"]), arcname=f"merged/{merged_bundle['merged_stem']}.wav")
            if include_merged_transcript:
                zf.writestr(
                    f"merged/{merged_bundle['merged_stem']}.transcript.txt",
                    merged_bundle["transcript_txt"].encode("utf-8"),
                )
                zf.writestr(
                    f"merged/{merged_bundle['merged_stem']}.transcript.json",
                    json.dumps(merged_bundle["transcript"], indent=2).encode("utf-8"),
                )

        # 4. Merged multi-sensor dataset (CSV + Parquet + JSON)
        if include_merged_sensors and not rp_bundle["merged_sensors_df"].empty:
            for fmt in ("csv", "parquet", "json"):
                raw_b, _, ext = export_dataframe_bytes(rp_bundle["merged_sensors_df"], fmt)
                zf.writestr(f"merged/merged_sensors.{ext}", raw_b)

        # 5. RedPandas Master Table exports (CSV + Excel .xlsx + Parquet + JSON)
        if include_redpandas_exports and not rp_bundle["master_df"].empty:
            extra_sheets = {
                "Merged_Sensors": rp_bundle["merged_sensors_df"],
                "YAMNet_521_Events": rp_bundle["yamnet_df"],
            }
            if merged_bundle is not None:
                seg_df = pd.DataFrame(merged_bundle["transcript"]["diarization"]["segments"])
                extra_sheets["Merged_Transcript"] = seg_df
            for fmt in ("csv", "xlsx", "parquet", "json"):
                raw_b, _, ext = export_dataframe_bytes(
                    rp_bundle["master_df"], fmt, extra_sheets=extra_sheets if fmt in ("xlsx", "json") else None
                )
                zf.writestr(f"redpandas/redpandas_master_table.{ext}", raw_b)

        # 6. Sensor & Cross-Sensor Correlation Heatmap PNG + JSON
        if corr_bundle.get("available"):
            if corr_bundle.get("heatmap_png_bytes"):
                zf.writestr("analytics/sensor_correlation_heatmap.png", corr_bundle["heatmap_png_bytes"])
            corr_clean = {k: v for k, v in corr_bundle.items() if k not in ("heatmap_png_bytes", "heatmap_png_b64")}
            zf.writestr("analytics/sensor_correlation_matrix.json", json.dumps(corr_clean, indent=2).encode("utf-8"))

        # 7. Holistic Professional PDF Report
        if include_pdf_report:
            pdf_bytes = generate_holistic_pdf_report(
                ordered,
                scope="file" if len(ordered) == 1 else "range",
                range_label=range_label or f"{len(ordered)} Selected File(s)",
                merged_bundle=merged_bundle,
                redpandas_bundle=rp_bundle,
                corr_bundle=corr_bundle,
            )
            zf.writestr("report/redvox_holistic_report.pdf", pdf_bytes)

        # 8. Top-level bundle manifest
        bundle_manifest = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "range_label": range_label,
            "file_count": len(ordered),
            "stations": sorted({m.station_id for m in ordered}),
            "total_duration_s": round(sum(m.duration_s for m in ordered), 3),
            "merged_stem": merged_bundle["merged_stem"] if merged_bundle else "",
            "redpandas_rows": int(len(rp_bundle["master_df"])),
            "merged_sensor_rows": int(len(rp_bundle["merged_sensors_df"])),
            "correlation_available": bool(corr_bundle.get("available")),
        }
        zf.writestr("manifest.json", json.dumps(bundle_manifest, indent=2).encode("utf-8"))

    return zip_path, bundle_manifest
