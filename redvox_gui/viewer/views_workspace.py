"""
Unified Workspace State, Live Ingest Revision Polling & Multi-File Bundle Inspection APIs.

Allows every page in the RedVox Django GUI to:
  1. Detect newly ingested/extracted/cloud-synced files automatically via a lightweight
     revision hash (``GET /api/workspace/state/``) so charts, waveforms, calendars, and
     tables refresh without manual re-uploads or reloading.
  2. Resolve any single file, group of files, or date range by ``file_ids``, ``packet_ids``,
     ``extracted_ids``, ``sample``, ``filename``, ``stations``, ``date``, ``start``/``end``,
     or ``latest=N`` (respecting ``MEDIA_ROOT`` and registered ``ExternalLibrarySource``
     boundaries for scan-in-place archives).
  3. Open any clicked filename (or multi-select batch / date range) in a unified explorer
     drawer (``GET/POST /api/workspace/inspect_bundle/``) returning tabular metadata,
     sensor summaries, waveform envelope peaks, audio/merged stream URLs, diarized
     transcripts, sound labels, direct export links, and auto-loading deep links into
     every specialized tab.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone as dt_tz
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

from django.db.models import Max
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods

from .audio_engine import (
    AudioPacketMetadata,
    audio_catalog,
    get_waveform_peaks,
    make_file_id,
    media_root,
    parse_time_param,
)
from .device_sync_engine import assign_fixed_device_color
from .models import (
    AudioTranscript,
    ConnectedMobileDevice,
    ExternalLibrarySource,
    DeviceExtractedFile,
    ProcessedPacket,
)
from .profile_settings import format_timestamp_with_pattern, get_active_date_format

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# Shared Resolution & Device Lookup Helpers
# ---------------------------------------------------------------------------------------------


def _split_csv(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple, set)):
        out: List[str] = []
        for item in val:
            out.extend(_split_csv(item))
        return out
    s = str(val).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:  # noqa: BLE001
            pass
    return [tok.strip() for tok in s.replace(";", ",").split(",") if tok.strip()]


def _parse_int_list(val: Any) -> List[int]:
    out: List[int] = []
    for tok in _split_csv(val):
        try:
            out.append(int(tok))
        except (TypeError, ValueError):
            continue
    return out


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def parse_request_params(request) -> Dict[str, Any]:
    """Merge GET, POST form, and optional JSON body parameters."""
    params: Dict[str, Any] = {}
    for k in request.GET.keys():
        params[k] = request.GET.get(k)
    if request.method in ("POST", "PUT", "PATCH"):
        ct = (request.content_type or "").lower()
        if "application/json" in ct and request.body:
            try:
                body = json.loads(request.body.decode("utf-8"))
                if isinstance(body, dict):
                    params.update(body)
            except Exception:  # noqa: BLE001
                pass
        else:
            for k in request.POST.keys():
                params[k] = request.POST.get(k)
    return params


def _safe_media_path(relpath: str) -> Optional[Path]:
    if not relpath:
        return None
    try:
        m_root = media_root().resolve()
        cand = (m_root / relpath).resolve()
        if cand == m_root or m_root in cand.parents:
            if cand.exists() and cand.is_file():
                return cand
    except OSError:
        return None
    return None


def _allowed_external_roots() -> List[Path]:
    roots: List[Path] = []
    try:
        for rp in ExternalLibrarySource.objects.filter(enabled=True).values_list("root_path", flat=True):
            if rp:
                try:
                    roots.append(Path(rp).resolve())
                except OSError:
                    continue
    except Exception:  # noqa: BLE001
        pass
    return roots


def resolve_packet_rdvxm_path(
    pkt: ProcessedPacket,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    """Resolve the on-disk `.rdvxm`/`.rdvxz` path for a ``ProcessedPacket`` safely."""
    p = _safe_media_path(pkt.rdvxm_relpath or "")
    if p is not None:
        return p

    ext_raw = getattr(pkt, "external_source_path", "") or ""
    if ext_raw:
        try:
            ext_cand = Path(ext_raw).resolve()
            roots = list(allowed_roots) if allowed_roots is not None else _allowed_external_roots()
            if any(ext_cand == r or r in ext_cand.parents for r in roots) and ext_cand.is_file():
                return ext_cand
        except OSError:
            pass

    # Fallback: check associated DeviceExtractedFile inside MEDIA_ROOT
    try:
        ef = pkt.device_extractions.exclude(local_relpath="").first()
        if ef is not None:
            ep = _safe_media_path(ef.local_relpath)
            if ep is not None:
                return ep
    except Exception:  # noqa: BLE001
        pass
    return None


def build_device_lookup() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Read-only mapping from ``station_id`` -> ``{id, display_name, color_hex, platform}``
    plus the full list of registered devices.
    """
    by_station: Dict[str, Dict[str, Any]] = {}
    devices_list: List[Dict[str, Any]] = []
    try:
        for dev in ConnectedMobileDevice.objects.all().order_by("id"):
            color = dev.color_hex or assign_fixed_device_color(dev.device_uid or dev.serial or str(dev.id))
            info = {
                "id": dev.id,
                "device_uid": dev.device_uid,
                "display_name": dev.display_label(),
                "friendly_name": dev.friendly_name or "",
                "color_hex": color,
                "platform": dev.platform or "android",
                "connection_state": dev.connection_state or "disconnected",
                "station_ids": list(dev.station_ids_json or []),
                "total_files_pulled": int(dev.total_files_pulled or 0),
                "last_synced_at": dev.last_synced_at.isoformat() if dev.last_synced_at else None,
            }
            devices_list.append(info)
            for sid in info["station_ids"]:
                s = str(sid).strip()
                if s and s not in by_station:
                    by_station[s] = info
            if dev.serial:
                if dev.serial.startswith("st-"):
                    by_station.setdefault(dev.serial[3:], info)
                else:
                    by_station.setdefault(dev.serial, info)
    except Exception:  # noqa: BLE001
        pass
    return by_station, devices_list


def device_info_for_station(
    station_id: str,
    by_station: Dict[str, Dict[str, Any]],
    fallback_label: str = "",
) -> Dict[str, Any]:
    sid = str(station_id or "").strip()
    if sid and sid in by_station:
        return by_station[sid]
    return {
        "id": None,
        "display_name": fallback_label or (f"Station {sid}" if sid else "RedVox Device"),
        "color_hex": assign_fixed_device_color(f"station:{sid or fallback_label or 'unknown'}"),
        "platform": "android",
    }


def _date_bounds_epoch(date_str: str) -> Tuple[Optional[float], Optional[float]]:
    s = (date_str or "").strip()
    if not s:
        return None, None
    try:
        if len(s) == 10:  # YYYY-MM-DD
            d0 = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=dt_tz.utc)
            return d0.timestamp(), (d0 + timedelta(days=1)).timestamp()
        if len(s) == 7:  # YYYY-MM
            d0 = datetime.strptime(s + "-01", "%Y-%m-%d").replace(tzinfo=dt_tz.utc)
            nxt = (d0.replace(day=28) + timedelta(days=4)).replace(day=1)
            return d0.timestamp(), nxt.timestamp()
        if len(s) == 4:  # YYYY
            d0 = datetime(int(s), 1, 1, tzinfo=dt_tz.utc)
            d1 = datetime(int(s) + 1, 1, 1, tzinfo=dt_tz.utc)
            return d0.timestamp(), d1.timestamp()
    except ValueError:
        return None, None
    return None, None


def build_tab_links(
    file_ids: Sequence[str] = (),
    packet_ids: Sequence[int] = (),
    stations: Sequence[str] = (),
    date_str: str = "",
    start_iso: str = "",
    end_iso: str = "",
    sample: str = "",
) -> Dict[str, str]:
    """Generate deep-link URLs that auto-load the exact selection in every specialized tab."""
    q_parts: List[Tuple[str, str]] = []
    fids = [str(x).strip() for x in file_ids if str(x).strip()]
    pids = [str(int(x)) for x in packet_ids if x is not None]
    sids = [str(x).strip() for x in stations if str(x).strip()]

    if fids:
        q_parts.append(("file_ids", ",".join(fids[:40])))
    if pids:
        q_parts.append(("packet_ids", ",".join(pids[:40])))
    if not fids and not pids:
        if sids:
            q_parts.append(("stations", ",".join(sids[:20])))
        if date_str:
            q_parts.append(("date", date_str))
        if start_iso:
            q_parts.append(("start", start_iso))
        if end_iso:
            q_parts.append(("end", end_iso))
    if sample and not fids and not pids:
        q_parts.append(("sample", sample))

    qs = urlencode(q_parts)
    suffix = f"?{qs}" if qs else ""

    inspect_q: List[Tuple[str, str]] = []
    if fids:
        inspect_q.append(("file_id", fids[0]))
    elif pids:
        inspect_q.append(("packet_id", pids[0]))
    elif sample:
        inspect_q.append(("sample", sample))
    inspect_suffix = f"?{urlencode(inspect_q)}" if inspect_q else ""

    cal_q: List[Tuple[str, str]] = []
    if date_str:
        cal_q.append(("date", date_str[:10]))
    elif start_iso and len(start_iso) >= 10:
        cal_q.append(("date", start_iso[:10]))
    if sids:
        cal_q.append(("stations", ",".join(sids[:20])))
    cal_suffix = f"?{urlencode(cal_q)}" if cal_q else ""

    map_q: List[Tuple[str, str]] = []
    if sids:
        map_q.append(("stations", ",".join(sids[:20])))
    if date_str:
        map_q.append(("date", date_str))
    map_suffix = f"?{urlencode(map_q)}" if map_q else ""

    return {
        "analysis": f"/analysis/{suffix}",
        "nextgen": f"/nextgen/{suffix}",
        "enhancer": f"/audio-enhancer/{suffix}",
        "selective": f"/selective-studio/{suffix}",
        "map": f"/map/{map_suffix}",
        "inspect": f"/inspect/{inspect_suffix}",
        "calendar": f"/calendar/{cal_suffix}",
        "ml_studio": f"/ml-studio/{suffix}",
        "passive": "/passive-ingest/" + (f"?station_id={sids[0]}" if len(sids) == 1 else ""),
    }


def _match_packet_for_meta(
    meta: AudioPacketMetadata,
    pkts_by_key: Dict[Tuple[str, int], ProcessedPacket],
    pkts_by_name: Dict[str, ProcessedPacket],
) -> Optional[ProcessedPacket]:
    sec_key = (str(meta.station_id), int(round(meta.epoch_s)))
    if sec_key in pkts_by_key:
        return pkts_by_key[sec_key]
    for delta in (-1, 1):
        alt = (str(meta.station_id), sec_key[1] + delta)
        if alt in pkts_by_key:
            return pkts_by_key[alt]
    if meta.filename in pkts_by_name:
        return pkts_by_name[meta.filename]
    stem = Path(meta.filename).stem
    if stem in pkts_by_name:
        return pkts_by_name[stem]
    return None


def _index_packets_light() -> Tuple[Dict[Tuple[str, int], ProcessedPacket], Dict[str, ProcessedPacket], List[ProcessedPacket]]:
    pkts = list(
        ProcessedPacket.objects.select_related("transcript")
        .order_by("-packet_start_utc")[:1500]
    )
    by_key: Dict[Tuple[str, int], ProcessedPacket] = {}
    by_name: Dict[str, ProcessedPacket] = {}
    for pkt in pkts:
        sec = int(round((pkt.packet_start_epoch_us or 0) / 1e6))
        if pkt.station_id and sec > 0:
            by_key.setdefault((str(pkt.station_id), sec), pkt)
        if pkt.original_filename:
            by_name.setdefault(pkt.original_filename, pkt)
        if pkt.canonical_stem:
            by_name.setdefault(pkt.canonical_stem, pkt)
            by_name.setdefault(f"{pkt.canonical_stem}.rdvxm", pkt)
        if pkt.rdvxm_relpath:
            by_name.setdefault(Path(pkt.rdvxm_relpath).name, pkt)
    return by_key, by_name, pkts


def resolve_unified_targets(
    file_ids: Sequence[str] = (),
    packet_ids: Sequence[int] = (),
    extracted_ids: Sequence[int] = (),
    sample: str = "",
    filename: str = "",
    stations: Sequence[str] = (),
    date: str = "",
    start: Any = None,
    end: Any = None,
    latest: int = 0,
    max_items: int = 24,
    refresh_catalog: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Resolve a unified, deduplicated list of RedVox packet targets from any selector combination.
    Returns ``(items, total_matched)`` where each item has:
    ``path, filename, file_id, packet_id, meta, packet, station_id, start_s``.
    """
    if refresh_catalog:
        audio_catalog.scan_catalog(force=True)
    else:
        audio_catalog.ensure_scanned()

    cat_items = audio_catalog.all_items()
    cat_by_id = {m.file_id: m for m in cat_items}
    cat_by_path: Dict[str, AudioPacketMetadata] = {}
    cat_by_name: Dict[str, AudioPacketMetadata] = {}
    cat_by_key: Dict[Tuple[str, int], AudioPacketMetadata] = {}
    for m in cat_items:
        try:
            cat_by_path[str(m.file_path.resolve())] = m
        except OSError:
            pass
        cat_by_name.setdefault(m.filename, m)
        cat_by_name.setdefault(Path(m.filename).stem, m)
        cat_by_key.setdefault((str(m.station_id), int(round(m.epoch_s))), m)

    pkts_by_key, pkts_by_name, all_pkts = _index_packets_light()
    allowed_roots = _allowed_external_roots()

    results: List[Dict[str, Any]] = []
    seen_keys: set = set()

    def _add_entry(
        path: Optional[Path] = None,
        fname: str = "",
        meta: Optional[AudioPacketMetadata] = None,
        pkt: Optional[ProcessedPacket] = None,
    ) -> None:
        if meta is not None and pkt is None:
            pkt = _match_packet_for_meta(meta, pkts_by_key, pkts_by_name)
        if pkt is not None and meta is None:
            p_disk = path or resolve_packet_rdvxm_path(pkt, allowed_roots=allowed_roots)
            if p_disk is not None:
                try:
                    meta = cat_by_path.get(str(p_disk.resolve()))
                except OSError:
                    meta = None
                if meta is None:
                    meta = cat_by_id.get(make_file_id(p_disk))
            if meta is None and pkt.station_id and pkt.packet_start_epoch_us:
                sec = int(round(pkt.packet_start_epoch_us / 1e6))
                meta = cat_by_key.get((str(pkt.station_id), sec))
            if meta is None and pkt.original_filename:
                meta = cat_by_name.get(pkt.original_filename)
            if path is None:
                path = p_disk
        if path is None and meta is not None and meta.file_path.exists():
            path = meta.file_path
        if not fname:
            if meta is not None:
                fname = meta.filename
            elif pkt is not None:
                fname = pkt.original_filename or (Path(pkt.rdvxm_relpath).name if pkt.rdvxm_relpath else f"{pkt.canonical_stem}.rdvxm")
            elif path is not None:
                fname = path.name
            else:
                fname = "unknown.rdvxm"

        fid = meta.file_id if meta is not None else ""
        pid = pkt.id if pkt is not None else None
        sid = str(
            (pkt.station_id if pkt is not None and pkt.station_id else "")
            or (meta.station_id if meta is not None else "")
        )
        start_s = 0.0
        if pkt is not None and pkt.packet_start_epoch_us:
            start_s = pkt.packet_start_epoch_us / 1e6
        elif meta is not None:
            start_s = float(meta.epoch_s or 0.0)

        dedup_key = (
            f"p:{pid}" if pid is not None
            else (f"f:{fid}" if fid else (f"path:{path.resolve()}" if path is not None and path.exists() else f"n:{fname}"))
        )
        if dedup_key in seen_keys:
            return
        seen_keys.add(dedup_key)
        results.append({
            "path": path,
            "filename": fname,
            "file_id": fid,
            "packet_id": pid,
            "meta": meta,
            "packet": pkt,
            "station_id": sid,
            "start_s": start_s,
        })

    explicit = False

    # 1. Explicit file_ids
    for fid in _split_csv(file_ids):
        explicit = True
        m = cat_by_id.get(fid)
        if m is None:
            audio_catalog.scan_catalog(force=True)
            m = audio_catalog.get_metadata_by_id(fid)
            if m is not None:
                cat_by_id[fid] = m
        if m is not None:
            _add_entry(meta=m)

    # 2. Explicit packet_ids
    pid_list = _parse_int_list(packet_ids)
    if pid_list:
        explicit = True
        pkt_map = {
            p.id: p
            for p in ProcessedPacket.objects.select_related("transcript").filter(id__in=pid_list)
        }
        for pid in pid_list:
            pkt = pkt_map.get(pid)
            if pkt is not None:
                _add_entry(pkt=pkt)

    # 3. Explicit extracted_ids (DeviceExtractedFile ledger rows)
    eid_list = _parse_int_list(extracted_ids)
    if eid_list:
        explicit = True
        ef_map = {
            ef.id: ef
            for ef in DeviceExtractedFile.objects.select_related("processed_packet").filter(id__in=eid_list)
        }
        for eid in eid_list:
            ef = ef_map.get(eid)
            if ef is None:
                continue
            if ef.processed_packet is not None:
                _add_entry(pkt=ef.processed_packet)
            else:
                ep = _safe_media_path(ef.local_relpath or "")
                m = cat_by_name.get(ef.filename)
                if ep is not None:
                    try:
                        m = cat_by_path.get(str(ep.resolve())) or m
                    except OSError:
                        pass
                pkt = pkts_by_name.get(ef.filename)
                if pkt is not None or m is not None or ep is not None:
                    _add_entry(path=ep, fname=ef.filename, meta=m, pkt=pkt)

    # 4. Bundled sample
    if sample:
        explicit = True
        from .views import _resolve_sample_file_path
        sp = _resolve_sample_file_path(str(sample).strip())
        if sp is not None:
            try:
                m = cat_by_path.get(str(sp.resolve()))
            except OSError:
                m = None
            _add_entry(path=sp, fname=sp.name, meta=m)

    # 5. Filename lookup
    if filename:
        explicit = True
        fn = Path(str(filename).strip()).name
        m = cat_by_name.get(fn) or cat_by_name.get(Path(fn).stem)
        pkt = pkts_by_name.get(fn) or pkts_by_name.get(Path(fn).stem)
        if m is not None or pkt is not None:
            _add_entry(fname=fn, meta=m, pkt=pkt)
        else:
            ef = DeviceExtractedFile.objects.select_related("processed_packet").filter(filename=fn).first()
            if ef is not None:
                _add_entry(
                    path=_safe_media_path(ef.local_relpath or ""),
                    fname=ef.filename,
                    pkt=ef.processed_packet,
                )

    # 6. Filter by stations / date / start / end
    sid_filter = set(_split_csv(stations))
    start_s = parse_time_param(start)
    end_s = parse_time_param(end)
    d_start, d_end = _date_bounds_epoch(date)
    if start_s is None and d_start is not None:
        start_s = d_start
    if end_s is None and d_end is not None:
        end_s = d_end

    has_range_filter = bool(sid_filter or start_s is not None or end_s is not None)
    if has_range_filter and not explicit:
        explicit = True
        for pkt in all_pkts:
            t_s = (pkt.packet_start_epoch_us or 0) / 1e6
            if sid_filter and str(pkt.station_id) not in sid_filter:
                continue
            if start_s is not None and t_s < start_s:
                continue
            if end_s is not None and t_s > end_s:
                continue
            _add_entry(pkt=pkt)
        for m in cat_items:
            if sid_filter and str(m.station_id) not in sid_filter:
                continue
            if start_s is not None and m.epoch_s < start_s:
                continue
            if end_s is not None and m.epoch_s > end_s:
                continue
            _add_entry(meta=m)
        results.sort(key=lambda r: (r["start_s"], r["filename"]))

    # 7. Latest N fallback (newest first!)
    if not explicit and latest and latest > 0:
        for pkt in all_pkts:
            _add_entry(pkt=pkt)
        for m in cat_items:
            _add_entry(meta=m)
        # Prefer recently ingested packets, then newest recording timestamp
        def _sort_latest(item: Dict[str, Any]) -> Tuple[float, int, str]:
            pkt = item["packet"]
            proc_ts = pkt.processed_at.timestamp() if (pkt is not None and pkt.processed_at) else 0.0
            return (max(item["start_s"], proc_ts if item["start_s"] <= 0 else item["start_s"]), item["packet_id"] or 0, item["filename"])
        results.sort(key=_sort_latest, reverse=True)
        total = len(results)
        cap = min(max_items, max(1, int(latest)))
        chosen = results[:cap]
        chosen.sort(key=lambda r: (r["start_s"], r["filename"]))
        return chosen, total

    total = len(results)
    if max_items and len(results) > max_items:
        results = results[:max_items]
    return results, total


def _serialize_recent_item(
    entry: Dict[str, Any],
    by_station: Dict[str, Dict[str, Any]],
    date_fmt: str,
) -> Dict[str, Any]:
    pkt: Optional[ProcessedPacket] = entry["packet"]
    meta: Optional[AudioPacketMetadata] = entry["meta"]
    fid = entry["file_id"]
    pid = entry["packet_id"]
    fname = entry["filename"]
    sid = entry["station_id"] or "Unknown"
    start_s = entry["start_s"]
    start_iso = (
        pkt.packet_start_utc.isoformat()
        if pkt is not None and pkt.packet_start_utc
        else (meta.dt.isoformat() if meta is not None else "")
    )
    fallback_dev = (
        pkt.device_label
        if pkt is not None
        else (
            " ".join(x for x in (meta.make, meta.model) if x and x != "n/a")
            if meta is not None
            else ""
        )
    )
    dev = device_info_for_station(sid, by_station, fallback_label=fallback_dev)
    duration_s = round(
        float(pkt.duration_s if pkt is not None else (meta.duration_s if meta is not None else 0.0)),
        3,
    )
    sr = round(
        float(pkt.sample_rate_hz if pkt is not None else (meta.sample_rate_hz if meta is not None else 0.0)),
        2,
    )
    has_audio = bool(pkt.has_audio if pkt is not None else (meta is not None and meta.num_samples > 0))
    stream_url = (
        f"/api/audio/stream/{fid}/"
        if fid
        else (f"/api/passive/packets/{pid}/artifact/wav/" if (pid and pkt and pkt.wav_relpath) else "")
    )
    download_wav_url = (
        f"/api/audio/download/{fid}/"
        if fid
        else (f"/api/passive/packets/{pid}/artifact/wav/?download=1" if (pid and pkt and pkt.wav_relpath) else "")
    )
    download_rdvxm_url = (
        f"/api/passive/packets/{pid}/artifact/rdvxm/?download=1"
        if (pid and pkt and (pkt.rdvxm_relpath or pkt.external_source_path))
        else (f"/api/audio/bulk_download/?track_ids={fid}&mode=zip_raw" if fid else "")
    )
    pdf_url = (
        f"/api/report/holistic_pdf/?scope=file&file_id={fid}"
        if fid
        else (f"/api/report/holistic_pdf/?scope=file&packet_id={pid}" if pid else "")
    )
    transcript_obj = getattr(pkt, "transcript", None) if pkt is not None else None
    date_part = start_iso[:10] if len(start_iso) >= 10 else ""
    links = build_tab_links(
        file_ids=[fid] if fid else (),
        packet_ids=[pid] if pid else (),
        stations=[sid] if sid and sid != "Unknown" else (),
        date_str=date_part,
        start_iso=start_iso,
    )
    return {
        "file_id": fid,
        "packet_id": pid,
        "filename": fname,
        "canonical_stem": pkt.canonical_stem if pkt is not None else Path(fname).stem,
        "station_id": sid,
        "device_display_name": dev["display_name"],
        "device_color": dev["color_hex"],
        "platform": dev.get("platform", "android"),
        "api_version": (pkt.api_version if pkt is not None else (meta.api_version if meta is not None else "API 1000")),
        "source": (pkt.source if pkt is not None else (meta.source if meta is not None else "local")),
        "start_epoch_s": round(start_s, 3),
        "start_iso": start_iso,
        "date": date_part,
        "formatted_ts": format_timestamp_with_pattern(start_s or fname, date_fmt),
        "duration_s": duration_s,
        "sample_rate_hz": sr,
        "has_audio": has_audio,
        "sensor_count": int(pkt.sensor_count if pkt is not None else 0),
        "has_transcript": bool(transcript_obj and transcript_obj.full_text),
        "speaker_count": int(transcript_obj.speaker_count if transcript_obj else 0),
        "audio_rms_db": pkt.audio_rms_db if pkt is not None else None,
        "dominant_freq_hz": pkt.dominant_freq_hz if pkt is not None else None,
        "latitude": pkt.latitude if pkt is not None else None,
        "longitude": pkt.longitude if pkt is not None else None,
        "altitude_m": pkt.altitude_m if pkt is not None else None,
        "stream_url": stream_url,
        "download_wav_url": download_wav_url,
        "download_rdvxm_url": download_rdvxm_url,
        "pdf_url": pdf_url,
        "links": links,
    }


# ---------------------------------------------------------------------------------------------
# Django API Endpoints
# ---------------------------------------------------------------------------------------------


@require_GET
def api_workspace_state(request):
    """
    Lightweight workspace snapshot & revision token polled by ``workspace_hub.js``
    to auto-refresh charts, waveforms, calendars, and tables whenever new RedVox data
    is extracted from a device, imported from disk, or pulled from the Cloud API.
    """
    force_refresh = _as_bool(request.GET.get("refresh"), default=False)
    try:
        limit = min(200, max(0, int(request.GET.get("limit", 40))))
    except (TypeError, ValueError):
        limit = 40

    try:
        audio_catalog.scan_catalog(force=force_refresh)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Workspace catalog scan note: %s", exc)

    cat_items = audio_catalog.all_items()
    cat_count = len(cat_items)
    latest_cat_epoch = max((float(m.epoch_s or 0.0) for m in cat_items), default=0.0)

    pkt_agg = ProcessedPacket.objects.aggregate(max_id=Max("id"), max_proc=Max("processed_at"))
    proc_count = ProcessedPacket.objects.count()
    latest_pkt_id = pkt_agg.get("max_id") or 0
    latest_proc_dt = pkt_agg.get("max_proc")
    latest_proc_iso = latest_proc_dt.isoformat() if latest_proc_dt else ""
    ext_count = DeviceExtractedFile.objects.count()

    rev_raw = f"{proc_count}|{latest_pkt_id}|{latest_proc_iso}|{ext_count}|{cat_count}|{int(latest_cat_epoch)}"
    revision = hashlib.sha1(rev_raw.encode("utf-8")).hexdigest()[:16]

    # Fast path when caller only wants to check revision delta
    if _as_bool(request.GET.get("light"), default=False):
        return JsonResponse({
            "success": True,
            "revision": revision,
            "processed_count": proc_count,
            "extracted_count": ext_count,
            "catalog_count": cat_count,
            "latest_packet_id": latest_pkt_id or None,
            "latest_ingested_utc": latest_proc_iso or None,
        })

    by_station, devices_list = build_device_lookup()
    date_fmt = get_active_date_format()

    pkts_by_key, pkts_by_name, all_pkts = _index_packets_light()
    cat_by_key = {(str(m.station_id), int(round(m.epoch_s))): m for m in cat_items}
    cat_by_name = {m.filename: m for m in cat_items}

    merged: List[Dict[str, Any]] = []
    seen: set = set()
    for pkt in all_pkts:
        sec = int(round((pkt.packet_start_epoch_us or 0) / 1e6))
        m = cat_by_key.get((str(pkt.station_id), sec)) or cat_by_name.get(pkt.original_filename or "")
        key = f"p:{pkt.id}"
        if key in seen:
            continue
        seen.add(key)
        merged.append({
            "path": None,
            "filename": (m.filename if m else (pkt.original_filename or f"{pkt.canonical_stem}.rdvxm")),
            "file_id": m.file_id if m else "",
            "packet_id": pkt.id,
            "meta": m,
            "packet": pkt,
            "station_id": pkt.station_id,
            "start_s": (pkt.packet_start_epoch_us or 0) / 1e6,
            "sort_ts": max(
                (pkt.packet_start_epoch_us or 0) / 1e6,
                pkt.processed_at.timestamp() if pkt.processed_at else 0.0,
            ),
        })

    matched_fids = {x["file_id"] for x in merged if x["file_id"]}
    matched_keys = {(str(x["station_id"]), int(round(x["start_s"]))) for x in merged if x["station_id"] and x["start_s"] > 0}
    for m in cat_items:
        if m.file_id in matched_fids:
            continue
        if (str(m.station_id), int(round(m.epoch_s))) in matched_keys:
            continue
        merged.append({
            "path": m.file_path,
            "filename": m.filename,
            "file_id": m.file_id,
            "packet_id": None,
            "meta": m,
            "packet": None,
            "station_id": m.station_id,
            "start_s": float(m.epoch_s or 0.0),
            "sort_ts": float(m.epoch_s or 0.0),
        })

    merged.sort(key=lambda x: (x["start_s"], x["packet_id"] or 0, x["filename"]), reverse=True)

    # Per-station packet counts & available dates
    station_counts: Dict[str, int] = {}
    date_counts: Dict[str, int] = {}
    for item in merged:
        sid = str(item["station_id"] or "")
        if sid:
            station_counts[sid] = station_counts.get(sid, 0) + 1
        if item["start_s"] > 0:
            ds = datetime.fromtimestamp(item["start_s"], tz=dt_tz.utc).strftime("%Y-%m-%d")
            date_counts[ds] = date_counts.get(ds, 0) + 1

    for dev in devices_list:
        dev["packet_count"] = sum(station_counts.get(str(s), 0) for s in dev.get("station_ids") or [])

    recent_serialized = [_serialize_recent_item(e, by_station, date_fmt) for e in merged[:limit]] if limit > 0 else []
    newest = recent_serialized[0] if recent_serialized else None

    return JsonResponse({
        "success": True,
        "revision": revision,
        "processed_count": proc_count,
        "extracted_count": ext_count,
        "catalog_count": cat_count,
        "total_files": len(merged),
        "latest_packet_id": latest_pkt_id or None,
        "latest_file_id": newest["file_id"] if newest else None,
        "latest_filename": newest["filename"] if newest else None,
        "latest_date": newest["date"] if newest else None,
        "latest_station_id": newest["station_id"] if newest else None,
        "latest_ingested_utc": latest_proc_iso or None,
        "date_format": date_fmt,
        "devices": devices_list,
        "dates_available": [{"date": d, "count": c} for d, c in sorted(date_counts.items(), reverse=True)[:90]],
        "recent_files": recent_serialized,
    })


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_workspace_inspect_bundle(request):
    """
    Resolve a single file, multi-file group, or date range into a unified payload powering
    the global File & Group Explorer drawer (audio streams, waveform peaks, tabular metadata,
    sensor stats, diarized transcripts, sound labels, export links, and tab deep links).
    """
    params = parse_request_params(request)
    try:
        max_files = min(50, max(1, int(params.get("max_files") or 16)))
    except (TypeError, ValueError):
        max_files = 16
    try:
        latest = int(params.get("latest") or 0)
    except (TypeError, ValueError):
        latest = 0
    include_peaks = _as_bool(params.get("include_peaks"), default=True)

    entries, total_matched = resolve_unified_targets(
        file_ids=_split_csv(params.get("file_ids") or params.get("file_id")),
        packet_ids=_parse_int_list(params.get("packet_ids") or params.get("packet_id")),
        extracted_ids=_parse_int_list(params.get("extracted_ids") or params.get("extracted_id")),
        sample=str(params.get("sample") or "").strip(),
        filename=str(params.get("filename") or "").strip(),
        stations=_split_csv(params.get("stations") or params.get("station_id")),
        date=str(params.get("date") or "").strip(),
        start=params.get("start"),
        end=params.get("end"),
        latest=latest,
        max_items=max_files,
        refresh_catalog=_as_bool(params.get("refresh"), default=False),
    )

    if not entries:
        return JsonResponse({
            "success": True,
            "empty": True,
            "total_matched": 0,
            "returned_count": 0,
            "label": "No matching RedVox recordings",
            "files": [],
            "exports": {},
            "links": build_tab_links(),
        })

    by_station, _ = build_device_lookup()
    date_fmt = get_active_date_format()
    sample_param = str(params.get("sample") or "").strip()

    detailed_files: List[Dict[str, Any]] = []
    all_fids: List[str] = []
    all_pids: List[int] = []
    all_sids: List[str] = []
    total_dur = 0.0

    for idx, entry in enumerate(entries):
        base = _serialize_recent_item(entry, by_station, date_fmt)
        pkt: Optional[ProcessedPacket] = entry["packet"]
        meta: Optional[AudioPacketMetadata] = entry["meta"]
        path: Optional[Path] = entry["path"]

        if base["file_id"]:
            all_fids.append(base["file_id"])
        if base["packet_id"] is not None:
            all_pids.append(base["packet_id"])
        if base["station_id"] and base["station_id"] != "Unknown" and base["station_id"] not in all_sids:
            all_sids.append(base["station_id"])
        total_dur += float(base["duration_s"] or 0.0)

        # Fast waveform envelope peaks for first 4 files (keeps bundle response snappy & low-RAM)
        peaks: List[float] = []
        if include_peaks and idx < 4 and meta is not None and meta.num_samples > 0:
            try:
                peaks = [round(float(v), 4) for v in get_waveform_peaks(meta, num_points=180)]
            except Exception:  # noqa: BLE001
                peaks = []

        # Sensor rows (prefer persisted SensorReadingRecord; fallback to packet sensor_summary or light parse)
        sensors: List[Dict[str, Any]] = []
        if pkt is not None:
            for sr_obj in pkt.sensor_records.all().order_by("sensor_type"):
                st = sr_obj.stats_json or {}
                sensors.append({
                    "sensor_type": sr_obj.sensor_type,
                    "sensor_name": sr_obj.sensor_type.replace("_", " ").title(),
                    "unit": sr_obj.unit or "",
                    "sample_rate_hz": round(float(sr_obj.sample_rate_hz or 0.0), 2),
                    "sample_count": int(sr_obj.sample_count or 0),
                    "min": st.get("min"),
                    "max": st.get("max"),
                    "mean": st.get("mean"),
                    "std": st.get("std"),
                    "rms": st.get("rms"),
                })
            if not sensors and isinstance(pkt.sensor_summary, dict):
                for stype, sinfo in sorted(pkt.sensor_summary.items()):
                    if isinstance(sinfo, dict):
                        st = sinfo.get("stats") or sinfo
                        sensors.append({
                            "sensor_type": stype,
                            "sensor_name": stype.replace("_", " ").title(),
                            "unit": sinfo.get("unit", ""),
                            "sample_rate_hz": round(float(sinfo.get("sample_rate_hz") or 0.0), 2),
                            "sample_count": int(sinfo.get("sample_count") or 0),
                            "min": st.get("min"),
                            "max": st.get("max"),
                            "mean": st.get("mean"),
                            "std": st.get("std"),
                            "rms": st.get("rms"),
                        })
        elif idx < 2 and path is not None and path.exists() and path.suffix.lower() in (".rdvxm", ".rdvxz"):
            try:
                from .holistic_processor import extract_holistic_packet_data
                hol = extract_holistic_packet_data(path)
                for rec in (hol.get("sensor_records") or []):
                    st = rec.get("stats") or {}
                    stype = str(rec.get("sensor_type") or "")
                    sensors.append({
                        "sensor_type": stype,
                        "sensor_name": stype.replace("_", " ").title(),
                        "unit": rec.get("unit", ""),
                        "sample_rate_hz": round(float(rec.get("sample_rate_hz") or 0.0), 2),
                        "sample_count": int(rec.get("sample_count") or 0),
                        "min": st.get("min"),
                        "max": st.get("max"),
                        "mean": st.get("mean"),
                        "std": st.get("std"),
                        "rms": st.get("rms"),
                    })
                if base["latitude"] is None:
                    base["latitude"] = hol.get("latitude")
                    base["longitude"] = hol.get("longitude")
                    base["altitude_m"] = hol.get("altitude_m")
                base["sensor_count"] = len(sensors)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Bundle fallback parse note for %s: %s", base["filename"], exc)

        # Enrich any kPa pressure sensor rows with ISO 1683 / IEC 61672-1 dynamic dB SPL metrics
        from .spl_metrology_engine import summarize_pressure_stats_to_spl
        pressure_spl_summary = None
        for s_row in sensors:
            if s_row.get("sensor_type") == "pressure" or str(s_row.get("unit") or "").lower() == "kpa":
                spl_s = summarize_pressure_stats_to_spl(
                    s_row.get("mean"), s_row.get("std"), s_row.get("min"), s_row.get("max")
                )
                s_row["spl_metrics"] = spl_s
                if pressure_spl_summary is None:
                    pressure_spl_summary = spl_s

        # Transcript & sound labels
        transcript_data: Optional[Dict[str, Any]] = None
        sound_annotations: List[Dict[str, Any]] = []
        if pkt is not None:
            tr: Optional[AudioTranscript] = getattr(pkt, "transcript", None)
            if tr is not None:
                transcript_data = {
                    "engine": tr.engine,
                    "diarization_engine": tr.diarization_engine,
                    "language": tr.language,
                    "full_text": tr.full_text,
                    "word_count": tr.word_count,
                    "speaker_count": tr.speaker_count,
                    "speakers": tr.speakers_json or [],
                    "segments": (tr.segments_json or [])[:120],
                    "top_sound_labels": tr.sound_labels_json or [],
                }
            sound_annotations = [
                {
                    "label": a.label,
                    "confidence": round(float(a.confidence or 0.0), 3),
                    "start_s": round(float(a.start_s or 0.0), 2),
                    "end_s": round(float(a.end_s or 0.0), 2),
                    "speaker": a.speaker or "",
                    "source": a.source or "",
                }
                for a in pkt.sound_annotations.all().order_by("start_s", "-confidence")[:80]
            ]

        artifact_urls = {
            "stream_wav": base["stream_url"],
            "download_wav": base["download_wav_url"],
            "download_rdvxm": base["download_rdvxm_url"],
            "sensors_json": (
                f"/api/passive/packets/{pkt.id}/artifact/sensors_json/"
                if (pkt and pkt.sensors_json_relpath) else ""
            ),
            "transcript_txt": (
                f"/api/passive/packets/{pkt.id}/artifact/transcript_txt/"
                if (pkt and pkt.transcript_txt_relpath) else ""
            ),
            "transcript_json": (
                f"/api/passive/packets/{pkt.id}/artifact/transcript_json/"
                if (pkt and pkt.transcript_json_relpath) else ""
            ),
            "pdf": base["pdf_url"],
        }

        detailed_files.append({
            **base,
            "sha256_hash": (pkt.sha256_hash if pkt else ""),
            "file_size_bytes": int(meta.file_size_bytes if meta else (path.stat().st_size if (path and path.exists()) else 0)),
            "waveform_peaks": peaks,
            "sensors": sensors,
            "pressure_spl": pressure_spl_summary,
            "transcript": transcript_data,
            "sound_annotations": sound_annotations,
            "artifact_urls": artifact_urls,
        })

    # Human-friendly title & group-level export URLs
    start_isos = [f["start_iso"] for f in detailed_files if f["start_iso"]]
    if len(detailed_files) == 1:
        label = detailed_files[0]["filename"]
    else:
        date_tag = str(params.get("date") or "").strip()
        if not date_tag and start_isos:
            d0, d1 = start_isos[0][:10], start_isos[-1][:10]
            date_tag = d0 if d0 == d1 else f"{d0} → {d1}"
        label = f"{total_matched} recording(s)" + (f" — {date_tag}" if date_tag else "")

    fids_csv = ",".join(all_fids[:40])
    sel_qs = urlencode([("file_ids", fids_csv)]) if all_fids else urlencode([
        k_v for k_v in (
            ("preset", "all"),
            ("stations", ",".join(all_sids)),
            ("date", str(params.get("date") or "").strip()),
        ) if k_v[1]
    ])
    pdf_url = (
        f"/api/report/holistic_pdf/?scope=file&file_id={all_fids[0]}"
        if len(all_fids) == 1
        else f"/api/report/holistic_pdf/?scope=range&{sel_qs}"
    )

    exports = {
        "wav_single": detailed_files[0]["download_wav_url"] if len(detailed_files) == 1 else "",
        "rdvxm_single": detailed_files[0]["download_rdvxm_url"] if len(detailed_files) == 1 else "",
        "wav_merged": f"/api/audio/continuous/?track_ids={fids_csv}&gap_mode=skip&download=1" if all_fids else "",
        "zip_wav": f"/api/audio/bulk_download/?track_ids={fids_csv}&mode=zip_wav" if all_fids else "",
        "zip_both": f"/api/audio/bulk_download/?track_ids={fids_csv}&mode=zip_both" if all_fids else "",
        "zip_raw": f"/api/audio/bulk_download/?track_ids={fids_csv}&mode=zip_raw" if all_fids else "",
        "csv": f"/api/redpandas/export/?dataset=master&format=csv&{sel_qs}",
        "xlsx": f"/api/redpandas/export/?dataset=master&format=xlsx&{sel_qs}",
        "parquet": f"/api/redpandas/export/?dataset=master&format=parquet&{sel_qs}",
        "json": f"/api/redpandas/export/?dataset=master&format=json&{sel_qs}",
        "pdf": pdf_url,
        "kml": f"/api/gis/kml_export/?format=kml&{sel_qs}",
        "bundle_zip": f"/api/selective/bundle/?{sel_qs}",
    }

    links = build_tab_links(
        file_ids=all_fids,
        packet_ids=all_pids,
        stations=all_sids,
        date_str=str(params.get("date") or "").strip() or (start_isos[0][:10] if start_isos else ""),
        start_iso=start_isos[0] if start_isos else "",
        end_iso=start_isos[-1] if start_isos else "",
        sample=sample_param if not all_fids and not all_pids else "",
    )

    # Cap analysis-preview file_ids/packet_ids to 4 to protect 512 MB Railway RAM
    analysis_preview_params: Dict[str, Any] = {}
    if all_fids:
        analysis_preview_params["file_ids"] = all_fids[:4]
    elif all_pids:
        analysis_preview_params["packet_ids"] = all_pids[:4]
    elif sample_param:
        analysis_preview_params["sample"] = sample_param

    return JsonResponse({
        "success": True,
        "empty": False,
        "label": label,
        "total_matched": total_matched,
        "returned_count": len(detailed_files),
        "truncated": total_matched > len(detailed_files),
        "total_duration_s": round(total_dur, 3),
        "stations": all_sids,
        "file_ids": all_fids,
        "packet_ids": all_pids,
        "date_range": {
            "start_iso": start_isos[0] if start_isos else None,
            "end_iso": start_isos[-1] if start_isos else None,
        },
        "merged_stream_url": (
            f"/api/audio/continuous/?track_ids={fids_csv}&gap_mode=skip"
            if len(all_fids) > 1
            else (detailed_files[0]["stream_url"] if detailed_files else "")
        ),
        "analysis_preview_params": analysis_preview_params,
        "exports": exports,
        "links": links,
        "files": detailed_files,
    })
