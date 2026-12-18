"""
Unified Fixed-Color Device Registry, Colour-Coded Availability Calendar, and
Timestamp-Adjusted Side-by-Side Overlapping Comparison Engine.

Every physical RedVox device / station is assigned a single deterministic, persistent
``color_hex`` stored in ``ConnectedMobileDevice`` so its color stays 100% consistent
across dates, sessions, charts, and restarts (while still allowing user customization
of both display name and hex color).
"""

from __future__ import annotations

import calendar as py_calendar
import logging
import math
import re
from datetime import date, datetime, timedelta, timezone as dt_tz
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audio_engine import AudioPacketMetadata, audio_catalog
from .device_sync_engine import _record_station_id, _upsert_device, assign_fixed_device_color
from .models import ConnectedMobileDevice, ProcessedPacket
from .multidevice_engine import (
    choose_common_sample_rate,
    extract_side_by_side_telemetry,
    find_aligned_windows,
    render_station_timeline,
)

logger = logging.getLogger(__name__)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def ensure_station_device(
    station_id: str,
    make: str = "",
    model: str = "",
    os_version: str = "",
    platform: str = "",
) -> ConnectedMobileDevice:
    """Return (or create) the persistent ``ConnectedMobileDevice`` carrying the fixed color for ``station_id``."""
    sid = str(station_id or "").strip()
    if sid:
        for dev in ConnectedMobileDevice.objects.all():
            if sid in (dev.station_ids_json or []) or dev.serial in (sid, f"st-{sid}"):
                dirty: List[str] = []
                if not dev.color_hex:
                    dev.color_hex = assign_fixed_device_color(dev.device_uid)
                    dirty.append("color_hex")
                if make and not dev.manufacturer:
                    dev.manufacturer = make
                    dirty.append("manufacturer")
                if model and not dev.model:
                    dev.model = model
                    dirty.append("model")
                if sid not in (dev.station_ids_json or []):
                    _record_station_id(dev, sid)
                    dirty.append("station_ids_json")
                if dirty:
                    dirty.append("updated_at")
                    dev.save(update_fields=dirty)
                return dev

    low = f"{make} {model} {os_version}".lower()
    plat = platform or ("ios" if ("apple" in low or "iphone" in low or "ipad" in low or "ios" in low) else "android")
    dev = _upsert_device(
        platform=plat,
        serial=f"st-{sid}" if sid else "unknown",
        transport="catalog",
        manufacturer=make,
        model=model,
        os_version=os_version,
        connection_state="disconnected",
    )
    if sid:
        _record_station_id(dev, sid)
        dev.save(update_fields=["station_ids_json", "updated_at"])
    return dev


def _collect_unified_spans(
    station_ids: Optional[Sequence[str]] = None,
    device_query: str = "",
    start_epoch_s: Optional[float] = None,
    end_epoch_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Merge packet availability spans from ``audio_catalog`` (including scan-in-place external
    libraries, uploads, samples, cloud) and ``ProcessedPacket`` DB rows, deduplicated by
    ``(station_id, round(start_s, 2))``.
    """
    audio_catalog.ensure_scanned()
    sid_filter = {str(s).strip() for s in (station_ids or []) if str(s).strip()}
    dq = (device_query or "").strip().lower()

    by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for m in audio_catalog.all_items():
        if sid_filter and m.station_id not in sid_filter:
            continue
        if start_epoch_s is not None and m.end_epoch_s <= start_epoch_s:
            continue
        if end_epoch_s is not None and m.epoch_s >= end_epoch_s:
            continue
        k = (m.station_id, int(round(m.epoch_s * 100)))
        by_key[k] = {
            "station_id": m.station_id,
            "file_id": m.file_id,
            "filename": m.filename,
            "start_s": float(m.epoch_s),
            "end_s": float(m.end_epoch_s),
            "duration_s": float(max(0.0, m.duration_s)),
            "make": m.make or "",
            "model": m.model or "",
            "os_version": "",
            "sample_rate_hz": float(m.sample_rate_hz),
            "source": m.source,
            "packet_id": None,
        }

    qs = ProcessedPacket.objects.all()
    if sid_filter:
        qs = qs.filter(station_id__in=list(sid_filter))
    if start_epoch_s is not None:
        qs = qs.filter(packet_end_utc__gte=datetime.fromtimestamp(start_epoch_s, tz=dt_tz.utc))
    if end_epoch_s is not None:
        qs = qs.filter(packet_start_utc__lte=datetime.fromtimestamp(end_epoch_s, tz=dt_tz.utc))

    for pkt in qs.only(
        "id", "station_id", "canonical_stem", "original_filename",
        "packet_start_epoch_us", "duration_s", "device_make", "device_model",
        "device_os", "sample_rate_hz", "source",
    ):
        s_s = float(pkt.packet_start_epoch_us) / 1e6
        dur = float(max(0.0, pkt.duration_s or 0.0))
        e_s = s_s + dur
        k = (pkt.station_id, int(round(s_s * 100)))
        if k in by_key:
            by_key[k]["packet_id"] = pkt.id
            if pkt.device_make and not by_key[k]["make"]:
                by_key[k]["make"] = pkt.device_make
            if pkt.device_model and not by_key[k]["model"]:
                by_key[k]["model"] = pkt.device_model
            if pkt.device_os:
                by_key[k]["os_version"] = pkt.device_os
        else:
            by_key[k] = {
                "station_id": pkt.station_id,
                "file_id": "",
                "filename": pkt.original_filename or f"{pkt.canonical_stem}.rdvxm",
                "start_s": s_s,
                "end_s": e_s,
                "duration_s": dur,
                "make": pkt.device_make or "",
                "model": pkt.device_model or "",
                "os_version": pkt.device_os or "",
                "sample_rate_hz": float(pkt.sample_rate_hz or 0.0),
                "source": pkt.source or "passive",
                "packet_id": pkt.id,
            }

    spans = sorted(by_key.values(), key=lambda x: (x["start_s"], x["station_id"]))
    if dq:
        reg_map = build_station_color_map()
        filtered = []
        for sp in spans:
            info = reg_map.get(sp["station_id"], {})
            hay = " ".join([
                sp["station_id"],
                sp["make"],
                sp["model"],
                info.get("display_name", ""),
                info.get("friendly_name", ""),
            ]).lower()
            if dq in hay:
                filtered.append(sp)
        spans = filtered
    return spans


def get_unified_device_registry(ensure_all: bool = True) -> List[Dict[str, Any]]:
    """
    Return the authoritative list of devices with fixed persistent ``color_hex``,
    editable friendly name, hardware metadata, station IDs, and availability statistics.
    """
    spans = _collect_unified_spans()
    stats_by_sid: Dict[str, Dict[str, Any]] = {}
    for sp in spans:
        sid = sp["station_id"]
        st = stats_by_sid.setdefault(
            sid,
            {
                "count": 0,
                "duration_s": 0.0,
                "first_s": sp["start_s"],
                "last_s": sp["end_s"],
                "make": "",
                "model": "",
                "os_version": "",
                "sources": set(),
            },
        )
        st["count"] += 1
        st["duration_s"] += sp["duration_s"]
        st["first_s"] = min(st["first_s"], sp["start_s"])
        st["last_s"] = max(st["last_s"], sp["end_s"])
        if sp["make"] and not st["make"]:
            st["make"] = sp["make"]
        if sp["model"] and not st["model"]:
            st["model"] = sp["model"]
        if sp["os_version"] and not st["os_version"]:
            st["os_version"] = sp["os_version"]
        st["sources"].add(sp["source"])

    if ensure_all:
        for sid, st in stats_by_sid.items():
            ensure_station_device(sid, make=st["make"], model=st["model"], os_version=st["os_version"])

    # Also ensure every existing ConnectedMobileDevice has a color
    out: List[Dict[str, Any]] = []
    for dev in ConnectedMobileDevice.objects.all().order_by("platform", "friendly_name", "folder_name"):
        if not dev.color_hex:
            dev.color_hex = assign_fixed_device_color(dev.device_uid)
            dev.save(update_fields=["color_hex", "updated_at"])
        sids = list(dev.station_ids_json or [])
        if dev.serial.startswith("st-") and dev.serial[3:] not in sids:
            sids.append(dev.serial[3:])
        pkt_count = 0
        dur_s = 0.0
        first_s = None
        last_s = None
        sources = set()
        for sid in sids:
            st = stats_by_sid.get(sid)
            if not st:
                continue
            pkt_count += st["count"]
            dur_s += st["duration_s"]
            first_s = st["first_s"] if first_s is None else min(first_s, st["first_s"])
            last_s = st["last_s"] if last_s is None else max(last_s, st["last_s"])
            sources.update(st["sources"])

        primary_sid = sids[0] if sids else (dev.serial[3:] if dev.serial.startswith("st-") else dev.serial)
        hw = " ".join(p for p in (dev.manufacturer, dev.model) if p and p.lower() != "unknown")
        display_name = dev.friendly_name or (f"{hw} ({primary_sid})" if hw else f"Station {primary_sid}")
        out.append({
            "id": dev.id,
            "device_uid": dev.device_uid,
            "station_id": primary_sid,
            "station_ids": sorted(set(sids)),
            "platform": dev.platform,
            "transport": dev.transport,
            "manufacturer": dev.manufacturer,
            "model": dev.model,
            "os_version": dev.os_version,
            "friendly_name": dev.friendly_name,
            "display_name": display_name,
            "folder_name": dev.folder_name,
            "color_hex": dev.color_hex,
            "connection_state": dev.connection_state,
            "redvox_installed": dev.redvox_installed,
            "packet_count": pkt_count,
            "duration_s": round(dur_s, 3),
            "first_utc": datetime.fromtimestamp(first_s, tz=dt_tz.utc).isoformat() if first_s is not None else None,
            "last_utc": datetime.fromtimestamp(last_s, tz=dt_tz.utc).isoformat() if last_s is not None else None,
            "sources": sorted(sources),
        })
    return out


def build_station_color_map() -> Dict[str, Dict[str, Any]]:
    """Map every ``station_id`` -> ``{device_id, device_uid, display_name, friendly_name, color_hex, platform, make, model}``."""
    mapping: Dict[str, Dict[str, Any]] = {}
    for item in get_unified_device_registry(ensure_all=False):
        for sid in item["station_ids"] or [item["station_id"]]:
            if sid and sid not in mapping:
                mapping[sid] = item
    return mapping


def update_device_appearance(device_id: int, friendly_name: Optional[str] = None, color_hex: Optional[str] = None) -> ConnectedMobileDevice:
    dev = ConnectedMobileDevice.objects.get(pk=device_id)
    dirty = ["updated_at"]
    if friendly_name is not None:
        dev.friendly_name = str(friendly_name).strip()[:160]
        dirty.append("friendly_name")
    if color_hex is not None:
        c = str(color_hex).strip()
        if _HEX_COLOR_RE.match(c):
            dev.color_hex = c.lower()
            dirty.append("color_hex")
    dev.save(update_fields=dirty)
    return dev


def _merge_intervals(intervals: Sequence[Tuple[float, float]], tol_s: float = 2.0) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + tol_s:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(a, b) for a, b in merged]


def _sweep_overlaps(spans: Sequence[Dict[str, Any]], gap_tol_s: float = 2.0) -> List[Dict[str, Any]]:
    """Fast sweep-line detecting every interval where 2+ distinct stations overlap."""
    events: List[Tuple[float, int, str]] = []
    by_sid: Dict[str, List[Tuple[float, float]]] = {}
    for sp in spans:
        by_sid.setdefault(sp["station_id"], []).append((sp["start_s"], max(sp["end_s"], sp["start_s"] + 0.01)))
    for sid, ivs in by_sid.items():
        for s, e in _merge_intervals(ivs, tol_s=gap_tol_s):
            events.append((s, 1, sid))
            events.append((e, -1, sid))
    events.sort(key=lambda x: (x[0], x[1]))
    active: Dict[str, int] = {}
    prev_t: Optional[float] = None
    windows: List[Dict[str, Any]] = []
    for t, delta, sid in events:
        if prev_t is not None and t > prev_t:
            present = sorted(k for k, v in active.items() if v > 0)
            if len(present) >= 2:
                if windows and windows[-1]["station_ids"] == present and abs(windows[-1]["end_s"] - prev_t) <= gap_tol_s:
                    windows[-1]["end_s"] = t
                    windows[-1]["duration_s"] = round(t - windows[-1]["start_s"], 3)
                else:
                    windows.append({
                        "station_ids": present,
                        "device_count": len(present),
                        "start_s": prev_t,
                        "end_s": t,
                        "duration_s": round(t - prev_t, 3),
                        "start_iso": datetime.fromtimestamp(prev_t, tz=dt_tz.utc).isoformat(),
                        "end_iso": datetime.fromtimestamp(t, tz=dt_tz.utc).isoformat(),
                    })
        active[sid] = active.get(sid, 0) + delta
        prev_t = t
    return windows


def build_calendar_payload(
    *,
    view_mode: str = "month",
    year: Optional[int] = None,
    month: Optional[int] = None,
    date_str: Optional[str] = None,
    station_ids: Optional[Sequence[str]] = None,
    device_query: str = "",
) -> Dict[str, Any]:
    registry = get_unified_device_registry(ensure_all=True)
    color_map: Dict[str, Dict[str, Any]] = {}
    for item in registry:
        for sid in item["station_ids"] or [item["station_id"]]:
            color_map[sid] = item

    all_spans = _collect_unified_spans(station_ids=station_ids, device_query=device_query)
    available_months_set = set()
    latest_dt: Optional[datetime] = None
    for sp in all_spans:
        dt = datetime.fromtimestamp(sp["start_s"], tz=dt_tz.utc)
        available_months_set.add(f"{dt.year:04d}-{dt.month:02d}")
        if latest_dt is None or dt > latest_dt:
            latest_dt = dt
    available_months = sorted(available_months_set, reverse=True)

    today = datetime.now(dt_tz.utc).date()
    if date_str:
        try:
            anchor = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
        except ValueError:
            anchor = latest_dt.date() if latest_dt else today
    elif year and month:
        anchor = date(int(year), max(1, min(12, int(month))), 1)
    elif latest_dt is not None:
        anchor = latest_dt.date()
    else:
        anchor = today

    view_mode = (view_mode or "month").strip().lower()
    if view_mode not in ("month", "week", "day"):
        view_mode = "month"

    def _dev_badge(sid: str) -> Dict[str, Any]:
        info = color_map.get(sid)
        if info:
            return {
                "device_id": info["id"],
                "station_id": sid,
                "display_name": info["display_name"],
                "color_hex": info["color_hex"],
                "platform": info["platform"],
            }
        return {
            "device_id": None,
            "station_id": sid,
            "display_name": f"Station {sid}",
            "color_hex": assign_fixed_device_color(f"station:{sid}"),
            "platform": "android",
        }

    # Build day summaries across requested range
    if view_mode == "month":
        _, num_days = py_calendar.monthrange(anchor.year, anchor.month)
        first_day = date(anchor.year, anchor.month, 1)
        last_day = date(anchor.year, anchor.month, num_days)
    elif view_mode == "week":
        first_day = anchor - timedelta(days=anchor.weekday())
        last_day = first_day + timedelta(days=6)
    else:
        first_day = anchor
        last_day = anchor

    range_start_s = datetime(first_day.year, first_day.month, first_day.day, tzinfo=dt_tz.utc).timestamp()
    range_end_s = datetime(last_day.year, last_day.month, last_day.day, 23, 59, 59, 999000, tzinfo=dt_tz.utc).timestamp() + 0.001

    range_spans = [sp for sp in all_spans if sp["end_s"] > range_start_s and sp["start_s"] < range_end_s]
    day_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for sp in range_spans:
        s_clamped = max(sp["start_s"], range_start_s)
        e_clamped = min(max(sp["end_s"], sp["start_s"] + 0.01), range_end_s)
        cur = datetime.fromtimestamp(s_clamped, tz=dt_tz.utc).date()
        end_d = datetime.fromtimestamp(max(s_clamped, e_clamped - 1e-3), tz=dt_tz.utc).date()
        while cur <= end_d:
            dk = cur.isoformat()
            d0 = datetime(cur.year, cur.month, cur.day, tzinfo=dt_tz.utc).timestamp()
            d1 = d0 + 86400.0
            day_buckets.setdefault(dk, []).append({
                **sp,
                "clip_start_s": max(s_clamped, d0),
                "clip_end_s": min(e_clamped, d1),
                "start_min": round(max(0.0, (max(s_clamped, d0) - d0) / 60.0), 2),
                "end_min": round(min(1440.0, (min(e_clamped, d1) - d0) / 60.0), 2),
                "hour": int(max(0, min(23, (max(s_clamped, d0) - d0) // 3600))),
            })
            cur += timedelta(days=1)

    days_out: List[Dict[str, Any]] = []
    cur = first_day
    while cur <= last_day:
        dk = cur.isoformat()
        dspans = day_buckets.get(dk, [])
        per_dev: Dict[str, Dict[str, Any]] = {}
        hours_map: Dict[int, List[str]] = {}
        for sp in dspans:
            sid = sp["station_id"]
            b = per_dev.setdefault(sid, {**_dev_badge(sid), "count": 0, "duration_s": 0.0, "hours": set()})
            b["count"] += 1
            b["duration_s"] += max(0.0, sp["clip_end_s"] - sp["clip_start_s"])
            h0 = int(max(0, min(23, sp["start_min"] // 60)))
            h1 = int(max(0, min(23, max(sp["start_min"], sp["end_min"] - 0.001) // 60)))
            for hh in range(h0, h1 + 1):
                b["hours"].add(hh)
                if sid not in hours_map.setdefault(hh, []):
                    hours_map[hh].append(sid)
        dev_list = []
        for sid in sorted(per_dev):
            row = per_dev[sid]
            row["duration_s"] = round(row["duration_s"], 2)
            row["hours"] = sorted(row["hours"])
            dev_list.append(row)
        overlaps = _sweep_overlaps(dspans)
        days_out.append({
            "date": dk,
            "day": cur.day,
            "weekday": cur.weekday(),
            "packet_count": len(dspans),
            "device_count": len(dev_list),
            "devices": dev_list,
            "has_overlap": len(overlaps) > 0,
            "overlap_count": len(overlaps),
            "overlap_duration_s": round(sum(o["duration_s"] for o in overlaps), 2),
            "hours": {str(h): sids for h, sids in sorted(hours_map.items())},
        })
        cur += timedelta(days=1)

    # Always include detailed day drill-down for `anchor`
    anchor_key = anchor.isoformat()
    anchor_spans = day_buckets.get(anchor_key, [])
    anchor_overlaps = _sweep_overlaps(anchor_spans)
    for ov in anchor_overlaps:
        ov["devices"] = [_dev_badge(sid) for sid in ov["station_ids"]]

    swimlanes: Dict[str, Dict[str, Any]] = {}
    for sp in anchor_spans:
        sid = sp["station_id"]
        lane = swimlanes.setdefault(sid, {**_dev_badge(sid), "spans": []})
        lane["spans"].append({
            "filename": sp["filename"],
            "file_id": sp["file_id"],
            "packet_id": sp["packet_id"],
            "start_s": sp["clip_start_s"],
            "end_s": sp["clip_end_s"],
            "start_min": sp["start_min"],
            "end_min": sp["end_min"],
            "duration_s": round(sp["clip_end_s"] - sp["clip_start_s"], 3),
            "source": sp["source"],
            "start_iso": datetime.fromtimestamp(sp["clip_start_s"], tz=dt_tz.utc).isoformat(),
        })

    return {
        "view_mode": view_mode,
        "year": anchor.year,
        "month": anchor.month,
        "month_name": py_calendar.month_name[anchor.month],
        "anchor_date": anchor_key,
        "first_weekday": py_calendar.monthrange(anchor.year, anchor.month)[0],
        "latest_date": latest_dt.date().isoformat() if latest_dt else None,
        "available_months": available_months,
        "device_key": registry,
        "days": days_out,
        "selected_day": {
            "date": anchor_key,
            "packet_count": len(anchor_spans),
            "swimlanes": sorted(swimlanes.values(), key=lambda x: x["display_name"].lower()),
            "overlaps": anchor_overlaps,
            "packets": [
                {
                    "filename": sp["filename"],
                    "file_id": sp["file_id"],
                    "packet_id": sp["packet_id"],
                    "station_id": sp["station_id"],
                    "device": _dev_badge(sp["station_id"]),
                    "start_iso": datetime.fromtimestamp(sp["start_s"], tz=dt_tz.utc).isoformat(),
                    "duration_s": round(sp["duration_s"], 3),
                    "sample_rate_hz": sp["sample_rate_hz"],
                    "source": sp["source"],
                }
                for sp in anchor_spans[:250]
            ],
        },
    }


def _estimate_lag_ms(ref: np.ndarray, sig: np.ndarray, sample_rate: int, max_lag_s: float = 2.0) -> Tuple[float, float]:
    """FFT cross-correlation lag in ms (positive means ``sig`` lags behind ``ref``) + normalized peak."""
    n = min(ref.size, sig.size)
    if n < 32 or sample_rate <= 0:
        return 0.0, 0.0
    a = ref[:n].astype(np.float64) - float(np.mean(ref[:n]))
    b = sig[:n].astype(np.float64) - float(np.mean(sig[:n]))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0, 0.0
    size = 1 << (2 * n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(b, n=size) * np.conj(np.fft.rfft(a, n=size)), n=size)
    max_shift = min(n - 1, int(round(max_lag_s * sample_rate)))
    pos = corr[: max_shift + 1]
    neg = corr[size - max_shift :]
    best_idx = 0
    best_val = float(pos[0])
    p_i = int(np.argmax(pos))
    if float(pos[p_i]) > best_val:
        best_val = float(pos[p_i])
        best_idx = p_i
    if neg.size:
        n_i = int(np.argmax(neg))
        if float(neg[n_i]) > best_val:
            best_val = float(neg[n_i])
            best_idx = n_i - max_shift
    lag_ms = (best_idx / float(sample_rate)) * 1000.0
    return round(lag_ms, 2), round(best_val / (na * nb), 4)


def compare_overlapping_devices(
    *,
    stations: Sequence[str],
    start_s: float,
    end_s: float,
    offsets_ms: Optional[Dict[str, float]] = None,
    auto_align: bool = False,
    waveform_points: int = 240,
) -> Dict[str, Any]:
    """
    Side-by-side multi-device comparison & analytics with per-device timestamp offset
    adjustment (ms), optional FFT cross-correlation auto-alignment, aligned waveforms,
    acoustic metrics, and correlated transcripts.
    """
    audio_catalog.ensure_scanned()
    sids = list(dict.fromkeys(str(s).strip() for s in stations if str(s).strip()))
    if not sids or end_s <= start_s:
        return {"success": False, "error": "Provide at least 1 station and end_s > start_s."}

    # Cap interactive waveform render window to 180s to stay fast on 512 MB RAM
    render_end_s = min(float(end_s), float(start_s) + 180.0)
    truncated = render_end_s < float(end_s)
    offsets = {sid: float((offsets_ms or {}).get(sid, 0.0) or 0.0) for sid in sids}
    color_map = build_station_color_map()

    all_pkts: List[AudioPacketMetadata] = []
    pkts_by_sid: Dict[str, List[AudioPacketMetadata]] = {}
    for sid in sids:
        shift_s = offsets[sid] / 1000.0
        ps = audio_catalog.query(stations=[sid], start=start_s + shift_s - 2.0, end=render_end_s + shift_s + 2.0)
        pkts_by_sid[sid] = ps
        all_pkts.extend(ps)

    if not all_pkts:
        return {"success": False, "error": "No cataloged audio packets overlap this window."}

    rate = choose_common_sample_rate(all_pkts, browser_safe=True)
    rendered: Dict[str, Tuple[np.ndarray, float, int]] = {}
    for sid in sids:
        shift_s = offsets[sid] / 1000.0
        sig, cov, used = render_station_timeline(pkts_by_sid[sid], start_s + shift_s, render_end_s + shift_s, rate, norm="none")
        rendered[sid] = (sig, cov, used)

    ref_sid = sids[0]
    ref_sig = rendered[ref_sid][0]
    lags: Dict[str, Tuple[float, float]] = {ref_sid: (0.0, 1.0)}
    for sid in sids[1:]:
        lags[sid] = _estimate_lag_ms(ref_sig, rendered[sid][0], rate)

    if auto_align and len(sids) >= 2:
        for sid in sids[1:]:
            lag_ms, corr = lags[sid]
            if corr >= 0.15 and abs(lag_ms) <= 5000.0:
                offsets[sid] = round(offsets[sid] + lag_ms, 2)
                shift_s = offsets[sid] / 1000.0
                ps = audio_catalog.query(stations=[sid], start=start_s + shift_s - 2.0, end=render_end_s + shift_s + 2.0)
                pkts_by_sid[sid] = ps
                rendered[sid] = render_station_timeline(ps, start_s + shift_s, render_end_s + shift_s, rate, norm="none")
                lags[sid] = _estimate_lag_ms(ref_sig, rendered[sid][0], rate)

    channels: List[Dict[str, Any]] = []
    wp = max(60, min(500, int(waveform_points)))
    for sid in sids:
        sig, cov, used = rendered[sid]
        shift_s = offsets[sid] / 1000.0
        peak = float(np.max(np.abs(sig))) if sig.size else 0.0
        rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2))) if sig.size else 0.0
        rms_db = round(20.0 * math.log10(max(rms, 1e-9)), 2) if sig.size else -99.0
        dom_hz = 0.0
        if sig.size >= 64:
            spec = np.abs(np.fft.rfft(sig.astype(np.float64) * np.hanning(sig.size)))
            freqs = np.fft.rfftfreq(sig.size, d=1.0 / rate)
            dom_hz = round(float(freqs[int(np.argmax(spec[1:]) + 1)]), 2) if spec.size > 1 else 0.0
        # Downsample envelope peaks for crisp browser SVG/canvas plot
        env: List[float] = []
        if sig.size:
            step = max(1, sig.size // wp)
            for i in range(0, sig.size, step):
                blk = sig[i : i + step]
                env.append(round(float(np.max(np.abs(blk))), 4))
                if len(env) >= wp:
                    break
        # Pull matching transcripts from ProcessedPacket
        t_start = datetime.fromtimestamp(start_s + shift_s, tz=dt_tz.utc)
        t_end = datetime.fromtimestamp(render_end_s + shift_s, tz=dt_tz.utc)
        tx_snippets: List[str] = []
        for pkt in ProcessedPacket.objects.select_related("transcript").filter(
            station_id=sid, packet_end_utc__gte=t_start, packet_start_utc__lte=t_end
        )[:5]:
            tr = getattr(pkt, "transcript", None)
            if tr and tr.full_text:
                tx_snippets.append(tr.full_text.strip()[:300])

        info = color_map.get(sid) or {}
        lag_ms, corr = lags[sid]
        channels.append({
            "station_id": sid,
            "display_name": info.get("display_name") or f"Station {sid}",
            "color_hex": info.get("color_hex") or assign_fixed_device_color(f"station:{sid}"),
            "platform": info.get("platform") or "android",
            "offset_ms": offsets[sid],
            "estimated_lag_ms": lag_ms,
            "cross_corr": corr,
            "coverage_ratio": round(float(cov), 4),
            "packets_used": int(used),
            "sample_rate_hz": int(rate),
            "rms_db": rms_db,
            "peak": round(peak, 5),
            "dominant_freq_hz": dom_hz,
            "waveform_env": env,
            "transcripts": tx_snippets,
            "stream_url": f"/api/audio/multidevice/channel_stream/?station_id={sid}&start={start_s + shift_s:.6f}&end={render_end_s + shift_s:.6f}&rate={rate}",
        })

    return {
        "success": True,
        "start_s": float(start_s),
        "end_s": float(render_end_s),
        "requested_end_s": float(end_s),
        "truncated_to_180s": truncated,
        "duration_s": round(render_end_s - float(start_s), 3),
        "sample_rate_hz": int(rate),
        "reference_station": ref_sid,
        "auto_aligned": bool(auto_align),
        "offsets_ms": offsets,
        "channels": channels,
    }
