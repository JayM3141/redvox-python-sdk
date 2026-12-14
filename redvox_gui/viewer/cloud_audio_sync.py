"""
RedVox Cloud Server Audio Sync & Remote Session Discovery.

Fixes and extends RedVox Cloud integration for the Next-Gen Django Audio Suite:
- Properly uses ``redvox.cloud.client.cloud_client`` context manager (closing timers & sessions).
- Authenticates with either RedVox email/password or a bearer auth token, sharing credentials
  seamlessly with the Django session (``/cloud/`` and ``/nextgen/``).
- Queries remote recording sessions across all years (2015 through 2026+) and detects
  multi-device simultaneous sessions operated by the same user.
- Downloads packets from the RedVox server via chunked ``request_data_range`` calls and
  thread-pooled signed URL downloads into ``MEDIA_ROOT/cloud/``, skipping already-cached
  files and immediately refreshing ``audio_catalog`` so all server audio is ready for
  continuous chronological playback, multi-device simultaneous playback, and bulk download.
"""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

from .audio_engine import audio_catalog, cloud_data_dir, parse_time_param

logger = logging.getLogger(__name__)
_MKDIR_LOCK = threading.Lock()


def resolve_cloud_credentials(request, body: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve RedVox Cloud connection parameters from request body, Django session, or env."""
    host = (
        body.get("host")
        or request.session.get("rv_host")
        or os.environ.get("REDVOX_CLOUD_HOST")
        or os.environ.get("REDVOX_HOST")
        or "redvox.io"
    )
    port_raw = (
        body.get("port")
        or request.session.get("rv_port")
        or os.environ.get("REDVOX_CLOUD_PORT")
        or os.environ.get("REDVOX_PORT")
        or 8080
    )
    protocol = (
        body.get("protocol")
        or request.session.get("rv_protocol")
        or os.environ.get("REDVOX_CLOUD_PROTOCOL")
        or os.environ.get("REDVOX_PROTOCOL")
        or "https"
    )
    auth_token = (
        body.get("auth_token")
        or request.session.get("rv_auth_token")
        or os.environ.get("REDVOX_AUTH_TOKEN")
        or ""
    ).strip()
    username = (
        body.get("username")
        or request.session.get("rv_username")
        or os.environ.get("REDVOX_USERNAME")
        or ""
    ).strip()
    password = (body.get("password") or os.environ.get("REDVOX_PASSWORD") or "").strip()
    secret_token = (body.get("secret_token") or os.environ.get("REDVOX_SECRET_TOKEN") or None)

    return {
        "host": str(host).strip(),
        "port": int(port_raw),
        "protocol": str(protocol).strip(),
        "auth_token": auth_token,
        "username": username,
        "password": password,
        "secret_token": secret_token,
    }


def build_redvox_config(creds: Dict[str, Any], request=None):
    """
    Create an authenticated ``RedVoxConfig`` (obtaining an auth token if username/password
    was supplied) and persist the active token into the Django session when available.
    """
    from redvox.cloud.client import cloud_client
    from redvox.cloud.config import RedVoxConfig

    auth_token = creds.get("auth_token") or ""
    host = creds["host"]
    port = int(creds["port"])
    protocol = creds["protocol"]
    secret_token = creds.get("secret_token")

    if not auth_token and creds.get("username") and creds.get("password"):
        cfg = RedVoxConfig(
            username=creds["username"],
            password=creds["password"],
            protocol=protocol,
            host=host,
            port=port,
            secret_token=secret_token,
        )
        with cloud_client(cfg, timeout=15.0) as client:
            auth_token = client.auth_token

        if request is not None and auth_token:
            request.session["rv_auth_token"] = auth_token
            request.session["rv_username"] = creds["username"]
            request.session["rv_host"] = host
            request.session["rv_port"] = port
            request.session["rv_protocol"] = protocol

    if not auth_token:
        return None

    if request is not None and creds.get("auth_token"):
        request.session["rv_auth_token"] = auth_token
        request.session["rv_host"] = host
        request.session["rv_port"] = port
        request.session["rv_protocol"] = protocol

    return RedVoxConfig.from_auth_token(
        auth_token=auth_token,
        protocol=protocol,
        host=host,
        port=port,
        secret_token=secret_token,
    )


def _year_or_range_bounds_s(
    year: Any = None,
    month: Any = None,
    day: Any = None,
    date: Any = None,
    start: Any = None,
    end: Any = None,
) -> Tuple[Optional[int], Optional[int]]:
    """
    Convert optional ``date`` (``YYYY-MM-DD``), ``year``/``month``/``day``, or explicit
    ISO/epoch ``start``/``end`` parameters into UTC epoch seconds bounds ``[start_s, end_s)``.
    """
    from datetime import timedelta

    start_s = parse_time_param(start)
    end_s = parse_time_param(end)

    date_str = str(date).strip() if date is not None else ""
    if date_str:
        try:
            d_clean = date_str[:10]
            day_dt = datetime.strptime(d_clean, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if start_s is None:
                start_s = day_dt.timestamp()
            if end_s is None:
                end_s = (day_dt + timedelta(days=1)).timestamp()
        except ValueError as exc:
            raise ValueError(f"Invalid date '{date_str}'. Expected YYYY-MM-DD.") from exc
    elif year is not None and str(year).strip() not in ("", "ALL"):
        y = int(year)
        m_raw = str(month).strip() if month is not None else ""
        d_raw = str(day).strip() if day is not None else ""
        if m_raw and m_raw != "ALL" and d_raw and d_raw != "ALL":
            day_dt = datetime(y, int(m_raw), int(d_raw), 0, 0, 0, tzinfo=timezone.utc)
            if start_s is None:
                start_s = day_dt.timestamp()
            if end_s is None:
                end_s = (day_dt + timedelta(days=1)).timestamp()
        elif m_raw and m_raw != "ALL":
            m_int = int(m_raw)
            m_start = datetime(y, m_int, 1, 0, 0, 0, tzinfo=timezone.utc)
            m_end = datetime(y + 1, 1, 1, 0, 0, 0, tzinfo=timezone.utc) if m_int == 12 else datetime(y, m_int + 1, 1, 0, 0, 0, tzinfo=timezone.utc)
            if start_s is None:
                start_s = m_start.timestamp()
            if end_s is None:
                end_s = m_end.timestamp()
        else:
            if start_s is None:
                start_s = datetime(y, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
            if end_s is None:
                end_s = datetime(y + 1, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()

    return (
        int(start_s) if start_s is not None else None,
        int(end_s) if end_s is not None else None,
    )


def query_cloud_sessions(
    cfg,
    station_ids: Optional[Sequence[str]] = None,
    owner: Optional[str] = None,
    year: Any = None,
    month: Any = None,
    day: Any = None,
    date: Any = None,
    start: Any = None,
    end: Any = None,
    include_public: bool = False,
) -> Dict[str, Any]:
    """
    Query RedVox Cloud server for recording sessions across all selectable years (including 2026+)
    and summarize stations/devices + overlapping multi-device sessions.
    """
    from redvox.cloud.client import cloud_client

    start_s, end_s = _year_or_range_bounds_s(
        year=year, month=month, day=day, date=date, start=start, end=end
    )
    start_us = start_s * 1_000_000 if start_s is not None else None
    end_us = end_s * 1_000_000 if end_s is not None else None
    id_uuids = [str(s).strip() for s in station_ids if str(s).strip()] if station_ids else None

    with cloud_client(cfg, timeout=20.0) as client:
        resp = client.request_session_models(
            id_uuids=id_uuids,
            owner=owner or None,
            start_ts=start_us,
            end_ts=end_us,
            include_public=bool(include_public),
        )
        sessions = list(resp.sessions) if resp and getattr(resp, "sessions", None) else []

    cloud_sessions_data: List[Dict[str, Any]] = []
    stations_seen = set()
    years_seen = set()
    total_packets = 0

    for s in sessions:
        n_pkts = int(getattr(s, "n_pkts", 0) or 0)
        total_packets += n_pkts
        sid = str(getattr(s, "id", ""))
        stations_seen.add(sid)

        timing = getattr(s, "timing", None)
        s_start_s = None
        s_end_s = None
        start_dt_iso = None
        end_dt_iso = None
        if timing is not None:
            try:
                first_dt = timing.first_data_dt()
                last_dt = timing.last_data_dt()
                start_dt_iso = first_dt.isoformat()
                end_dt_iso = last_dt.isoformat()
                s_start_s = first_dt.timestamp()
                s_end_s = last_dt.timestamp()
                years_seen.add(first_dt.year)
                years_seen.add(last_dt.year)
            except Exception:  # noqa: BLE001
                pass

        make = getattr(s, "make", "") or ""
        model = getattr(s, "model", "") or ""
        cloud_sessions_data.append({
            "id": sid,
            "uuid": getattr(s, "uuid", "") or "",
            "session_key": s.session_key() if hasattr(s, "session_key") else sid,
            "desc": getattr(s, "desc", "") or "",
            "owner": getattr(s, "owner", "") or "",
            "device": " ".join(x for x in (make, model) if x) or "RedVox Device",
            "api": getattr(s, "api", None),
            "n_pkts": n_pkts,
            "packet_dur_s": float(getattr(s, "packet_dur", 0.0) or 0.0),
            "start_epoch_s": s_start_s,
            "end_epoch_s": s_end_s,
            "start_dt": start_dt_iso,
            "end_dt": end_dt_iso,
            "private": bool(getattr(s, "private", False)),
        })

    cloud_sessions_data.sort(key=lambda x: x["start_epoch_s"] or 0.0)

    # Identify multi-device overlapping remote sessions
    remote_overlaps = []
    for i in range(len(cloud_sessions_data)):
        a = cloud_sessions_data[i]
        if a["start_epoch_s"] is None or a["end_epoch_s"] is None:
            continue
        for j in range(i + 1, len(cloud_sessions_data)):
            b = cloud_sessions_data[j]
            if b["id"] == a["id"] or b["start_epoch_s"] is None or b["end_epoch_s"] is None:
                continue
            ov_s = max(a["start_epoch_s"], b["start_epoch_s"])
            ov_e = min(a["end_epoch_s"], b["end_epoch_s"])
            if ov_e > ov_s:
                remote_overlaps.append({
                    "station_ids": sorted([a["id"], b["id"]]),
                    "start_epoch_s": ov_s,
                    "end_epoch_s": ov_e,
                    "duration_s": round(ov_e - ov_s, 2),
                    "start_dt": datetime.fromtimestamp(ov_s, tz=timezone.utc).isoformat(),
                    "end_dt": datetime.fromtimestamp(ov_e, tz=timezone.utc).isoformat(),
                })

    return {
        "status": "connected",
        "cloud_configured": True,
        "host": cfg.host,
        "total_remote_sessions": len(cloud_sessions_data),
        "total_remote_packets": total_packets,
        "remote_stations": sorted(stations_seen),
        "remote_years": sorted(years_seen),
        "remote_overlaps": remote_overlaps,
        "sessions": cloud_sessions_data,
    }


def _download_signed_url(
    url: str,
    out_dir: Path,
    retries: int = 3,
    session: Optional[requests.Session] = None,
) -> Tuple[str, int, bool]:
    """
    Download a single RedVox signed S3 URL into ``out_dir`` safely inside a worker thread.
    Returns ``(relative_key, bytes_written, skipped_existing)``.
    """
    from redvox.cloud.data_io import find_between

    if "/rdvxdata/" in url:
        data_key = find_between("/rdvxdata/", "?X-Amz-Algorithm=", url)
    elif "/rdvxdata.s3.amazonaws.com/" in url:
        data_key = find_between("/rdvxdata.s3.amazonaws.com/", "?AWSAccessKeyId=", url)
    else:
        # Fallback for custom/self-hosted RedVox endpoints
        clean = url.split("?", 1)[0].rstrip("/")
        data_key = clean.rsplit("/", 1)[-1] or "packet.rdvxm"

    # Normalize to safe relative POSIX segments without calling Path.resolve() concurrently
    # with mkdir() (on Windows/Python 3.13, concurrent resolve() + mkdir() can intermittently
    # return `\\?\C:\...` vs `C:\...` causing spurious path-containment mismatches).
    safe_parts = [
        part for part in data_key.replace("\\", "/").split("/")
        if part and part not in (".", "..") and ":" not in part
    ]
    if not safe_parts:
        safe_parts = ["packet.rdvxm"]
    rel_key = "/".join(safe_parts)

    out_abs = os.path.abspath(str(out_dir))
    target_abs = os.path.abspath(os.path.join(out_abs, *safe_parts))
    # Prevent path traversal outside out_dir
    if os.path.commonpath([out_abs, target_abs]) != out_abs:
        rel_key = safe_parts[-1]
        target_abs = os.path.join(out_abs, rel_key)
    target_path = Path(target_abs)

    if target_path.exists() and target_path.stat().st_size > 0:
        return rel_key, target_path.stat().st_size, True

    import time as _time

    with _MKDIR_LOCK:
        target_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    getter = session.get if session is not None else requests.get
    for attempt in range(max(1, retries)):
        try:
            resp = getter(url, timeout=30)
            if resp.status_code == 200:
                target_path.write_bytes(resp.content)
                return rel_key, len(resp.content), False
            last_err = RuntimeError(f"HTTP {resp.status_code}")
        except Exception as e:  # noqa: BLE001
            last_err = e
        if attempt + 1 < retries:
            _time.sleep(0.05 * (attempt + 1))

    logger.warning("Failed downloading RedVox signed URL %s: %s", rel_key, last_err)
    return rel_key, 0, False


def sync_cloud_audio(
    cfg,
    station_ids: Sequence[str],
    start: Any = None,
    end: Any = None,
    year: Any = None,
    month: Any = None,
    day: Any = None,
    date: Any = None,
    api_type: str = "API_900_1000",
    correct_query_timing: bool = True,
    max_workers: int = 8,
    max_chunk_s: int = 3600,
    max_files: Optional[int] = 10000,
) -> Dict[str, Any]:
    """
    Download RedVox audio packets from the RedVox Cloud server for one or multiple stations
    (e.g. a full single day of 1,440+ `.rdvxm` files or a multi-phone sensor array) across
    the specified single day, year, or UTC time range, save them into ``MEDIA_ROOT/cloud/``,
    and immediately re-index ``audio_catalog``.

    Pass ``max_files=0`` or ``max_files=None`` for completely unlimited packet pulls.
    """
    from redvox.cloud.client import chunk_time_range, cloud_client
    from redvox.cloud.data_api import DataRangeReqType

    clean_stations = [str(s).strip() for s in station_ids if str(s).strip()]
    if not clean_stations:
        raise ValueError("Provide at least one RedVox Station ID to sync from the RedVox server.")

    start_s, end_s = _year_or_range_bounds_s(
        year=year, month=month, day=day, date=date, start=start, end=end
    )
    if start_s is None or end_s is None:
        raise ValueError("Provide a Date (YYYY-MM-DD), Year, or explicit Start and End timestamps for Cloud sync.")
    if end_s <= start_s:
        raise ValueError("End timestamp must be after Start timestamp.")

    req_type_map = {
        "API_900": DataRangeReqType.API_900,
        "API_1000": DataRangeReqType.API_1000,
        "API_900_1000": DataRangeReqType.API_900_1000,
    }
    req_type = req_type_map.get((api_type or "API_900_1000").upper(), DataRangeReqType.API_900_1000)

    effective_max = int(max_files) if (max_files is not None and int(max_files) > 0) else None
    chunks = chunk_time_range(start_s, end_s, max(60, int(max_chunk_s)))
    seen_urls: set = set()
    signed_urls: List[str] = []
    total_available = 0
    truncated = False

    with cloud_client(cfg, timeout=30.0) as client:
        for c_start, c_end in chunks:
            resp = client.request_data_range(
                start_ts_s=c_start,
                end_ts_s=c_end,
                station_ids=clean_stations,
                req_type=req_type,
                correct_query_timing=correct_query_timing,
            )
            if resp and getattr(resp, "signed_urls", None):
                for url in resp.signed_urls:
                    dedup_key = url.split("?", 1)[0]
                    if dedup_key not in seen_urls:
                        seen_urls.add(dedup_key)
                        total_available += 1
                        if effective_max is None or len(signed_urls) < effective_max:
                            signed_urls.append(url)
                        else:
                            truncated = True

    out_dir = cloud_data_dir()
    downloaded = 0
    skipped = 0
    failed = 0
    total_bytes = 0

    if signed_urls:
        pool_workers = min(max_workers, len(signed_urls))
        use_pooled_session = getattr(requests.get, "__module__", "").startswith("requests")
        dl_session = requests.Session() if use_pooled_session else None
        try:
            if dl_session is not None:
                adapter = requests.adapters.HTTPAdapter(
                    pool_connections=pool_workers,
                    pool_maxsize=pool_workers,
                )
                dl_session.mount("http://", adapter)
                dl_session.mount("https://", adapter)
            with ThreadPoolExecutor(max_workers=pool_workers) as pool:
                futures = [
                    pool.submit(_download_signed_url, url, out_dir, 3, dl_session)
                    for url in signed_urls
                ]
                for fut in as_completed(futures):
                    _, nbytes, was_skipped = fut.result()
                    if was_skipped:
                        skipped += 1
                        total_bytes += nbytes
                    elif nbytes > 0:
                        downloaded += 1
                        total_bytes += nbytes
                    else:
                        failed += 1
        finally:
            if dl_session is not None:
                dl_session.close()

    # Refresh catalog so newly synced server audio is immediately playable & exportable
    summary = audio_catalog.scan_catalog(force=True)
    return {
        "status": "synced",
        "station_ids": clean_stations,
        "start_iso": datetime.fromtimestamp(start_s, tz=timezone.utc).isoformat(),
        "end_iso": datetime.fromtimestamp(end_s, tz=timezone.utc).isoformat(),
        "chunks_queried": len(chunks),
        "total_signed_urls_available": total_available,
        "signed_urls_found": len(signed_urls),
        "truncated": truncated,
        "downloaded_files": downloaded,
        "skipped_existing": skipped,
        "failed_files": failed,
        "total_bytes": total_bytes,
        "catalog_total_files": summary["total_files"],
        "catalog_total_stations": summary["total_stations"],
    }
