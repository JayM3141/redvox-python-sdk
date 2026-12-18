"""
Audio Engine for the RedVox Python SDK Web GUI.

Responsibilities
----------------
* Unified cataloguing of API 900 (``.rdvxz``) and API 1000/M (``.rdvxm``) packets found in
  ``MEDIA_ROOT`` (samples, uploads, data windows and packets synced from the RedVox Cloud server).
* A persistent SQLite metadata index so that very large archives (multi-year, multi-device,
  hundreds of thousands of packets) are only parsed once.
* Chronological grouping (Year -> Month -> Day -> Track) with filtering by year / month / day /
  station / absolute time range.  Every year from ``REDVOX_FIRST_YEAR`` up to *next* year (and any
  later year present in the data, e.g. 2026, 2027 ...) is always selectable.
* Per-station (per-device) summaries used by the multi-device array player.
* Audio extraction, consistent level scaling, resampling and 16-bit PCM WAV generation with
  disk caching for single-packet playback.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import scipy.io.wavfile as wavfile
from scipy import signal as scipy_signal
from django.conf import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------

#: Minimum sample rate for standard browser HTML5 audio playback.
MIN_BROWSER_AUDIO_SAMPLE_RATE = 8000
#: Rate low-rate (infrasound) packets are resampled to for single-file browser playback.
TARGET_RESAMPLE_RATE = 16000
#: API 900 microphone payloads are 16-bit integer counts.
API900_FULL_SCALE = 32768.0
#: Bump when the index schema / parsed fields change to force a re-parse.
INDEX_SCHEMA_VERSION = 2
#: Upper bound for plausible timestamps (year 2100).
MAX_PLAUSIBLE_EPOCH_S = 4102444800


def first_selectable_year() -> int:
    """First year shown in year selectors (RedVox apps first shipped in 2015)."""
    return int(getattr(settings, "REDVOX_FIRST_YEAR", os.getenv("REDVOX_FIRST_YEAR", 2015)))


def selectable_years(available_years: Iterable[int] = ()) -> List[int]:
    """
    Every year a user can pick in the UI: always includes the full modern RedVox range
    from ``REDVOX_FIRST_YEAR`` (default 2015) through next calendar year (so 2026, 2027+
    are always selectable), extended up to any future year present in data, plus any
    specific earlier historical year that actually contains files (e.g. 1970 synthetic test
    packets) without filling unused historical decades.
    """
    available = [int(y) for y in available_years]
    now_year = datetime.now(timezone.utc).year
    first_modern = first_selectable_year()
    last_modern = max([now_year + 1, 2027] + [y for y in available if y >= first_modern])
    years = set(range(first_modern, last_modern + 1))
    years.update(available)
    return sorted(years)


def media_root() -> Path:
    return Path(settings.MEDIA_ROOT)


def audio_cache_dir() -> Path:
    """Cache directory for extracted WAV files and the catalog index (honours MEDIA_ROOT overrides)."""
    d = media_root() / "audio_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cloud_data_dir() -> Path:
    """Directory where packets downloaded from the RedVox Cloud server are stored."""
    d = media_root() / "cloud"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Backwards compatible module-level constant (evaluated at import time).
AUDIO_CACHE_DIR = audio_cache_dir()


def format_duration(seconds: float) -> str:
    """Format duration in seconds into a human-friendly string (e.g., '01:23' or '2h 15m 30s')."""
    if seconds is None or seconds < 0:
        return "00:00"
    total_seconds = int(round(seconds))
    days = total_seconds // 86400
    hours = (total_seconds % 86400) // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    hours = total_seconds // 3600
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes:02d}:{secs:02d}"


def get_file_cache_key(file_path: Path) -> str:
    """Generate a unique cache key based on file path, size, and modification time."""
    stat = file_path.stat()
    key_str = f"{file_path.resolve()}_{stat.st_size}_{stat.st_mtime}"
    return hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]


def make_file_id(file_path: Path) -> str:
    rel_path_id = hashlib.md5(str(file_path.resolve()).encode("utf-8")).hexdigest()[:12]
    return f"{rel_path_id}_{file_path.stem}"


def parse_time_param(value: Any) -> Optional[float]:
    """
    Parse a time value from a query string: epoch seconds, epoch milliseconds / microseconds
    (auto-detected by magnitude) or an ISO-8601 string (``2026-03-01T12:00:00Z``).
    Returns epoch seconds (UTC) or ``None``.
    """
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        v = float(value)
    else:
        s = str(value).strip()
        try:
            v = float(s)
        except ValueError:
            try:
                dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            except ValueError:
                return None
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
    if v > 1e14:  # microseconds
        return v / 1e6
    if v > 1e11:  # milliseconds
        return v / 1e3
    return v


# ---------------------------------------------------------------------------------------------
# Packet metadata
# ---------------------------------------------------------------------------------------------


class AudioPacketMetadata:
    """Parsed metadata for an audio-bearing RedVox packet."""

    def __init__(
        self,
        file_path: Path,
        file_id: str,
        filename: str,
        api_version: str,
        station_id: str,
        station_uuid: str,
        first_sample_epoch_us: float,
        sample_rate_hz: float,
        num_samples: int,
        duration_s: float,
        sensor_description: str = "",
        file_size_bytes: int = 0,
        make: str = "",
        model: str = "",
        peak: float = 0.0,
        source: str = "local",
    ):
        self.file_path = Path(file_path)
        self.file_id = file_id
        self.filename = filename
        self.api_version = api_version
        self.station_id = str(station_id)
        self.station_uuid = station_uuid
        self.first_sample_epoch_us = first_sample_epoch_us
        self.sample_rate_hz = sample_rate_hz
        self.num_samples = num_samples
        self.duration_s = duration_s
        self.sensor_description = sensor_description
        self.file_size_bytes = file_size_bytes
        self.make = make or ""
        self.model = model or ""
        self.peak = float(peak or 0.0)
        self.source = source

        epoch_s = first_sample_epoch_us / 1e6
        # Guard against zero or corrupted timestamps
        if epoch_s <= 0 or epoch_s > MAX_PLAUSIBLE_EPOCH_S:
            try:
                epoch_s = self.file_path.stat().st_mtime
            except OSError:
                epoch_s = 0.0

        self.epoch_s = epoch_s
        self.end_epoch_s = epoch_s + max(0.0, duration_s)
        self.dt = datetime.fromtimestamp(epoch_s, tz=timezone.utc)
        self.year = self.dt.year
        self.month = self.dt.month
        self.day = self.dt.day
        self.hour = self.dt.hour
        self.minute = self.dt.minute
        self.second = self.dt.second

    # -- serialisation -----------------------------------------------------------------------
    def to_index_dict(self) -> Dict[str, Any]:
        return {
            "v": INDEX_SCHEMA_VERSION,
            "file_id": self.file_id,
            "filename": self.filename,
            "api_version": self.api_version,
            "station_id": self.station_id,
            "station_uuid": self.station_uuid,
            "first_sample_epoch_us": self.first_sample_epoch_us,
            "sample_rate_hz": self.sample_rate_hz,
            "num_samples": self.num_samples,
            "duration_s": self.duration_s,
            "sensor_description": self.sensor_description,
            "file_size_bytes": self.file_size_bytes,
            "make": self.make,
            "model": self.model,
            "peak": self.peak,
            "source": self.source,
        }

    @classmethod
    def from_index_dict(cls, file_path: Path, d: Dict[str, Any]) -> "AudioPacketMetadata":
        return cls(
            file_path=file_path,
            file_id=d["file_id"],
            filename=d["filename"],
            api_version=d["api_version"],
            station_id=d["station_id"],
            station_uuid=d.get("station_uuid", ""),
            first_sample_epoch_us=d["first_sample_epoch_us"],
            sample_rate_hz=d["sample_rate_hz"],
            num_samples=d["num_samples"],
            duration_s=d["duration_s"],
            sensor_description=d.get("sensor_description", ""),
            file_size_bytes=d.get("file_size_bytes", 0),
            make=d.get("make", ""),
            model=d.get("model", ""),
            peak=d.get("peak", 0.0),
            source=d.get("source", "local"),
        )

    def to_dict(self) -> Dict[str, Any]:
        try:
            from .profile_settings import format_timestamp_with_pattern
            display_dt = format_timestamp_with_pattern(self.epoch_s)
        except Exception:  # noqa: BLE001
            display_dt = self.dt.strftime("%b %d, %Y %H:%M:%S UTC")
        return {
            "id": self.file_id,
            "filename": self.filename,
            "api_version": self.api_version,
            "station_id": self.station_id,
            "station_uuid": self.station_uuid,
            "device": " ".join(x for x in (self.make, self.model) if x and x != "n/a"),
            "source": self.source,
            "epoch_s": self.epoch_s,
            "end_epoch_s": self.end_epoch_s,
            "epoch_us": self.first_sample_epoch_us,
            "timestamp_iso": self.dt.isoformat(),
            "formatted_date": self.dt.strftime("%Y-%m-%d"),
            "formatted_time": self.dt.strftime("%H:%M:%S UTC"),
            "display_datetime": display_dt,
            "year": self.year,
            "month": self.month,
            "day": self.day,
            "hour": self.hour,
            "duration_s": round(self.duration_s, 3),
            "duration_formatted": format_duration(self.duration_s),
            "sample_rate_hz": round(self.sample_rate_hz, 2),
            "num_samples": self.num_samples,
            "peak": round(self.peak, 6),
            "sensor_description": self.sensor_description,
            "file_size_bytes": self.file_size_bytes,
            "file_size_formatted": f"{self.file_size_bytes / 1024:.1f} KB",
            "stream_url": f"/api/audio/stream/{self.file_id}/",
            "metadata_url": f"/api/audio/metadata/{self.file_id}/",
            "download_url": f"/api/audio/download/{self.file_id}/",
        }


def _source_for_path(file_path: Path) -> str:
    resolved = file_path.resolve()
    try:
        resolved.relative_to((media_root() / "cloud").resolve())
        return "cloud"
    except (ValueError, OSError):
        pass
    try:
        resolved.relative_to((media_root() / "passive_ingest").resolve())
        return "passive"
    except (ValueError, OSError):
        return "local"


def parse_packet_metadata(file_path: Path) -> Optional[AudioPacketMetadata]:
    """Inspects a .rdvxm or .rdvxz file and extracts audio metadata (``None`` if no audio)."""
    file_path = Path(file_path)
    if not file_path.exists() or not file_path.is_file():
        return None

    filename = file_path.name
    file_id = make_file_id(file_path)
    source = _source_for_path(file_path)

    try:
        if file_path.suffix.lower() == ".rdvxm":
            from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

            p = WrappedRedvoxPacketM.from_compressed_path(str(file_path))
            sensors = p.get_sensors()
            if not sensors.has_audio():
                return None

            audio = sensors.get_audio()
            station_info = p.get_station_information()
            sample_rate = float(audio.get_sample_rate())
            num_samples = int(audio.get_num_samples())
            values = np.asarray(audio.get_samples().get_values(), dtype=np.float32)
            peak = float(np.max(np.abs(values))) if values.size else 0.0
            duration_s = num_samples / sample_rate if sample_rate > 0 else 0.0
            return AudioPacketMetadata(
                file_path=file_path,
                file_id=file_id,
                filename=filename,
                api_version="API 1000",
                station_id=station_info.get_id() or "Unknown",
                station_uuid=station_info.get_uuid() or "",
                first_sample_epoch_us=float(audio.get_first_sample_timestamp()),
                sample_rate_hz=sample_rate,
                num_samples=num_samples,
                duration_s=duration_s,
                sensor_description=audio.get_sensor_description() or "API 1000 Audio",
                file_size_bytes=file_path.stat().st_size,
                make=station_info.get_make() or "",
                model=station_info.get_model() or "",
                peak=peak,
                source=source,
            )

        if file_path.suffix.lower() == ".rdvxz":
            from redvox.api900 import reader

            p = reader.read_rdvxz_file(str(file_path))
            if not p.has_microphone_sensor():
                return None

            mic = p.microphone_sensor()
            sample_rate = float(mic.sample_rate_hz())
            samples = np.asarray(mic.payload_values())
            num_samples = int(samples.size)
            peak = float(np.max(np.abs(samples))) / API900_FULL_SCALE if num_samples else 0.0
            duration_s = num_samples / sample_rate if sample_rate > 0 else 0.0
            return AudioPacketMetadata(
                file_path=file_path,
                file_id=file_id,
                filename=filename,
                api_version="API 900",
                station_id=p.redvox_id() or "Unknown",
                station_uuid=p.uuid() or "",
                first_sample_epoch_us=float(mic.first_sample_timestamp_epoch_microseconds_utc()),
                sample_rate_hz=sample_rate,
                num_samples=num_samples,
                duration_s=duration_s,
                sensor_description="API 900 Microphone",
                file_size_bytes=file_path.stat().st_size,
                make=p.device_make() or "",
                model=p.device_model() or "",
                peak=peak,
                source=source,
            )
    except Exception as e:  # noqa: BLE001 - corrupt / foreign files must never break the catalog
        logger.warning("Could not parse RedVox packet %s: %s", file_path, e)
        return None

    return None


# ---------------------------------------------------------------------------------------------
# Persistent metadata index
# ---------------------------------------------------------------------------------------------


class CatalogIndex:
    """
    SQLite-backed cache of parsed packet metadata keyed by absolute path + size + mtime.
    Non-audio packets are remembered too (``data`` = '') so they are not re-parsed.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = self._open()
        try:
            with con:
                con.execute(
                    "CREATE TABLE IF NOT EXISTS packets ("
                    " path TEXT PRIMARY KEY, size INTEGER, mtime REAL, schema INTEGER, data TEXT)"
                )
        finally:
            con.close()

    def _open(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=30)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def load_all(self) -> Dict[str, Tuple[int, float, int, str]]:
        con = self._open()
        try:
            rows = con.execute("SELECT path, size, mtime, schema, data FROM packets").fetchall()
            return {r[0]: (r[1], r[2], r[3], r[4]) for r in rows}
        finally:
            con.close()

    def upsert_many(self, rows: List[Tuple[str, int, float, int, str]]) -> None:
        if not rows:
            return
        con = self._open()
        try:
            with con:
                con.executemany(
                    "INSERT OR REPLACE INTO packets (path, size, mtime, schema, data) VALUES (?,?,?,?,?)",
                    rows,
                )
        finally:
            con.close()

    def delete_paths(self, paths: Iterable[str]) -> None:
        paths = list(paths)
        if not paths:
            return
        con = self._open()
        try:
            with con:
                con.executemany("DELETE FROM packets WHERE path = ?", [(p,) for p in paths])
        finally:
            con.close()


# ---------------------------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------------------------


def _csv_set(value: Any) -> Optional[set]:
    if value is None or value == "" or value == "ALL":
        return None
    if isinstance(value, (list, tuple, set)):
        items = value
    else:
        items = str(value).split(",")
    out = {str(v).strip() for v in items if str(v).strip()}
    return out or None


class RedVoxAudioCatalog:
    """Manages the full catalog of accessible RedVox audio packets."""

    def __init__(self, search_paths: Optional[List[Path]] = None):
        self._explicit_search_paths = search_paths
        self._file_map: Dict[str, AudioPacketMetadata] = {}
        self._sorted: List[AudioPacketMetadata] = []
        self._last_scan: float = 0
        self._scanned_root: Optional[str] = None
        self._cache_ttl: float = float(os.getenv("REDVOX_CATALOG_TTL", 15.0))
        self._lock = threading.RLock()

    # -- discovery ---------------------------------------------------------------------------
    @property
    def search_paths(self) -> List[Path]:
        if self._explicit_search_paths is not None:
            return list(self._explicit_search_paths)
        root = media_root()
        paths = [root / "samples", root / "uploads", root / "data_windows", root / "cloud", root / "passive_ingest", root]
        extra = os.getenv("REDVOX_EXTRA_DATA_DIRS", "")
        paths.extend(Path(p) for p in extra.split(os.pathsep) if p.strip())
        # Include any enabled scan-in-place ExternalLibrarySource roots (e.g. G:\My Drive\RedVox\)
        try:
            from .models import ExternalLibrarySource

            for rp in ExternalLibrarySource.objects.filter(enabled=True).values_list("root_path", flat=True):
                if rp:
                    p_obj = Path(rp)
                    if p_obj not in paths:
                        paths.append(p_obj)
        except Exception:  # noqa: BLE001
            pass
        return paths

    @search_paths.setter
    def search_paths(self, value: Optional[List[Path]]) -> None:
        self._explicit_search_paths = value
        self._last_scan = 0

    def _iter_packet_files(self) -> Iterable[Path]:
        visited = set()
        cache_dir = audio_cache_dir().resolve()
        inbox_dir = (media_root() / "inbox").resolve()
        usb_dir = (media_root() / "usb_devices").resolve()
        for search_dir in self.search_paths:
            if not search_dir.exists():
                continue
            for ext in ("*.rdvxm", "*.rdvxz"):
                for p in search_dir.rglob(ext):
                    try:
                        real = p.resolve()
                    except OSError:
                        continue
                    if (
                        real in visited
                        or cache_dir in real.parents
                        or inbox_dir in real.parents
                        or usb_dir in real.parents
                    ):
                        continue
                    visited.add(real)
                    yield real

    def scan_catalog(self, force: bool = False) -> Dict[str, Any]:
        """Scans all search directories (using the persistent index) and returns the summary."""
        from .telemetry import start_span

        with start_span("audio_catalog.scan", kind="internal", attributes={"audio.force_scan": bool(force)}) as span:
            summary = self._scan_catalog_impl(force=force)
            span.set_attribute("audio.item_count", int(summary.get("total_files", 0)))
            return summary

    def _scan_catalog_impl(self, force: bool = False) -> Dict[str, Any]:
        """Internal catalog scanner executed inside the telemetry span."""
        with self._lock:
            now = time.time()
            root_key = str(media_root())
            fresh = (now - self._last_scan) < self._cache_ttl and self._scanned_root == root_key
            if not force and fresh and self._file_map:
                return self.get_summary()

            index = CatalogIndex(audio_cache_dir() / "catalog_index.sqlite3")
            known = index.load_all()
            found: Dict[str, AudioPacketMetadata] = {}
            updates: List[Tuple[str, int, float, int, str]] = []
            seen_paths = set()

            for path in self._iter_packet_files():
                spath = str(path)
                seen_paths.add(spath)
                try:
                    st = path.stat()
                except OSError:
                    continue
                row = known.get(spath)
                meta: Optional[AudioPacketMetadata] = None
                if row and row[0] == st.st_size and abs(row[1] - st.st_mtime) < 1e-6 and row[2] == INDEX_SCHEMA_VERSION:
                    if row[3]:
                        try:
                            meta = AudioPacketMetadata.from_index_dict(path, json.loads(row[3]))
                        except Exception:  # noqa: BLE001
                            meta = None
                    else:
                        continue  # known non-audio packet
                if meta is None and not (row and row[0] == st.st_size and abs(row[1] - st.st_mtime) < 1e-6
                                         and row[2] == INDEX_SCHEMA_VERSION and not row[3]):
                    meta = parse_packet_metadata(path)
                    updates.append((spath, st.st_size, st.st_mtime, INDEX_SCHEMA_VERSION,
                                    json.dumps(meta.to_index_dict()) if meta else ""))
                if meta:
                    found[meta.file_id] = meta

            index.upsert_many(updates)
            index.delete_paths(p for p in known if p not in seen_paths)

            self._file_map = found
            self._sorted = sorted(found.values(), key=lambda m: (m.epoch_s, m.station_id))
            self._last_scan = now
            self._scanned_root = root_key
            return self.get_summary()

    def ensure_scanned(self) -> None:
        if not self._file_map or self._scanned_root != str(media_root()):
            self.scan_catalog()

    def get_metadata_by_id(self, file_id: str) -> Optional[AudioPacketMetadata]:
        """Lookup metadata for a specific file by its file_id."""
        self.ensure_scanned()
        if file_id in self._file_map:
            return self._file_map[file_id]
        self.scan_catalog(force=True)
        return self._file_map.get(file_id)

    def get_metadata(self, file_id: str) -> Optional[AudioPacketMetadata]:
        """Alias for get_metadata_by_id."""
        return self.get_metadata_by_id(file_id)

    # -- querying ----------------------------------------------------------------------------
    def all_items(self) -> List[AudioPacketMetadata]:
        self.ensure_scanned()
        return list(self._sorted)

    def query(
        self,
        stations: Any = None,
        year: Any = None,
        month: Any = None,
        day: Any = None,
        date: Any = None,
        start: Any = None,
        end: Any = None,
        api: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[AudioPacketMetadata]:
        """Filter packets. ``date`` accepts ``YYYY-MM-DD``; ``year``/``month``/``day`` accept ints or CSV."""
        self.ensure_scanned()
        if date and str(date).strip() and str(date).strip().upper() != "ALL":
            d_clean = str(date).strip()[:10]
            try:
                dt_obj = datetime.strptime(d_clean, "%Y-%m-%d")
                if not year:
                    year = dt_obj.year
                if not month:
                    month = dt_obj.month
                if not day:
                    day = dt_obj.day
            except ValueError:
                pass
        station_set = _csv_set(stations)
        years = {int(y) for y in _csv_set(year)} if _csv_set(year) else None
        months = {int(m) for m in _csv_set(month)} if _csv_set(month) else None
        days = {int(d) for d in _csv_set(day)} if _csv_set(day) else None
        start_s = parse_time_param(start)
        end_s = parse_time_param(end)
        out = []
        for m in self._sorted:
            if station_set and m.station_id not in station_set:
                continue
            if years and m.year not in years:
                continue
            if months and m.month not in months:
                continue
            if days and m.day not in days:
                continue
            if start_s is not None and m.end_epoch_s <= start_s:
                continue
            if end_s is not None and m.epoch_s >= end_s:
                continue
            if api and api != "ALL" and m.api_version != api:
                continue
            if source and source != "ALL" and m.source != source:
                continue
            out.append(m)
        return out

    def station_details(self, items: Optional[List[AudioPacketMetadata]] = None) -> List[Dict[str, Any]]:
        """Per-station (device) summary: counts, durations, coverage, sample rates, years."""
        items = self.all_items() if items is None else items
        by_station: Dict[str, Dict[str, Any]] = {}
        for m in items:
            s = by_station.setdefault(m.station_id, {
                "station_id": m.station_id,
                "station_uuids": set(),
                "devices": set(),
                "api_versions": set(),
                "sample_rates": set(),
                "sources": set(),
                "years": set(),
                "count": 0,
                "duration_s": 0.0,
                "first_epoch_s": m.epoch_s,
                "last_epoch_s": m.end_epoch_s,
                "max_peak": 0.0,
            })
            s["count"] += 1
            s["duration_s"] += m.duration_s
            s["first_epoch_s"] = min(s["first_epoch_s"], m.epoch_s)
            s["last_epoch_s"] = max(s["last_epoch_s"], m.end_epoch_s)
            s["max_peak"] = max(s["max_peak"], m.peak)
            if m.station_uuid:
                s["station_uuids"].add(m.station_uuid)
            dev = " ".join(x for x in (m.make, m.model) if x and x != "n/a")
            if dev:
                s["devices"].add(dev)
            s["api_versions"].add(m.api_version)
            s["sample_rates"].add(round(m.sample_rate_hz, 2))
            s["sources"].add(m.source)
            s["years"].add(m.year)

        out = []
        for sid in sorted(by_station):
            s = by_station[sid]
            out.append({
                "station_id": sid,
                "station_uuids": sorted(s["station_uuids"]),
                "devices": sorted(s["devices"]),
                "device": ", ".join(sorted(s["devices"])) or "Unknown device",
                "api_versions": sorted(s["api_versions"]),
                "sample_rates": sorted(s["sample_rates"]),
                "sources": sorted(s["sources"]),
                "years": sorted(s["years"]),
                "count": s["count"],
                "duration_s": round(s["duration_s"], 3),
                "duration_formatted": format_duration(s["duration_s"]),
                "first_epoch_s": s["first_epoch_s"],
                "last_epoch_s": s["last_epoch_s"],
                "first_iso": datetime.fromtimestamp(s["first_epoch_s"], tz=timezone.utc).isoformat(),
                "last_iso": datetime.fromtimestamp(s["last_epoch_s"], tz=timezone.utc).isoformat(),
                "max_peak": round(s["max_peak"], 6),
            })
        return out

    def get_summary(self, items: Optional[List[AudioPacketMetadata]] = None,
                    include_tracks: bool = True, include_tree_tracks: bool = True) -> Dict[str, Any]:
        """Compute totals, chronological hierarchy, station summaries and sorted tracks."""
        all_items = list(self._sorted)
        items = all_items if items is None else items

        total_duration_s = sum(m.duration_s for m in items)
        total_samples = sum(m.num_samples for m in items)
        hierarchy: Dict[int, Any] = {}
        stations_set = set()
        tracks_list = []

        for idx, item in enumerate(items):
            stations_set.add(item.station_id)
            d = item.to_dict()
            d["track_number"] = idx + 1
            if include_tracks:
                tracks_list.append(d)

            y, mth, day = item.year, item.month, item.day
            y_node = hierarchy.setdefault(y, {"year": y, "count": 0, "duration_s": 0.0, "months": {}, "stations": set()})
            y_node["count"] += 1
            y_node["duration_s"] += item.duration_s
            y_node["stations"].add(item.station_id)

            m_node = y_node["months"].setdefault(mth, {
                "month": mth, "month_name": datetime(y, mth, 1).strftime("%B"),
                "count": 0, "duration_s": 0.0, "days": {}, "stations": set(),
            })
            m_node["count"] += 1
            m_node["duration_s"] += item.duration_s
            m_node["stations"].add(item.station_id)

            d_node = m_node["days"].setdefault(day, {
                "day": day,
                "formatted_date": item.dt.strftime("%Y-%m-%d"),
                "display_date": item.dt.strftime("%a, %b %d, %Y"),
                "count": 0, "duration_s": 0.0, "tracks": [], "stations": set(),
            })
            d_node["count"] += 1
            d_node["duration_s"] += item.duration_s
            d_node["stations"].add(item.station_id)
            if include_tree_tracks:
                d_node["tracks"].append(d)

        formatted_hierarchy = []
        for y in sorted(hierarchy):
            y_item = dict(hierarchy[y])
            y_item["duration_formatted"] = format_duration(y_item["duration_s"])
            y_item["stations"] = sorted(y_item["stations"])
            months_list = []
            for mth in sorted(y_item["months"]):
                m_item = dict(y_item["months"][mth])
                m_item["duration_formatted"] = format_duration(m_item["duration_s"])
                m_item["stations"] = sorted(m_item["stations"])
                days_list = []
                for dd in sorted(m_item["days"]):
                    d_item = dict(m_item["days"][dd])
                    d_item["duration_formatted"] = format_duration(d_item["duration_s"])
                    d_item["stations"] = sorted(d_item["stations"])
                    days_list.append(d_item)
                m_item["days"] = days_list
                months_list.append(m_item)
            y_item["months"] = months_list
            formatted_hierarchy.append(y_item)

        available_years = sorted({m.year for m in all_items})
        return {
            "total_files": len(items),
            "total_duration_seconds": round(total_duration_s, 2),
            "total_duration_formatted": format_duration(total_duration_s),
            "total_samples": total_samples,
            "total_stations": len(stations_set),
            "stations": sorted(stations_set),
            "station_details": self.station_details(items),
            "available_years": available_years,
            "selectable_years": selectable_years(available_years),
            "first_epoch_s": items[0].epoch_s if items else None,
            "last_epoch_s": max(m.end_epoch_s for m in items) if items else None,
            "hierarchy": formatted_hierarchy,
            "tracks": tracks_list,
        }


# Singleton catalog instance
audio_catalog = RedVoxAudioCatalog()


# ---------------------------------------------------------------------------------------------
# Sample loading / resampling (shared with the multi-device engine)
# ---------------------------------------------------------------------------------------------


class _ArrayLRU:
    """Tiny thread-safe LRU cache for numpy arrays bounded by total bytes."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._data: "OrderedDict[Any, np.ndarray]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            arr = self._data.get(key)
            if arr is not None:
                self._data.move_to_end(key)
            return arr

    def put(self, key, arr: np.ndarray) -> None:
        with self._lock:
            if key in self._data:
                self._bytes -= self._data.pop(key).nbytes
            self._data[key] = arr
            self._bytes += arr.nbytes
            while self._bytes > self.max_bytes and len(self._data) > 1:
                _, old = self._data.popitem(last=False)
                self._bytes -= old.nbytes

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._bytes = 0


_SAMPLE_CACHE = _ArrayLRU(int(os.getenv("REDVOX_SAMPLE_CACHE_MB", 384)) * 1024 * 1024)


def load_normalized_samples(meta: AudioPacketMetadata) -> np.ndarray:
    """
    Load a packet's audio as float32 on a common full-scale (+/-1.0) for both API versions,
    so that levels are comparable across packets and devices.
    """
    key = ("raw", meta.file_id)
    cached = _SAMPLE_CACHE.get(key)
    if cached is not None:
        return cached
    if meta.api_version == "API 1000":
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

        p = WrappedRedvoxPacketM.from_compressed_path(str(meta.file_path))
        arr = np.asarray(p.get_sensors().get_audio().get_samples().get_values(), dtype=np.float32)
    else:
        from redvox.api900 import reader

        p = reader.read_rdvxz_file(str(meta.file_path))
        arr = np.asarray(p.microphone_sensor().payload_values(), dtype=np.float32) / API900_FULL_SCALE
    arr = np.nan_to_num(arr, copy=False)
    _SAMPLE_CACHE.put(key, arr)
    return arr


def extract_audio_samples(file_path: Path) -> Tuple[np.ndarray, float]:
    """
    Extract raw float32 audio samples and sample rate (Hz) directly from a `.rdvxm` or `.rdvxz`
    packet path (handling uncompressed API 1000 audio, compressed API 1000 audio via ffmpeg
    fallback, and API 900 microphone sensors).
    """
    fp = Path(file_path)
    ext = fp.suffix.lower()
    if ext == ".rdvxm":
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

        p = WrappedRedvoxPacketM.from_compressed_path(str(fp))
        s = p.get_sensors()
        if s.has_audio():
            aud = s.get_audio()
            arr = np.nan_to_num(np.asarray(aud.get_samples().get_values(), dtype=np.float32), copy=False)
            return arr, float(aud.get_sample_rate() or 0.0)
        if s.has_compressed_audio():
            ca = s.get_compressed_audio()
            sr = float(ca.get_sample_rate() or 0.0)
            raw_bytes = bytes(ca.get_audio_bytes() or b"")
            if raw_bytes:
                import subprocess
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf_in:
                    tf_in.write(raw_bytes)
                    in_path = Path(tf_in.name)
                out_path = in_path.with_suffix(".wav")
                try:
                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(in_path), "-ac", "1", str(out_path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=True,
                        timeout=20,
                    )
                    w_sr, w_pcm = wavfile.read(str(out_path))
                    if w_pcm.dtype == np.int16:
                        arr = w_pcm.astype(np.float32) / 32768.0
                    else:
                        arr = w_pcm.astype(np.float32)
                    return np.nan_to_num(arr, copy=False), float(w_sr or sr)
                finally:
                    for tmp_p in (in_path, out_path):
                        try:
                            if tmp_p.exists():
                                tmp_p.unlink()
                        except OSError:
                            pass
        return np.zeros(0, dtype=np.float32), 0.0
    if ext == ".rdvxz":
        from redvox.api900 import reader

        p = reader.read_rdvxz_file(str(fp))
        if p.has_microphone_sensor():
            mic = p.microphone_sensor()
            arr = np.nan_to_num(np.asarray(mic.payload_values(), dtype=np.float32) / API900_FULL_SCALE, copy=False)
            return arr, float(mic.sample_rate_hz() or 0.0)
    return np.zeros(0, dtype=np.float32), 0.0


def resample_audio(samples: np.ndarray, src_rate: float, dst_rate: float) -> np.ndarray:
    """Polyphase resampling between arbitrary rates (identity when equal)."""
    if samples.size == 0 or src_rate <= 0 or abs(src_rate - dst_rate) < 1e-6:
        return samples.astype(np.float32, copy=False)
    frac = Fraction(float(dst_rate) / float(src_rate)).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    if samples.size < 4:
        n_out = max(1, int(round(samples.size * dst_rate / src_rate)))
        return np.interp(np.linspace(0, samples.size - 1, n_out), np.arange(samples.size), samples).astype(np.float32)
    return scipy_signal.resample_poly(samples, up, down).astype(np.float32)


def load_resampled_samples(meta: AudioPacketMetadata, rate: float) -> np.ndarray:
    key = ("rs", meta.file_id, int(round(rate)))
    cached = _SAMPLE_CACHE.get(key)
    if cached is not None:
        return cached
    out = resample_audio(load_normalized_samples(meta), meta.sample_rate_hz, rate)
    _SAMPLE_CACHE.put(key, out)
    return out


def to_pcm16(samples: np.ndarray) -> np.ndarray:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")


# ---------------------------------------------------------------------------------------------
# Single packet WAV extraction (legacy single-file player)
# ---------------------------------------------------------------------------------------------


def extract_wav_bytes(meta: AudioPacketMetadata) -> Tuple[bytes, int, int]:
    """
    Extracts raw audio samples from the packet, peak-normalises, resamples low-rate packets for
    browser compatibility and returns ``(wav_bytes, final_sample_rate, num_samples)``.
    Caches the generated WAV file to disk.
    """
    cache_file = audio_cache_dir() / f"{meta.file_id}.wav"
    if cache_file.exists():
        wav_bytes = cache_file.read_bytes()
        try:
            rate, data = wavfile.read(io.BytesIO(wav_bytes))
            return wav_bytes, int(rate), int(len(data))
        except Exception:  # noqa: BLE001
            return wav_bytes, int(meta.sample_rate_hz), meta.num_samples

    samples = load_normalized_samples(meta)
    max_val = float(np.max(np.abs(samples))) if samples.size else 0.0
    samples_normalized = samples / max_val if max_val > 0 else samples

    final_rate = int(round(meta.sample_rate_hz))
    if meta.sample_rate_hz < MIN_BROWSER_AUDIO_SAMPLE_RATE and samples_normalized.size > 1:
        target_num_samples = int(samples_normalized.size * TARGET_RESAMPLE_RATE / meta.sample_rate_hz)
        if target_num_samples > 10:
            samples_normalized = resample_audio(samples_normalized, meta.sample_rate_hz, TARGET_RESAMPLE_RATE)
            final_rate = TARGET_RESAMPLE_RATE

    samples_pcm = to_pcm16(samples_normalized)
    buf = io.BytesIO()
    wavfile.write(buf, final_rate, samples_pcm)
    wav_bytes = buf.getvalue()

    try:
        cache_file.write_bytes(wav_bytes)
    except OSError as e:
        logger.warning("Could not write cache file %s: %s", cache_file, e)

    return wav_bytes, final_rate, len(samples_pcm)


def packet_wav_bytes(meta: AudioPacketMetadata, norm: str = "none", rate: Optional[float] = None) -> bytes:
    """WAV for archival/bulk export: native rate by default and true levels unless ``norm='file'``."""
    samples = load_normalized_samples(meta)
    if norm == "file":
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 0:
            samples = samples / peak
    out_rate = int(round(rate or meta.sample_rate_hz))
    if rate and abs(rate - meta.sample_rate_hz) > 1e-6:
        samples = resample_audio(samples, meta.sample_rate_hz, rate)
    buf = io.BytesIO()
    wavfile.write(buf, out_rate, to_pcm16(samples))
    return buf.getvalue()


def get_waveform_peaks(meta: AudioPacketMetadata, num_points: int = 200) -> List[float]:
    """Returns a downsampled normalized waveform envelope for fast visual rendering."""
    try:
        arr = load_normalized_samples(meta)
        if arr.size == 0:
            return [0.0] * num_points
        max_abs = float(np.max(np.abs(arr))) or 1.0
        norm = np.abs(arr) / max_abs
        chunk_size = max(1, norm.size // num_points)
        peaks = []
        for i in range(num_points):
            start = i * chunk_size
            end = min(norm.size, start + chunk_size)
            peaks.append(float(np.max(norm[start:end])) if start < norm.size else 0.0)
        return peaks
    except Exception as e:  # noqa: BLE001
        logger.warning("Waveform peak extraction failed for %s: %s", meta.file_id, e)
        return [0.0] * num_points
