"""
Manual Recursive Local Filesystem Importer & In-Place Library Manager.

Allows a user to select any local/mapped folder recursively (e.g. ``G:\\My Drive\\RedVox\\``)
and/or multiple individual ``.rdvxm`` / ``.rdvxz`` files and either:
  - ``move``: safely move into the centralized RedVox archive using per-device separation
    followed by RedVox's chronological hierarchy (``<device_folder>/<YYYY>/<MM>/<DD>/<HH>/``),
    derived from packet metadata first and falling back to the Unix timestamp in the filename.
    Cross-drive safe (copy to ``.part`` -> verify SHA-256 -> atomic replace -> remove source).
  - ``copy``: copy into the same centralized hierarchy while keeping originals untouched.
  - ``scan_in_place``: leave ``.rdvxm`` files exactly where they live, register the folder in
    ``ExternalLibrarySource``, cache metadata in ``RedVoxAudioCatalog``'s SQLite index, and
    persist correlated ``ProcessedPacket`` rows referencing ``external_source_path``.

Deduplication:
  Detects duplicates by **SHA-256 content hash** AND **`(station_id, packet_start_epoch_us)`**
  even when files have completely different names (both against existing DB records and within
  the same batch). In ``move`` mode, byte-identical duplicate source files are preserved by
  default unless ``delete_duplicate_sources=True`` is explicitly requested.
"""

from __future__ import annotations

import logging
import os
import shutil
import string
from datetime import datetime, timezone as dt_tz
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from django.utils import timezone as dj_tz

from .audio_engine import audio_catalog, parse_packet_metadata
from .device_sync_engine import (
    _is_on_railway,
    _record_station_id,
    _upsert_device,
    build_device_folder_name,
    is_packet_filename,
    parse_redvox_filename_key,
    sanitize_folder_component,
)
from .holistic_processor import compute_sha256
from .models import ExternalLibrarySource, IngestRun, ProcessedPacket
from .passive_ingest import passive_ingest_root, process_redvox_packet_file

logger = logging.getLogger(__name__)


def _list_windows_drives() -> List[Dict[str, Any]]:
    drives: List[Dict[str, Any]] = []
    for letter in string.ascii_uppercase:
        root = Path(f"{letter}:\\")
        if root.exists():
            drives.append({"name": f"{letter}:\\", "path": str(root), "is_dir": True})
    return drives


def browse_server_filesystem(raw_path: str = "", max_entries: int = 250) -> Dict[str, Any]:
    """Browse local/mounted server directories & ``.rdvxm``/``.rdvxz`` files (disabled on cloud Railway)."""
    if _is_on_railway():
        return {
            "supported": False,
            "error": "Direct server filesystem browsing is disabled on cloud Railway. Use the Browser Folder / Files Sync tab or run locally / in Docker with a bind-mounted drive.",
            "current_path": "",
            "parent_path": "",
            "directories": [],
            "files": [],
        }

    cleaned = (raw_path or "").strip()
    if not cleaned:
        if os.name == "nt":
            return {
                "supported": True,
                "current_path": "",
                "parent_path": "",
                "directories": _list_windows_drives(),
                "files": [],
                "home_path": str(Path.home()),
            }
        cleaned = str(Path.home())

    target = Path(cleaned).expanduser()
    if not target.exists() or not target.is_dir():
        return {
            "supported": True,
            "error": f"Directory not found: {cleaned}",
            "current_path": cleaned,
            "parent_path": str(target.parent) if target.parent != target else "",
            "directories": [],
            "files": [],
        }

    dirs: List[Dict[str, Any]] = []
    files: List[Dict[str, Any]] = []
    try:
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError:
        return {
            "supported": True,
            "error": f"Permission denied: {target}",
            "current_path": str(target),
            "parent_path": str(target.parent) if target.parent != target else "",
            "directories": [],
            "files": [],
        }

    for ent in entries:
        if len(dirs) + len(files) >= max_entries:
            break
        try:
            if ent.is_dir():
                dirs.append({"name": ent.name, "path": str(ent), "is_dir": True})
            elif ent.is_file() and is_packet_filename(ent.name, include_rdvxz=True):
                st = ent.stat()
                files.append({
                    "name": ent.name,
                    "path": str(ent),
                    "is_dir": False,
                    "size_bytes": st.st_size,
                    "mtime_iso": datetime.fromtimestamp(st.st_mtime, tz=dt_tz.utc).isoformat(),
                })
        except OSError:
            continue

    parent = str(target.parent) if target.parent != target else ("" if os.name == "nt" else "/")
    return {
        "supported": True,
        "current_path": str(target),
        "parent_path": parent,
        "directories": dirs,
        "files": files,
        "home_path": str(Path.home()),
        "truncated": len(entries) > max_entries,
    }


def _collect_source_files(source_paths: Sequence[str], recursive: bool = True) -> Tuple[List[Path], List[Path], List[str]]:
    """Expand directories & explicit file paths into ``(packet_files, source_dirs, errors)``."""
    seen: set = set()
    files: List[Path] = []
    dirs: List[Path] = []
    errors: List[str] = []
    for raw in source_paths:
        s = str(raw or "").strip()
        if not s:
            continue
        p = Path(s).expanduser()
        if not p.exists():
            errors.append(f"Path not found: {s}")
            continue
        if p.is_file():
            if not is_packet_filename(p.name, include_rdvxz=True):
                errors.append(f"Skipped unsupported file: {p.name}")
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(rp)
        elif p.is_dir():
            rd = p.resolve()
            if rd not in dirs:
                dirs.append(rd)
            iterator = rd.rglob("*") if recursive else rd.iterdir()
            for child in iterator:
                try:
                    if child.is_file() and is_packet_filename(child.name, include_rdvxz=True):
                        rc = child.resolve()
                        if rc not in seen:
                            seen.add(rc)
                            files.append(rc)
                except OSError:
                    continue
    # Prefer canonical RedVox-named packets over arbitrary renamed copies when deduplicating within a batch
    files.sort(key=lambda x: (0 if parse_redvox_filename_key(x.name) else 1, str(x).lower()))
    return files, dirs, errors


def inspect_packet_for_library(file_path: Path) -> Dict[str, Any]:
    """
    Read SHA-256 + device identity + chronological start timestamp (metadata first,
    then Unix timestamp in filename, then filesystem mtime).
    """
    st = file_path.stat()
    file_hash = compute_sha256(file_path)
    meta = parse_packet_metadata(file_path)
    fname_key = parse_redvox_filename_key(file_path.name)

    station_id = ""
    station_uuid = ""
    make = ""
    model = ""
    start_us = 0
    ts_source = "mtime"

    if meta is not None:
        station_id = (meta.station_id or "").strip()
        station_uuid = (meta.station_uuid or "").strip()
        make = (meta.make or "").strip()
        model = (meta.model or "").strip()
        if meta.first_sample_epoch_us and meta.first_sample_epoch_us > 0:
            start_us = int(round(meta.first_sample_epoch_us))
            ts_source = "metadata"

    if not station_id and fname_key:
        station_id = fname_key[0]
    if not station_id:
        station_id = f"unknown_{file_hash[:8]}"

    if start_us <= 0 and fname_key:
        start_us = int(fname_key[1])
        ts_source = "filename"
    if start_us <= 0:
        start_us = int(st.st_mtime * 1_000_000)
        ts_source = "mtime"

    start_s = start_us / 1e6
    try:
        start_dt = datetime.fromtimestamp(start_s, tz=dt_tz.utc)
    except (OverflowError, OSError, ValueError):
        start_dt = datetime.fromtimestamp(st.st_mtime, tz=dt_tz.utc)
        start_us = int(st.st_mtime * 1_000_000)
        ts_source = "mtime"

    low_hw = f"{make} {model}".lower()
    platform = "ios" if ("apple" in low_hw or "iphone" in low_hw or "ipad" in low_hw) else "android"
    device_folder = build_device_folder_name(make, model, f"st-{station_id}", platform=platform)
    ext = file_path.suffix.lower()
    canonical_file = f"{sanitize_folder_component(station_id, 'station', 40)}_{start_us}{ext}"

    return {
        "source_path": str(file_path),
        "filename": file_path.name,
        "size_bytes": st.st_size,
        "sha256_hash": file_hash,
        "station_id": station_id,
        "station_uuid": station_uuid,
        "make": make,
        "model": model,
        "platform": platform,
        "device_folder": device_folder,
        "start_us": start_us,
        "start_dt": start_dt,
        "start_iso": start_dt.isoformat(),
        "timestamp_source": ts_source,
        "target_dir": (
            passive_ingest_root()
            / device_folder
            / f"{start_dt.year:04d}"
            / f"{start_dt.month:02d}"
            / f"{start_dt.day:02d}"
            / f"{start_dt.hour:02d}"
        ),
        "target_filename": canonical_file,
    }


def _find_duplicate_packet(file_hash: str, station_id: str, start_us: int) -> Tuple[Optional[ProcessedPacket], str]:
    by_hash = ProcessedPacket.objects.filter(sha256_hash=file_hash).first()
    if by_hash is not None:
        return by_hash, "sha256"
    by_key = ProcessedPacket.objects.filter(station_id=station_id, packet_start_epoch_us=start_us).first()
    if by_key is not None:
        return by_key, "station_timestamp"
    return None, ""


def _ensure_device_from_info(info: Dict[str, Any], transport: str) -> Any:
    sid = info["station_id"]
    dev = _upsert_device(
        platform=info["platform"],
        serial=f"st-{sid}",
        transport=transport,
        manufacturer=info["make"],
        model=info["model"],
        os_version="iOS" if info["platform"] == "ios" else "Android",
        connection_state="disconnected",
    )
    _record_station_id(dev, sid)
    dev.save(update_fields=["station_ids_json", "updated_at"])
    return dev


def _safe_copy_or_move(src: Path, dest: Path, expected_sha: str, expected_size: int) -> None:
    """Cross-drive-safe atomic copy with SHA-256 verification (caller removes ``src`` for move)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dest.resolve():
        return
    if dest.exists():
        if compute_sha256(dest) == expected_sha:
            return
        dest = dest.with_name(f"{dest.stem}_{expected_sha[:8]}{dest.suffix}")
    part = dest.with_name(dest.name + ".part")
    try:
        shutil.copy2(str(src), str(part))
        if part.stat().st_size != expected_size or compute_sha256(part) != expected_sha:
            raise RuntimeError(f"Integrity verification failed copying {src.name}")
        os.replace(str(part), str(dest))
    except Exception:
        part.unlink(missing_ok=True)
        raise


def import_filesystem_packets(
    *,
    source_paths: Sequence[str],
    mode: str = "move",
    dry_run: bool = False,
    delete_duplicate_sources: bool = False,
    auto_ingest: bool = True,
    auto_convert_wav: bool = True,
    auto_transcribe: bool = True,
    auto_diarize: bool = True,
    auto_sound_label: bool = True,
    recursive: bool = True,
) -> Dict[str, Any]:
    mode = (mode or "move").strip().lower()
    if mode not in ("move", "copy", "scan_in_place"):
        return {"success": False, "error": f"Unsupported mode '{mode}'. Use move, copy, or scan_in_place."}
    if _is_on_railway():
        return {
            "success": False,
            "error": "Direct server filesystem import is disabled on cloud Railway. Upload files via the Browser Folder / Files Sync tab.",
        }

    files, dirs, collect_errors = _collect_source_files(source_paths, recursive=recursive)
    summary: Dict[str, Any] = {
        "success": True,
        "mode": mode,
        "dry_run": bool(dry_run),
        "discovered": len(files),
        "total_bytes": sum(f.stat().st_size for f in files if f.exists()),
        "new_count": 0,
        "moved_count": 0,
        "copied_count": 0,
        "indexed_in_place_count": 0,
        "duplicate_count": 0,
        "duplicate_sha256_count": 0,
        "duplicate_timestamp_count": 0,
        "duplicate_sources_removed": 0,
        "failed_count": 0,
        "by_device": {},
        "sample_plans": [],
        "registered_sources": [],
        "errors": list(collect_errors),
    }

    batch_hashes: Dict[str, str] = {}
    batch_keys: Dict[Tuple[str, int], str] = {}
    ingest_run = (
        IngestRun.objects.create(trigger=f"fs_{mode}"[:32], status="running")
        if (not dry_run and auto_ingest and files)
        else None
    )

    if not dry_run and mode == "scan_in_place":
        for d in dirs:
            src_obj, _ = ExternalLibrarySource.objects.get_or_create(
                root_path=str(d),
                defaults={"label": d.name or str(d), "recursive": recursive, "enabled": True},
            )
            if not src_obj.enabled:
                src_obj.enabled = True
                src_obj.save(update_fields=["enabled", "updated_at"])
            summary["registered_sources"].append(src_obj.to_dict())
        # Also ensure parent folders of individually selected files are registered so artifact streaming is allowed
        for f in files:
            parent_dir = f.parent.resolve()
            if not any(parent_dir == d or d in parent_dir.parents for d in dirs):
                src_obj, _ = ExternalLibrarySource.objects.get_or_create(
                    root_path=str(parent_dir),
                    defaults={"label": parent_dir.name or str(parent_dir), "recursive": False, "enabled": True},
                )
                if not any(r["id"] == src_obj.id for r in summary["registered_sources"]):
                    summary["registered_sources"].append(src_obj.to_dict())

    for fpath in files:
        try:
            info = inspect_packet_for_library(fpath)
        except Exception as exc:  # noqa: BLE001
            summary["failed_count"] += 1
            summary["errors"].append(f"{fpath.name}: {exc}")
            continue

        dev_bucket = summary["by_device"].setdefault(
            info["device_folder"],
            {
                "device_folder": info["device_folder"],
                "station_id": info["station_id"],
                "make": info["make"],
                "model": info["model"],
                "platform": info["platform"],
                "count": 0,
                "new": 0,
                "duplicate": 0,
                "bytes": 0,
            },
        )
        dev_bucket["count"] += 1
        dev_bucket["bytes"] += info["size_bytes"]

        fhash = info["sha256_hash"]
        key = (info["station_id"], info["start_us"])
        dup_pkt, dup_reason = _find_duplicate_packet(fhash, info["station_id"], info["start_us"])
        dup_of_desc = ""
        if dup_pkt is not None:
            dup_of_desc = dup_pkt.canonical_stem
        elif fhash in batch_hashes:
            dup_reason = "sha256"
            dup_of_desc = batch_hashes[fhash]
        elif key in batch_keys:
            dup_reason = "station_timestamp"
            dup_of_desc = batch_keys[key]

        dest_path = info["target_dir"] / info["target_filename"]
        if dup_reason:
            summary["duplicate_count"] += 1
            dev_bucket["duplicate"] += 1
            if dup_reason == "sha256":
                summary["duplicate_sha256_count"] += 1
            else:
                summary["duplicate_timestamp_count"] += 1
            action = f"skip_duplicate_{dup_reason}"
            if not dry_run and mode == "move" and delete_duplicate_sources and dup_reason == "sha256":
                # Only remove if distinct from the already-stored file!
                keep_existing_safe = True
                if dup_pkt and dup_pkt.external_source_path and Path(dup_pkt.external_source_path).resolve() == fpath.resolve():
                    keep_existing_safe = False
                if dup_pkt and dup_pkt.rdvxm_relpath:
                    existing_local = (passive_ingest_root().parent / dup_pkt.rdvxm_relpath).resolve()
                    if existing_local == fpath.resolve():
                        keep_existing_safe = False
                if keep_existing_safe:
                    fpath.unlink(missing_ok=True)
                    summary["duplicate_sources_removed"] += 1
                    action = "removed_duplicate_source_sha256"
            if len(summary["sample_plans"]) < 40:
                summary["sample_plans"].append({
                    "source": str(fpath),
                    "destination": str(dest_path) if mode != "scan_in_place" else str(fpath),
                    "device_folder": info["device_folder"],
                    "start_iso": info["start_iso"],
                    "timestamp_source": info["timestamp_source"],
                    "action": action,
                    "duplicate_of": dup_of_desc,
                })
            continue

        batch_hashes[fhash] = fpath.name
        batch_keys[key] = fpath.name
        summary["new_count"] += 1
        dev_bucket["new"] += 1

        if dry_run:
            if len(summary["sample_plans"]) < 40:
                summary["sample_plans"].append({
                    "source": str(fpath),
                    "destination": str(dest_path) if mode != "scan_in_place" else str(fpath),
                    "device_folder": info["device_folder"],
                    "start_iso": info["start_iso"],
                    "timestamp_source": info["timestamp_source"],
                    "action": mode,
                })
            continue

        try:
            _ensure_device_from_info(info, transport=f"fs_{mode}")
            if mode in ("move", "copy"):
                _safe_copy_or_move(fpath, dest_path, fhash, info["size_bytes"])
                ingest_src = dest_path
                keep_in_place = False
            else:
                ingest_src = fpath
                keep_in_place = True

            if auto_ingest:
                process_redvox_packet_file(
                    ingest_src,
                    ingest_run=ingest_run,
                    source=f"fs_{mode}",
                    source_data_key=f"fs_{mode}/{info['device_folder']}/{info['start_dt'].strftime('%Y/%m/%d/%H')}/{fpath.name}",
                    auto_convert_wav=auto_convert_wav,
                    auto_transcribe=auto_transcribe,
                    auto_diarize=auto_diarize,
                    auto_sound_label=auto_sound_label,
                    custom_target_dir=info["target_dir"],
                    keep_source_in_place=keep_in_place,
                )

            if mode == "move" and fpath.resolve() != dest_path.resolve():
                if dest_path.is_file() and dest_path.stat().st_size == info["size_bytes"]:
                    fpath.unlink()
                    summary["moved_count"] += 1
            elif mode == "copy":
                summary["copied_count"] += 1
            else:
                summary["indexed_in_place_count"] += 1

            if len(summary["sample_plans"]) < 40:
                summary["sample_plans"].append({
                    "source": str(fpath),
                    "destination": str(dest_path) if mode != "scan_in_place" else str(fpath),
                    "device_folder": info["device_folder"],
                    "start_iso": info["start_iso"],
                    "timestamp_source": info["timestamp_source"],
                    "action": f"{mode}_ok",
                })
        except Exception as exc:  # noqa: BLE001
            summary["failed_count"] += 1
            summary["errors"].append(f"{fpath.name}: {exc}")

    summary["by_device"] = sorted(summary["by_device"].values(), key=lambda d: (-d["count"], d["device_folder"]))

    if not dry_run:
        if mode == "scan_in_place":
            now = dj_tz.now()
            for r in summary["registered_sources"]:
                obj = ExternalLibrarySource.objects.filter(pk=r["id"]).first()
                if obj and Path(obj.root_path).is_dir():
                    cnt = 0
                    tb = 0
                    for ch in Path(obj.root_path).rglob("*") if obj.recursive else Path(obj.root_path).iterdir():
                        if ch.is_file() and is_packet_filename(ch.name, True):
                            cnt += 1
                            tb += ch.stat().st_size
                    obj.file_count = cnt
                    obj.total_bytes = tb
                    obj.last_scanned_at = now
                    obj.last_error = ""
                    obj.save(update_fields=["file_count", "total_bytes", "last_scanned_at", "last_error", "updated_at"])
        if ingest_run is not None:
            ingest_run.packets_discovered = summary["discovered"]
            ingest_run.packets_processed = summary["moved_count"] + summary["copied_count"] + summary["indexed_in_place_count"]
            ingest_run.packets_skipped_duplicate = summary["duplicate_count"]
            ingest_run.packets_failed = summary["failed_count"]
            ingest_run.error_message = "; ".join(summary["errors"][:5])
            ingest_run.status = "completed_with_errors" if summary["failed_count"] > 0 else "completed"
            ingest_run.completed_at = dj_tz.now()
            ingest_run.save()
        if summary["moved_count"] or summary["copied_count"] or summary["indexed_in_place_count"]:
            try:
                audio_catalog.scan_catalog(force=True)
            except Exception:  # noqa: BLE001
                pass

    summary["success"] = summary["failed_count"] == 0
    return summary
