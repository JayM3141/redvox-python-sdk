"""
Unified Mobile Device USB & Wireless Auto-Sync Engine (Android ADB, WebUSB, iOS, Watch Folders).

Supports all deployment topologies from a single self-contained RedVox package:
  1. Local Native (Windows/macOS/Linux) & Linux Docker (with USB passthrough):
     - Android via bundled/system ``adb`` (multi-device ``-s <serial>``, event-driven
       ``adb track-devices``, optional ADB-over-Wi-Fi ``host:port`` or remote ADB server
       ``ANDROID_ADB_SERVER_ADDRESS=host.docker.internal``).
     - iOS (iPhone/iPad) via ``pymobiledevice3`` (pure Python AFC/HouseArrest, no FUSE)
       or bundled ``libimobiledevice-utils`` + ``ifuse`` fallback on Linux/Docker.
     - Local watch folders (iCloud Drive, Finder/Apple Devices exports, MTP, SD cards).
  2. Browser Zero-Install (Railway HTTPS & Windows/macOS Docker Desktop — NO ``adb`` install):
     - Android via Tango WebUSB ADB compiled into Django's own static assets (Chrome/Edge).
     - Android & iOS via Directory Picker / iPhone Files app / Apple Shortcuts multipart upload.
  3. Optional One-Click Standalone Host USB Bridge (pure Python 3 stdlib, served directly by
     this Django app via ``/api/devices/agent/download/`` pre-pointed at the active server URL).

Safety invariants:
  - Per-device folder isolation: ``MEDIA_ROOT/usb_devices/<platform>/<Make>_<Model>_<Serial>/...``
  - Strict packet extension filter (``.rdvxm`` / ``.rdvxz`` only — never deletes app prefs/cache).
  - Active-recording age guard (skips files modified within ``min_file_age_seconds``).
  - Atomic ``.part`` pulls + byte-size verification + SHA-256 & ``(station_id, start_us)`` dedup.
  - Copy-only by default (``delete_after_verified_pull = False``); remote deletion ONLY occurs
    when explicitly enabled AND size matches AND ingest succeeded (or verified duplicate).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import platform as py_platform
import posixpath
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone as dt_tz
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from django.db import IntegrityError, close_old_connections
from django.utils import timezone as dj_tz

from .audio_engine import audio_catalog, media_root, parse_packet_metadata
from .holistic_processor import compute_sha256
from .models import (
    DEFAULT_ANDROID_REDVOX_PACKAGES,
    DEFAULT_ANDROID_REMOTE_PATHS,
    DEFAULT_IOS_BUNDLE_IDS,
    ConnectedMobileDevice,
    DeviceExtractedFile,
    DeviceSyncConfig,
    DeviceSyncRun,
    IngestRun,
    ProcessedPacket,
)
from .passive_ingest import process_redvox_packet_file

logger = logging.getLogger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_REDVOX_FNAME_RE = re.compile(r"^([A-Za-z0-9_-]{3,40})_(\d{10,19})\.(rdvxm|rdvxz)$", re.IGNORECASE)
_TCP_TARGET_RE = re.compile(r"^[A-Za-z0-9.\-]+:\d{1,5}$")
_ADB_SERIAL_RE = re.compile(r"^[A-Za-z0-9._:\-]+$")
_STAT_LINE_RE = re.compile(r"^(\d+)\|(\d+)\|(.+)$")
_SYNC_LOCK = threading.Lock()


@dataclass
class RemotePacketEntry:
    remote_path: str
    rel_path: str
    filename: str
    size_bytes: int
    mtime_epoch: int
    base_root: str = ""
    bundle_id: str = ""


# ---------------------------------------------------------------------------------------------
# Config, Paths & Sanitization Helpers
# ---------------------------------------------------------------------------------------------


def get_or_create_device_sync_config() -> DeviceSyncConfig:
    cfg, _ = DeviceSyncConfig.objects.get_or_create(config_key="default")
    return cfg


def usb_devices_root() -> Path:
    d = media_root() / "usb_devices"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sanitize_folder_component(value: str, fallback: str = "device", max_len: int = 64) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", (value or "").strip()).strip("._-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len]


def build_device_folder_name(manufacturer: str, model: str, serial: str, platform: str = "android") -> str:
    parts: List[str] = []
    mfr = sanitize_folder_component(manufacturer, fallback="", max_len=32)
    mdl = sanitize_folder_component(model, fallback="", max_len=40)
    if mfr and mfr.lower() not in ("unknown", "n_a", "na"):
        parts.append(mfr)
    if mdl and mdl.lower() not in ("unknown", "n_a", "na"):
        if not parts or not mdl.lower().startswith(parts[0].lower()):
            parts.append(mdl)
    if not parts:
        parts.append("Apple_iOS" if platform == "ios" else ("WatchFolder" if platform == "folder" else "Android"))
    ser = sanitize_folder_component(serial, fallback="unknown", max_len=48)
    # Keep a short stable suffix if serial is very long (e.g. 40-char iOS UDID)
    if len(ser) > 24:
        digest = hashlib.sha256(serial.encode("utf-8", errors="ignore")).hexdigest()[:8]
        ser = f"{ser[:12]}_{digest}"
    return sanitize_folder_component("_".join(parts + [ser]), fallback=f"{platform}_{ser}", max_len=140)


def normalize_relative_remote_path(remote_path: str, base_root: str = "") -> str:
    """
    Strip ``base_root`` safely (fixing unescaped regex / optional-char bugs like
    ``io.redvox.InfraSoundRecorder?``) and remove any leading slashes or ``..`` traversal.
    """
    rp = (remote_path or "").replace("\\", "/").strip()
    br = (base_root or "").replace("\\", "/").rstrip("/")
    if br and (rp == br or rp.startswith(br + "/")):
        rel = rp[len(br) :].lstrip("/")
    else:
        rel = rp.lstrip("/")
    safe_parts: List[str] = []
    for part in rel.split("/"):
        if not part or part in (".", ".."):
            continue
        safe_parts.append(sanitize_folder_component(part, fallback="item", max_len=120))
    if not safe_parts:
        safe_parts.append(sanitize_folder_component(posixpath.basename(rp) or "packet.rdvxm", max_len=120))
    return "/".join(safe_parts)


def allowed_packet_extensions(include_rdvxz: bool = True) -> Tuple[str, ...]:
    return (".rdvxm", ".rdvxz") if include_rdvxz else (".rdvxm",)


def is_packet_filename(name: str, include_rdvxz: bool = True) -> bool:
    return (name or "").lower().endswith(allowed_packet_extensions(include_rdvxz))


def parse_redvox_filename_key(filename: str) -> Optional[Tuple[str, int]]:
    m = _REDVOX_FNAME_RE.match(Path(filename or "").name)
    if not m:
        return None
    station_id = m.group(1)
    try:
        ts_val = int(m.group(2))
    except ValueError:
        return None
    # Convert seconds/ms to microseconds if shorter than 16 digits
    if ts_val < 10 ** 11:
        ts_val *= 1_000_000
    elif ts_val < 10 ** 14:
        ts_val *= 1_000
    return station_id, ts_val


def _posix_single_quote(path_str: str) -> str:
    return "'" + (path_str or "").replace("'", "'\"'\"'") + "'"


def _effective_delete_after_pull(config: DeviceSyncConfig, device: ConnectedMobileDevice) -> bool:
    if device.delete_after_pull_override is not None:
        return bool(device.delete_after_pull_override)
    return bool(config.delete_after_verified_pull)


def _safe_device_dest(device: ConnectedMobileDevice, rel_posix: str) -> Path:
    dev_root = (usb_devices_root() / sanitize_folder_component(device.platform, "device") / sanitize_folder_component(device.folder_name, "device")).resolve()
    dev_root.mkdir(parents=True, exist_ok=True)
    parts = [p for p in rel_posix.replace("\\", "/").split("/") if p and p not in (".", "..")]
    if not parts:
        parts = [f"packet_{int(time.time())}.rdvxm"]
    dest = (dev_root.joinpath(*parts)).resolve()
    dest.relative_to(dev_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _mirror_to_custom_root(config: DeviceSyncConfig, device: ConnectedMobileDevice, rel_posix: str, src_file: Path) -> str:
    raw_root = (config.custom_extract_root or "").strip()
    if not raw_root:
        return ""
    try:
        base = Path(raw_root).expanduser().resolve()
        dev_dir = (base / sanitize_folder_component(device.folder_name, "device")).resolve()
        dev_dir.relative_to(base)
        parts = [p for p in rel_posix.replace("\\", "/").split("/") if p and p not in (".", "..")]
        dst = (dev_dir.joinpath(*parts)).resolve()
        dst.relative_to(dev_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src_file.stat().st_size:
            shutil.copy2(str(src_file), str(dst))
        return str(dst)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Custom extract mirror failed for %s: %s", src_file.name, exc)
        return ""


def _record_station_id(device: ConnectedMobileDevice, station_id: str) -> None:
    sid = (station_id or "").strip()
    if not sid:
        return
    current = list(device.station_ids_json or [])
    if sid not in current:
        current.append(sid)
        device.station_ids_json = sorted(current)


DEVICE_COLOR_PALETTE = [
    "#2563eb",  # royal blue
    "#dc2626",  # crimson
    "#16a34a",  # emerald
    "#d97706",  # amber
    "#7c3aed",  # violet
    "#0891b2",  # cyan
    "#db2777",  # magenta
    "#65a30d",  # lime
    "#ea580c",  # orange
    "#4f46e5",  # indigo
    "#0d9488",  # teal
    "#e11d48",  # rose
    "#0284c7",  # sky
    "#9333ea",  # purple
    "#ca8a04",  # gold
    "#059669",  # green
    "#c026d3",  # fuchsia
    "#b45309",  # bronze
    "#1d4ed8",  # cobalt
    "#be123c",  # ruby
]


def assign_fixed_device_color(device_key: str) -> str:
    """
    Pick a deterministic, visually distinct fixed hex color for a device key.
    Prefers an unused color from ``DEVICE_COLOR_PALETTE`` starting at a SHA-256-seeded
    index so each device keeps a unique, stable color across time once saved.
    """
    seed = int(hashlib.sha256((device_key or "redvox").encode("utf-8", errors="ignore")).hexdigest()[:8], 16)
    n = len(DEVICE_COLOR_PALETTE)
    start = seed % n
    try:
        used = {
            c.strip().lower()
            for c in ConnectedMobileDevice.objects.exclude(color_hex="").values_list("color_hex", flat=True)
            if c
        }
    except Exception:  # noqa: BLE001
        used = set()
    for offset in range(n):
        candidate = DEVICE_COLOR_PALETTE[(start + offset) % n]
        if candidate.lower() not in used:
            return candidate
    return DEVICE_COLOR_PALETTE[start]


def _upsert_device(
    *,
    platform: str,
    serial: str,
    transport: str,
    manufacturer: str = "",
    model: str = "",
    os_version: str = "",
    friendly_name: str = "",
    connection_state: str = "connected",
    redvox_installed: Optional[bool] = None,
    redvox_packages: Optional[List[str]] = None,
) -> ConnectedMobileDevice:
    uid = f"{platform}:{serial}"
    folder = build_device_folder_name(manufacturer, model, serial, platform=platform)
    now = dj_tz.now()
    dev, created = ConnectedMobileDevice.objects.get_or_create(
        device_uid=uid,
        defaults={
            "platform": platform,
            "serial": serial,
            "transport": transport,
            "manufacturer": manufacturer,
            "model": model,
            "os_version": os_version,
            "friendly_name": friendly_name,
            "folder_name": folder,
            "color_hex": assign_fixed_device_color(uid),
            "redvox_installed": redvox_installed,
            "redvox_packages_json": list(redvox_packages or []),
            "connection_state": connection_state,
            "last_seen_at": now,
        },
    )
    if not created:
        dirty: List[str] = ["last_seen_at", "updated_at"]
        dev.last_seen_at = now
        if not dev.color_hex:
            dev.color_hex = assign_fixed_device_color(uid)
            dirty.append("color_hex")
        if redvox_installed is not None and dev.redvox_installed != redvox_installed:
            dev.redvox_installed = redvox_installed
            dirty.append("redvox_installed")
        if redvox_packages is not None and list(redvox_packages) != list(dev.redvox_packages_json or []):
            dev.redvox_packages_json = list(redvox_packages)
            dirty.append("redvox_packages_json")
        if transport and dev.transport != transport:
            dev.transport = transport
            dirty.append("transport")
        if manufacturer and not dev.manufacturer:
            dev.manufacturer = manufacturer
            dirty.append("manufacturer")
        if model and not dev.model:
            dev.model = model
            dirty.append("model")
        if os_version and dev.os_version != os_version:
            dev.os_version = os_version
            dirty.append("os_version")
        if friendly_name and not dev.friendly_name:
            dev.friendly_name = friendly_name
            dirty.append("friendly_name")
        if connection_state and dev.connection_state != connection_state:
            dev.connection_state = connection_state
            dirty.append("connection_state")
        # Keep existing folder_name stable once created unless it was previously generic Android/iOS unknown
        if dev.folder_name.startswith(("Android_", "Apple_iOS_")) and (manufacturer or model):
            new_folder = build_device_folder_name(dev.manufacturer, dev.model, dev.serial, platform=platform)
            if new_folder != dev.folder_name and not (usb_devices_root() / platform / dev.folder_name).exists():
                dev.folder_name = new_folder
                dirty.append("folder_name")
        dev.save(update_fields=dirty)
    return dev


# ---------------------------------------------------------------------------------------------
# Environment & Bundled Tool Discovery
# ---------------------------------------------------------------------------------------------


def find_adb_binary(config: Optional[DeviceSyncConfig] = None) -> Optional[str]:
    candidates: List[str] = []
    if config and config.adb_binary_path:
        candidates.append(config.adb_binary_path.strip())
    env_bin = os.getenv("REDVOX_ADB_PATH", "").strip()
    if env_bin:
        candidates.append(env_bin)
    found = shutil.which("adb")
    if found:
        candidates.append(found)
    if os.name == "nt":
        local_app = os.getenv("LOCALAPPDATA", "")
        candidates.extend([
            r"C:\ADB\platform-tools\adb.exe",
            r"C:\platform-tools\adb.exe",
            r"C:\Android\platform-tools\adb.exe",
            str(Path(local_app) / "Android" / "Sdk" / "platform-tools" / "adb.exe") if local_app else "",
        ])
    else:
        candidates.extend([
            "/usr/bin/adb",
            "/usr/local/bin/adb",
            str(Path.home() / "Android" / "Sdk" / "platform-tools" / "adb"),
            str(Path.home() / "Library" / "Android" / "sdk" / "platform-tools" / "adb"),
        ])
    for c in candidates:
        if c and Path(c).is_file():
            return str(Path(c))
    return None


def _adb_base_cmd(config: Optional[DeviceSyncConfig] = None) -> Tuple[Optional[str], List[str]]:
    adb_bin = find_adb_binary(config)
    if not adb_bin:
        return None, []
    cmd = [adb_bin]
    host = ((config.adb_server_host if config else "") or os.getenv("ANDROID_ADB_SERVER_ADDRESS", "")).strip()
    port = int((config.adb_server_port if config else 5037) or os.getenv("ANDROID_ADB_SERVER_PORT", "5037") or 5037)
    if host:
        cmd.extend(["-H", host, "-P", str(port)])
    return adb_bin, cmd


def _has_pymobiledevice3() -> bool:
    return importlib.util.find_spec("pymobiledevice3") is not None


def _has_webusb_bundle() -> bool:
    static_root = Path(__file__).resolve().parent / "static" / "nextgen" / "assets"
    return (static_root / "webusb-adb.js").is_file() or (static_root / "index.js").is_file()


def _is_in_docker() -> bool:
    return Path("/.dockerenv").exists() or os.getenv("REDVOX_IN_DOCKER", "").lower() in ("1", "true", "yes")


def _is_on_railway() -> bool:
    return bool(
        os.getenv("RAILWAY_ENVIRONMENT")
        or os.getenv("RAILWAY_PROJECT_ID")
        or os.getenv("RAILWAY_SERVICE_ID")
    )


def _adb_version_string(adb_bin: Optional[str]) -> str:
    if not adb_bin:
        return ""
    try:
        res = subprocess.run([adb_bin, "version"], capture_output=True, text=True, timeout=4, check=False)
        first = (res.stdout or "").splitlines()
        return first[0].strip() if first else ""
    except Exception:  # noqa: BLE001
        return ""


def _can_reach_remote_adb(config: Optional[DeviceSyncConfig]) -> bool:
    host = ((config.adb_server_host if config else "") or os.getenv("ANDROID_ADB_SERVER_ADDRESS", "")).strip()
    if not host:
        return False
    port = int((config.adb_server_port if config else 5037) or 5037)
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def detect_device_sync_capabilities(config: Optional[DeviceSyncConfig] = None) -> Dict[str, Any]:
    if config is None:
        config = get_or_create_device_sync_config()
    adb_bin = find_adb_binary(config)
    idevice_id = shutil.which("idevice_id")
    ideviceinfo = shutil.which("ideviceinfo")
    ifuse_bin = shutil.which("ifuse")
    usbmuxd_bin = shutil.which("usbmuxd")
    has_pmd3 = _has_pymobiledevice3()
    in_docker = _is_in_docker()
    on_railway = _is_on_railway()
    has_usb_bus = True if os.name == "nt" else Path("/dev/bus/usb").exists()
    has_fuse = Path("/dev/fuse").exists()
    has_usbmux_sock = Path("/var/run/usbmuxd").exists()
    adb_server_host = (config.adb_server_host or os.getenv("ANDROID_ADB_SERVER_ADDRESS", "")).strip()
    adb_tcp_targets = list(config.android_tcp_targets_json or [])
    webusb_bundle = (Path(__file__).resolve().parent / "static" / "nextgen" / "assets" / "webusb-adb.js").is_file()

    # Determine whether server-side USB probing makes sense (avoid subprocess spam on Railway)
    server_adb_usb_capable = bool(adb_bin and (not on_railway) and (not in_docker or has_usb_bus or adb_server_host or adb_tcp_targets))
    server_ios_usb_capable = bool(
        (not on_railway)
        and (
            (has_pmd3 and (os.name == "nt" or has_usbmux_sock or has_usb_bus or py_platform.system() == "Darwin"))
            or (idevice_id and (has_usbmux_sock or py_platform.system() == "Darwin"))
        )
    )

    if on_railway:
        deployment_mode = "cloud_railway"
        recommended_android = "browser_webusb"
        recommended_ios = "browser_folder_or_iphone_files"
    elif in_docker and not has_usb_bus:
        deployment_mode = "docker_desktop_vm"
        recommended_android = "browser_webusb" if not adb_server_host else "adb_remote_server"
        recommended_ios = "browser_folder_or_host_bridge"
    elif in_docker and has_usb_bus:
        deployment_mode = "docker_linux_usb"
        recommended_android = "adb_usb_bundled"
        recommended_ios = "ios_usb_bundled" if (has_pmd3 or (idevice_id and ifuse_bin and has_fuse)) else "browser_folder_or_iphone_files"
    else:
        deployment_mode = "local_native"
        recommended_android = "adb_usb_native" if adb_bin else "browser_webusb"
        recommended_ios = "ios_usb_pymobiledevice3" if has_pmd3 else "browser_folder_or_iphone_files"

    return {
        "os": py_platform.system(),
        "in_docker": in_docker,
        "on_railway": on_railway,
        "deployment_mode": deployment_mode,
        "recommended_android": recommended_android,
        "recommended_ios": recommended_ios,
        "adb_available": bool(adb_bin),
        "adb_path": adb_bin or "",
        "adb_version": _adb_version_string(adb_bin) if adb_bin else "",
        "adb_server_host": adb_server_host,
        "adb_server_port": int(config.adb_server_port or 5037),
        "adb_tcp_targets_count": len(adb_tcp_targets),
        "server_adb_usb_capable": server_adb_usb_capable,
        "webusb_bundle_available": webusb_bundle,
        "has_dev_bus_usb": has_usb_bus,
        "has_dev_fuse": has_fuse,
        "has_usbmuxd_socket": has_usbmux_sock,
        "ios_pymobiledevice3": has_pmd3,
        "ios_idevice_id": bool(idevice_id),
        "ios_ideviceinfo": bool(ideviceinfo),
        "ios_ifuse": bool(ifuse_bin),
        "ios_usbmuxd": bool(usbmuxd_bin),
        "ios_mount_ready": bool(has_pmd3 or (idevice_id and ifuse_bin and has_fuse and has_usbmux_sock)),
        "server_ios_usb_capable": server_ios_usb_capable,
        "watch_folders_count": len(config.watch_folders_json or []),
        "usb_devices_root": str(usb_devices_root()),
    }


# ---------------------------------------------------------------------------------------------
# Android ADB Backend (Multi-Device Safe, Hardened Pull & Optional Verified Delete)
# ---------------------------------------------------------------------------------------------


def _run_adb(
    args: Sequence[str],
    config: Optional[DeviceSyncConfig] = None,
    serial: Optional[str] = None,
    timeout: float = 20.0,
) -> subprocess.CompletedProcess:
    adb_bin, base = _adb_base_cmd(config)
    if not adb_bin:
        raise RuntimeError("adb binary not found")
    cmd = list(base)
    if serial:
        if not _ADB_SERIAL_RE.match(serial):
            raise ValueError(f"Invalid ADB serial: {serial!r}")
        cmd.extend(["-s", serial])
    cmd.extend(args)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=flags, check=False)


def parse_adb_devices_output(stdout: str) -> List[Dict[str, str]]:
    """Parse ``adb devices -l`` output into structured dicts."""
    devices: List[Dict[str, str]] = []
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("*") or line.lower().startswith("list of devices"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial = parts[0]
        state = parts[1].lower()
        meta: Dict[str, str] = {"serial": serial, "state": state}
        for tok in parts[2:]:
            if ":" in tok:
                k, v = tok.split(":", 1)
                meta[k.strip()] = v.strip()
        devices.append(meta)
    return devices


def _adb_getprop(serial: str, prop: str, config: DeviceSyncConfig) -> str:
    try:
        res = _run_adb(["shell", "-T", "getprop", prop], config=config, serial=serial, timeout=6.0)
        if res.returncode != 0:
            res = _run_adb(["shell", "getprop", prop], config=config, serial=serial, timeout=6.0)
        return (res.stdout or "").strip() if res.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def connect_adb_wifi(target: str, config: Optional[DeviceSyncConfig] = None) -> Dict[str, Any]:
    target = (target or "").strip()
    if not _TCP_TARGET_RE.match(target):
        return {"success": False, "error": "Target must be host:port (e.g. 192.168.1.42:5555)."}
    if config is None:
        config = get_or_create_device_sync_config()
    try:
        res = _run_adb(["connect", target], config=config, timeout=10.0)
        out = ((res.stdout or "") + " " + (res.stderr or "")).strip()
        ok = res.returncode == 0 and ("connected to" in out.lower() or "already connected" in out.lower())
        if ok:
            targets = list(config.android_tcp_targets_json or [])
            if target not in targets:
                targets.append(target)
                config.android_tcp_targets_json = targets
                config.save(update_fields=["android_tcp_targets_json", "updated_at"])
        return {"success": ok, "target": target, "message": out}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "target": target, "error": str(exc)}


def disconnect_adb_wifi(target: str, config: Optional[DeviceSyncConfig] = None) -> Dict[str, Any]:
    target = (target or "").strip()
    if config is None:
        config = get_or_create_device_sync_config()
    targets = [t for t in (config.android_tcp_targets_json or []) if t != target]
    config.android_tcp_targets_json = targets
    config.save(update_fields=["android_tcp_targets_json", "updated_at"])
    if not _TCP_TARGET_RE.match(target):
        return {"success": True, "target": target, "message": "Removed from saved list."}
    try:
        res = _run_adb(["disconnect", target], config=config, timeout=8.0)
        return {"success": res.returncode == 0, "target": target, "message": (res.stdout or res.stderr or "").strip()}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "target": target, "error": str(exc)}


def check_adb_redvox_installed(
    serial: str,
    config: Optional[DeviceSyncConfig] = None,
) -> Tuple[Optional[bool], List[str]]:
    """
    Verify whether an Android device has a RedVox package installed via ``pm list packages``.
    Returns ``(True, matched_packages)``, ``(False, [])``, or ``(None, [])`` if the query failed.
    """
    patterns = [
        str(p).strip().lower()
        for p in ((config.android_redvox_packages_json if config else None) or DEFAULT_ANDROID_REDVOX_PACKAGES)
        if str(p).strip()
    ]
    try:
        res = _run_adb(["shell", "-T", "pm", "list", "packages"], config=config, serial=serial, timeout=10.0)
        if res.returncode != 0:
            res = _run_adb(["shell", "pm", "list", "packages"], config=config, serial=serial, timeout=10.0)
    except Exception as exc:  # noqa: BLE001
        logger.debug("pm list packages failed on %s: %s", serial, exc)
        return None, []
    if res.returncode != 0:
        return None, []
    matched: List[str] = []
    for raw in (res.stdout or "").splitlines():
        line = raw.strip()
        if line.startswith("package:"):
            pkg = line[len("package:") :].strip()
        else:
            pkg = line
        if not pkg:
            continue
        low = pkg.lower()
        for pat in patterns:
            if low == pat or low.startswith(pat) or (pat.endswith(".") and low.startswith(pat)) or (len(pat) >= 5 and "." not in pat and pat in low):
                if pkg not in matched:
                    matched.append(pkg)
                break
    return bool(matched), sorted(matched)


def list_adb_devices(config: DeviceSyncConfig, connect_saved_wifi: bool = True) -> List[Dict[str, Any]]:
    if not find_adb_binary(config):
        return []
    if connect_saved_wifi:
        for target in list(config.android_tcp_targets_json or []):
            if _TCP_TARGET_RE.match(str(target).strip()):
                try:
                    _run_adb(["connect", str(target).strip()], config=config, timeout=5.0)
                except Exception:  # noqa: BLE001
                    pass
    try:
        res = _run_adb(["devices", "-l"], config=config, timeout=10.0)
    except Exception as exc:  # noqa: BLE001
        logger.debug("adb devices failed: %s", exc)
        return []
    if res.returncode != 0:
        return []
    parsed = parse_adb_devices_output(res.stdout)
    for item in parsed:
        serial = item["serial"]
        item["transport"] = "adb_wifi" if ":" in serial else "adb_usb"
        if item["state"] == "device":
            mfr = _adb_getprop(serial, "ro.product.manufacturer", config)
            mdl = _adb_getprop(serial, "ro.product.model", config) or item.get("model", "")
            os_ver = _adb_getprop(serial, "ro.build.version.release", config)
            has_rv, rv_pkgs = check_adb_redvox_installed(serial, config)
            item["manufacturer"] = mfr
            item["model"] = mdl
            item["os_version"] = f"Android {os_ver}" if os_ver else "Android"
            item["connection_state"] = "connected"
            item["redvox_installed"] = has_rv
            item["redvox_packages"] = rv_pkgs
        else:
            item["manufacturer"] = ""
            item["model"] = item.get("model", "")
            item["os_version"] = "Android"
            item["connection_state"] = item["state"] if item["state"] in ("unauthorized", "offline") else "offline"
            item["redvox_installed"] = None
            item["redvox_packages"] = []
    return parsed


def scan_adb_device_files(
    serial: str,
    remote_paths: Sequence[str],
    include_rdvxz: bool = True,
    config: Optional[DeviceSyncConfig] = None,
) -> List[RemotePacketEntry]:
    """
    Enumerate strictly ``.rdvxm`` (and optionally ``.rdvxz``) files on a specific Android device
    using POSIX-quoted ``find`` + ``stat -c '%s|%Y|%n'`` (with plain ``find`` fallback).
    Deduplicates overlapping roots (e.g. ``.../files`` inside ``.../io.redvox.InfraSoundRecorder``).
    """
    seen_paths: Dict[str, RemotePacketEntry] = {}
    name_expr = "\\( -iname '*.rdvxm' -o -iname '*.rdvxz' \\)" if include_rdvxz else "-iname '*.rdvxm'"
    # Sort deepest base roots first so relative paths stay clean when roots overlap
    ordered_roots = sorted(
        [str(p).strip().rstrip("/") for p in remote_paths if str(p).strip().startswith("/")],
        key=len,
        reverse=True,
    )
    for base in ordered_roots:
        q_base = _posix_single_quote(base)
        shell_cmd = f"if [ -d {q_base} ]; then find {q_base} -type f {name_expr} -exec stat -c '%s|%Y|%n' {{}} + 2>/dev/null; fi"
        try:
            res = _run_adb(["shell", "-T", shell_cmd], config=config, serial=serial, timeout=30.0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ADB scan failed on %s (%s): %s", serial, base, exc)
            continue
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        if not lines:
            # Fallback if toybox stat syntax is unavailable on an older Android build
            fb_cmd = f"if [ -d {q_base} ]; then find {q_base} -type f {name_expr} 2>/dev/null; fi"
            try:
                fb = _run_adb(["shell", "-T", fb_cmd], config=config, serial=serial, timeout=30.0)
                lines = [ln.strip() for ln in (fb.stdout or "").splitlines() if ln.strip()]
            except Exception:  # noqa: BLE001
                lines = []
        for ln in lines:
            m = _STAT_LINE_RE.match(ln)
            if m:
                size_b, mtime_s, rpath = int(m.group(1)), int(m.group(2)), m.group(3).strip()
            else:
                size_b, mtime_s, rpath = 0, 0, ln
            if not rpath.startswith("/") or not is_packet_filename(rpath, include_rdvxz):
                continue
            if rpath in seen_paths:
                continue
            rel = normalize_relative_remote_path(rpath, base_root=base)
            seen_paths[rpath] = RemotePacketEntry(
                remote_path=rpath,
                rel_path=rel,
                filename=posixpath.basename(rpath),
                size_bytes=size_b,
                mtime_epoch=mtime_s,
                base_root=base,
            )
    return sorted(seen_paths.values(), key=lambda e: e.remote_path)


def _ingest_local_extracted_file(
    *,
    device: ConnectedMobileDevice,
    entry: RemotePacketEntry,
    dest_path: Path,
    config: DeviceSyncConfig,
    ingest_run: Optional[IngestRun],
    source_tag: str,
) -> Tuple[DeviceExtractedFile, bool]:
    """
    Record an extracted file in ``DeviceExtractedFile`` and optionally ingest it via
    ``process_redvox_packet_file``. Returns ``(record, safe_to_delete_remote)``.
    """
    actual_size = dest_path.stat().st_size
    file_hash = compute_sha256(dest_path)
    m_root = media_root().resolve()
    local_rel = dest_path.resolve().relative_to(m_root).as_posix()
    mirror_path = _mirror_to_custom_root(config, device, entry.rel_path, dest_path)

    pkt_obj: Optional[ProcessedPacket] = None
    station_id = ""
    status = "pulled"
    err_msg = ""
    safe_delete = False

    if config.auto_ingest_into_passive:
        try:
            pkt_obj, was_dup = process_redvox_packet_file(
                dest_path,
                monitored_station=None,
                ingest_run=ingest_run,
                source=source_tag,
                source_data_key=f"{source_tag}/{device.folder_name}/{entry.rel_path}",
            )
            station_id = pkt_obj.station_id
            _record_station_id(device, station_id)
            status = "duplicate" if was_dup else "ingested"
            safe_delete = actual_size > 0
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            err_msg = f"{type(exc).__name__}: {exc}"
            safe_delete = False
    else:
        meta = parse_packet_metadata(dest_path)
        if meta is not None:
            station_id = meta.station_id
            _record_station_id(device, station_id)
        safe_delete = actual_size > 0

    rec, _ = DeviceExtractedFile.objects.update_or_create(
        device=device,
        remote_path=entry.remote_path,
        remote_size_bytes=entry.size_bytes or actual_size,
        remote_mtime_epoch=entry.mtime_epoch,
        defaults={
            "filename": entry.filename,
            "sha256_hash": file_hash,
            "local_relpath": local_rel,
            "mirror_path": mirror_path,
            "station_id": station_id,
            "processed_packet": pkt_obj,
            "status": status,
            "error_message": err_msg,
        },
    )
    return rec, safe_delete


def _already_known_remote(device: ConnectedMobileDevice, entry: RemotePacketEntry) -> bool:
    if DeviceExtractedFile.objects.filter(
        device=device,
        remote_path=entry.remote_path,
        remote_size_bytes=entry.size_bytes,
        remote_mtime_epoch=entry.mtime_epoch,
    ).exists():
        return True
    parsed_key = parse_redvox_filename_key(entry.filename)
    if parsed_key and ProcessedPacket.objects.filter(station_id=parsed_key[0], packet_start_epoch_us=parsed_key[1]).exists():
        return True
    return False


def sync_adb_device(
    device: ConnectedMobileDevice,
    config: DeviceSyncConfig,
    ingest_run: Optional[IngestRun] = None,
    delete_override: Optional[bool] = None,
) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "device_uid": device.device_uid,
        "platform": "android",
        "discovered": 0,
        "pulled": 0,
        "ingested": 0,
        "skipped_duplicate": 0,
        "skipped_active": 0,
        "deleted_remote": 0,
        "failed": 0,
        "bytes": 0,
        "errors": [],
    }
    if device.connection_state not in ("connected", "syncing"):
        return stats
    do_delete = bool(delete_override) if delete_override is not None else _effective_delete_after_pull(config, device)
    remote_paths = list(config.android_remote_paths_json or DEFAULT_ANDROID_REMOTE_PATHS)
    entries = scan_adb_device_files(device.serial, remote_paths, include_rdvxz=config.include_rdvxz, config=config)
    stats["discovered"] = len(entries)
    now_s = int(time.time())
    min_age = max(0, int(config.min_file_age_seconds or 0))

    prev_state = device.connection_state
    device.connection_state = "syncing"
    device.save(update_fields=["connection_state", "updated_at"])

    try:
        # Phase 1: Pull ALL unseen, non-active .rdvxm/.rdvxz files from the phone first so the
        # user sees every file extracted onto disk immediately and can safely unplug even while
        # Phase 2 (WAV conversion, holistic sensor extraction & transcription) runs.
        pulled_items: List[Tuple[RemotePacketEntry, Path, int]] = []
        for entry in entries:
            if _already_known_remote(device, entry):
                stats["skipped_duplicate"] += 1
                continue
            if entry.mtime_epoch > 0 and min_age > 0 and (now_s - entry.mtime_epoch) < min_age:
                stats["skipped_active"] += 1
                continue
            try:
                dest = _safe_device_dest(device, entry.rel_path)
                if dest.is_file() and entry.size_bytes > 0 and dest.stat().st_size == entry.size_bytes:
                    pulled_size = dest.stat().st_size
                else:
                    tmp_part = dest.with_name(dest.name + ".part")
                    if tmp_part.exists():
                        tmp_part.unlink()
                    pull_res = _run_adb(
                        ["pull", "-a", entry.remote_path, str(tmp_part)],
                        config=config,
                        serial=device.serial,
                        timeout=120.0,
                    )
                    if pull_res.returncode != 0 or not tmp_part.is_file():
                        if tmp_part.exists():
                            tmp_part.unlink(missing_ok=True)
                        raise RuntimeError((pull_res.stderr or pull_res.stdout or f"adb pull exited {pull_res.returncode}").strip())
                    pulled_size = tmp_part.stat().st_size
                    if pulled_size <= 0 or (entry.size_bytes > 0 and pulled_size != entry.size_bytes):
                        tmp_part.unlink(missing_ok=True)
                        raise RuntimeError(f"Size mismatch after pull: got {pulled_size}, expected {entry.size_bytes}")
                    os.replace(str(tmp_part), str(dest))
                stats["pulled"] += 1
                stats["bytes"] += pulled_size
                pulled_items.append((entry, dest, pulled_size))
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                stats["errors"].append(f"{entry.filename}: {exc}")

        if stats["pulled"] > 0:
            device.total_files_pulled += stats["pulled"]
            device.total_bytes_pulled += stats["bytes"]
            device.save(update_fields=["total_files_pulled", "total_bytes_pulled", "updated_at"])

        # Phase 2: Ingest each pulled packet into the passive pipeline & persist live progress
        for entry, dest, pulled_size in pulled_items:
            try:
                rec, safe_delete = _ingest_local_extracted_file(
                    device=device,
                    entry=entry,
                    dest_path=dest,
                    config=config,
                    ingest_run=ingest_run,
                    source_tag="android_usb" if device.transport != "adb_wifi" else "android_wifi",
                )
                if rec.status == "ingested":
                    stats["ingested"] += 1
                    device.save(update_fields=["station_ids_json", "updated_at"])
                elif rec.status == "duplicate":
                    stats["skipped_duplicate"] += 1
                elif rec.status == "failed":
                    stats["failed"] += 1
                    stats["errors"].append(f"{entry.filename}: {rec.error_message}")

                if do_delete and safe_delete and dest.is_file() and dest.stat().st_size == pulled_size:
                    rm_res = _run_adb(
                        ["shell", "-T", f"rm -f -- {_posix_single_quote(entry.remote_path)}"],
                        config=config,
                        serial=device.serial,
                        timeout=15.0,
                    )
                    if rm_res.returncode == 0:
                        rec.deleted_from_device = True
                        rec.deleted_from_device_at = dj_tz.now()
                        rec.save(update_fields=["deleted_from_device", "deleted_from_device_at"])
                        stats["deleted_remote"] += 1
                        device.total_files_deleted_remote += 1
                    else:
                        stats["errors"].append(f"Delete failed for {entry.filename}: {(rm_res.stderr or rm_res.stdout or '').strip()}")
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                stats["errors"].append(f"{entry.filename}: {exc}")

        device.last_synced_at = dj_tz.now()
        device.last_error = "; ".join(stats["errors"][:3]) if stats["errors"] else ""
    finally:
        device.connection_state = "connected" if prev_state in ("connected", "syncing") else prev_state
        device.save(update_fields=[
            "connection_state", "station_ids_json", "total_files_pulled",
            "total_bytes_pulled", "total_files_deleted_remote",
            "last_synced_at", "last_error", "updated_at",
        ])
    return stats


# ---------------------------------------------------------------------------------------------
# iOS USB Backend (pymobiledevice3 AFC/HouseArrest + libimobiledevice/ifuse fallback)
# ---------------------------------------------------------------------------------------------


def list_ios_devices(config: DeviceSyncConfig) -> List[Dict[str, str]]:
    if not config.ios_enabled:
        return []
    devices: List[Dict[str, str]] = []
    if _has_pymobiledevice3():
        try:
            from pymobiledevice3 import usbmux  # type: ignore[import-not-found]
            from pymobiledevice3.lockdown import create_using_usbmux  # type: ignore[import-not-found]

            for mux_dev in usbmux.list_devices():
                udid = str(getattr(mux_dev, "serial", "") or "").strip()
                if not udid:
                    continue
                info: Dict[str, str] = {
                    "serial": udid,
                    "manufacturer": "Apple",
                    "model": "iOS Device",
                    "os_version": "iOS",
                    "friendly_name": "",
                    "transport": "ios_pymobiledevice3",
                    "connection_state": "connected",
                }
                try:
                    ld = create_using_usbmux(serial=udid)
                    vals = getattr(ld, "all_values", {}) or {}
                    info["model"] = str(vals.get("ProductType") or vals.get("DeviceClass") or "iOS Device")
                    pv = str(vals.get("ProductVersion") or "")
                    info["os_version"] = f"iOS {pv}" if pv else "iOS"
                    info["friendly_name"] = str(vals.get("DeviceName") or "")
                    if not getattr(ld, "paired", True):
                        info["connection_state"] = "unpaired"
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc).lower()
                    info["connection_state"] = "unpaired" if ("pair" in msg or "trust" in msg or "lock" in msg) else "offline"
                devices.append(info)
            return devices
        except Exception as exc:  # noqa: BLE001
            logger.debug("pymobiledevice3 list_devices skipped: %s", exc)

    idevice_id = shutil.which("idevice_id")
    if idevice_id:
        try:
            res = subprocess.run([idevice_id, "-l"], capture_output=True, text=True, timeout=6, check=False)
            if res.returncode == 0:
                ideviceinfo = shutil.which("ideviceinfo")
                for line in (res.stdout or "").splitlines():
                    udid = line.strip()
                    if not udid:
                        continue
                    info = {
                        "serial": udid,
                        "manufacturer": "Apple",
                        "model": "iOS Device",
                        "os_version": "iOS",
                        "friendly_name": "",
                        "transport": "ios_libimobiledevice",
                        "connection_state": "connected",
                    }
                    if ideviceinfo:
                        for key, field in (("ProductType", "model"), ("DeviceName", "friendly_name"), ("ProductVersion", "os_version")):
                            try:
                                r2 = subprocess.run([ideviceinfo, "-u", udid, "-k", key], capture_output=True, text=True, timeout=4, check=False)
                                if r2.returncode == 0 and r2.stdout.strip():
                                    val = r2.stdout.strip()
                                    info[field] = f"iOS {val}" if field == "os_version" else val
                                elif "trust" in (r2.stderr or "").lower() or "pair" in (r2.stderr or "").lower():
                                    info["connection_state"] = "unpaired"
                            except Exception:  # noqa: BLE001
                                pass
                    devices.append(info)
        except Exception as exc:  # noqa: BLE001
            logger.debug("idevice_id skipped: %s", exc)
    return devices


def _sync_ios_via_pymobiledevice3(
    device: ConnectedMobileDevice,
    config: DeviceSyncConfig,
    ingest_run: Optional[IngestRun],
    do_delete: bool,
    stats: Dict[str, Any],
) -> None:
    from pymobiledevice3.lockdown import create_using_usbmux  # type: ignore[import-not-found]
    from pymobiledevice3.services.house_arrest import HouseArrestService  # type: ignore[import-not-found]
    from pymobiledevice3.services.installation_proxy import InstallationProxyService  # type: ignore[import-not-found]

    ld = create_using_usbmux(serial=device.serial)
    bundle_ids = list(config.ios_bundle_ids_json or DEFAULT_IOS_BUNDLE_IDS)
    try:
        apps = InstallationProxyService(lockdown=ld).get_apps(app_type="User") or {}
        for bid in apps.keys():
            if "redvox" in str(bid).lower() and bid not in bundle_ids:
                bundle_ids.insert(0, str(bid))
    except Exception:  # noqa: BLE001
        pass

    now_s = int(time.time())
    min_age = max(0, int(config.min_file_age_seconds or 0))
    opened_any = False

    for bid in bundle_ids:
        try:
            ha = HouseArrestService(lockdown=ld, bundle_id=bid, documents_only=True)
            opened_any = True
        except Exception:  # noqa: BLE001
            continue
        try:
            for root_dir, _, filenames in ha.walk("/Documents"):
                for fname in sorted(filenames):
                    if not is_packet_filename(fname, config.include_rdvxz):
                        continue
                    rpath = posixpath.join(root_dir, fname)
                    try:
                        st = ha.stat(rpath) or {}
                        size_b = int(st.get("st_size", 0) or 0)
                        mtime_raw = st.get("st_mtime", 0) or 0
                        mtime_s = int(mtime_raw.timestamp()) if hasattr(mtime_raw, "timestamp") else int(mtime_raw)
                        if mtime_s > 10 ** 12:
                            mtime_s //= 1_000_000_000
                    except Exception:  # noqa: BLE001
                        size_b, mtime_s = 0, 0
                    entry = RemotePacketEntry(
                        remote_path=f"ios://{bid}{rpath}",
                        rel_path=normalize_relative_remote_path(rpath, base_root="/Documents"),
                        filename=fname,
                        size_bytes=size_b,
                        mtime_epoch=mtime_s,
                        bundle_id=bid,
                    )
                    stats["discovered"] += 1
                    if _already_known_remote(device, entry):
                        stats["skipped_duplicate"] += 1
                        continue
                    if mtime_s > 0 and min_age > 0 and (now_s - mtime_s) < min_age:
                        stats["skipped_active"] += 1
                        continue
                    try:
                        payload = ha.get_file_contents(rpath)
                        if not payload or (size_b > 0 and len(payload) != size_b):
                            raise RuntimeError(f"Size mismatch reading {rpath}")
                        dest = _safe_device_dest(device, entry.rel_path)
                        tmp_part = dest.with_name(dest.name + ".part")
                        tmp_part.write_bytes(payload)
                        os.replace(str(tmp_part), str(dest))
                        stats["pulled"] += 1
                        stats["bytes"] += len(payload)
                        rec, safe_delete = _ingest_local_extracted_file(
                            device=device,
                            entry=entry,
                            dest_path=dest,
                            config=config,
                            ingest_run=ingest_run,
                            source_tag="ios_usb",
                        )
                        if rec.status == "ingested":
                            stats["ingested"] += 1
                        elif rec.status == "duplicate":
                            stats["skipped_duplicate"] += 1
                        elif rec.status == "failed":
                            stats["failed"] += 1
                            stats["errors"].append(f"{fname}: {rec.error_message}")
                        if do_delete and safe_delete and dest.stat().st_size == len(payload):
                            ha.rm(rpath)
                            rec.deleted_from_device = True
                            rec.deleted_from_device_at = dj_tz.now()
                            rec.save(update_fields=["deleted_from_device", "deleted_from_device_at"])
                            stats["deleted_remote"] += 1
                            device.total_files_deleted_remote += 1
                    except Exception as exc:  # noqa: BLE001
                        stats["failed"] += 1
                        stats["errors"].append(f"{fname}: {exc}")
        finally:
            try:
                ha.close()
            except Exception:  # noqa: BLE001
                pass

    if not opened_any:
        stats["errors"].append(
            "No RedVox iOS app with File Sharing enabled matched configured bundle IDs "
            f"({', '.join(bundle_ids[:4])}). You can add a custom bundle ID in Settings or use "
            "Browser Folder / iPhone Files upload."
        )


def _sync_ios_via_ifuse(
    device: ConnectedMobileDevice,
    config: DeviceSyncConfig,
    ingest_run: Optional[IngestRun],
    do_delete: bool,
    stats: Dict[str, Any],
) -> None:
    ifuse_bin = shutil.which("ifuse")
    if not ifuse_bin or not Path("/dev/fuse").exists():
        stats["errors"].append(
            "iOS device detected, but neither pymobiledevice3 nor ifuse+/dev/fuse is available. "
            "Use the Browser Folder / iPhone Files sync tab, install pymobiledevice3, or run Docker "
            "with --device /dev/fuse --cap-add SYS_ADMIN and /var/run/usbmuxd mounted."
        )
        return
    bundle_ids = list(config.ios_bundle_ids_json or DEFAULT_IOS_BUNDLE_IDS)
    now_s = int(time.time())
    min_age = max(0, int(config.min_file_age_seconds or 0))
    mounted_any = False

    for bid in bundle_ids:
        with tempfile.TemporaryDirectory(prefix="rv_ifuse_") as mnt_str:
            mnt = Path(mnt_str)
            res = subprocess.run([ifuse_bin, "-u", device.serial, "--documents", bid, mnt_str], capture_output=True, text=True, timeout=15, check=False)
            if res.returncode != 0:
                continue
            mounted_any = True
            try:
                for ext in allowed_packet_extensions(config.include_rdvxz):
                    for fpath in sorted(mnt.rglob(f"*{ext}")):
                        st = fpath.stat()
                        rel_posix = fpath.relative_to(mnt).as_posix()
                        entry = RemotePacketEntry(
                            remote_path=f"ios://{bid}/Documents/{rel_posix}",
                            rel_path=normalize_relative_remote_path(rel_posix),
                            filename=fpath.name,
                            size_bytes=st.st_size,
                            mtime_epoch=int(st.st_mtime),
                            bundle_id=bid,
                        )
                        stats["discovered"] += 1
                        if _already_known_remote(device, entry):
                            stats["skipped_duplicate"] += 1
                            continue
                        if min_age > 0 and (now_s - int(st.st_mtime)) < min_age:
                            stats["skipped_active"] += 1
                            continue
                        try:
                            dest = _safe_device_dest(device, entry.rel_path)
                            tmp_part = dest.with_name(dest.name + ".part")
                            shutil.copy2(str(fpath), str(tmp_part))
                            if tmp_part.stat().st_size != st.st_size:
                                tmp_part.unlink(missing_ok=True)
                                raise RuntimeError("Size mismatch copying from iOS ifuse mount")
                            os.replace(str(tmp_part), str(dest))
                            stats["pulled"] += 1
                            stats["bytes"] += st.st_size
                            rec, safe_delete = _ingest_local_extracted_file(
                                device=device,
                                entry=entry,
                                dest_path=dest,
                                config=config,
                                ingest_run=ingest_run,
                                source_tag="ios_usb",
                            )
                            if rec.status == "ingested":
                                stats["ingested"] += 1
                            elif rec.status == "duplicate":
                                stats["skipped_duplicate"] += 1
                            elif rec.status == "failed":
                                stats["failed"] += 1
                            if do_delete and safe_delete and dest.stat().st_size == st.st_size:
                                fpath.unlink()
                                rec.deleted_from_device = True
                                rec.deleted_from_device_at = dj_tz.now()
                                rec.save(update_fields=["deleted_from_device", "deleted_from_device_at"])
                                stats["deleted_remote"] += 1
                                device.total_files_deleted_remote += 1
                        except Exception as exc:  # noqa: BLE001
                            stats["failed"] += 1
                            stats["errors"].append(f"{fpath.name}: {exc}")
            finally:
                unmount_cmd = shutil.which("fusermount3") or shutil.which("fusermount") or shutil.which("umount")
                if unmount_cmd:
                    args = [unmount_cmd, "-u", mnt_str] if "fusermount" in unmount_cmd else [unmount_cmd, mnt_str]
                    subprocess.run(args, capture_output=True, timeout=10, check=False)

    if not mounted_any:
        stats["errors"].append(
            "Could not mount RedVox Documents folder via ifuse. Ensure the iPhone is unlocked & trusted, "
            "or use the Browser Folder / iPhone Files sync option."
        )


def sync_ios_device(
    device: ConnectedMobileDevice,
    config: DeviceSyncConfig,
    ingest_run: Optional[IngestRun] = None,
    delete_override: Optional[bool] = None,
) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "device_uid": device.device_uid,
        "platform": "ios",
        "discovered": 0,
        "pulled": 0,
        "ingested": 0,
        "skipped_duplicate": 0,
        "skipped_active": 0,
        "deleted_remote": 0,
        "failed": 0,
        "bytes": 0,
        "errors": [],
    }
    if device.connection_state == "unpaired":
        stats["errors"].append("iPhone/iPad is unpaired. Unlock the device and tap 'Trust This Computer'.")
        device.last_error = stats["errors"][0]
        device.save(update_fields=["last_error", "updated_at"])
        return stats
    do_delete = bool(delete_override) if delete_override is not None else _effective_delete_after_pull(config, device)
    prev_state = device.connection_state
    device.connection_state = "syncing"
    device.save(update_fields=["connection_state", "updated_at"])
    try:
        if _has_pymobiledevice3():
            _sync_ios_via_pymobiledevice3(device, config, ingest_run, do_delete, stats)
        else:
            _sync_ios_via_ifuse(device, config, ingest_run, do_delete, stats)
        device.total_files_pulled += stats["pulled"]
        device.total_bytes_pulled += stats["bytes"]
        device.last_synced_at = dj_tz.now()
        device.last_error = "; ".join(stats["errors"][:3]) if stats["errors"] else ""
    except Exception as exc:  # noqa: BLE001
        stats["failed"] += 1
        stats["errors"].append(str(exc))
        device.last_error = str(exc)
    finally:
        device.connection_state = "connected" if prev_state in ("connected", "syncing") else prev_state
        device.save(update_fields=[
            "connection_state", "station_ids_json", "total_files_pulled",
            "total_bytes_pulled", "total_files_deleted_remote",
            "last_synced_at", "last_error", "updated_at",
        ])
    return stats


# ---------------------------------------------------------------------------------------------
# Local Watch Folders Backend (iCloud Drive, Finder/Apple Devices, MTP, SD Cards)
# ---------------------------------------------------------------------------------------------


def sync_watch_folders(config: DeviceSyncConfig, ingest_run: Optional[IngestRun] = None) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    now_s = int(time.time())
    min_age = max(0, int(config.min_file_age_seconds or 0))
    for raw_dir in list(config.watch_folders_json or []):
        raw_str = str(raw_dir).strip()
        if not raw_str:
            continue
        folder_path = Path(raw_str).expanduser()
        slug = sanitize_folder_component(folder_path.name or "watch", max_len=40)
        digest = hashlib.sha256(str(folder_path).encode("utf-8", errors="ignore")).hexdigest()[:8]
        dev = _upsert_device(
            platform="folder",
            serial=f"{slug}_{digest}",
            transport="watch_folder",
            manufacturer="WatchFolder",
            model=folder_path.name or str(folder_path),
            friendly_name=f"Folder: {folder_path.name or raw_str}",
            connection_state="connected" if folder_path.is_dir() else "disconnected",
        )
        stats: Dict[str, Any] = {
            "device_uid": dev.device_uid,
            "platform": "folder",
            "path": str(folder_path),
            "discovered": 0,
            "pulled": 0,
            "ingested": 0,
            "skipped_duplicate": 0,
            "skipped_active": 0,
            "deleted_remote": 0,
            "failed": 0,
            "bytes": 0,
            "errors": [],
        }
        if not folder_path.is_dir() or not dev.auto_sync:
            results.append(stats)
            continue
        do_delete = _effective_delete_after_pull(config, dev)
        for ext in allowed_packet_extensions(config.include_rdvxz):
            for fpath in sorted(folder_path.rglob(f"*{ext}")):
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                rel_posix = normalize_relative_remote_path(fpath.relative_to(folder_path).as_posix())
                entry = RemotePacketEntry(
                    remote_path=str(fpath.resolve()),
                    rel_path=rel_posix,
                    filename=fpath.name,
                    size_bytes=st.st_size,
                    mtime_epoch=int(st.st_mtime),
                )
                stats["discovered"] += 1
                if _already_known_remote(dev, entry):
                    stats["skipped_duplicate"] += 1
                    continue
                if min_age > 0 and (now_s - int(st.st_mtime)) < min_age:
                    stats["skipped_active"] += 1
                    continue
                try:
                    dest = _safe_device_dest(dev, rel_posix)
                    tmp_part = dest.with_name(dest.name + ".part")
                    shutil.copy2(str(fpath), str(tmp_part))
                    os.replace(str(tmp_part), str(dest))
                    stats["pulled"] += 1
                    stats["bytes"] += st.st_size
                    rec, safe_delete = _ingest_local_extracted_file(
                        device=dev,
                        entry=entry,
                        dest_path=dest,
                        config=config,
                        ingest_run=ingest_run,
                        source_tag="watch_folder",
                    )
                    if rec.status == "ingested":
                        stats["ingested"] += 1
                    elif rec.status == "duplicate":
                        stats["skipped_duplicate"] += 1
                    elif rec.status == "failed":
                        stats["failed"] += 1
                    if do_delete and safe_delete and dest.stat().st_size == st.st_size:
                        fpath.unlink()
                        rec.deleted_from_device = True
                        rec.deleted_from_device_at = dj_tz.now()
                        rec.save(update_fields=["deleted_from_device", "deleted_from_device_at"])
                        stats["deleted_remote"] += 1
                        dev.total_files_deleted_remote += 1
                except Exception as exc:  # noqa: BLE001
                    stats["failed"] += 1
                    stats["errors"].append(f"{fpath.name}: {exc}")
        dev.total_files_pulled += stats["pulled"]
        dev.total_bytes_pulled += stats["bytes"]
        dev.last_synced_at = dj_tz.now()
        dev.save(update_fields=["station_ids_json", "total_files_pulled", "total_bytes_pulled", "total_files_deleted_remote", "last_synced_at", "updated_at"])
        results.append(stats)
    return results


# ---------------------------------------------------------------------------------------------
# Full Server-Side Discovery & Sync Orchestrator
# ---------------------------------------------------------------------------------------------


def refresh_connected_devices(config: Optional[DeviceSyncConfig] = None) -> List[ConnectedMobileDevice]:
    if config is None:
        config = get_or_create_device_sync_config()
    caps = detect_device_sync_capabilities(config)
    seen_uids: set = set()

    if caps["server_adb_usb_capable"]:
        for item in list_adb_devices(config):
            dev = _upsert_device(
                platform="android",
                serial=item["serial"],
                transport=item.get("transport", "adb_usb"),
                manufacturer=item.get("manufacturer", ""),
                model=item.get("model", ""),
                os_version=item.get("os_version", "Android"),
                connection_state=item.get("connection_state", "connected"),
                redvox_installed=item.get("redvox_installed"),
                redvox_packages=item.get("redvox_packages"),
            )
            seen_uids.add(dev.device_uid)

    if caps["server_ios_usb_capable"]:
        for item in list_ios_devices(config):
            dev = _upsert_device(
                platform="ios",
                serial=item["serial"],
                transport=item.get("transport", "ios_libimobiledevice"),
                manufacturer=item.get("manufacturer", "Apple"),
                model=item.get("model", "iOS Device"),
                os_version=item.get("os_version", "iOS"),
                friendly_name=item.get("friendly_name", ""),
                connection_state=item.get("connection_state", "connected"),
            )
            seen_uids.add(dev.device_uid)

    # Mark previously USB-attached server-managed devices disconnected if no longer present
    server_transports = ("adb_usb", "adb_wifi", "ios_pymobiledevice3", "ios_libimobiledevice")
    for dev in ConnectedMobileDevice.objects.filter(transport__in=server_transports).exclude(connection_state="disconnected"):
        if dev.device_uid not in seen_uids and (
            (dev.platform == "android" and caps["server_adb_usb_capable"])
            or (dev.platform == "ios" and caps["server_ios_usb_capable"])
        ):
            dev.connection_state = "disconnected"
            dev.save(update_fields=["connection_state", "updated_at"])

    return list(ConnectedMobileDevice.objects.all())


def sync_all_devices(
    trigger: str = "manual_api",
    device_uid: Optional[str] = None,
    respect_auto_sync: bool = False,
    delete_override: Optional[bool] = None,
) -> DeviceSyncRun:
    with _SYNC_LOCK:
        config = get_or_create_device_sync_config()
        run = DeviceSyncRun.objects.create(trigger=trigger, status="running")
        ingest_run = IngestRun.objects.create(trigger=f"device_{trigger}"[:32], status="running") if config.auto_ingest_into_passive else None
        per_device: List[Dict[str, Any]] = []
        errors: List[str] = []

        devices = refresh_connected_devices(config)
        connected_usb = [d for d in devices if d.connection_state == "connected" and d.platform in ("android", "ios") and d.transport in ("adb_usb", "adb_wifi", "ios_pymobiledevice3", "ios_libimobiledevice")]
        if device_uid:
            connected_usb = [d for d in connected_usb if d.device_uid == device_uid]
            run.device = connected_usb[0] if connected_usb else ConnectedMobileDevice.objects.filter(device_uid=device_uid).first()

        for dev in connected_usb:
            if respect_auto_sync and not dev.auto_sync:
                continue
            if dev.platform == "android":
                if config.require_redvox_installed and dev.redvox_installed is False and not (device_uid and trigger == "manual_force"):
                    msg = "Skipped: RedVox app is not installed on this Android device."
                    dev.last_error = msg
                    dev.save(update_fields=["last_error", "updated_at"])
                    per_device.append({
                        "device_uid": dev.device_uid, "platform": "android",
                        "skipped_no_redvox": True, "discovered": 0, "pulled": 0,
                        "ingested": 0, "skipped_duplicate": 0, "skipped_active": 0,
                        "deleted_remote": 0, "failed": 0, "bytes": 0, "errors": [],
                    })
                    continue
                st = sync_adb_device(dev, config, ingest_run=ingest_run, delete_override=delete_override)
            elif dev.platform == "ios":
                st = sync_ios_device(dev, config, ingest_run=ingest_run, delete_override=delete_override)
            else:
                continue
            per_device.append(st)
            errors.extend(st.get("errors", []))

        if not device_uid and config.watch_folders_json:
            wf_results = sync_watch_folders(config, ingest_run=ingest_run)
            per_device.extend(wf_results)
            for st in wf_results:
                errors.extend(st.get("errors", []))

        run.devices_seen = len(connected_usb) + (len(config.watch_folders_json or []) if not device_uid else 0)
        run.files_discovered = sum(int(s.get("discovered", 0)) for s in per_device)
        run.files_pulled = sum(int(s.get("pulled", 0)) for s in per_device)
        run.files_ingested = sum(int(s.get("ingested", 0)) for s in per_device)
        run.files_skipped_duplicate = sum(int(s.get("skipped_duplicate", 0)) for s in per_device)
        run.files_skipped_active = sum(int(s.get("skipped_active", 0)) for s in per_device)
        run.files_deleted_remote = sum(int(s.get("deleted_remote", 0)) for s in per_device)
        run.files_failed = sum(int(s.get("failed", 0)) for s in per_device)
        run.bytes_transferred = sum(int(s.get("bytes", 0)) for s in per_device)
        run.details = {"devices": per_device}
        run.error_message = "; ".join(errors[:5])
        run.status = "completed_with_errors" if (errors or run.files_failed > 0) else "completed"
        run.completed_at = dj_tz.now()
        # Avoid cluttering the audit log with empty background auto_connect polls
        if (
            trigger == "auto_connect"
            and run.files_pulled == 0
            and run.files_ingested == 0
            and run.files_deleted_remote == 0
            and run.files_failed == 0
            and not errors
        ):
            run.delete()
        else:
            run.save()

        if ingest_run is not None:
            if run.files_ingested > 0 or run.files_skipped_duplicate > 0 or run.files_failed > 0:
                ingest_run.packets_discovered = run.files_discovered
                ingest_run.packets_processed = run.files_ingested
                ingest_run.packets_skipped_duplicate = run.files_skipped_duplicate
                ingest_run.packets_failed = run.files_failed
                ingest_run.error_message = run.error_message
                ingest_run.status = run.status
                ingest_run.completed_at = run.completed_at
                ingest_run.save()
            else:
                ingest_run.delete()

        if run.files_ingested > 0:
            try:
                audio_catalog.scan_catalog(force=True)
            except Exception:  # noqa: BLE001
                pass
        return run


def release_adb_usb_lock(pause_seconds: int = 120, config: Optional[DeviceSyncConfig] = None) -> Dict[str, Any]:
    """
    Silently pause the background ADB watcher and run ``adb kill-server`` so Browser WebUSB
    (or another exclusive USB consumer) can claim Android USB interfaces cleanly without
    encountering 'USB interface is busy' conflicts.
    """
    if config is None:
        config = get_or_create_device_sync_config()
    pause_s = max(15, min(600, int(pause_seconds or 120)))
    device_sync_watcher.pause_adb_for_webusb(pause_s)
    adb_bin = find_adb_binary(config)
    killed = False
    msg = "Background ADB watcher paused."
    if adb_bin:
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            res = subprocess.run([adb_bin, "kill-server"], capture_output=True, text=True, timeout=8, creationflags=flags, check=False)
            killed = res.returncode == 0
            msg = "Local ADB daemon released cleanly for WebUSB."
        except Exception as exc:  # noqa: BLE001
            msg = f"ADB watcher paused (kill-server note: {exc})."
    return {
        "success": True,
        "released": True,
        "adb_killed": killed,
        "paused_seconds": pause_s,
        "message": msg,
    }


def resume_adb_usb_lock() -> Dict[str, Any]:
    """Resume background ADB tracking after a Browser WebUSB session completes."""
    device_sync_watcher.resume_adb_after_webusb()
    return {"success": True, "resumed": True}


def one_click_extract_devices(
    *,
    device_uid: Optional[str] = None,
    serial: Optional[str] = None,
    delete_override: Optional[bool] = None,
    trigger: str = "one_click",
) -> Dict[str, Any]:
    """
    Unified conflict-free one-click extraction across one or multiple simultaneously
    connected RedVox Android (and iOS) devices, guaranteeing strict per-device directory
    and metadata isolation (``usb_devices/<platform>/<Make>_<Model>_<Serial>/``).
    """
    config = get_or_create_device_sync_config()
    caps = detect_device_sync_capabilities(config)
    device_sync_watcher.resume_adb_after_webusb()

    # Ensure local ADB server is awake (silently recovers if previously killed for WebUSB)
    if caps["server_adb_usb_capable"] and caps.get("adb_path"):
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            subprocess.run([caps["adb_path"], "start-server"], capture_output=True, timeout=12, creationflags=flags, check=False)
        except Exception:  # noqa: BLE001
            pass

    target_uid = (device_uid or "").strip() or (f"android:{serial.strip()}" if serial and serial.strip() else None)
    run = sync_all_devices(
        trigger=trigger,
        device_uid=target_uid,
        respect_auto_sync=False,
        delete_override=delete_override,
    )

    all_devices = [d.to_dict() for d in ConnectedMobileDevice.objects.all()]
    connected = [d for d in all_devices if d["connection_state"] in ("connected", "syncing")]
    unauthorized = [d for d in all_devices if d["connection_state"] in ("unauthorized", "unpaired")]
    per_device_raw = (run.details or {}).get("devices") or []
    dev_map = {d["device_uid"]: d for d in all_devices}
    per_device = []
    for st in per_device_raw:
        uid = st.get("device_uid", "")
        meta = dev_map.get(uid, {})
        per_device.append({
            **st,
            "display_label": meta.get("display_label") or uid,
            "serial": meta.get("serial") or "",
            "folder_name": meta.get("folder_name") or "",
            "relative_folder": meta.get("relative_folder") or "",
            "color_hex": meta.get("color_hex") or "#2563eb",
            "redvox_installed": meta.get("redvox_installed"),
            "station_ids": meta.get("station_ids") or [],
        })

    return {
        "success": run.files_failed == 0,
        "transport_used": "server_adb" if caps["server_adb_usb_capable"] else "watch_folders",
        "server_adb_usb_capable": caps["server_adb_usb_capable"],
        "devices_connected_count": len(connected),
        "redvox_devices_synced": sum(1 for p in per_device if not p.get("skipped_no_redvox")),
        "non_redvox_skipped": sum(1 for p in per_device if p.get("skipped_no_redvox")),
        "unauthorized_devices": unauthorized,
        "per_device": per_device,
        "devices": all_devices,
        "run": run.to_dict(),
    }


# ---------------------------------------------------------------------------------------------
# Zero-Install Browser WebUSB / Folder / iPhone Files / Host-Bridge Upload Endpoints Logic
# ---------------------------------------------------------------------------------------------


def check_existing_device_files(device_uid: str, items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Fast pre-transfer deduplication check used by Browser WebUSB ADB, Browser Folder Picker,
    and the standalone Host Bridge so already-ingested files are skipped BEFORE pulling/uploading.
    """
    dev = ConnectedMobileDevice.objects.filter(device_uid=device_uid).first() if device_uid else None
    results: List[Dict[str, Any]] = []
    existing_count = 0
    for it in items:
        rpath = str(it.get("remote_path") or "")
        fname = str(it.get("filename") or posixpath.basename(rpath) or "")
        size_b = int(it.get("size_bytes") or 0)
        mtime_s = int(it.get("mtime_epoch") or 0)
        sha = str(it.get("sha256_hash") or "").strip().lower()
        exists = False
        reason = ""
        if sha and ProcessedPacket.objects.filter(sha256_hash=sha).exists():
            exists, reason = True, "sha256"
        elif dev is not None and rpath and DeviceExtractedFile.objects.filter(
            device=dev, remote_path=rpath, remote_size_bytes=size_b, remote_mtime_epoch=mtime_s
        ).exists():
            exists, reason = True, "device_ledger"
        else:
            parsed = parse_redvox_filename_key(fname)
            if parsed and ProcessedPacket.objects.filter(station_id=parsed[0], packet_start_epoch_us=parsed[1]).exists():
                exists, reason = True, "station_timestamp"
        if exists:
            existing_count += 1
        results.append({
            "remote_path": rpath,
            "filename": fname,
            "exists": exists,
            "reason": reason,
        })
    return {
        "total": len(results),
        "existing": existing_count,
        "missing": len(results) - existing_count,
        "items": results,
    }


def _infer_platform_and_hw_from_packet(tmp_path: Path) -> Tuple[str, str, str, str, str]:
    """Return ``(platform, manufacturer, model, station_id, station_uuid)`` from a packet header."""
    meta = parse_packet_metadata(tmp_path)
    if meta is None:
        return "unknown", "", "", "", ""
    mfr = (meta.make or "").strip()
    mdl = (meta.model or "").strip()
    low = f"{mfr} {mdl}".lower()
    plat = "ios" if ("apple" in low or "iphone" in low or "ipad" in low) else ("android" if mfr or mdl else "unknown")
    return plat, mfr, mdl, meta.station_id or "", meta.station_uuid or ""


def ingest_uploaded_device_files(
    *,
    uploaded_files: Sequence[Any],
    platform: str = "",
    serial: str = "",
    transport: str = "browser_folder",
    manufacturer: str = "",
    model: str = "",
    os_version: str = "",
    friendly_name: str = "",
    remote_paths: Optional[Sequence[str]] = None,
    remote_mtimes: Optional[Sequence[int]] = None,
    base_root: str = "",
    trigger: str = "webusb",
) -> Dict[str, Any]:
    """
    Accept ``.rdvxm``/``.rdvxz`` files streamed from Browser WebUSB ADB, Browser Folder Picker,
    iPhone Safari Files app, Apple Shortcuts, or the standalone Host USB Bridge.
    Automatically isolates every device into its own folder and returns verified SHA-256 +
    ``safe_to_delete_remote`` flags.
    """
    config = get_or_create_device_sync_config()
    ingest_run = IngestRun.objects.create(trigger=f"device_{trigger}"[:32], status="running") if config.auto_ingest_into_passive else None
    run = DeviceSyncRun.objects.create(platform=platform or "mixed", trigger=trigger, status="running", files_discovered=len(uploaded_files))

    per_file: List[Dict[str, Any]] = []
    touched_devices: Dict[str, ConnectedMobileDevice] = {}
    errors: List[str] = []
    ingested_n = dup_n = fail_n = pulled_n = total_bytes = 0

    with tempfile.TemporaryDirectory(prefix="rv_dev_up_") as tmpd:
        tmp_dir = Path(tmpd)
        for idx, uf in enumerate(uploaded_files):
            raw_name = Path(getattr(uf, "name", f"packet_{idx}.rdvxm")).name
            rpath = str(remote_paths[idx]).strip() if (remote_paths and idx < len(remote_paths) and remote_paths[idx]) else raw_name
            try:
                rmtime = int(remote_mtimes[idx]) if (remote_mtimes and idx < len(remote_mtimes) and remote_mtimes[idx]) else 0
            except (TypeError, ValueError):
                rmtime = 0
            if not is_packet_filename(raw_name, include_rdvxz=True):
                fail_n += 1
                msg = f"Unsupported file extension: {raw_name}"
                errors.append(msg)
                per_file.append({"filename": raw_name, "remote_path": rpath, "status": "failed", "safe_to_delete_remote": False, "error": msg})
                continue

            tmp_file = tmp_dir / f"{idx:04d}_{sanitize_folder_component(raw_name, max_len=120)}"
            size_written = 0
            with open(tmp_file, "wb") as out:
                if hasattr(uf, "chunks"):
                    for chunk in uf.chunks():
                        out.write(chunk)
                        size_written += len(chunk)
                else:
                    data = uf.read()
                    out.write(data)
                    size_written = len(data)

            eff_platform = (platform or "").strip().lower()
            eff_serial = (serial or "").strip()
            eff_mfr = (manufacturer or "").strip()
            eff_model = (model or "").strip()
            if not eff_serial or not eff_platform or not eff_mfr:
                inf_plat, inf_mfr, inf_mdl, inf_sid, inf_uuid = _infer_platform_and_hw_from_packet(tmp_file)
                if not eff_platform or eff_platform == "auto":
                    eff_platform = inf_plat if inf_plat != "unknown" else "ios" if transport == "ios_files_upload" else "android"
                if not eff_mfr and inf_mfr:
                    eff_mfr = inf_mfr
                if not eff_model and inf_mdl:
                    eff_model = inf_mdl
                if not eff_serial:
                    eff_serial = inf_sid or inf_uuid or f"{eff_platform}_import"

            dev = _upsert_device(
                platform=eff_platform,
                serial=eff_serial,
                transport=transport or "browser_folder",
                manufacturer=eff_mfr,
                model=eff_model,
                os_version=os_version or ("iOS" if eff_platform == "ios" else "Android"),
                friendly_name=friendly_name,
                connection_state="connected",
            )
            touched_devices[dev.device_uid] = dev

            rel_posix = normalize_relative_remote_path(rpath, base_root=base_root)
            try:
                dest = _safe_device_dest(dev, rel_posix)
                tmp_part = dest.with_name(dest.name + ".part")
                shutil.copy2(str(tmp_file), str(tmp_part))
                os.replace(str(tmp_part), str(dest))
                entry = RemotePacketEntry(
                    remote_path=rpath,
                    rel_path=rel_posix,
                    filename=raw_name,
                    size_bytes=size_written,
                    mtime_epoch=rmtime,
                )
                rec, safe_delete = _ingest_local_extracted_file(
                    device=dev,
                    entry=entry,
                    dest_path=dest,
                    config=config,
                    ingest_run=ingest_run,
                    source_tag=f"{eff_platform}_{transport}"[:32],
                )
                pulled_n += 1
                total_bytes += size_written
                if rec.status == "ingested":
                    ingested_n += 1
                elif rec.status == "duplicate":
                    dup_n += 1
                elif rec.status == "failed":
                    fail_n += 1
                    errors.append(f"{raw_name}: {rec.error_message}")
                dev.total_files_pulled += 1
                dev.total_bytes_pulled += size_written
                dev.last_synced_at = dj_tz.now()
                per_file.append({
                    "filename": raw_name,
                    "remote_path": rpath,
                    "device_uid": dev.device_uid,
                    "folder_name": dev.folder_name,
                    "local_relpath": rec.local_relpath,
                    "station_id": rec.station_id,
                    "verified_size_bytes": size_written,
                    "verified_sha256": rec.sha256_hash,
                    "status": rec.status,
                    "processed_packet_id": rec.processed_packet_id,
                    "extracted_file_id": rec.id,
                    "safe_to_delete_remote": bool(safe_delete and dest.is_file() and dest.stat().st_size == size_written),
                    "error": rec.error_message,
                })
            except Exception as exc:  # noqa: BLE001
                fail_n += 1
                errors.append(f"{raw_name}: {exc}")
                per_file.append({"filename": raw_name, "remote_path": rpath, "status": "failed", "safe_to_delete_remote": False, "error": str(exc)})

    for dev in touched_devices.values():
        dev.save(update_fields=["station_ids_json", "total_files_pulled", "total_bytes_pulled", "last_synced_at", "updated_at"])

    run.devices_seen = len(touched_devices)
    if len(touched_devices) == 1:
        run.device = next(iter(touched_devices.values()))
        run.platform = run.device.platform
    run.files_pulled = pulled_n
    run.files_ingested = ingested_n
    run.files_skipped_duplicate = dup_n
    run.files_failed = fail_n
    run.bytes_transferred = total_bytes
    run.error_message = "; ".join(errors[:5])
    run.status = "completed_with_errors" if fail_n > 0 else "completed"
    run.completed_at = dj_tz.now()
    run.save()

    if ingest_run is not None:
        ingest_run.packets_discovered = len(uploaded_files)
        ingest_run.packets_processed = ingested_n
        ingest_run.packets_skipped_duplicate = dup_n
        ingest_run.packets_failed = fail_n
        ingest_run.error_message = run.error_message
        ingest_run.status = run.status
        ingest_run.completed_at = run.completed_at
        ingest_run.save()

    if ingested_n > 0:
        try:
            audio_catalog.scan_catalog(force=True)
        except Exception:  # noqa: BLE001
            pass

    return {
        "success": fail_n == 0,
        "status": run.status,
        "pulled": pulled_n,
        "ingested": ingested_n,
        "skipped_duplicate": dup_n,
        "failed": fail_n,
        "bytes_transferred": total_bytes,
        "devices": [d.to_dict() for d in touched_devices.values()],
        "files": per_file,
        "errors": errors,
        "run": run.to_dict(),
    }


def mark_remote_files_deleted(device_uid: str, remote_paths: Sequence[str]) -> int:
    dev = ConnectedMobileDevice.objects.filter(device_uid=device_uid).first()
    if dev is None or not remote_paths:
        return 0
    now = dj_tz.now()
    updated = DeviceExtractedFile.objects.filter(
        device=dev, remote_path__in=list(remote_paths), deleted_from_device=False
    ).update(deleted_from_device=True, deleted_from_device_at=now)
    if updated:
        dev.total_files_deleted_remote += int(updated)
        dev.save(update_fields=["total_files_deleted_remote", "updated_at"])
    return int(updated)


# ---------------------------------------------------------------------------------------------
# Event-Driven Background Watcher (adb track-devices + periodic iOS / watch-folder tick)
# ---------------------------------------------------------------------------------------------


class MobileDeviceSyncWatcher:
    """Lightweight singleton thread watching for newly attached Android/iOS devices."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._adb_proc: Optional[subprocess.Popen] = None
        self._adb_tracker_thread: Optional[threading.Thread] = None
        self._running = False
        self._last_event_utc: Optional[str] = None
        self._last_poll_utc: Optional[str] = None
        self._events_seen = 0
        self._last_error = ""
        self._adb_paused_until: float = 0.0

    def is_adb_paused(self) -> bool:
        return time.monotonic() < self._adb_paused_until

    def pause_adb_for_webusb(self, seconds: int = 120) -> None:
        self._adb_paused_until = time.monotonic() + max(15, min(600, int(seconds or 120)))
        proc = self._adb_proc
        if proc is not None:
            try:
                if hasattr(proc, "close"):
                    proc.close()
                else:
                    proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            self._adb_proc = None

    def resume_adb_after_webusb(self) -> None:
        was_paused = self.is_adb_paused()
        self._adb_paused_until = 0.0
        if was_paused:
            self._wake.set()

    @property
    def is_running(self) -> bool:
        return bool(self._running and self._thread is not None and self._thread.is_alive())

    def start(self) -> bool:
        with self._lock:
            if self.is_running:
                return False
            self._stop.clear()
            self._wake.clear()
            self._running = True
            self._thread = threading.Thread(target=self._run_loop, name="redvox-mobile-device-watcher", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> bool:
        with self._lock:
            if not self._running:
                return False
            self._running = False
            self._stop.set()
            self._wake.set()
            proc = self._adb_proc
        if proc is not None:
            try:
                if hasattr(proc, "close"):
                    proc.close()
                else:
                    proc.terminate()
            except Exception:  # noqa: BLE001
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        return True

    def trigger_scan(self) -> None:
        self._wake.set()

    def _ensure_adb_tracker(self, config: DeviceSyncConfig) -> None:
        if self._adb_tracker_thread is not None and self._adb_tracker_thread.is_alive():
            return
        adb_bin = find_adb_binary(config)
        if not adb_bin:
            return
        host = (config.adb_server_host or os.getenv("ANDROID_ADB_SERVER_ADDRESS", "") or "127.0.0.1").strip()
        port = int(config.adb_server_port or os.getenv("ANDROID_ADB_SERVER_PORT", "5037") or 5037)
        self._adb_tracker_thread = threading.Thread(
            target=self._track_adb_loop, args=(adb_bin, host, port), name="redvox-adb-track", daemon=True
        )
        self._adb_tracker_thread.start()

    def _track_adb_loop(self, adb_bin: str, host: str, port: int) -> None:
        """
        Stream device plug/unplug events via the raw binary ADB TCP protocol (`host:track-devices`)
        so Windows `adb.exe` stdout CRLF translation never desyncs the 4-hex-digit length prefix.
        """
        def _recv_exact(sock_obj: socket.socket, n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                chunk = sock_obj.recv(n - len(buf))
                if not chunk:
                    raise EOFError("ADB track-devices socket closed")
                buf.extend(chunk)
            return bytes(buf)

        try:
            if host in ("127.0.0.1", "localhost"):
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
                subprocess.run([adb_bin, "start-server"], capture_output=True, timeout=15, creationflags=flags, check=False)
            with socket.create_connection((host, port), timeout=10.0) as sock:
                sock.settimeout(2.0)
                self._adb_proc = sock  # type: ignore[assignment]
                req = b"host:track-devices"
                sock.sendall(f"{len(req):04x}".encode("ascii") + req)
                if _recv_exact(sock, 4) != b"OKAY":
                    return
                while not self._stop.is_set():
                    try:
                        hdr = _recv_exact(sock, 4)
                    except socket.timeout:
                        continue
                    length = int(hdr.decode("ascii"), 16)
                    if length > 0:
                        sock.settimeout(10.0)
                        _recv_exact(sock, length)
                        sock.settimeout(2.0)
                    self._events_seen += 1
                    self._last_event_utc = datetime.now(dt_tz.utc).isoformat()
                    self._wake.set()
        except Exception as exc:  # noqa: BLE001
            self._last_error = str(exc)
        finally:
            if self._adb_proc is not None:
                try:
                    self._adb_proc.close()
                except Exception:  # noqa: BLE001
                    pass
                self._adb_proc = None

    def _run_loop(self) -> None:
        delay_s = max(2.0, float(os.getenv("REDVOX_WATCHER_START_DELAY_S", "10.0") or 10.0))
        if self._stop.wait(timeout=delay_s):
            return
        while not self._stop.is_set():
            interval = 30
            try:
                close_old_connections()
                cfg = get_or_create_device_sync_config()
                interval = max(10, int(cfg.poll_interval_seconds or 15))
                if cfg.enabled:
                    caps = detect_device_sync_capabilities(cfg)
                    if self.is_adb_paused():
                        # Yield USB interface cleanly while Browser WebUSB holds the handset
                        interval = 5
                    else:
                        if caps["server_adb_usb_capable"]:
                            self._ensure_adb_tracker(cfg)
                        if caps["server_adb_usb_capable"] or caps["server_ios_usb_capable"] or caps["watch_folders_count"] > 0:
                            if cfg.auto_pull_on_connect:
                                sync_all_devices(trigger="auto_connect", respect_auto_sync=True)
                            else:
                                refresh_connected_devices(cfg)
                            self._last_poll_utc = datetime.now(dt_tz.utc).isoformat()
                        else:
                            # Cloud / container without USB passthrough: stay quiet and sleep longer
                            interval = max(interval, 60)
            except Exception as exc:  # noqa: BLE001
                self._last_error = str(exc)
                logger.debug("Mobile device watcher tick skipped: %s", exc)
            finally:
                close_old_connections()

            self._wake.clear()
            waited = 0.0
            while waited < interval and not self._stop.is_set() and not self._wake.is_set():
                time.sleep(min(1.0, interval - waited))
                waited += 1.0

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.is_running,
            "adb_tracker_active": bool(self._adb_tracker_thread and self._adb_tracker_thread.is_alive()),
            "adb_paused_for_webusb": self.is_adb_paused(),
            "events_seen": self._events_seen,
            "last_event_utc": self._last_event_utc,
            "last_poll_utc": self._last_poll_utc,
            "last_error": self._last_error,
        }


device_sync_watcher = MobileDeviceSyncWatcher()


def should_autostart_device_watcher() -> bool:
    """Start the lightweight mobile device watcher on local/Docker servers (skip management commands & tests)."""
    import sys

    blocked_cmds = {"test", "migrate", "makemigrations", "collectstatic", "check", "shell", "dbshell"}
    if any(arg in blocked_cmds for arg in sys.argv[1:3]):
        return False
    if "runserver" in sys.argv and "--noreload" not in sys.argv and os.environ.get("RUN_MAIN") != "true":
        return False
    if os.getenv("REDVOX_DEVICE_SYNC_ENABLED", "1").lower() in ("0", "false", "no"):
        return False
    return True


# ---------------------------------------------------------------------------------------------
# Self-Contained Pure-Stdlib Host USB Bridge (Downloadable Straight from Django /devices/)
# ---------------------------------------------------------------------------------------------


def render_host_bridge_script(server_url: str) -> str:
    clean_url = (server_url or "http://127.0.0.1:8000").rstrip("/")
    return f'''#!/usr/bin/env python3
"""
RedVox Zero-Dependency Host USB Auto-Sync Bridge (Android ADB).

Use this optional lightweight bridge on Windows/macOS/Linux laptops when the RedVox web app
is running inside Docker Desktop or on Railway HTTPS and you want fully automatic background
USB plug-in extraction (even without keeping a browser tab open).

Features:
  - Pure Python 3 standard library (NO pip install required).
  - Auto-detects multiple Android phones via `adb -s <serial>` (never mixes devices).
  - Saves raw `.rdvxm`/`.rdvxz` packets to `./redvox_extracted/<Make>_<Model>_<Serial>/`.
  - Pre-checks `/api/devices/check_hashes/` so only unseen packets are pulled & uploaded.
  - Uploads in batches to `{clean_url}/api/devices/upload/` for full passive processing.
  - Copy-only by default; pass `--delete-after-verify` to remove ONLY server-verified files.
"""

import argparse
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

DEFAULT_SERVER = {clean_url!r}
ANDROID_ROOTS = [
    "/sdcard/Android/data/io.redvox.InfraSoundRecorder/files",
    "/sdcard/Android/data/io.redvox.InfraSoundRecorder",
    "/sdcard/Download/RedVox",
]
STAT_RE = re.compile(r"^(\\d+)\\|(\\d+)\\|(.+)$")
SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_part(s, fb="item", n=64):
    c = SAFE_RE.sub("_", (s or "").strip()).strip("._-")
    return (c or fb)[:n]


def find_adb():
    p = shutil.which("adb")
    if p:
        return p
    if os.name == "nt":
        for c in (
            r"C:\\ADB\\platform-tools\\adb.exe",
            r"C:\\platform-tools\\adb.exe",
            os.path.join(os.getenv("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe"),
        ):
            if c and os.path.isfile(c):
                return c
    return None


def http_json(url, payload, timeout=30):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={{"Content-Type": "application/json"}}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_multipart(url, fields, files, timeout=120):
    boundary = "----RedVoxBoundary" + uuid.uuid4().hex
    chunks = []
    for k, v in fields:
        chunks.append(f"--{{boundary}}\\r\\nContent-Disposition: form-data; name=\\"{{k}}\\"\\r\\n\\r\\n{{v}}\\r\\n".encode("utf-8"))
    for field_name, filename, fpath in files:
        chunks.append(
            f"--{{boundary}}\\r\\nContent-Disposition: form-data; name=\\"{{field_name}}\\"; filename=\\"{{filename}}\\"\\r\\n"
            f"Content-Type: application/octet-stream\\r\\n\\r\\n".encode("utf-8")
        )
        chunks.append(Path(fpath).read_bytes())
        chunks.append(b"\\r\\n")
    chunks.append(f"--{{boundary}}--\\r\\n".encode("utf-8"))
    body = b"".join(chunks)
    req = urllib.request.Request(
        url, data=body, headers={{"Content-Type": f"multipart/form-data; boundary={{boundary}}"}}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def posix_quote(s):
    return shlex.quote(s)


def sync_android(adb, out_root, server, min_age, delete_after):
    res = subprocess.run([adb, "devices", "-l"], capture_output=True, text=True, timeout=10)
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1].lower()
        if state != "device":
            print(f"[ADB] Skipping {{serial}} (state={{state}} — authorize USB debugging on phone)")
            continue
        mfr = subprocess.run([adb, "-s", serial, "shell", "-T", "getprop", "ro.product.manufacturer"], capture_output=True, text=True).stdout.strip()
        mdl = subprocess.run([adb, "-s", serial, "shell", "-T", "getprop", "ro.product.model"], capture_output=True, text=True).stdout.strip()
        osv = subprocess.run([adb, "-s", serial, "shell", "-T", "getprop", "ro.build.version.release"], capture_output=True, text=True).stdout.strip()
        folder = safe_part(f"{{mfr or 'Android'}}_{{mdl or 'Device'}}_{{serial[:16]}}", n=120)
        dev_dir = Path(out_root) / "android" / folder
        dev_dir.mkdir(parents=True, exist_ok=True)
        found = {{}}
        for base in sorted(ANDROID_ROOTS, key=len, reverse=True):
            cmd = f"if [ -d {{posix_quote(base)}} ]; then find {{posix_quote(base)}} -type f \\\\( -iname '*.rdvxm' -o -iname '*.rdvxz' \\\\) -exec stat -c '%s|%Y|%n' {{{{}}}} + 2>/dev/null; fi"
            r = subprocess.run([adb, "-s", serial, "shell", "-T", cmd], capture_output=True, text=True, timeout=30)
            for ln in r.stdout.splitlines():
                m = STAT_RE.match(ln.strip())
                if m and m.group(3) not in found:
                    rpath = m.group(3).strip()
                    rel = rpath[len(base):].lstrip("/") if rpath.startswith(base + "/") else rpath.lstrip("/")
                    found[rpath] = (int(m.group(1)), int(m.group(2)), rel)
        if not found:
            continue
        now_s = int(time.time())
        candidates = [(rp, sz, mt, rel) for rp, (sz, mt, rel) in sorted(found.items()) if mt == 0 or (now_s - mt) >= min_age]
        existing_set = set()
        if server and candidates:
            try:
                chk = http_json(f"{{server}}/api/devices/check_hashes/", {{
                    "device_uid": f"android:{{serial}}",
                    "items": [{{"remote_path": rp, "filename": posixpath.basename(rp), "size_bytes": sz, "mtime_epoch": mt}} for rp, sz, mt, _ in candidates],
                }})
                existing_set = {{it["remote_path"] for it in chk.get("items", []) if it.get("exists")}}
            except Exception as exc:
                print(f"[WARN] Pre-check offline ({{exc}}); pulling locally only.")
        for rp, sz, mt, rel in candidates:
            if rp in existing_set:
                continue
            dest = dev_dir / Path(*[safe_part(p) for p in rel.split("/") if p and p not in (".", "..")])
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            pr = subprocess.run([adb, "-s", serial, "pull", "-a", rp, str(part)], capture_output=True, text=True, timeout=120)
            if pr.returncode != 0 or not part.is_file() or (sz > 0 and part.stat().st_size != sz):
                part.unlink(missing_ok=True)
                print(f"[ERR] Pull failed: {{rp}}")
                continue
            os.replace(str(part), str(dest))
            local_sha = sha256_file(dest)
            print(f"[PULL] {{folder}}/{{dest.name}} ({{dest.stat().st_size}} B)")
            verified_remote = not bool(server)
            if server:
                try:
                    up = upload_multipart(
                        f"{{server}}/api/devices/upload/",
                        [
                            ("platform", "android"), ("serial", serial), ("transport", "host_bridge"),
                            ("manufacturer", mfr), ("model", mdl), ("os_version", f"Android {{osv}}" if osv else "Android"),
                            ("remote_paths", rp), ("remote_mtimes", str(mt)), ("trigger", "host_bridge"),
                        ],
                        [("files", dest.name, str(dest))],
                    )
                    fres = (up.get("files") or [{{}}])[0]
                    verified_remote = bool(fres.get("safe_to_delete_remote")) and fres.get("verified_sha256") == local_sha
                    print(f"[SYNC] {{dest.name}} -> {{fres.get('status')}} (verified={{verified_remote}})")
                except Exception as exc:
                    print(f"[WARN] Upload failed for {{dest.name}}: {{exc}} (kept safely on disk & phone)")
                    verified_remote = False
            if delete_after and verified_remote:
                rm = subprocess.run([adb, "-s", serial, "shell", "-T", f"rm -f -- {{posix_quote(rp)}}"], capture_output=True, text=True)
                if rm.returncode == 0:
                    print(f"[CLEAN] Removed verified file from phone: {{rp}}")
                    if server:
                        try:
                            http_json(f"{{server}}/api/devices/mark_deleted/", {{"device_uid": f"android:{{serial}}", "remote_paths": [rp]}})
                        except Exception:
                            pass


def main():
    ap = argparse.ArgumentParser(description="RedVox Host USB Auto-Sync Bridge")
    ap.add_argument("--server", default=DEFAULT_SERVER, help="RedVox Django server URL (empty for local folder only)")
    ap.add_argument("--out", default=str(Path.home() / "RedVox_USB_Extracted"), help="Per-device local archive folder")
    ap.add_argument("--interval", type=int, default=10, help="Poll interval in seconds")
    ap.add_argument("--min-age", type=int, default=25, help="Skip files modified within this many seconds")
    ap.add_argument("--delete-after-verify", action="store_true", help="Delete from phone ONLY after verified pull + server ingest")
    ap.add_argument("--once", action="store_true", help="Run one sync cycle and exit")
    args = ap.parse_args()
    adb = find_adb()
    print(f"=== RedVox USB Auto-Sync Bridge ===")
    print(f"Server:  {{args.server or '(local archive only)'}}")
    print(f"Archive: {{args.out}}")
    print(f"ADB:     {{adb or 'NOT FOUND (install platform-tools or use Browser WebUSB on /devices/)'}}")
    print(f"Delete:  {{'ON (verified only)' if args.delete_after_verify else 'OFF (copy-only)'}}")
    while True:
        if adb:
            try:
                sync_android(adb, args.out, args.server.rstrip("/"), args.min_age, args.delete_after_verify)
            except Exception as exc:
                print(f"[ERR] Cycle error: {{exc}}")
        if args.once:
            break
        time.sleep(max(3, args.interval))


if __name__ == "__main__":
    main()
'''


def build_host_bridge_zip(server_url: str) -> bytes:
    """Package `redvox_usb_agent.py` + 1-click `.bat` (Windows) and `.sh` (macOS/Linux) into a ZIP."""
    import io

    clean_url = (server_url or "http://127.0.0.1:8000").rstrip("/")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("redvox_usb_agent.py", render_host_bridge_script(clean_url))
        zf.writestr(
            "launch_redvox_usb_sync.bat",
            f"@echo off\r\ntitle RedVox USB Auto-Sync Bridge\r\ncd /d \"%~dp0\"\r\npython redvox_usb_agent.py --server \"{clean_url}\" %*\r\npause\r\n",
        )
        zf.writestr(
            "launch_redvox_usb_sync.sh",
            f"#!/usr/bin/env bash\ncd \"$(dirname \"$0\")\"\npython3 redvox_usb_agent.py --server \"{clean_url}\" \"$@\"\n",
        )
        zf.writestr(
            "README_USB_BRIDGE.txt",
            f"RedVox USB Auto-Sync Bridge (Pre-configured for {clean_url})\n"
            "==========================================================\n"
            "1. Double-click launch_redvox_usb_sync.bat (Windows) or run ./launch_redvox_usb_sync.sh (macOS/Linux).\n"
            "   Requires only Python 3 (no pip install needed).\n"
            "2. Plug in one or more Android phones (USB Debugging enabled).\n"
            "3. Files are archived per device in ~/RedVox_USB_Extracted/android/<Make>_<Model>_<Serial>/\n"
            f"   and automatically uploaded to {clean_url}/api/devices/upload/.\n"
            "4. Copy-only by default. To also remove verified files from the phone, run:\n"
            f"   python redvox_usb_agent.py --server \"{clean_url}\" --delete-after-verify\n",
        )
        repo = _repo_root_dir()
        for rel in ("scripts/redvox_autolaunch_watcher.py", "install_android_autolaunch.bat", "uninstall_android_autolaunch.bat"):
            fp = repo / rel
            if fp.is_file():
                zf.writestr(rel, fp.read_bytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------
# OS Auto-Launch Watcher Management (Windows Startup / macOS LaunchAgent / Linux systemd)
# ---------------------------------------------------------------------------------------------


def _repo_root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _autolaunch_watcher_script() -> Path:
    return _repo_root_dir() / "scripts" / "redvox_autolaunch_watcher.py"


def get_autolaunch_status() -> Dict[str, Any]:
    sys_name = py_platform.system()
    script = _autolaunch_watcher_script()
    in_docker = _is_in_docker()
    on_railway = _is_on_railway()
    supported = (not in_docker) and (not on_railway) and script.is_file() and sys_name in ("Windows", "Darwin", "Linux")
    installed = False
    entry_path = ""
    if sys_name == "Windows":
        appdata = os.getenv("APPDATA", "")
        if appdata:
            vbs = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "RedVoxAndroidAutoLaunch.vbs"
            entry_path = str(vbs)
            installed = vbs.is_file()
    elif sys_name == "Darwin":
        plist = Path.home() / "Library" / "LaunchAgents" / "io.redvox.autolaunch.plist"
        entry_path = str(plist)
        installed = plist.is_file()
    elif sys_name == "Linux":
        unit = Path.home() / ".config" / "systemd" / "user" / "redvox-autolaunch.service"
        entry_path = str(unit)
        installed = unit.is_file()
    pid_file = Path.home() / ".redvox_autolaunch.pid"
    running = False
    pid_val = None
    if pid_file.is_file():
        try:
            pid_val = int(pid_file.read_text(encoding="utf-8").strip())
            if sys_name == "Windows":
                res = subprocess.run(["tasklist", "/FI", f"PID eq {pid_val}"], capture_output=True, text=True, timeout=4, check=False)
                running = str(pid_val) in (res.stdout or "")
            else:
                os.kill(pid_val, 0)
                running = True
        except Exception:  # noqa: BLE001
            running = False
    return {
        "os": sys_name,
        "supported": supported,
        "installed": installed,
        "running": running,
        "pid": pid_val if running else None,
        "entry_path": entry_path,
        "script_path": str(script),
        "reason": "" if supported else ("Auto-launch runs on your laptop OS, not inside Docker/Railway. Download the Bridge ZIP to enable it on your laptop." if (in_docker or on_railway) else "Watcher script not found."),
    }


def install_autolaunch_watcher(mode: str = "auto", open_browser: bool = True, start_now: bool = True) -> Dict[str, Any]:
    import sys as _sys

    st = get_autolaunch_status()
    if not st["supported"]:
        return {"success": False, "error": st["reason"], "status": st}
    mode = mode if mode in ("auto", "local", "docker") else "auto"
    script = _autolaunch_watcher_script()
    sys_name = py_platform.system()
    browser_flag = "--open-browser" if open_browser else "--no-browser"

    if sys_name == "Windows":
        py_exe = Path(_sys.executable)
        pyw_exe = py_exe.with_name("pythonw.exe")
        runner = str(pyw_exe if pyw_exe.is_file() else py_exe)
        vbs = Path(st["entry_path"])
        vbs.parent.mkdir(parents=True, exist_ok=True)
        cmd_line = f'""{runner}"" ""{script}"" --mode {mode} {browser_flag}'
        vbs_body = (
            'Set WshShell = CreateObject("WScript.Shell")\r\n'
            f'WshShell.Run "{cmd_line}", 0, False\r\n'
        )
        vbs.write_text(vbs_body, encoding="utf-8")
        # Register a per-user battery-friendly Windows Scheduled Task so the watcher runs
        # inside Task Scheduler's session and survives closing any terminal/IDE Job Object.
        vbs_esc = str(vbs).replace("'", "''")
        ps_cmd = (
            f"$a = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument '\"{vbs_esc}\"'; "
            f"$t = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME; "
            f"$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries "
            f"-ExecutionTimeLimit (New-TimeSpan -Days 0) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) "
            f"-MultipleInstances IgnoreNew; "
            f"Register-ScheduledTask -TaskName 'RedVoxAndroidAutoLaunch' -Action $a -Trigger $t -Settings $s -Force | Out-Null"
        )
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        reg_res = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            capture_output=True, text=True, timeout=20, creationflags=flags, check=False,
        )
        if start_now and not st["running"]:
            started_via_task = False
            if reg_res.returncode == 0:
                run_res = subprocess.run(
                    ["schtasks", "/Run", "/TN", "RedVoxAndroidAutoLaunch"],
                    capture_output=True, text=True, timeout=15, creationflags=flags, check=False,
                )
                started_via_task = run_res.returncode == 0
            if not started_via_task:
                try:
                    subprocess.Popen(
                        [runner, str(script), "--mode", mode, browser_flag],
                        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | flags,
                        close_fds=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to start watcher immediately: %s", exc)
    elif sys_name == "Darwin":
        plist = Path(st["entry_path"])
        plist.parent.mkdir(parents=True, exist_ok=True)
        plist.write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>io.redvox.autolaunch</string>
  <key>ProgramArguments</key><array>
    <string>{_sys.executable}</string>
    <string>{script}</string>
    <string>--mode</string><string>{mode}</string>
    <string>{browser_flag}</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
</dict></plist>
""",
            encoding="utf-8",
        )
        if start_now:
            subprocess.run(["launchctl", "load", "-w", str(plist)], capture_output=True, check=False)
    else:
        unit = Path(st["entry_path"])
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(
            f"[Unit]\nDescription=RedVox Android USB Auto-Launch Watcher\nAfter=network.target\n\n"
            f"[Service]\nExecStart={shlex.quote(_sys.executable)} {shlex.quote(str(script))} --mode {mode} {browser_flag}\n"
            f"Restart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n",
            encoding="utf-8",
        )
        if start_now:
            subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True, check=False)
            subprocess.run(["systemctl", "--user", "enable", "--now", "redvox-autolaunch.service"], capture_output=True, check=False)
    return {"success": True, "status": get_autolaunch_status()}


def uninstall_autolaunch_watcher() -> Dict[str, Any]:
    st = get_autolaunch_status()
    entry = Path(st["entry_path"]) if st.get("entry_path") else None
    sys_name = py_platform.system()
    if sys_name == "Windows":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(["schtasks", "/End", "/TN", "RedVoxAndroidAutoLaunch"], capture_output=True, timeout=8, creationflags=flags, check=False)
        subprocess.run(["schtasks", "/Delete", "/TN", "RedVoxAndroidAutoLaunch", "/F"], capture_output=True, timeout=8, creationflags=flags, check=False)
    elif sys_name == "Darwin" and entry and entry.is_file():
        subprocess.run(["launchctl", "unload", "-w", str(entry)], capture_output=True, check=False)
    elif sys_name == "Linux" and entry and entry.is_file():
        subprocess.run(["systemctl", "--user", "disable", "--now", "redvox-autolaunch.service"], capture_output=True, check=False)
    if entry and entry.is_file():
        entry.unlink(missing_ok=True)
    if st.get("running") and st.get("pid"):
        try:
            if sys_name == "Windows":
                subprocess.run(["taskkill", "/PID", str(st["pid"]), "/F"], capture_output=True, timeout=5, check=False)
            else:
                os.kill(int(st["pid"]), 15)
        except Exception:  # noqa: BLE001
            pass
    (Path.home() / ".redvox_autolaunch.pid").unlink(missing_ok=True)
    return {"success": True, "status": get_autolaunch_status()}
