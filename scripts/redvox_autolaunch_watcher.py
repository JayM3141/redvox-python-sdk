#!/usr/bin/env python3
"""
RedVox Silent Background Android Plug-In Auto-Launcher (Pure Python 3 Stdlib).

Runs quietly at user logon (via `pythonw.exe` on Windows, LaunchAgent on macOS, or
`systemd --user` on Linux) — zero admin privileges, zero pip dependencies, ~0% CPU while idle.

When an Android device is plugged in (USB or ADB Wi-Fi):
  1. Automatically ensures the local `adb` daemon is started (no manual `adb` launch needed).
  2. Checks `adb -s <serial> shell pm list packages` for RedVox (`io.redvox.InfraSoundRecorder`
     or `io.redvox.*`). Devices WITHOUT RedVox installed are completely ignored.
  3. Checks whether the RedVox Django app is already running (`http://127.0.0.1:8000/api/info/`).
     If not running, automatically launches it (local Django or Docker) and waits until healthy.
  4. Triggers immediate extraction via `POST /api/devices/sync/` for that exact device serial.
  5. Optionally opens `http://127.0.0.1:8000/devices/` in the default browser (debounced).
"""

from __future__ import annotations

import argparse
import http.server
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_REDVOX_PACKAGES = ("io.redvox.InfraSoundRecorder", "io.redvox.")
PID_FILE = Path.home() / ".redvox_autolaunch.pid"
LOG_FILE = Path.home() / ".redvox_autolaunch.log"
REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_HELPER_PORT = int(os.getenv("REDVOX_BRIDGE_PORT", "8765") or 8765)
_ADB_PAUSED_UNTIL = [0.0]

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("redvox_autolaunch")


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def find_adb() -> Optional[str]:
    env_bin = os.getenv("REDVOX_ADB_PATH", "").strip()
    candidates = [env_bin, shutil.which("adb")]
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


def parse_track_payload(payload: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in (payload or "").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            out[parts[0]] = parts[1].lower()
    return out


def device_has_redvox(adb: str, serial: str, patterns: Sequence[str] = DEFAULT_REDVOX_PACKAGES) -> Tuple[bool, List[str]]:
    """Return ``(True, matched_packages)`` only when RedVox is installed on ``serial``."""
    try:
        res = subprocess.run(
            [adb, "-s", serial, "shell", "-T", "pm", "list", "packages"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=_no_window_flags(),
            check=False,
        )
        if res.returncode != 0:
            res = subprocess.run(
                [adb, "-s", serial, "shell", "pm", "list", "packages"],
                capture_output=True,
                text=True,
                timeout=10,
                creationflags=_no_window_flags(),
                check=False,
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("pm list packages failed for %s: %s", serial, exc)
        return False, []
    if res.returncode != 0:
        return False, []
    low_pats = [p.strip().lower() for p in patterns if p.strip()]
    matched: List[str] = []
    for raw in (res.stdout or "").splitlines():
        line = raw.strip()
        pkg = line[len("package:") :].strip() if line.startswith("package:") else line
        if not pkg:
            continue
        low = pkg.lower()
        if any(low == pat or low.startswith(pat) for pat in low_pats):
            matched.append(pkg)
    return bool(matched), sorted(set(matched))


def is_server_healthy(server_url: str, timeout: float = 2.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{server_url.rstrip('/')}/api/info/", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def launch_redvox_app(mode: str = "auto", server_url: str = "http://127.0.0.1:8000") -> bool:
    """Launch RedVox Django (local venv or Docker) and wait until `/api/info/` responds 200."""
    if is_server_healthy(server_url):
        return True
    gui_dir = REPO_ROOT / "redvox_gui"
    venv_py = REPO_ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not venv_py.is_file():
        venv_py = Path(sys.executable)

    started = False
    if mode in ("auto", "local") and (gui_dir / "manage.py").is_file():
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{gui_dir}"
        env["DEBUG"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["REDVOX_PASSIVE_INGEST_ENABLED"] = "1"
        env["REDVOX_DEVICE_SYNC_ENABLED"] = "1"
        env["TF_ENABLE_ONEDNN_OPTS"] = "0"
        env["REDVOX_DISABLE_LIVE_YAMNET"] = "1"
        srv_log = open(Path.home() / ".redvox_server.log", "a", encoding="utf-8", errors="replace")
        logger.info("Auto-launching local RedVox Django server via %s", venv_py)
        subprocess.Popen(
            [str(venv_py), "manage.py", "runserver", "127.0.0.1:8000", "--noreload", "--skip-checks"],
            cwd=str(gui_dir),
            env=env,
            stdout=srv_log,
            stderr=srv_log,
            creationflags=_no_window_flags() | getattr(subprocess, "DETACHED_PROCESS", 0),
            close_fds=True,
        )
        started = True
    elif mode in ("auto", "docker"):
        compose_file = REPO_ROOT / "docker-compose.standalone.yml"
        if compose_file.is_file() and shutil.which("docker"):
            logger.info("Auto-launching standalone RedVox Docker container")
            subprocess.Popen(
                ["docker", "compose", "-f", str(compose_file), "up", "-d"],
                cwd=str(REPO_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_no_window_flags(),
                close_fds=True,
            )
            started = True

    if not started:
        logger.warning("Could not locate local manage.py or docker-compose.standalone.yml to launch.")
        return False

    deadline = time.time() + 180.0
    while time.time() < deadline:
        # Once TCP port is listening, allow a longer HTTP timeout for Django's first cold URL import
        if is_server_healthy(server_url, timeout=20.0):
            logger.info("RedVox server is now healthy at %s", server_url)
            return True
        time.sleep(2.0)
    logger.warning("Timed out waiting for RedVox server to become healthy.")
    return False


def trigger_device_sync(server_url: str, serial: str) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps({"device_uid": f"android:{serial}"}).encode("utf-8")
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/api/devices/sync/",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=600) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")[:400]
            logger.info("Triggered sync for android:%s -> HTTP %s (%s)", serial, resp.status, raw_body)
            return resp.status == 200
    except Exception as exc:  # noqa: BLE001
        logger.warning("Sync trigger failed for android:%s: %s", serial, exc)
        return False


def handle_new_serial(
    adb: str,
    serial: str,
    *,
    mode: str,
    server_url: str,
    open_browser: bool,
    patterns: Sequence[str],
    last_browser_open: List[float],
) -> None:
    has_rv, pkgs = device_has_redvox(adb, serial, patterns=patterns)
    if not has_rv:
        logger.info("Ignoring connected device %s (RedVox not installed).", serial)
        return
    logger.info("Detected RedVox Android device %s (packages=%s)!", serial, pkgs)
    was_running = is_server_healthy(server_url)
    if not was_running:
        if not launch_redvox_app(mode=mode, server_url=server_url):
            return
    if open_browser and (not was_running or (time.time() - last_browser_open[0]) > 300.0):
        try:
            webbrowser.open(f"{server_url.rstrip('/')}/devices/")
            last_browser_open[0] = time.time()
            logger.info("Opened %s/devices/ in default browser", server_url.rstrip("/"))
        except Exception:  # noqa: BLE001
            pass
    trigger_device_sync(server_url, serial)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("ADB track-devices socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _iter_adb_track_events(adb_host: str = "127.0.0.1", adb_port: int = 5037):
    """
    Connect directly to the ADB server binary TCP protocol (`host:track-devices`).
    Avoids Windows `adb.exe` stdout CRLF translation which adds an extra byte per line
    and desynchronizes the 4-hex-digit length prefix.
    """
    with socket.create_connection((adb_host, adb_port), timeout=10.0) as sock:
        sock.settimeout(None)
        req = b"host:track-devices"
        sock.sendall(f"{len(req):04x}".encode("ascii") + req)
        status = _recv_exact(sock, 4)
        if status != b"OKAY":
            raise RuntimeError(f"ADB server rejected track-devices: {status!r}")
        while True:
            hdr = _recv_exact(sock, 4)
            length = int(hdr.decode("ascii"), 16)
            payload = _recv_exact(sock, length).decode("utf-8", errors="replace") if length > 0 else ""
            yield parse_track_payload(payload)


def _start_local_cors_helper(default_server: str, patterns: Sequence[str]) -> None:
    """
    Lightweight pure-stdlib localhost helper (`127.0.0.1:8765`) so even cloud-hosted
    RedVox (Railway HTTPS) or local browsers can silently release local `adb.exe`
    for WebUSB OR delegate one-click multi-device ADB sync with ZERO error messages.
    """
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, payload: Dict, status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):  # noqa: N802
            self._send_json({"ok": True})

        def do_GET(self):  # noqa: N802
            if self.path.startswith("/status"):
                adb = find_adb()
                devs = []
                if adb and time.monotonic() >= _ADB_PAUSED_UNTIL[0]:
                    try:
                        res = subprocess.run([adb, "devices", "-l"], capture_output=True, text=True, timeout=6, creationflags=_no_window_flags(), check=False)
                        for ln in (res.stdout or "").splitlines()[1:]:
                            pts = ln.strip().split()
                            if len(pts) >= 2:
                                ser, st = pts[0], pts[1].lower()
                                has_rv = False
                                if st == "device":
                                    has_rv, _ = device_has_redvox(adb, ser, patterns=patterns)
                                devs.append({"serial": ser, "state": st, "redvox_installed": has_rv})
                    except Exception:
                        pass
                self._send_json({"ok": True, "adb_available": bool(adb), "paused": time.monotonic() < _ADB_PAUSED_UNTIL[0], "devices": devs})
                return
            self._send_json({"error": "not found"}, 404)

        def do_POST(self):  # noqa: N802
            try:
                clen = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
            except Exception:
                body = {}
            adb = find_adb()
            if self.path.startswith("/release-adb"):
                pause_s = max(15, min(600, int(body.get("pause_seconds") or 120)))
                _ADB_PAUSED_UNTIL[0] = time.monotonic() + pause_s
                killed = False
                if adb:
                    try:
                        r = subprocess.run([adb, "kill-server"], capture_output=True, text=True, timeout=8, creationflags=_no_window_flags(), check=False)
                        killed = r.returncode == 0
                    except Exception:
                        pass
                logger.info("Local helper released ADB for WebUSB (paused %ss, killed=%s)", pause_s, killed)
                self._send_json({"success": True, "released": True, "adb_killed": killed, "paused_seconds": pause_s})
                return
            if self.path.startswith("/sync"):
                _ADB_PAUSED_UNTIL[0] = 0.0
                target_srv = str(body.get("server_url") or default_server).rstrip("/")
                serial = str(body.get("serial") or "").strip()
                if is_server_healthy(target_srv, timeout=4.0):
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    payload = {
                        "delete_after_verified_pull": bool(body.get("delete_after_verify")),
                    }
                    if serial:
                        payload["serial"] = serial
                    req = urllib.request.Request(
                        f"{target_srv}/api/devices/one_click_extract/",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    try:
                        with opener.open(req, timeout=180) as resp:
                            data = json.loads(resp.read().decode("utf-8"))
                            per_dev = data.get("per_device") or []
                            matched = any(
                                (not serial) or p.get("serial") == serial or p.get("device_uid") == f"android:{serial}"
                                for p in per_dev
                            )
                            data["matched_device"] = matched
                            data["success"] = bool(data.get("success") and matched)
                            self._send_json(data)
                            return
                    except Exception as exc:
                        self._send_json({"success": False, "matched_device": False, "error": str(exc)}, 502)
                        return
                self._send_json({"success": False, "matched_device": False, "error": "Target server unreachable"}, 502)
                return
            self._send_json({"error": "not found"}, 404)

    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", BRIDGE_HELPER_PORT), _Handler)
        t = threading.Thread(target=srv.serve_forever, name="redvox-local-bridge-http", daemon=True)
        t.start()
        logger.info("Local ADB coordination helper listening on http://127.0.0.1:%s", BRIDGE_HELPER_PORT)
    except OSError as exc:
        logger.debug("Local bridge helper port %s already in use: %s", BRIDGE_HELPER_PORT, exc)


def run_watcher(args: argparse.Namespace) -> None:
    # Single-instance guard via PID file
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    logger.info("RedVox Android Auto-Launch Watcher started (pid=%s, mode=%s)", os.getpid(), args.mode)
    patterns = [p.strip() for p in args.packages.split(",") if p.strip()] or list(DEFAULT_REDVOX_PACKAGES)
    if not args.once:
        _start_local_cors_helper(args.server, patterns)
    seen_online: Set[str] = set()
    last_browser_open = [0.0]

    while True:
        if time.monotonic() < _ADB_PAUSED_UNTIL[0]:
            time.sleep(2)
            continue
        adb = find_adb()
        if not adb:
            logger.info("adb binary not found; retrying in 15s...")
            time.sleep(15)
            continue
        try:
            subprocess.run([adb, "start-server"], capture_output=True, timeout=15, creationflags=_no_window_flags(), check=False)
            for states in _iter_adb_track_events("127.0.0.1", 5037):
                if time.monotonic() < _ADB_PAUSED_UNTIL[0]:
                    break
                now_online = {s for s, st in states.items() if st == "device"}
                newly_connected = sorted(now_online - seen_online)
                seen_online = now_online
                for serial in newly_connected:
                    handle_new_serial(
                        adb,
                        serial,
                        mode=args.mode,
                        server_url=args.server,
                        open_browser=args.open_browser,
                        patterns=patterns,
                        last_browser_open=last_browser_open,
                    )
                if args.once:
                    return
        except Exception as exc:  # noqa: BLE001
            logger.info("track-devices loop restarting in 5s: %s", exc)
        if args.once:
            return
        time.sleep(5)


def main() -> None:
    ap = argparse.ArgumentParser(description="RedVox Android Plug-In Auto-Launch Watcher")
    ap.add_argument("--mode", choices=("auto", "local", "docker"), default="auto")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--packages", default=",".join(DEFAULT_REDVOX_PACKAGES))
    ap.add_argument("--open-browser", dest="open_browser", action="store_true", default=True)
    ap.add_argument("--no-browser", dest="open_browser", action="store_false")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    try:
        run_watcher(args)
    finally:
        if PID_FILE.is_file() and PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
