"""
Singleton Passive Background Daemon for Continuous Automatic RedVox Ingestion.

Runs cleanly inside standalone Django / Gunicorn containers (without requiring Celery)
while also coexisting safely with Celery Beat in multi-container Docker Compose mode.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class PassiveIngestDaemon:
    """Thread-safe singleton background polling worker."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._poll_interval_s = max(10, int(os.getenv("REDVOX_PASSIVE_POLL_SECONDS", "60")))
        self._last_cycle_utc: Optional[str] = None
        self._last_run_id: Optional[int] = None
        self._last_error: str = ""
        self._cycles_completed: int = 0

    @property
    def is_running(self) -> bool:
        return bool(self._running and self._thread is not None and self._thread.is_alive())

    def start(self, interval_seconds: Optional[int] = None) -> bool:
        with self._lock:
            if interval_seconds is not None:
                self._poll_interval_s = max(10, int(interval_seconds))
            if self.is_running:
                return False
            self._stop_event.clear()
            self._wake_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                name="redvox-passive-ingest-daemon",
                daemon=True,
            )
            self._thread.start()
            logger.info("Started RedVox Passive Ingest Daemon (interval=%ss)", self._poll_interval_s)
            return True

    def stop(self) -> bool:
        with self._lock:
            if not self._running:
                return False
            self._running = False
            self._stop_event.set()
            self._wake_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        logger.info("Stopped RedVox Passive Ingest Daemon")
        return True

    def trigger_wake(self) -> None:
        self._wake_event.set()

    def set_interval(self, interval_seconds: int) -> None:
        with self._lock:
            self._poll_interval_s = max(10, int(interval_seconds))
            self._wake_event.set()

    def _run_loop(self) -> None:
        from django.db import close_old_connections
        from .passive_ingest import poll_all_active_stations
        from .telemetry import start_span

        # Delay briefly so Django startup, URL imports & port binding finish cleanly before background work
        if self._stop_event.wait(timeout=8.0):
            return

        while not self._stop_event.is_set():
            try:
                close_old_connections()
                with start_span(
                    "passive_ingest.poll_cycle",
                    kind="consumer",
                    attributes={"passive.trigger": "passive_daemon"},
                ) as span:
                    run = poll_all_active_stations(trigger="passive_daemon", force=False)
                    span.set_attribute("passive.run_id", int(run.id))
                    span.set_attribute("passive.stations_checked", int(run.stations_checked))
                    span.set_attribute("passive.packets_processed", int(run.packets_processed))
                    span.set_attribute("passive.status", str(run.status))
                self._last_run_id = run.id
                self._last_cycle_utc = datetime.now(timezone.utc).isoformat()
                self._cycles_completed += 1
                self._last_error = run.error_message or ""
                # Automatically flush dirty local hybrid vector memories when reconnecting online
                try:
                    from .hybrid_memory_engine import check_and_auto_sync_all
                    check_and_auto_sync_all(trigger="passive_daemon")
                except Exception as mem_exc:  # noqa: BLE001
                    logger.debug("Hybrid memory auto-sync check skipped: %s", mem_exc)
            except Exception as e:  # noqa: BLE001
                logger.warning("Passive ingest daemon cycle error: %s", e)
                self._last_error = str(e)
            finally:
                close_old_connections()

            self._wake_event.clear()
            # Wait for poll_interval_s unless woken early or stopped
            waited = 0.0
            while waited < self._poll_interval_s and not self._stop_event.is_set() and not self._wake_event.is_set():
                step = min(1.0, self._poll_interval_s - waited)
                time.sleep(step)
                waited += step

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.is_running,
            "poll_interval_seconds": self._poll_interval_s,
            "cycles_completed": self._cycles_completed,
            "last_cycle_utc": self._last_cycle_utc,
            "last_run_id": self._last_run_id,
            "last_error": self._last_error,
        }


passive_daemon = PassiveIngestDaemon()


def should_autostart_daemon() -> bool:
    """
    Auto-start the embedded passive auto-transcription daemon when either:
      - ``REDVOX_PASSIVE_INGEST_ENABLED=1`` is set, OR
      - The persistent ``UserAppProfile`` has ``auto_transcribe_on_startup=True`` with
        connected RedVox credentials / monitored Station IDs so newly arrived or
        unprocessed station files are picked up automatically on startup across sessions.
    Never starts during management commands like test, migrate, makemigrations, or check.
    """
    blocked_cmds = {"test", "migrate", "makemigrations", "collectstatic", "check", "shell", "dbshell"}
    if any(arg in blocked_cmds for arg in sys.argv[1:3]):
        return False
    # Prevent Django runserver reloader parent process from spawning a second daemon
    if "runserver" in sys.argv and "--noreload" not in sys.argv and os.environ.get("RUN_MAIN") != "true":
        return False
    if os.getenv("REDVOX_PASSIVE_INGEST_ENABLED", "0").lower() in ("1", "true", "yes"):
        return True
    try:
        from .models import MonitoredStation, UserAppProfile

        prof = UserAppProfile.objects.filter(profile_key="default").first()
        if prof and prof.auto_transcribe_on_startup and (
            (prof.is_connected and prof.station_ids_json) or MonitoredStation.objects.filter(is_active=True).exists()
        ):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False
