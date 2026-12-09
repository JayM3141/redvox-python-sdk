"""
Django management command to run the RedVox Passive Backend Ingestion Service.

Examples:
    python manage.py run_passive_ingest --once
    python manage.py run_passive_ingest --interval 60
    python manage.py run_passive_ingest --station-ids 1637681016,1637681017 --force --once
"""

import time
from django.core.management.base import BaseCommand
from viewer.passive_ingest import bootstrap_env_stations, poll_all_active_stations


class Command(BaseCommand):
    help = "Run the passive RedVox backend ingestion service (online station polling, WAV conversion, holistic sensor DB storage, transcription, speaker diarization & RedVox sound labeling)."

    def add_arguments(self, parser):
        parser.add_argument(
            "--once",
            action="store_true",
            help="Run a single passive ingestion cycle and exit.",
        )
        parser.add_argument(
            "--interval",
            type=int,
            default=60,
            help="Polling interval in seconds when running continuously (default: 60).",
        )
        parser.add_argument(
            "--force",
            action="store_true",
            help="Force range queries even if station status reports offline.",
        )
        parser.add_argument(
            "--station-ids",
            type=str,
            default="",
            help="Comma-separated list of specific RedVox Station IDs to poll.",
        )

    def handle(self, *args, **options):
        bootstrap_env_stations()
        once = options["once"]
        interval = max(5, int(options["interval"]))
        force = bool(options["force"])
        sids = [s.strip() for s in options["station_ids"].split(",") if s.strip()] or None

        self.stdout.write(
            self.style.SUCCESS(
                f"RedVox Passive Backend Service starting (once={once}, interval={interval}s, force={force})"
            )
        )
        while True:
            run = poll_all_active_stations(trigger="cli", force=force, station_ids=sids)
            self.stdout.write(
                f"[Run #{run.id}] status={run.status} checked={run.stations_checked} "
                f"online={run.stations_online} discovered={run.packets_discovered} "
                f"processed={run.packets_processed} skipped={run.packets_skipped_duplicate} "
                f"failed={run.packets_failed}"
            )
            if once:
                break
            time.sleep(interval)
