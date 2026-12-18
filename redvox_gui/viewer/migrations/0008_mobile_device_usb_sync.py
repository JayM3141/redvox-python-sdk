import django.db.models.deletion
from django.db import migrations, models

import viewer.models


class Migration(migrations.Migration):

    dependencies = [
        ("viewer", "0007_ml_routing_hf_rl_and_hybrid_memory"),
    ]

    operations = [
        migrations.CreateModel(
            name="DeviceSyncConfig",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("config_key", models.CharField(default="default", max_length=32, unique=True)),
                ("enabled", models.BooleanField(default=True)),
                ("auto_pull_on_connect", models.BooleanField(default=True)),
                ("auto_ingest_into_passive", models.BooleanField(default=True)),
                ("delete_after_verified_pull", models.BooleanField(default=False)),
                ("min_file_age_seconds", models.PositiveIntegerField(default=25)),
                ("include_rdvxz", models.BooleanField(default=True)),
                ("poll_interval_seconds", models.PositiveIntegerField(default=15)),
                ("custom_extract_root", models.CharField(blank=True, default="", max_length=512)),
                ("android_remote_paths_json", models.JSONField(default=viewer.models._default_android_paths)),
                ("android_tcp_targets_json", models.JSONField(default=list)),
                ("adb_binary_path", models.CharField(blank=True, default="", max_length=512)),
                ("adb_server_host", models.CharField(blank=True, default="", max_length=255)),
                ("adb_server_port", models.PositiveIntegerField(default=5037)),
                ("ios_enabled", models.BooleanField(default=True)),
                ("ios_bundle_ids_json", models.JSONField(default=viewer.models._default_ios_bundles)),
                ("watch_folders_json", models.JSONField(default=list)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={"verbose_name": "Device Sync Configuration"},
        ),
        migrations.CreateModel(
            name="ConnectedMobileDevice",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("device_uid", models.CharField(db_index=True, max_length=192, unique=True)),
                ("platform", models.CharField(db_index=True, default="android", max_length=24)),
                ("serial", models.CharField(db_index=True, max_length=128)),
                ("transport", models.CharField(default="adb_usb", max_length=32)),
                ("manufacturer", models.CharField(blank=True, default="", max_length=128)),
                ("model", models.CharField(blank=True, default="", max_length=128)),
                ("os_version", models.CharField(blank=True, default="", max_length=64)),
                ("friendly_name", models.CharField(blank=True, default="", max_length=160)),
                ("folder_name", models.CharField(db_index=True, max_length=192)),
                ("station_ids_json", models.JSONField(default=list)),
                ("connection_state", models.CharField(db_index=True, default="disconnected", max_length=32)),
                ("auto_sync", models.BooleanField(default=True)),
                ("delete_after_pull_override", models.BooleanField(blank=True, null=True)),
                ("total_files_pulled", models.PositiveIntegerField(default=0)),
                ("total_bytes_pulled", models.BigIntegerField(default=0)),
                ("total_files_deleted_remote", models.PositiveIntegerField(default=0)),
                ("last_seen_at", models.DateTimeField(blank=True, null=True)),
                ("last_synced_at", models.DateTimeField(blank=True, null=True)),
                ("last_error", models.TextField(blank=True, default="")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={"ordering": ["-last_seen_at", "platform", "folder_name"]},
        ),
        migrations.CreateModel(
            name="DeviceExtractedFile",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("remote_path", models.CharField(max_length=768)),
                ("filename", models.CharField(db_index=True, max_length=255)),
                ("remote_size_bytes", models.BigIntegerField(default=0)),
                ("remote_mtime_epoch", models.BigIntegerField(default=0)),
                ("sha256_hash", models.CharField(blank=True, db_index=True, default="", max_length=64)),
                ("local_relpath", models.CharField(blank=True, default="", max_length=768)),
                ("mirror_path", models.CharField(blank=True, default="", max_length=768)),
                ("station_id", models.CharField(blank=True, db_index=True, default="", max_length=64)),
                ("status", models.CharField(db_index=True, default="pulled", max_length=32)),
                ("deleted_from_device", models.BooleanField(default=False)),
                ("deleted_from_device_at", models.DateTimeField(blank=True, null=True)),
                ("error_message", models.TextField(blank=True, default="")),
                ("pulled_at", models.DateTimeField(auto_now_add=True, db_index=True)),
                (
                    "device",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="extracted_files",
                        to="viewer.connectedmobiledevice",
                    ),
                ),
                (
                    "processed_packet",
                    models.ForeignKey(
                        blank=True,
                        null=True,
                        on_delete=django.db.models.deletion.SET_NULL,
                        related_name="device_extractions",
                        to="viewer.processedpacket",
                    ),
                ),
            ],
            options={"ordering": ["-pulled_at"]},
        ),
        migrations.CreateModel(
            name="DeviceSyncRun",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("platform", models.CharField(db_index=True, default="all", max_length=24)),
                ("trigger", models.CharField(default="auto_connect", max_length=32)),
                ("status", models.CharField(db_index=True, default="completed", max_length=32)),
                ("devices_seen", models.PositiveIntegerField(default=0)),
                ("files_discovered", models.PositiveIntegerField(default=0)),
                ("files_pulled", models.PositiveIntegerField(default=0)),
                ("files_ingested", models.PositiveIntegerField(default=0)),
                ("files_skipped_duplicate", models.PositiveIntegerField(default=0)),
                ("files_skipped_active", models.PositiveIntegerField(default=0)),
                ("files_deleted_remote", models.PositiveIntegerField(default=0)),
                ("files_failed", models.PositiveIntegerField(default=0)),
                ("bytes_transferred", models.BigIntegerField(default=0)),
                ("details", models.JSONField(default=dict)),
                ("error_message", models.TextField(blank=True, default="")),
                ("started_at", models.DateTimeField(auto_now_add=True, db_index=True)),
                ("completed_at", models.DateTimeField(blank=True, null=True)),
                (
                    "device",
                    models.ForeignKey(
                        blank=True,
                        null=True,
                        on_delete=django.db.models.deletion.SET_NULL,
                        related_name="sync_runs",
                        to="viewer.connectedmobiledevice",
                    ),
                ),
            ],
            options={"ordering": ["-started_at"]},
        ),
        migrations.AddConstraint(
            model_name="deviceextractedfile",
            constraint=models.UniqueConstraint(
                fields=("device", "remote_path", "remote_size_bytes", "remote_mtime_epoch"),
                name="uniq_device_remote_file_ver",
            ),
        ),
    ]
