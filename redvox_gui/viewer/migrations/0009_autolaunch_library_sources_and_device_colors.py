from django.db import migrations, models

import viewer.models


class Migration(migrations.Migration):

    dependencies = [
        ("viewer", "0008_mobile_device_usb_sync"),
    ]

    operations = [
        migrations.AddField(
            model_name="processedpacket",
            name="external_source_path",
            field=models.CharField(blank=True, default="", max_length=1024),
        ),
        migrations.AddField(
            model_name="devicesyncconfig",
            name="require_redvox_installed",
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name="devicesyncconfig",
            name="android_redvox_packages_json",
            field=models.JSONField(default=viewer.models._default_android_redvox_packages),
        ),
        migrations.AddField(
            model_name="devicesyncconfig",
            name="auto_launch_on_connect",
            field=models.BooleanField(default=True),
        ),
        migrations.AddField(
            model_name="connectedmobiledevice",
            name="color_hex",
            field=models.CharField(blank=True, default="", max_length=16),
        ),
        migrations.AddField(
            model_name="connectedmobiledevice",
            name="redvox_installed",
            field=models.BooleanField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="connectedmobiledevice",
            name="redvox_packages_json",
            field=models.JSONField(default=list),
        ),
        migrations.CreateModel(
            name="ExternalLibrarySource",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("root_path", models.CharField(max_length=1024, unique=True)),
                ("label", models.CharField(blank=True, default="", max_length=160)),
                ("enabled", models.BooleanField(db_index=True, default=True)),
                ("recursive", models.BooleanField(default=True)),
                ("last_scanned_at", models.DateTimeField(blank=True, null=True)),
                ("file_count", models.PositiveIntegerField(default=0)),
                ("total_bytes", models.BigIntegerField(default=0)),
                ("last_error", models.TextField(blank=True, default="")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={"ordering": ["-enabled", "label", "root_path"]},
        ),
    ]
