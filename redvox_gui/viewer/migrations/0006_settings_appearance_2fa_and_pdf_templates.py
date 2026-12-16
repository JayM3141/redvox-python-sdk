from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("viewer", "0005_user_profile_and_enhanced_transcripts"),
    ]

    operations = [
        migrations.AddField(
            model_name="userappprofile",
            name="display_name",
            field=models.CharField(blank=True, default="", max_length=128),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="account_email",
            field=models.CharField(blank=True, default="", max_length=255),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="organization_name",
            field=models.CharField(blank=True, default="", max_length=255),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="role_title",
            field=models.CharField(blank=True, default="", max_length=128),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="bio",
            field=models.TextField(blank=True, default=""),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="avatar_color",
            field=models.CharField(default="#e84855", max_length=24),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="appearance_json",
            field=models.JSONField(default=dict),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="language_code",
            field=models.CharField(default="en-GB", max_length=16),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="timezone_name",
            field=models.CharField(default="UTC", max_length=64),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="unit_system",
            field=models.CharField(default="metric", max_length=16),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="coord_format",
            field=models.CharField(default="decimal", max_length=16),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="redvox_prefs_json",
            field=models.JSONField(default=dict),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="pdf_template_config_json",
            field=models.JSONField(default=dict),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="two_factor_enabled",
            field=models.BooleanField(db_index=True, default=False),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="two_factor_secret_stored",
            field=models.TextField(blank=True, default=""),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="two_factor_recovery_codes_json",
            field=models.JSONField(default=list),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="two_factor_verified_at",
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="userappprofile",
            name="security_prefs_json",
            field=models.JSONField(default=dict),
        ),
    ]
