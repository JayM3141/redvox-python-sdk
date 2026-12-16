# Generated for RedVox Persistent User Profile & Isolated Enhanced Audio Transcripts

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('viewer', '0004_ml_voice_corpus_models'),
    ]

    operations = [
        migrations.CreateModel(
            name='UserAppProfile',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('profile_key', models.CharField(db_index=True, default='default', max_length=64, unique=True)),
                ('cloud_username', models.CharField(blank=True, default='', max_length=255)),
                ('cloud_password_stored', models.TextField(blank=True, default='')),
                ('cloud_auth_token', models.TextField(blank=True, default='')),
                ('cloud_host', models.CharField(default='redvox.io', max_length=255)),
                ('cloud_port', models.PositiveIntegerField(default=8080)),
                ('cloud_protocol', models.CharField(default='https', max_length=16)),
                ('is_connected', models.BooleanField(db_index=True, default=False)),
                ('station_ids_json', models.JSONField(default=list)),
                ('station_labels_json', models.JSONField(default=dict)),
                ('discovered_years_json', models.JSONField(default=list)),
                ('discovered_sessions_json', models.JSONField(default=list)),
                ('date_format', models.CharField(default='DD-MM-YYYY-HHmmss', max_length=64)),
                ('chart_preferences_json', models.JSONField(default=dict)),
                ('custom_report_fields_json', models.JSONField(default=dict)),
                ('auto_transcribe_on_startup', models.BooleanField(default=True)),
                ('last_cloud_sync_at', models.DateTimeField(blank=True, null=True)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('updated_at', models.DateTimeField(auto_now=True)),
            ],
            options={
                'ordering': ['profile_key'],
            },
        ),
        migrations.CreateModel(
            name='EnhancedAudioTranscript',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('transcript_uid', models.CharField(db_index=True, max_length=64, unique=True)),
                ('source_filenames_json', models.JSONField(default=list)),
                ('station_ids_json', models.JSONField(default=list)),
                ('is_merged', models.BooleanField(db_index=True, default=False)),
                ('plugins_applied_json', models.JSONField(default=list)),
                ('provenance_sha256', models.CharField(blank=True, db_index=True, default='', max_length=64)),
                ('enhanced_wav_relpath', models.CharField(blank=True, default='', max_length=512)),
                ('transcript_txt_relpath', models.CharField(blank=True, default='', max_length=512)),
                ('duration_s', models.FloatField(default=0.0)),
                ('sample_rate_hz', models.FloatField(default=0.0)),
                ('engine', models.CharField(blank=True, default='', max_length=64)),
                ('diarization_engine', models.CharField(blank=True, default='', max_length=64)),
                ('full_text', models.TextField(blank=True, default='')),
                ('word_count', models.PositiveIntegerField(default=0)),
                ('speaker_count', models.PositiveIntegerField(default=0)),
                ('speakers_json', models.JSONField(default=list)),
                ('segments_json', models.JSONField(default=list)),
                ('sound_labels_json', models.JSONField(default=list)),
                ('metrics_json', models.JSONField(default=dict)),
                ('created_at', models.DateTimeField(auto_now_add=True, db_index=True)),
            ],
            options={
                'ordering': ['-created_at'],
            },
        ),
    ]
