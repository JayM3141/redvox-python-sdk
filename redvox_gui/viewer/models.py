import uuid
from django.db import models


class DashboardShareToken(models.Model):
    token = models.UUIDField(default=uuid.uuid4, editable=False, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField(db_index=True)
    # Storing state/parameters to recreate dashboard view
    state = models.JSONField(default=dict)

    @property
    def is_valid(self):
        from django.utils import timezone
        return timezone.now() < self.expires_at


class MonitoredStation(models.Model):
    """
    Configuration and live incremental-sync watermark for a RedVox Station ID
    monitored by the passive backend ingestion service.
    """

    STATUS_UNKNOWN = "unknown"
    STATUS_ONLINE = "online"
    STATUS_OFFLINE = "offline"
    STATUS_ERROR = "error"
    STATUS_CHOICES = [
        (STATUS_UNKNOWN, "Unknown"),
        (STATUS_ONLINE, "Online"),
        (STATUS_OFFLINE, "Offline"),
        (STATUS_ERROR, "Error"),
    ]

    station_id = models.CharField(max_length=64, unique=True, db_index=True)
    label = models.CharField(max_length=128, blank=True, default="")
    is_active = models.BooleanField(default=True, db_index=True)

    # RedVox Cloud connection parameters (falls back to env/session if blank)
    cloud_host = models.CharField(max_length=255, default="redvox.io")
    cloud_port = models.PositiveIntegerField(default=8080)
    cloud_protocol = models.CharField(max_length=16, default="https")
    cloud_username = models.CharField(max_length=255, blank=True, default="")
    cloud_auth_token = models.TextField(blank=True, default="")
    api_type = models.CharField(max_length=32, default="API_900_1000")

    # Online status & incremental watermark (so only NEW data is pulled & processed)
    online_status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=STATUS_UNKNOWN, db_index=True)
    recording_state = models.CharField(max_length=64, blank=True, default="")
    last_checked_at = models.DateTimeField(null=True, blank=True)
    last_seen_online_at = models.DateTimeField(null=True, blank=True)
    last_synced_epoch_s = models.FloatField(null=True, blank=True, db_index=True)
    initial_lookback_seconds = models.PositiveIntegerField(default=3600)
    poll_interval_seconds = models.PositiveIntegerField(default=60)

    # Device metadata observed from station status / packets
    device_make = models.CharField(max_length=128, blank=True, default="")
    device_model = models.CharField(max_length=128, blank=True, default="")
    device_os = models.CharField(max_length=64, blank=True, default="")

    # Automated pipeline toggles
    auto_convert_wav = models.BooleanField(default=True)
    auto_transcribe = models.BooleanField(default=True)
    auto_diarize = models.BooleanField(default=True)
    auto_sound_label = models.BooleanField(default=True)

    # Telemetry / health counters
    total_packets_processed = models.PositiveIntegerField(default=0)
    last_error = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["station_id"]

    def __str__(self):
        return f"RedVox Station {self.station_id} ({self.online_status})"

    def to_dict(self):
        return {
            "id": self.id,
            "station_id": self.station_id,
            "label": self.label or f"Station {self.station_id}",
            "is_active": self.is_active,
            "cloud_host": self.cloud_host,
            "cloud_port": self.cloud_port,
            "cloud_protocol": self.cloud_protocol,
            "cloud_username": self.cloud_username,
            "has_auth_token": bool(self.cloud_auth_token),
            "api_type": self.api_type,
            "online_status": self.online_status,
            "recording_state": self.recording_state,
            "last_checked_at": self.last_checked_at.isoformat() if self.last_checked_at else None,
            "last_seen_online_at": self.last_seen_online_at.isoformat() if self.last_seen_online_at else None,
            "last_synced_epoch_s": self.last_synced_epoch_s,
            "initial_lookback_seconds": self.initial_lookback_seconds,
            "poll_interval_seconds": self.poll_interval_seconds,
            "device_make": self.device_make,
            "device_model": self.device_model,
            "device_os": self.device_os,
            "auto_convert_wav": self.auto_convert_wav,
            "auto_transcribe": self.auto_transcribe,
            "auto_diarize": self.auto_diarize,
            "auto_sound_label": self.auto_sound_label,
            "total_packets_processed": self.total_packets_processed,
            "last_error": self.last_error,
        }


class IngestRun(models.Model):
    """Audit record for each passive or triggered ingestion cycle."""

    TRIGGER_CHOICES = [
        ("passive_daemon", "Passive Daemon"),
        ("celery_beat", "Celery Beat"),
        ("cli", "CLI Command"),
        ("manual", "Manual API"),
        ("local_watch", "Local Watch"),
        ("demo", "Demo Pipeline"),
    ]

    trigger = models.CharField(max_length=32, choices=TRIGGER_CHOICES, default="passive_daemon", db_index=True)
    status = models.CharField(max_length=32, default="running", db_index=True)
    started_at = models.DateTimeField(auto_now_add=True, db_index=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    stations_checked = models.PositiveIntegerField(default=0)
    stations_online = models.PositiveIntegerField(default=0)
    packets_discovered = models.PositiveIntegerField(default=0)
    packets_processed = models.PositiveIntegerField(default=0)
    packets_skipped_duplicate = models.PositiveIntegerField(default=0)
    packets_failed = models.PositiveIntegerField(default=0)
    details = models.JSONField(default=dict)
    error_message = models.TextField(blank=True, default="")

    class Meta:
        ordering = ["-started_at"]

    def to_dict(self):
        duration_s = None
        if self.completed_at and self.started_at:
            duration_s = round((self.completed_at - self.started_at).total_seconds(), 3)
        return {
            "id": self.id,
            "trigger": self.trigger,
            "status": self.status,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "duration_s": duration_s,
            "stations_checked": self.stations_checked,
            "stations_online": self.stations_online,
            "packets_discovered": self.packets_discovered,
            "packets_processed": self.packets_processed,
            "packets_skipped_duplicate": self.packets_skipped_duplicate,
            "packets_failed": self.packets_failed,
            "details": self.details,
            "error_message": self.error_message,
        }


class ProcessedPacket(models.Model):
    """
    Canonical correlated database record for every RedVox packet processed by the
    passive ingestion suite. Links retained .rdvxm/.rdvxz, converted .wav, holistic
    sensor data, transcript, speaker diarization, and RedVox sound event annotations
    under a single aligned ``canonical_stem``.
    """

    monitored_station = models.ForeignKey(
        MonitoredStation,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="packets",
    )
    ingest_run = models.ForeignKey(
        IngestRun,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="packets",
    )

    # Exact correlation identifiers
    canonical_stem = models.CharField(max_length=255, unique=True, db_index=True)
    sha256_hash = models.CharField(max_length=64, unique=True, db_index=True)
    source = models.CharField(max_length=32, default="cloud_api", db_index=True)
    source_data_key = models.CharField(max_length=512, blank=True, default="", db_index=True)
    original_filename = models.CharField(max_length=255, blank=True, default="")

    # Station & device identity
    station_id = models.CharField(max_length=64, db_index=True)
    station_uuid = models.CharField(max_length=128, blank=True, default="")
    device_make = models.CharField(max_length=128, blank=True, default="")
    device_model = models.CharField(max_length=128, blank=True, default="")
    device_os = models.CharField(max_length=64, blank=True, default="")
    app_version = models.CharField(max_length=64, blank=True, default="")
    api_version = models.CharField(max_length=32, default="API 1000")

    # Timing
    packet_start_epoch_us = models.BigIntegerField(db_index=True)
    packet_start_utc = models.DateTimeField(db_index=True)
    packet_end_utc = models.DateTimeField(null=True, blank=True)
    duration_s = models.FloatField(default=0.0)
    year = models.PositiveIntegerField(db_index=True)
    month = models.PositiveSmallIntegerField(db_index=True)
    day = models.PositiveSmallIntegerField(db_index=True)

    # Location (extracted from RedVox Location sensor when available)
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)
    altitude_m = models.FloatField(null=True, blank=True)
    location_provider = models.CharField(max_length=64, blank=True, default="")

    # Audio properties
    has_audio = models.BooleanField(default=False)
    sample_rate_hz = models.FloatField(default=0.0)
    wav_sample_rate_hz = models.PositiveIntegerField(default=0)
    num_audio_samples = models.PositiveIntegerField(default=0)
    audio_rms_db = models.FloatField(null=True, blank=True)
    audio_peak = models.FloatField(null=True, blank=True)
    dominant_freq_hz = models.FloatField(null=True, blank=True)
    audio_sensor_description = models.CharField(max_length=255, blank=True, default="")

    # Aligned retained file paths (stored relative to MEDIA_ROOT for Docker/host portability)
    rdvxm_relpath = models.CharField(max_length=512, blank=True, default="")
    external_source_path = models.CharField(max_length=1024, blank=True, default="")
    wav_relpath = models.CharField(max_length=512, blank=True, default="")
    sensors_json_relpath = models.CharField(max_length=512, blank=True, default="")
    transcript_json_relpath = models.CharField(max_length=512, blank=True, default="")
    transcript_txt_relpath = models.CharField(max_length=512, blank=True, default="")

    # Holistic metadata & rollups
    sensor_count = models.PositiveSmallIntegerField(default=0)
    hardware_metadata = models.JSONField(default=dict)
    sensor_summary = models.JSONField(default=dict)
    sound_events_summary = models.JSONField(default=dict)

    processing_status = models.CharField(max_length=32, default="completed", db_index=True)
    error_message = models.TextField(blank=True, default="")
    processed_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-packet_start_utc"]
        constraints = [
            models.UniqueConstraint(
                fields=["station_id", "packet_start_epoch_us"],
                name="uniq_processed_packet_station_timestamp",
            )
        ]

    def __str__(self):
        return f"{self.canonical_stem} ({self.processing_status})"

    @property
    def device_label(self) -> str:
        parts = [p for p in (self.device_make, self.device_model) if p and p != "n/a"]
        return " ".join(parts) or "RedVox Device"

    def to_summary_dict(self):
        transcript_obj = getattr(self, "transcript", None)
        return {
            "id": self.id,
            "canonical_stem": self.canonical_stem,
            "sha256_hash": self.sha256_hash,
            "source": self.source,
            "station_id": self.station_id,
            "station_uuid": self.station_uuid,
            "device": self.device_label,
            "device_make": self.device_make,
            "device_model": self.device_model,
            "api_version": self.api_version,
            "packet_start_epoch_us": self.packet_start_epoch_us,
            "packet_start_utc": self.packet_start_utc.isoformat() if self.packet_start_utc else None,
            "packet_end_utc": self.packet_end_utc.isoformat() if self.packet_end_utc else None,
            "recorded_date": self.packet_start_utc.strftime("%Y-%m-%d") if self.packet_start_utc else "",
            "recorded_time_utc": self.packet_start_utc.strftime("%H:%M:%S UTC") if self.packet_start_utc else "",
            "duration_s": round(self.duration_s, 3),
            "year": self.year,
            "month": self.month,
            "day": self.day,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "altitude_m": self.altitude_m,
            "has_audio": self.has_audio,
            "sample_rate_hz": self.sample_rate_hz,
            "wav_sample_rate_hz": self.wav_sample_rate_hz,
            "audio_rms_db": self.audio_rms_db,
            "audio_peak": self.audio_peak,
            "dominant_freq_hz": self.dominant_freq_hz,
            "sensor_count": self.sensor_count,
            "sensors_present": sorted(list((self.sensor_summary or {}).keys())),
            "top_sound_labels": (self.sound_events_summary or {}).get("top_labels", []),
            "processing_status": self.processing_status,
            "processed_at": self.processed_at.isoformat() if self.processed_at else None,
            "files": {
                "rdvxm": self.rdvxm_relpath,
                "wav": self.wav_relpath,
                "sensors_json": self.sensors_json_relpath,
                "transcript_json": self.transcript_json_relpath,
                "transcript_txt": self.transcript_txt_relpath,
            },
            "artifact_urls": {
                "rdvxm": f"/api/passive/packets/{self.id}/artifact/rdvxm/" if self.rdvxm_relpath else None,
                "wav": f"/api/passive/packets/{self.id}/artifact/wav/" if self.wav_relpath else None,
                "sensors_json": f"/api/passive/packets/{self.id}/artifact/sensors_json/" if self.sensors_json_relpath else None,
                "transcript_json": f"/api/passive/packets/{self.id}/artifact/transcript_json/" if self.transcript_json_relpath else None,
                "transcript_txt": f"/api/passive/packets/{self.id}/artifact/transcript_txt/" if self.transcript_txt_relpath else None,
            },
            "transcript_preview": (transcript_obj.full_text[:220] if transcript_obj else ""),
            "speaker_count": (transcript_obj.speaker_count if transcript_obj else 0),
            "transcript_engine": (transcript_obj.engine if transcript_obj else ""),
        }


class SensorReadingRecord(models.Model):
    """Normalized holistic sensor telemetry summary & event classification per sensor channel."""

    packet = models.ForeignKey(ProcessedPacket, on_delete=models.CASCADE, related_name="sensor_records")
    sensor_type = models.CharField(max_length=64, db_index=True)
    sensor_description = models.CharField(max_length=255, blank=True, default="")
    unit = models.CharField(max_length=64, blank=True, default="")
    sample_rate_hz = models.FloatField(default=0.0)
    sample_count = models.PositiveIntegerField(default=0)
    first_timestamp_us = models.BigIntegerField(null=True, blank=True)
    last_timestamp_us = models.BigIntegerField(null=True, blank=True)
    stats_json = models.JSONField(default=dict)
    events_json = models.JSONField(default=dict)

    class Meta:
        ordering = ["sensor_type"]
        indexes = [models.Index(fields=["packet", "sensor_type"])]

    def to_dict(self):
        return {
            "id": self.id,
            "sensor_type": self.sensor_type,
            "sensor_description": self.sensor_description,
            "unit": self.unit,
            "sample_rate_hz": round(self.sample_rate_hz, 3),
            "sample_count": self.sample_count,
            "first_timestamp_us": self.first_timestamp_us,
            "last_timestamp_us": self.last_timestamp_us,
            "stats": self.stats_json,
            "events": self.events_json,
        }


class AudioTranscript(models.Model):
    """
    Correlated transcript database record storing full metadata (file, time, date,
    location, audio stats, duration), speech transcript, speaker diarization segments,
    and RedVox sound-event labeling.
    """

    packet = models.OneToOneField(ProcessedPacket, on_delete=models.CASCADE, related_name="transcript")
    canonical_stem = models.CharField(max_length=255, db_index=True)
    station_id = models.CharField(max_length=64, db_index=True)
    device_label = models.CharField(max_length=255, blank=True, default="")
    rdvxm_filename = models.CharField(max_length=255, blank=True, default="")
    wav_filename = models.CharField(max_length=255, blank=True, default="")
    transcript_filename = models.CharField(max_length=255, blank=True, default="")

    recorded_utc = models.DateTimeField(db_index=True)
    duration_s = models.FloatField(default=0.0)
    sample_rate_hz = models.FloatField(default=0.0)
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)
    altitude_m = models.FloatField(null=True, blank=True)
    audio_metadata_json = models.JSONField(default=dict)

    engine = models.CharField(max_length=64, default="acoustic_vad")
    diarization_engine = models.CharField(max_length=64, default="spectral_cluster")
    language = models.CharField(max_length=32, default="en")
    full_text = models.TextField(blank=True, default="")
    word_count = models.PositiveIntegerField(default=0)
    confidence = models.FloatField(default=0.0)

    speaker_count = models.PositiveSmallIntegerField(default=0)
    speakers_json = models.JSONField(default=list)
    segments_json = models.JSONField(default=list)
    sound_labels_json = models.JSONField(default=list)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-recorded_utc"]

    def to_dict(self):
        return {
            "id": self.id,
            "packet_id": self.packet_id,
            "canonical_stem": self.canonical_stem,
            "station_id": self.station_id,
            "device_label": self.device_label,
            "rdvxm_filename": self.rdvxm_filename,
            "wav_filename": self.wav_filename,
            "transcript_filename": self.transcript_filename,
            "recorded_utc": self.recorded_utc.isoformat() if self.recorded_utc else None,
            "recorded_date": self.recorded_utc.strftime("%Y-%m-%d") if self.recorded_utc else "",
            "recorded_time_utc": self.recorded_utc.strftime("%H:%M:%S UTC") if self.recorded_utc else "",
            "duration_s": round(self.duration_s, 3),
            "sample_rate_hz": self.sample_rate_hz,
            "location": {
                "latitude": self.latitude,
                "longitude": self.longitude,
                "altitude_m": self.altitude_m,
            },
            "audio_metadata": self.audio_metadata_json,
            "engine": self.engine,
            "diarization_engine": self.diarization_engine,
            "language": self.language,
            "full_text": self.full_text,
            "word_count": self.word_count,
            "confidence": round(self.confidence, 4),
            "speaker_count": self.speaker_count,
            "speakers": self.speakers_json,
            "segments": self.segments_json,
            "sound_labels": self.sound_labels_json,
        }


class SoundEventAnnotation(models.Model):
    """
    Indexed timestamped sound-event annotation row extracted from native RedVox
    ML inference event streams, custom RedVox EventStreams, YAMNet, acoustic DSP,
    and RedVox multi-sensor event classifiers.
    """

    packet = models.ForeignKey(ProcessedPacket, on_delete=models.CASCADE, related_name="sound_annotations")
    station_id = models.CharField(max_length=64, db_index=True)
    source = models.CharField(max_length=64, db_index=True)  # redvox_ml_inference | redvox_event_stream | yamnet | acoustic_dsp | sensor_event
    model_name = models.CharField(max_length=128, blank=True, default="")
    label = models.CharField(max_length=128, db_index=True)
    confidence = models.FloatField(default=0.0)
    start_s = models.FloatField(default=0.0)
    end_s = models.FloatField(default=0.0)
    timestamp_utc = models.DateTimeField(null=True, blank=True, db_index=True)
    speaker = models.CharField(max_length=64, blank=True, default="")
    metadata_json = models.JSONField(default=dict)

    class Meta:
        ordering = ["start_s", "-confidence"]
        indexes = [models.Index(fields=["station_id", "label"])]

    def to_dict(self):
        return {
            "id": self.id,
            "station_id": self.station_id,
            "source": self.source,
            "model_name": self.model_name,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "timestamp_utc": self.timestamp_utc.isoformat() if self.timestamp_utc else None,
            "speaker": self.speaker,
            "metadata": self.metadata_json,
        }


class VoiceProfile(models.Model):
    """
    Enrolled speaker profile storing multi-view voice biometrics:
    192-d speaker embedding + non-accent anatomical/articulatory invariants
    (glottal tonality, 3-12 kHz sibilance moments, F3-F5 vocal-tract geometry, VOT/nPVI).
    """

    profile_name = models.CharField(max_length=128, unique=True, db_index=True)
    speaker_code = models.CharField(max_length=64, blank=True, default="", db_index=True)
    sample_count = models.PositiveIntegerField(default=1)
    embedding_engine = models.CharField(max_length=64, default="ecapa_spectral_192")
    embedding_json = models.JSONField(default=list)
    forensic_profile_json = models.JSONField(default=dict)
    accent_invariant_vector_json = models.JSONField(default=list)
    source_files_json = models.JSONField(default=list)
    notes = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["profile_name"]

    def to_dict(self):
        return {
            "id": self.id,
            "profile_name": self.profile_name,
            "speaker_code": self.speaker_code or f"VP-{self.id:03d}",
            "sample_count": self.sample_count,
            "embedding_engine": self.embedding_engine,
            "embedding_dim": len(self.embedding_json or []),
            "forensic_profile": self.forensic_profile_json,
            "source_files": self.source_files_json,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class CorpusDocument(models.Model):
    """
    Ingested text corpus, domain glossary, field report, or reference script for
    forced audio-text alignment, ASR hotword biasing, and hybrid semantic matching.
    """

    title = models.CharField(max_length=255, db_index=True)
    domain = models.CharField(max_length=64, default="general", db_index=True)
    content = models.TextField()
    hotwords_json = models.JSONField(default=list)
    metadata_json = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def to_dict(self):
        return {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "content_preview": self.content[:280],
            "char_count": len(self.content),
            "word_count": len(self.content.split()),
            "hotwords": self.hotwords_json,
            "metadata": self.metadata_json,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class MLModelArtifact(models.Model):
    """
    Versioned registry of user-personalized fine-tuned & ONNX-quantized ML models
    with full feature-recipe lineage, validation metrics, and calibration metadata.
    """

    model_id = models.CharField(max_length=128, unique=True, db_index=True)
    display_name = models.CharField(max_length=255)
    preset_template = models.CharField(max_length=64, default="custom", db_index=True)
    model_family = models.CharField(max_length=64, default="yamnet_1024_probe")
    framework = models.CharField(max_length=32, default="onnx")
    quantization = models.CharField(max_length=32, default="int8_dynamic")
    artifact_relpath = models.CharField(max_length=512, blank=True, default="")
    model_size_mb = models.FloatField(default=0.0)
    class_labels_json = models.JSONField(default=list)
    feature_config_json = models.JSONField(default=dict)
    training_config_json = models.JSONField(default=dict)
    metrics_json = models.JSONField(default=dict)
    is_active = models.BooleanField(default=True, db_index=True)
    is_shadow = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def to_dict(self):
        return {
            "id": self.id,
            "model_id": self.model_id,
            "display_name": self.display_name,
            "preset_template": self.preset_template,
            "model_family": self.model_family,
            "framework": self.framework,
            "quantization": self.quantization,
            "artifact_relpath": self.artifact_relpath,
            "model_size_mb": round(self.model_size_mb, 4),
            "class_labels": self.class_labels_json,
            "feature_config": self.feature_config_json,
            "training_config": self.training_config_json,
            "metrics": self.metrics_json,
            "is_active": self.is_active,
            "is_shadow": self.is_shadow,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ActiveLearningTask(models.Model):
    """
    Human-in-the-loop Active Learning queue item surfaced automatically when the
    Intelligent Model Router encounters ambiguous or high-entropy RedVox windows.
    """

    STATUS_PENDING = "pending"
    STATUS_VERIFIED = "verified"
    STATUS_DISMISSED = "dismissed"

    file_id = models.CharField(max_length=255, blank=True, default="", db_index=True)
    station_id = models.CharField(max_length=64, blank=True, default="", db_index=True)
    start_s = models.FloatField(default=0.0)
    end_s = models.FloatField(default=0.0)
    model_id = models.CharField(max_length=128, db_index=True)
    predicted_label = models.CharField(max_length=128)
    confidence = models.FloatField(default=0.0)
    entropy = models.FloatField(default=0.0)
    verified_label = models.CharField(max_length=128, blank=True, default="")
    status = models.CharField(max_length=24, default=STATUS_PENDING, db_index=True)
    features_json = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    verified_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def to_dict(self):
        return {
            "id": self.id,
            "file_id": self.file_id,
            "station_id": self.station_id,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "model_id": self.model_id,
            "predicted_label": self.predicted_label,
            "confidence": round(self.confidence, 4),
            "entropy": round(self.entropy, 4),
            "verified_label": self.verified_label,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "verified_at": self.verified_at.isoformat() if self.verified_at else None,
        }


class MLDriftSnapshot(models.Model):
    """MLOps embedding drift (MMD), feature distribution shift (PSI), and calibration (ECE) log."""

    model_id = models.CharField(max_length=128, db_index=True)
    window_label = models.CharField(max_length=128, default="rolling")
    sample_count = models.PositiveIntegerField(default=0)
    psi_score = models.FloatField(default=0.0)
    mmd_score = models.FloatField(default=0.0)
    ece_score = models.FloatField(default=0.0)
    mean_confidence = models.FloatField(default=0.0)
    alert_triggered = models.BooleanField(default=False, db_index=True)
    details_json = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def to_dict(self):
        return {
            "id": self.id,
            "model_id": self.model_id,
            "window_label": self.window_label,
            "sample_count": self.sample_count,
            "psi_score": round(self.psi_score, 5),
            "mmd_score": round(self.mmd_score, 5),
            "ece_score": round(self.ece_score, 5),
            "mean_confidence": round(self.mean_confidence, 4),
            "alert_triggered": self.alert_triggered,
            "details": self.details_json,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# ---------------------------------------------------------------------------------------------
# Unified Persistent User Profile, Multi-Station Settings & Custom Report Metadata
# ---------------------------------------------------------------------------------------------


class UserAppProfile(models.Model):
    """
    Persistent application & RedVox Cloud profile retained across sessions/logins so users
    never need to re-enter credentials, multiple Station IDs, preferred timestamp formats,
    chart workspace layouts, or custom report metadata fields.
    """

    profile_key = models.CharField(max_length=64, unique=True, default="default", db_index=True)

    # Persistent unified RedVox Cloud authentication
    cloud_username = models.CharField(max_length=255, blank=True, default="")
    cloud_password_stored = models.TextField(blank=True, default="")
    cloud_auth_token = models.TextField(blank=True, default="")
    cloud_host = models.CharField(max_length=255, default="redvox.io")
    cloud_port = models.PositiveIntegerField(default=8080)
    cloud_protocol = models.CharField(max_length=16, default="https")
    is_connected = models.BooleanField(default=False, db_index=True)

    # Multi-device RedVox Station IDs & optional location/corner labels
    station_ids_json = models.JSONField(default=list)
    station_labels_json = models.JSONField(default=dict)

    # Dynamically discovered years & remote session summaries from the user's account/stations
    discovered_years_json = models.JSONField(default=list)
    discovered_sessions_json = models.JSONField(default=list)

    # User-customizable date/time format (e.g. DD-MM-YYYY-HHmmss)
    date_format = models.CharField(max_length=64, default="DD-MM-YYYY-HHmmss")

    # Persistent Signal Analysis chart preferences (colorscale, layout, order, hidden, sync)
    chart_preferences_json = models.JSONField(default=dict)

    # Persistent custom report & collage text/metadata fields (analyst, project, site, notes, extra)
    custom_report_fields_json = models.JSONField(default=dict)

    # Local User Profile details (display name, email, org, role, bio, avatar color)
    display_name = models.CharField(max_length=128, blank=True, default="")
    account_email = models.CharField(max_length=255, blank=True, default="")
    organization_name = models.CharField(max_length=255, blank=True, default="")
    role_title = models.CharField(max_length=128, blank=True, default="")
    bio = models.TextField(blank=True, default="")
    avatar_color = models.CharField(max_length=24, default="#e84855")

    # Appearance & Colour Customisation (theme preset, colors, dark mode, density, font scale, alignment)
    appearance_json = models.JSONField(default=dict)

    # Language, Timezone, Units & Regional Locale
    language_code = models.CharField(max_length=16, default="en-GB")
    timezone_name = models.CharField(max_length=64, default="UTC")
    unit_system = models.CharField(max_length=16, default="metric")
    coord_format = models.CharField(max_length=16, default="decimal")

    # RedVox operational defaults (API 1000/900, ENF 50/60/auto, polling, export defaults, AI tone)
    redvox_prefs_json = models.JSONField(default=dict)

    # Fully customizable PDF Report Template & Preset Layout configuration
    pdf_template_config_json = models.JSONField(default=dict)

    # Two-Factor Authentication (RFC 6238 TOTP) & Security Audit Preferences
    two_factor_enabled = models.BooleanField(default=False, db_index=True)
    two_factor_secret_stored = models.TextField(blank=True, default="")
    two_factor_recovery_codes_json = models.JSONField(default=list)
    two_factor_verified_at = models.DateTimeField(null=True, blank=True)
    security_prefs_json = models.JSONField(default=dict)

    # Automatic startup & cross-session transcription of station data
    auto_transcribe_on_startup = models.BooleanField(default=True)
    last_cloud_sync_at = models.DateTimeField(null=True, blank=True)

    # HuggingFace Hub / Inference Router connectivity & ML RL routing defaults
    huggingface_token_stored = models.TextField(blank=True, default="")
    huggingface_username = models.CharField(max_length=128, blank=True, default="")
    huggingface_endpoint_url = models.CharField(
        max_length=512,
        blank=True,
        default="https://router.huggingface.co/hf-inference/models",
    )
    ml_routing_policy = models.CharField(max_length=64, default="auto_rl")
    ml_routing_prefs_json = models.JSONField(default=dict)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["profile_key"]

    def __str__(self) -> str:
        return f"UserAppProfile({self.profile_key}, user={self.cloud_username or 'guest'})"


class EnhancedAudioTranscript(models.Model):
    """
    Isolated transcription & export log for manually enhanced audio produced by the
    Standalone Audio Plugin Control Panel. Kept strictly separate from the master
    single-source-of-truth ``AudioTranscript`` / ``ProcessedPacket`` table so the same
    raw RedVox recordings are never duplicated in the master transcription log.
    """

    transcript_uid = models.CharField(max_length=64, unique=True, db_index=True)
    source_filenames_json = models.JSONField(default=list)
    station_ids_json = models.JSONField(default=list)
    is_merged = models.BooleanField(default=False, db_index=True)

    # Enhancement plugin chain provenance
    plugins_applied_json = models.JSONField(default=list)
    provenance_sha256 = models.CharField(max_length=64, blank=True, default="", db_index=True)

    # Generated enhanced artifacts (relative to MEDIA_ROOT)
    enhanced_wav_relpath = models.CharField(max_length=512, blank=True, default="")
    transcript_txt_relpath = models.CharField(max_length=512, blank=True, default="")

    duration_s = models.FloatField(default=0.0)
    sample_rate_hz = models.FloatField(default=0.0)
    engine = models.CharField(max_length=64, blank=True, default="")
    diarization_engine = models.CharField(max_length=64, blank=True, default="")
    full_text = models.TextField(blank=True, default="")
    word_count = models.PositiveIntegerField(default=0)
    speaker_count = models.PositiveIntegerField(default=0)
    speakers_json = models.JSONField(default=list)
    segments_json = models.JSONField(default=list)
    sound_labels_json = models.JSONField(default=list)
    metrics_json = models.JSONField(default=dict)

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def to_dict(self):
        return {
            "id": self.id,
            "transcript_uid": self.transcript_uid,
            "source_filenames": self.source_filenames_json,
            "station_ids": self.station_ids_json,
            "is_merged": self.is_merged,
            "plugins_applied": self.plugins_applied_json,
            "provenance_sha256": self.provenance_sha256,
            "enhanced_wav_url": f"/media/{self.enhanced_wav_relpath}" if self.enhanced_wav_relpath else "",
            "transcript_txt_url": f"/media/{self.transcript_txt_relpath}" if self.transcript_txt_relpath else "",
            "duration_s": round(float(self.duration_s), 3),
            "sample_rate_hz": round(float(self.sample_rate_hz), 1),
            "engine": self.engine,
            "diarization_engine": self.diarization_engine,
            "full_text": self.full_text,
            "word_count": self.word_count,
            "speaker_count": self.speaker_count,
            "speakers": self.speakers_json,
            "segments": self.segments_json,
            "sound_labels": self.sound_labels_json,
            "metrics": self.metrics_json,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# ---------------------------------------------------------------------------------------------
# Specialised ML Model Routing Index, Self-RL Policy & Hybrid Chroma/Cloud Vector Memory
# ---------------------------------------------------------------------------------------------


class SpecialisedModelEntry(models.Model):
    """
    Domain-specialised ML model routing repository entry (local ONNX/sklearn artifacts,
    HuggingFace Hub inference models, local HF/ONNX weight snapshots, or custom endpoints).
    Maintains persistent Contextual LinUCB / bandit self-reinforcement learning statistics.
    """

    model_id = models.CharField(max_length=192, unique=True, db_index=True)
    display_name = models.CharField(max_length=255)
    repo_id = models.CharField(max_length=255, blank=True, default="", db_index=True)
    provider = models.CharField(max_length=64, default="local_onnx", db_index=True)
    domain_specialty = models.CharField(max_length=64, default="acoustic_event", db_index=True)
    modality = models.CharField(max_length=32, default="audio", db_index=True)
    pipeline_tag = models.CharField(max_length=64, blank=True, default="audio-classification")
    local_path = models.CharField(max_length=512, blank=True, default="")
    endpoint_url = models.CharField(max_length=512, blank=True, default="")
    embedding_dim = models.PositiveIntegerField(default=128)
    sample_rate_hz = models.PositiveIntegerField(default=16000)
    latency_ms_est = models.FloatField(default=25.0)
    ram_mb_est = models.FloatField(default=18.0)
    quality_prior = models.FloatField(default=0.75)
    cost_tier = models.CharField(max_length=24, default="free")
    supports_offline = models.BooleanField(default=True, db_index=True)
    supports_streaming = models.BooleanField(default=False)
    license_name = models.CharField(max_length=64, blank=True, default="apache-2.0")
    description = models.TextField(blank=True, default="")
    tags_json = models.JSONField(default=list)
    metrics_json = models.JSONField(default=dict)
    enabled = models.BooleanField(default=True, db_index=True)
    pinned = models.BooleanField(default=False, db_index=True)
    source_origin = models.CharField(max_length=64, default="curated_index")

    # Persistent Self-RL (Contextual LinUCB + EMA) routing statistics
    rl_pulls = models.PositiveIntegerField(default=0)
    rl_reward_sum = models.FloatField(default=0.0)
    rl_success_count = models.PositiveIntegerField(default=0)
    rl_avg_latency_ms = models.FloatField(default=0.0)
    rl_linucb_a_json = models.JSONField(default=list)
    rl_linucb_b_json = models.JSONField(default=list)
    last_used_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-pinned", "-enabled", "domain_specialty", "display_name"]

    def to_dict(self) -> dict:
        mean_r = (self.rl_reward_sum / self.rl_pulls) if self.rl_pulls > 0 else self.quality_prior
        succ_r = (self.rl_success_count / self.rl_pulls) if self.rl_pulls > 0 else 1.0
        return {
            "id": self.id,
            "model_id": self.model_id,
            "display_name": self.display_name,
            "repo_id": self.repo_id,
            "provider": self.provider,
            "domain_specialty": self.domain_specialty,
            "modality": self.modality,
            "pipeline_tag": self.pipeline_tag,
            "local_path": self.local_path,
            "endpoint_url": self.endpoint_url,
            "embedding_dim": int(self.embedding_dim),
            "sample_rate_hz": int(self.sample_rate_hz),
            "latency_ms_est": round(float(self.latency_ms_est), 1),
            "ram_mb_est": round(float(self.ram_mb_est), 1),
            "quality_prior": round(float(self.quality_prior), 3),
            "cost_tier": self.cost_tier,
            "supports_offline": bool(self.supports_offline),
            "supports_streaming": bool(self.supports_streaming),
            "license_name": self.license_name,
            "description": self.description,
            "tags": self.tags_json if isinstance(self.tags_json, list) else [],
            "metrics": self.metrics_json if isinstance(self.metrics_json, dict) else {},
            "enabled": bool(self.enabled),
            "pinned": bool(self.pinned),
            "source_origin": self.source_origin,
            "rl_pulls": int(self.rl_pulls),
            "rl_mean_reward": round(float(mean_r), 4),
            "rl_success_rate": round(float(succ_r), 4),
            "rl_avg_latency_ms": round(float(self.rl_avg_latency_ms or self.latency_ms_est), 1),
            "last_used_at": self.last_used_at.isoformat() if self.last_used_at else None,
        }


class RoutingDecisionEvent(models.Model):
    """Audit trail and RL experience-replay tuple for each specialised model routing decision."""

    decision_uid = models.CharField(max_length=64, unique=True, db_index=True)
    task_domain = models.CharField(max_length=64, db_index=True)
    policy_used = models.CharField(max_length=64, default="auto_rl")
    context_json = models.JSONField(default=dict)
    context_vector_json = models.JSONField(default=list)
    chosen_model_id = models.CharField(max_length=192, db_index=True)
    chosen_provider = models.CharField(max_length=64, default="local_onnx")
    fallback_used = models.BooleanField(default=False)
    fallback_model_id = models.CharField(max_length=192, blank=True, default="")
    candidate_scores_json = models.JSONField(default=list)
    memory_prior_json = models.JSONField(default=dict)
    top_label = models.CharField(max_length=192, blank=True, default="")
    confidence = models.FloatField(default=0.0)
    latency_ms = models.FloatField(default=0.0)
    success = models.BooleanField(default=True, db_index=True)
    auto_reward = models.FloatField(default=0.0)
    human_reward = models.FloatField(null=True, blank=True)
    effective_reward = models.FloatField(default=0.0)
    feedback_note = models.TextField(blank=True, default="")
    corrected_label = models.CharField(max_length=192, blank=True, default="")
    offline_mode = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def to_dict(self) -> dict:
        return {
            "decision_uid": self.decision_uid,
            "task_domain": self.task_domain,
            "policy_used": self.policy_used,
            "context": self.context_json,
            "chosen_model_id": self.chosen_model_id,
            "chosen_provider": self.chosen_provider,
            "fallback_used": bool(self.fallback_used),
            "fallback_model_id": self.fallback_model_id,
            "candidate_scores": self.candidate_scores_json,
            "memory_prior": self.memory_prior_json,
            "top_label": self.top_label,
            "confidence": round(float(self.confidence), 4),
            "latency_ms": round(float(self.latency_ms), 2),
            "success": bool(self.success),
            "auto_reward": round(float(self.auto_reward), 4),
            "human_reward": round(float(self.human_reward), 4) if self.human_reward is not None else None,
            "effective_reward": round(float(self.effective_reward), 4),
            "feedback_note": self.feedback_note,
            "corrected_label": self.corrected_label,
            "offline_mode": bool(self.offline_mode),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class VectorMemoryRecord(models.Model):
    """
    Hybrid multi-tier local vector memory record (mirrored to ChromaDB when installed, with
    a zero-bloat SQLite + NumPy cosine backend and standardized `RVX-VEC/1.0` interoperable
    vector projection + INT8 quantization for efficient offline-to-online cloud sync).
    """

    memory_uid = models.CharField(max_length=96, unique=True, db_index=True)
    namespace = models.CharField(max_length=64, default="memories", db_index=True)
    tier = models.CharField(max_length=24, default="episodic", db_index=True)
    content_text = models.TextField(blank=True, default="")
    content_sha256 = models.CharField(max_length=64, blank=True, default="", db_index=True)
    metadata_json = models.JSONField(default=dict)
    embedding_space = models.CharField(max_length=128, default="redvox-hybrid-128d", db_index=True)
    native_dim = models.PositiveIntegerField(default=128)
    interoperable_dim = models.PositiveIntegerField(default=128)
    vector_json = models.JSONField(default=list)
    native_vector_json = models.JSONField(default=list)
    quantized_int8_b64 = models.TextField(blank=True, default="")
    quant_scale = models.FloatField(default=1.0)
    metric = models.CharField(max_length=16, default="cosine")
    reward_score = models.FloatField(default=0.5, db_index=True)
    importance_score = models.FloatField(default=0.5, db_index=True)
    access_count = models.PositiveIntegerField(default=0)
    pinned = models.BooleanField(default=False, db_index=True)
    version = models.PositiveIntegerField(default=1, db_index=True)
    origin_ecosystem = models.CharField(max_length=64, default="redvox")
    is_vectors_only = models.BooleanField(default=False, db_index=True)
    is_deleted = models.BooleanField(default=False, db_index=True)
    sync_dirty = models.BooleanField(default=True, db_index=True)
    last_synced_at = models.DateTimeField(null=True, blank=True)
    cloud_target_id = models.CharField(max_length=96, blank=True, default="")
    last_accessed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def to_summary(self, include_vector: bool = False) -> dict:
        out = {
            "memory_uid": self.memory_uid,
            "namespace": self.namespace,
            "tier": self.tier,
            "content_text": self.content_text if not self.is_vectors_only else "",
            "content_sha256": self.content_sha256,
            "metadata": self.metadata_json if isinstance(self.metadata_json, dict) else {},
            "embedding_space": self.embedding_space,
            "native_dim": int(self.native_dim),
            "interoperable_dim": int(self.interoperable_dim),
            "metric": self.metric,
            "reward_score": round(float(self.reward_score), 4),
            "importance_score": round(float(self.importance_score), 4),
            "access_count": int(self.access_count),
            "pinned": bool(self.pinned),
            "version": int(self.version),
            "origin_ecosystem": self.origin_ecosystem,
            "is_vectors_only": bool(self.is_vectors_only),
            "is_deleted": bool(self.is_deleted),
            "sync_dirty": bool(self.sync_dirty),
            "last_synced_at": self.last_synced_at.isoformat() if self.last_synced_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
        if include_vector:
            out["vector"] = self.vector_json
        return out


class CloudMemorySyncTarget(models.Model):
    """
    Pluggable cloud vector/memory sync target supporting both same-ecosystem (RedVox peer
    direct) and separate-ecosystem (Pinecone, Qdrant, Chroma HTTP, or generic middleware
    webhook) backends with `full_memory` or `vectors_only` interoperable sync.
    """

    name = models.CharField(max_length=128, unique=True, db_index=True)
    provider = models.CharField(max_length=48, default="redvox_peer_direct", db_index=True)
    ecosystem_mode = models.CharField(max_length=32, default="same_ecosystem")
    uses_middleware = models.BooleanField(default=False)
    endpoint_url = models.CharField(max_length=512)
    api_key_stored = models.TextField(blank=True, default="")
    hmac_secret_stored = models.TextField(blank=True, default="")
    namespace_or_index = models.CharField(max_length=128, blank=True, default="redvox-memory")
    sync_mode = models.CharField(max_length=24, default="vectors_only")
    sync_direction = models.CharField(max_length=24, default="bidirectional")
    conflict_policy = models.CharField(max_length=32, default="latest_version_wins")
    vector_encoding = models.CharField(max_length=24, default="float32")
    target_dim = models.PositiveIntegerField(default=128)
    auto_sync_on_reconnect = models.BooleanField(default=True)
    elastic_spillover_enabled = models.BooleanField(default=True)
    max_local_memories = models.PositiveIntegerField(default=2500)
    enabled = models.BooleanField(default=True, db_index=True)
    last_online_state = models.BooleanField(default=False)
    last_checked_at = models.DateTimeField(null=True, blank=True)
    last_synced_at = models.DateTimeField(null=True, blank=True)
    last_synced_version = models.PositiveIntegerField(default=0)
    last_error = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-enabled", "name"]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "ecosystem_mode": self.ecosystem_mode,
            "uses_middleware": bool(self.uses_middleware),
            "endpoint_url": self.endpoint_url,
            "has_api_key": bool(self.api_key_stored),
            "has_hmac_secret": bool(self.hmac_secret_stored),
            "namespace_or_index": self.namespace_or_index,
            "sync_mode": self.sync_mode,
            "sync_direction": self.sync_direction,
            "conflict_policy": self.conflict_policy,
            "vector_encoding": self.vector_encoding,
            "target_dim": int(self.target_dim),
            "auto_sync_on_reconnect": bool(self.auto_sync_on_reconnect),
            "elastic_spillover_enabled": bool(self.elastic_spillover_enabled),
            "max_local_memories": int(self.max_local_memories),
            "enabled": bool(self.enabled),
            "last_online_state": bool(self.last_online_state),
            "last_checked_at": self.last_checked_at.isoformat() if self.last_checked_at else None,
            "last_synced_at": self.last_synced_at.isoformat() if self.last_synced_at else None,
            "last_synced_version": int(self.last_synced_version),
            "last_error": self.last_error,
        }


class MemorySyncLog(models.Model):
    """Audit log of every offline-to-online sync, elastic spillover offload, and bundle exchange."""

    target_name = models.CharField(max_length=128, db_index=True)
    provider = models.CharField(max_length=48, default="")
    sync_mode = models.CharField(max_length=24, default="vectors_only")
    direction = models.CharField(max_length=24, default="bidirectional")
    trigger = models.CharField(max_length=32, default="manual")
    status = models.CharField(max_length=24, default="success", db_index=True)
    pushed_count = models.PositiveIntegerField(default=0)
    pulled_count = models.PositiveIntegerField(default=0)
    skipped_count = models.PositiveIntegerField(default=0)
    offloaded_count = models.PositiveIntegerField(default=0)
    conflicts_resolved = models.PositiveIntegerField(default=0)
    bytes_transferred = models.PositiveIntegerField(default=0)
    error_message = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "target_name": self.target_name,
            "provider": self.provider,
            "sync_mode": self.sync_mode,
            "direction": self.direction,
            "trigger": self.trigger,
            "status": self.status,
            "pushed_count": int(self.pushed_count),
            "pulled_count": int(self.pulled_count),
            "skipped_count": int(self.skipped_count),
            "offloaded_count": int(self.offloaded_count),
            "conflicts_resolved": int(self.conflicts_resolved),
            "bytes_transferred": int(self.bytes_transferred),
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# =============================================================================================
# USB / Wireless Mobile Device Auto-Sync Models (Android ADB, WebUSB, iOS, Watch Folders)
# =============================================================================================


DEFAULT_ANDROID_REMOTE_PATHS = [
    "/sdcard/Android/data/io.redvox.InfraSoundRecorder/files",
    "/sdcard/Android/data/io.redvox.InfraSoundRecorder",
    "/sdcard/Download/RedVox",
]

DEFAULT_IOS_BUNDLE_IDS = [
    "io.redvox.InfraSoundRecorder",
    "io.redvox.RedVox",
    "io.redvox.redvox",
    "io.redvox.RedVoxRecorder",
    "io.redvox.RedVoxIII",
    "com.redvox.RedVox",
]


DEFAULT_ANDROID_REDVOX_PACKAGES = [
    "io.redvox.InfraSoundRecorder",
    "io.redvox.",
    "redvox",
]


def _default_android_paths():
    return list(DEFAULT_ANDROID_REMOTE_PATHS)


def _default_android_redvox_packages():
    return list(DEFAULT_ANDROID_REDVOX_PACKAGES)


def _default_ios_bundles():
    return list(DEFAULT_IOS_BUNDLE_IDS)


class DeviceSyncConfig(models.Model):
    """Singleton configuration for automatic Android (ADB/WebUSB), iOS, and watch-folder sync."""

    config_key = models.CharField(max_length=32, unique=True, default="default")
    enabled = models.BooleanField(default=True)
    auto_pull_on_connect = models.BooleanField(default=True)
    auto_ingest_into_passive = models.BooleanField(default=True)
    delete_after_verified_pull = models.BooleanField(default=False)
    min_file_age_seconds = models.PositiveIntegerField(default=25)
    include_rdvxz = models.BooleanField(default=True)
    poll_interval_seconds = models.PositiveIntegerField(default=15)
    custom_extract_root = models.CharField(max_length=512, blank=True, default="")
    android_remote_paths_json = models.JSONField(default=_default_android_paths)
    android_tcp_targets_json = models.JSONField(default=list)
    require_redvox_installed = models.BooleanField(default=True)
    android_redvox_packages_json = models.JSONField(default=_default_android_redvox_packages)
    auto_launch_on_connect = models.BooleanField(default=True)
    adb_binary_path = models.CharField(max_length=512, blank=True, default="")
    adb_server_host = models.CharField(max_length=255, blank=True, default="")
    adb_server_port = models.PositiveIntegerField(default=5037)
    ios_enabled = models.BooleanField(default=True)
    ios_bundle_ids_json = models.JSONField(default=_default_ios_bundles)
    watch_folders_json = models.JSONField(default=list)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Device Sync Configuration"

    def to_dict(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "auto_pull_on_connect": bool(self.auto_pull_on_connect),
            "auto_ingest_into_passive": bool(self.auto_ingest_into_passive),
            "delete_after_verified_pull": bool(self.delete_after_verified_pull),
            "min_file_age_seconds": int(self.min_file_age_seconds),
            "include_rdvxz": bool(self.include_rdvxz),
            "poll_interval_seconds": int(self.poll_interval_seconds),
            "custom_extract_root": self.custom_extract_root or "",
            "android_remote_paths": list(self.android_remote_paths_json or DEFAULT_ANDROID_REMOTE_PATHS),
            "android_tcp_targets": list(self.android_tcp_targets_json or []),
            "require_redvox_installed": bool(self.require_redvox_installed),
            "android_redvox_packages": list(self.android_redvox_packages_json or DEFAULT_ANDROID_REDVOX_PACKAGES),
            "auto_launch_on_connect": bool(self.auto_launch_on_connect),
            "adb_binary_path": self.adb_binary_path or "",
            "adb_server_host": self.adb_server_host or "",
            "adb_server_port": int(self.adb_server_port or 5037),
            "ios_enabled": bool(self.ios_enabled),
            "ios_bundle_ids": list(self.ios_bundle_ids_json or DEFAULT_IOS_BUNDLE_IDS),
            "watch_folders": list(self.watch_folders_json or []),
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class ConnectedMobileDevice(models.Model):
    """Per-device registry ensuring each Android/iOS handset gets its own isolated folder & history."""

    device_uid = models.CharField(max_length=192, unique=True, db_index=True)
    platform = models.CharField(max_length=24, default="android", db_index=True)
    serial = models.CharField(max_length=128, db_index=True)
    transport = models.CharField(max_length=32, default="adb_usb")
    manufacturer = models.CharField(max_length=128, blank=True, default="")
    model = models.CharField(max_length=128, blank=True, default="")
    os_version = models.CharField(max_length=64, blank=True, default="")
    friendly_name = models.CharField(max_length=160, blank=True, default="")
    folder_name = models.CharField(max_length=192, db_index=True)
    color_hex = models.CharField(max_length=16, blank=True, default="")
    redvox_installed = models.BooleanField(null=True, blank=True)
    redvox_packages_json = models.JSONField(default=list)
    station_ids_json = models.JSONField(default=list)
    connection_state = models.CharField(max_length=32, default="disconnected", db_index=True)
    auto_sync = models.BooleanField(default=True)
    delete_after_pull_override = models.BooleanField(null=True, blank=True)
    total_files_pulled = models.PositiveIntegerField(default=0)
    total_bytes_pulled = models.BigIntegerField(default=0)
    total_files_deleted_remote = models.PositiveIntegerField(default=0)
    last_seen_at = models.DateTimeField(null=True, blank=True)
    last_synced_at = models.DateTimeField(null=True, blank=True)
    last_error = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-last_seen_at", "platform", "folder_name"]

    def display_label(self) -> str:
        if self.friendly_name:
            return self.friendly_name
        hw = " ".join(p for p in (self.manufacturer, self.model) if p and p.lower() != "unknown")
        return f"{hw} ({self.serial})" if hw else self.serial

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "device_uid": self.device_uid,
            "platform": self.platform,
            "serial": self.serial,
            "transport": self.transport,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "os_version": self.os_version,
            "friendly_name": self.friendly_name,
            "display_label": self.display_label(),
            "folder_name": self.folder_name,
            "color_hex": self.color_hex or "",
            "redvox_installed": self.redvox_installed,
            "redvox_packages": list(self.redvox_packages_json or []),
            "relative_folder": f"usb_devices/{self.platform}/{self.folder_name}",
            "station_ids": list(self.station_ids_json or []),
            "connection_state": self.connection_state,
            "auto_sync": bool(self.auto_sync),
            "delete_after_pull_override": self.delete_after_pull_override,
            "total_files_pulled": int(self.total_files_pulled),
            "total_bytes_pulled": int(self.total_bytes_pulled),
            "total_files_deleted_remote": int(self.total_files_deleted_remote),
            "last_seen_at": self.last_seen_at.isoformat() if self.last_seen_at else None,
            "last_synced_at": self.last_synced_at.isoformat() if self.last_synced_at else None,
            "last_error": self.last_error or "",
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class DeviceExtractedFile(models.Model):
    """Audit & deduplication ledger for every RedVox packet pulled from a mobile device or watch folder."""

    device = models.ForeignKey(ConnectedMobileDevice, on_delete=models.CASCADE, related_name="extracted_files")
    remote_path = models.CharField(max_length=768)
    filename = models.CharField(max_length=255, db_index=True)
    remote_size_bytes = models.BigIntegerField(default=0)
    remote_mtime_epoch = models.BigIntegerField(default=0)
    sha256_hash = models.CharField(max_length=64, blank=True, default="", db_index=True)
    local_relpath = models.CharField(max_length=768, blank=True, default="")
    mirror_path = models.CharField(max_length=768, blank=True, default="")
    station_id = models.CharField(max_length=64, blank=True, default="", db_index=True)
    processed_packet = models.ForeignKey(
        ProcessedPacket,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="device_extractions",
    )
    status = models.CharField(max_length=32, default="pulled", db_index=True)
    deleted_from_device = models.BooleanField(default=False)
    deleted_from_device_at = models.DateTimeField(null=True, blank=True)
    error_message = models.TextField(blank=True, default="")
    pulled_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-pulled_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["device", "remote_path", "remote_size_bytes", "remote_mtime_epoch"],
                name="uniq_device_remote_file_ver",
            )
        ]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "device_id": self.device_id,
            "device_uid": self.device.device_uid if self.device_id else "",
            "device_label": self.device.display_label() if self.device_id else "",
            "platform": self.device.platform if self.device_id else "",
            "folder_name": self.device.folder_name if self.device_id else "",
            "remote_path": self.remote_path,
            "filename": self.filename,
            "remote_size_bytes": int(self.remote_size_bytes),
            "remote_mtime_epoch": int(self.remote_mtime_epoch),
            "sha256_hash": self.sha256_hash,
            "local_relpath": self.local_relpath,
            "mirror_path": self.mirror_path,
            "station_id": self.station_id,
            "processed_packet_id": self.processed_packet_id,
            "status": self.status,
            "deleted_from_device": bool(self.deleted_from_device),
            "deleted_from_device_at": self.deleted_from_device_at.isoformat() if self.deleted_from_device_at else None,
            "error_message": self.error_message or "",
            "pulled_at": self.pulled_at.isoformat() if self.pulled_at else None,
        }


class DeviceSyncRun(models.Model):
    """Execution audit row for every device scan/pull cycle (ADB, WebUSB, iOS, watch folder, bridge)."""

    device = models.ForeignKey(
        ConnectedMobileDevice,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="sync_runs",
    )
    platform = models.CharField(max_length=24, default="all", db_index=True)
    trigger = models.CharField(max_length=32, default="auto_connect")
    status = models.CharField(max_length=32, default="completed", db_index=True)
    devices_seen = models.PositiveIntegerField(default=0)
    files_discovered = models.PositiveIntegerField(default=0)
    files_pulled = models.PositiveIntegerField(default=0)
    files_ingested = models.PositiveIntegerField(default=0)
    files_skipped_duplicate = models.PositiveIntegerField(default=0)
    files_skipped_active = models.PositiveIntegerField(default=0)
    files_deleted_remote = models.PositiveIntegerField(default=0)
    files_failed = models.PositiveIntegerField(default=0)
    bytes_transferred = models.BigIntegerField(default=0)
    details = models.JSONField(default=dict)
    error_message = models.TextField(blank=True, default="")
    started_at = models.DateTimeField(auto_now_add=True, db_index=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "device_id": self.device_id,
            "platform": self.platform,
            "trigger": self.trigger,
            "status": self.status,
            "devices_seen": int(self.devices_seen),
            "files_discovered": int(self.files_discovered),
            "files_pulled": int(self.files_pulled),
            "files_ingested": int(self.files_ingested),
            "files_skipped_duplicate": int(self.files_skipped_duplicate),
            "files_skipped_active": int(self.files_skipped_active),
            "files_deleted_remote": int(self.files_deleted_remote),
            "files_failed": int(self.files_failed),
            "bytes_transferred": int(self.bytes_transferred),
            "details": self.details or {},
            "error_message": self.error_message or "",
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class ExternalLibrarySource(models.Model):
    """Registered local filesystem directory scanned in-place (files stay at their original path)."""

    root_path = models.CharField(max_length=1024, unique=True)
    label = models.CharField(max_length=160, blank=True, default="")
    enabled = models.BooleanField(default=True, db_index=True)
    recursive = models.BooleanField(default=True)
    last_scanned_at = models.DateTimeField(null=True, blank=True)
    file_count = models.PositiveIntegerField(default=0)
    total_bytes = models.BigIntegerField(default=0)
    last_error = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-enabled", "label", "root_path"]

    def to_dict(self) -> dict:
        from pathlib import Path as _P

        return {
            "id": self.id,
            "root_path": self.root_path,
            "label": self.label or _P(self.root_path).name or self.root_path,
            "enabled": bool(self.enabled),
            "recursive": bool(self.recursive),
            "exists": _P(self.root_path).is_dir(),
            "last_scanned_at": self.last_scanned_at.isoformat() if self.last_scanned_at else None,
            "file_count": int(self.file_count),
            "total_bytes": int(self.total_bytes),
            "last_error": self.last_error or "",
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
