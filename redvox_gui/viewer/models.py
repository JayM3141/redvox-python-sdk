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
