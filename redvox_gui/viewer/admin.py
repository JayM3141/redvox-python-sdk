from django.contrib import admin
from .models import (
    DashboardShareToken,
    MonitoredStation,
    IngestRun,
    ProcessedPacket,
    SensorReadingRecord,
    AudioTranscript,
    SoundEventAnnotation,
)

for _model in (
    DashboardShareToken,
    MonitoredStation,
    IngestRun,
    ProcessedPacket,
    SensorReadingRecord,
    AudioTranscript,
    SoundEventAnnotation,
):
    try:
        admin.site.register(_model)
    except Exception:
        pass
