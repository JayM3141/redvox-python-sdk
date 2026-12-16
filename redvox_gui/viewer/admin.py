from django.contrib import admin
from .models import (
    DashboardShareToken,
    MonitoredStation,
    IngestRun,
    ProcessedPacket,
    SensorReadingRecord,
    AudioTranscript,
    SoundEventAnnotation,
    VoiceProfile,
    CorpusDocument,
    MLModelArtifact,
    ActiveLearningTask,
    MLDriftSnapshot,
    UserAppProfile,
    EnhancedAudioTranscript,
)

for _model in (
    DashboardShareToken,
    MonitoredStation,
    IngestRun,
    ProcessedPacket,
    SensorReadingRecord,
    AudioTranscript,
    SoundEventAnnotation,
    VoiceProfile,
    CorpusDocument,
    MLModelArtifact,
    ActiveLearningTask,
    MLDriftSnapshot,
    UserAppProfile,
    EnhancedAudioTranscript,
):
    try:
        admin.site.register(_model)
    except Exception:
        pass
