# RedVox Web Application & SDK — Capabilities Report

**Last Updated**: December 2026  
**Project**: RedVox Python SDK (`3.8.6`) with Next-Gen Django Web Application (`Django 6.1`)  
**Repository (Open Access)**: [https://github.com/JayM3141/redvox-python-sdk](https://github.com/JayM3141/redvox-python-sdk)  
**Master Implementation Plan**: [DEVELOPMENT_AND_IMPLEMENTATION_PLAN.md](DEVELOPMENT_AND_IMPLEMENTATION_PLAN.md)

---

## Table of Contents

1. [Overview](#overview)
2. [Django Web Application Pages](#django-web-application-pages)
3. [Implemented Capabilities (Phases 1–8)](#implemented-capabilities-phases-18)
4. [Complete REST API Endpoints](#complete-rest-api-endpoints)
5. [Project File Structure](#project-file-structure)
6. [Summary Metrics](#summary-metrics)
7. [Future Roadmap (Phase 9+)](#future-roadmap-phase-9)

---

## Overview

The RedVox Web Application is a full-stack scientific platform built on **Django 6.1**, **Django REST Framework**, **Vue 3 + Vite 5**, **Web Audio API**, **PostgreSQL 16 / SQLite**, **Redis 7 + Celery 5**, and **Nginx 1.25** for reading, streaming, synchronizing, visualizing, classifying, and exporting RedVox API 900 (`.rdvxz`) and API 1000/M (`.rdvxm`) acoustic/infrasound and multi-sensor datasets.

---

## Django Web Application Pages

| # | Page / Route | View Function | Template / Asset | Purpose |
|---|---|---|---|---|
| 1 | `/` | `views.dashboard` | `viewer/dashboard.html` | Main SDK Dashboard & Next-Gen Audio/Array Quick Launch |
| 2 | `/nextgen/` | `views_audio.nextgen_player_view` | `viewer/nextgen_player.html` | **Next-Gen Continuous Audio Playback, Cloud Sync, Bulk Download & Multi-Device Array Sync Studio** |
| 3 | `/nextgen/spa/` | `views_audio.nextgen_spa_view` | `viewer/static/nextgen/index.html` | Standalone compiled **Vue 3 + Vite 5 SPA** |
| 4 | `/passive-ingest/` | `views_passive.passive_ingest_view` | `viewer/passive_ingest.html` | **Passive Backend Auto-Ingest, Holistic Sensor DB, Transcription, Speaker Diarization & RedVox Sound Labeling Console** |
| 5 | `/aggregate-player/` | `views_audio.nextgen_player_view` | `viewer/nextgen_player.html` | Alias to Next-Gen Continuous & Multi-Device Audio Suite |
| 5 | `/map/` | `views.map_dashboard` | `viewer/map.html` | Interactive Folium/Leaflet GIS Map & Spatial Filters |
| 6 | `/inspect/` | `views.inspect` | `viewer/inspect.html` | Upload & inspect `.rdvxz`, `.rdvxm`, `.json` packet metadata & sensors |
| 7 | `/data_window/` | `views.data_window` | `viewer/data_window.html` | Build, cache, and inspect time-bounded multi-station `DataWindow` objects |
| 8 | `/analysis/` | `views.analysis` | `viewer/analysis.html` | Waveform, FFT, Spectrogram, XYZ 3D plots & multi-sensor dashboards |
| 9 | `/converter/` | `views.converter` | `viewer/converter.html` | Convert between API 900 (`.rdvxz`), API 1000/M (`.rdvxm`), and JSON |
| 10 | `/validator/` | `views.validator` | `viewer/validator.html` | Spec-compliance validation for `.rdvxm` packets via `redvox-cli validate-m` |
| 11 | `/cloud/` | `views.cloud` | `viewer/cloud.html` | RedVox Cloud Connect, Token Validation, Station Stats & **Server Audio Sync (2015–2026+)** |
| 12 | `/cli/` | `views.cli_runner` | `viewer/cli_runner.html` | Interactive browser-based `redvox-cli` runner |
| 13 | `/samples/` | `views.samples` | `viewer/samples.html` | Sample RedVox packet library & downloads |
| 14 | `/swagger/`, `/redoc/` | `drf_yasg` `schema_view` | OpenAPI UI | Interactive REST API Documentation |
| 15 | `/shared/<uuid>/` | `views.view_shared_dashboard` | Share view | Expiring read-only shared dashboard snapshots |

---

## Implemented Capabilities (Phases 1–9)

### Passive Always-On Backend Service: Holistic Sensors, Transcription, Diarization & RedVox Sound Labeling (Phase 9) — ✅ Complete
- ✅ **6 Relational DB Models (`viewer/models.py`, migration `0003_passive_ingest_models`)**: `MonitoredStation`, `IngestRun`, `ProcessedPacket`, `SensorReadingRecord`, `AudioTranscript`, and `SoundEventAnnotation`.
- ✅ **Automatic Online-Only Incremental Polling (`passive_ingest.py`, `passive_worker.py`, `tasks.py`, `run_passive_ingest`)**: Checks station online state via `request_station_statuses` + `request_session_models`, watches `MEDIA_ROOT/inbox/`, advances `last_synced_epoch_s` watermark, and strictly deduplicates by `source_data_key`, SHA-256, and `(station_id, packet_start_epoch_us)`.
- ✅ **Aligned File Retention & 1-to-1 Correlation (`holistic_processor.py`)**: Retains BOTH `.rdvxm`/`.rdvxz` and converted 16-bit PCM `.wav` alongside `.sensors.json`, `.transcript.json`, and `.transcript.txt` using identical canonical filenames (`canonical_stem`) directly correlated to DB records.
- ✅ **Holistic Multi-Sensor Suite & RedVox Sound Labeling**: Extracts all 20+ API 1000/M & API 900 channels + `SensorEventClassifier` events, plus 4-tier RedVox sound event annotations (native API 1000 ML `"inference"` EventStreams via `redvox.api1000.wrapped_redvox_packet.ml.extract_ml_from_packet`, non-ML `EventStream`s, cached `YAMNetClassifier`, Acoustic DSP, and `SensorEventClassifier`).
- ✅ **Automatic Transcription & Speaker Diarization (`transcription_engine.py`)**: Pluggable ASR (`faster-whisper` → `openai-whisper` → pure-NumPy/SciPy `acoustic_vad`), acoustic spectral-clustering speaker diarization (`SPEAKER_01`, `SPEAKER_02`, ...), and full metadata headers (file names, UTC date/time, GPS location, audio metrics, duration, speakers, sound labels).
- ✅ **Operational Console (`/passive-ingest/`) & 9 REST APIs (`/api/passive/*`)**: Live daemon control, monitored station CRUD, correlated packet/transcript/sound-label search, HTTP 206 WAV range playback, aligned artifact downloads, and audit logs.

### Next-Gen Continuous Chronological Audio & RedVox Server Sync (Phase 7) — ✅ Complete
- ✅ **Persistent SQLite WAL Metadata Index (`audio_engine.py`)**: Fast incremental indexing of `.rdvxm` and `.rdvxz` audio packets across `samples/`, `uploads/`, `data_windows/`, `cloud/`, and custom `REDVOX_EXTRA_DATA_DIRS`.
- ✅ **Dynamic All-Years Selection (`2015 – 2026 – 2027+`)**: Automatic dynamic calendar horizon extending past the current year with no upper year cap.
- ✅ **RedVox Cloud Server Audio Sync (`cloud_audio_sync.py`)**: Email/password or Bearer Auth Token authentication (shared via Django session), remote session & multi-device overlap discovery, chunked `request_data_range` queries, deduplicated multi-threaded signed URL downloads directly into `MEDIA_ROOT/cloud/`.
- ✅ **Multi-File Continuous Chronological Playback**: Sequential auto-advance playlist AND stitched continuous chronological WAV streaming (`/api/audio/continuous/`) with HTTP 206 byte-range seeking and configurable `skip` (5ms crossfade) or `pad` (real-time silence) gap modes.
- ✅ **Full Playback Controls**: Play/Pause, Rewind (-10s), Skip (+10s), Prev/Next File, Continuous Play toggle, Repeat (`Off`/`One`/`All`), Variable Speed (`0.5x–2.0x`), Interactive Waveform Scrubber, Volume/Mute, Keyboard Shortcuts, and real-time Spectrum/Oscilloscope Visualizer.
- ✅ **Bulk Extraction & Download (`/api/audio/bulk_download/`)**: Downloadable `.zip` archives (`zip_wav`, `zip_raw`, `zip_both`, optional per-station stitched WAVs) with `manifest.json` & `manifest.csv`, OR single continuous chronological WAV (`concat_wav`), plus Celery/local server pre-caching (`/api/audio/bulk_extract/`) and multi-file browser upload (`/api/audio/upload/`).

### Dual & Multi-Device RedVox Sensor Array Integration (Phase 8) — ✅ Complete
- ✅ **Multi-Device Overlap Discovery (`multidevice_engine.py`)**: Sweep-line interval intersection across 2 to N devices/stations (e.g., 2 phones or 4 room corners) discovering all simultaneous overlapping timestamp windows.
- ✅ **Side-by-Side Timestamp-Aligned View**: Shared UTC master timeline displaying aligned waveform strips, exact coverage spans, strict common overlap boundaries, acoustic stats (RMS dB, peak, dominant frequency), auxiliary sensor telemetry (barometer, accelerometer, gyroscope, magnetometer, light, GPS), and FFT cross-correlation acoustic arrival lag (ms).
- ✅ **Simultaneous Multi-Stream Web Audio Mixer**: Sample-locked simultaneous playback across N independent device streams (`/api/audio/multidevice/channel_stream/` with HTTP 206) with **per-channel Mute (`M`)**, **Solo (`S`)**, **Gain (`0–200%`)**, **Spatial Stereo Pan (`L–C–R`)**, live per-channel VU meters, editable environment position labels, shared UTC playhead scrubbing, loop, and playback speed.
- ✅ **Holistic Overlapping Merged Audio Export (`/api/audio/multidevice/export_merged/`)**:
  - Strictly enforces overlapping timestamps across all active (unmuted) devices (`overlap_only=true`).
  - Supports **Holistic Mono Mix** (1-ch), **Spatial Stereo Mix** (2-ch honoring pans), and **Synchronized Multi-Channel WAV** (N discrete channels, e.g., 4-ch quadraphonic for 4 room corners).
  - Supports **Peak Normalization**, **RMS-Matched Array Balancing**, **Cross-Correlation Delay-and-Sum Alignment**, per-channel mute exclusion, and optional ZIP bundle with `holistic_sound_profile.json`.
- ✅ **On-Demand 4-Corner 2026 Room Array Demo (`/api/audio/multidevice/demo_array/`)**: One-click generation of 4 realistic overlapping 2026 `.rdvxm` stations with audio, barometer, accelerometer, and GPS telemetry.

### Core SDK, Multi-Sensor Analysis, GIS, ML & Enterprise Features (Phases 1–6) — ✅ Complete
- ✅ **File Formats & Sensors**: API 900 (`.rdvxz`), API 1000/M (`.rdvxm`), LZ4, Protobuf, JSON; 20+ sensors (audio, barometer, accelerometer, gyroscope, magnetometer, light, location, gravity, linear accel, orientation, proximity, temperature, humidity, rotation vector, velocity).
- ✅ **Interactive GIS & Spatial Filters**: Leaflet/Folium interactive maps, real KML/GMZ parsing (`fastkml`, `lxml`), GeoJSON polygon filtering (`shapely`).
- ✅ **3D Spatial Visualization & Scientific Video**: 5 dark-theme 3D sensor trajectory/fusion plots (`visualization_3d.py`) and FFmpeg synchronized multi-track video (`video_generator.py`).
- ✅ **Machine Learning & Sensor Event Classification**: 93 sensor event classifications across 6 sensor modalities (`SensorEventClassifier`), YAMNet / Late-Fusion CNN / Activity Graph CNN / AdaBoost framework, async `/api/ml/analyze_audio/`.
- ✅ **Scientific & Enterprise Exports**: HDF5 (`/api/export/hdf5/`), NetCDF4 (`/api/export/netcdf/`), ReportLab PDF (`/api/report/export/pdf/`), CSV, Excel, Parquet, JSON, HTML, AWS S3 & GCP Cloud Storage offload (`/api/export/cloud/`).
- ✅ **Production Stack & Reliability**: PostgreSQL 16 + SQLite fallback, Redis 7 + LocMem fallback, Celery 5 workers + Celery Beat scheduler, Nginx 1.25 byte-range streaming proxy, standalone unified container + 6-service Docker Compose deployment, Swagger/ReDoc OpenAPI, Dashboard share links, Session auth, ARIA accessibility, opt-in Sentry monitoring, and **47 automated Django tests**.

---

## Complete REST API Endpoints

| Category | Endpoint | Method | Purpose |
|---|---|---|---|
| **Audio & Playback** | `/api/audio/catalog/` | GET | Indexed catalog, `selectable_years` (2015–2026+), station details, filters |
| **Audio & Playback** | `/api/audio/stream/<file_id>/` | GET | Single-packet WAV stream (HTTP 206 Partial Content) |
| **Audio & Playback** | `/api/audio/download/<file_id>/` | GET | Single-packet 16-bit PCM WAV download |
| **Audio & Playback** | `/api/audio/continuous/` | GET | Continuous chronological stitched WAV stream/download (HTTP 206) |
| **Audio & Playback** | `/api/audio/metadata/<file_id>/` | GET | Packet metadata + waveform envelope peaks |
| **Audio & Playback** | `/api/audio/upload/` | POST | Multi-file `.rdvxm`/`.rdvxz` upload & immediate indexing |
| **Cloud Server Sync** | `/api/audio/cloud/catalog/` | POST | RedVox Cloud Server auth & remote session/overlap discovery |
| **Cloud Server Sync** | `/api/audio/cloud/sync/` | POST | Chunked multi-station download from RedVox Server into catalog |
| **Bulk Extraction** | `/api/audio/bulk_extract/` | POST | Background Celery / local WAV pre-caching |
| **Bulk Extraction** | `/api/audio/bulk_download/` | GET/POST | Bulk ZIP (`zip_wav`/`zip_raw`/`zip_both`) or `concat_wav` download |
| **Multi-Device Array** | `/api/audio/multidevice/overlaps/` | GET | Sweep-line multi-device overlap window discovery |
| **Multi-Device Array** | `/api/audio/multidevice/aligned/` | GET | Side-by-side aligned waveforms, telemetry & cross-correlation lags |
| **Multi-Device Array** | `/api/audio/multidevice/channel_stream/` | GET | Time-aligned per-station WAV stream (HTTP 206) |
| **Multi-Device Array** | `/api/audio/multidevice/export_merged/` | GET/POST | Strictly overlapping holistic merged WAV (`mono_mix`/`stereo_mix`/`multichannel`) or ZIP |
| **Multi-Device Array** | `/api/audio/multidevice/demo_array/` | POST | Generate 4-corner 2026 Room Sensor Array demo packets |
| **Analytics & ML** | `/api/info/` | GET | System status, SDK version & capabilities |
| **Analytics & ML** | `/api/bulk_process/` | POST | Bulk directory telemetry export (CSV/Excel/Parquet/JSON) |
| **Analytics & ML** | `/api/classify_sensors/` | POST | Multi-sensor ML & 93-class event classification |
| **Analytics & ML** | `/api/advanced_ml/` | POST | Late-Fusion CNN / Activity Graph / AdaBoost routing |
| **Analytics & ML** | `/api/ml/analyze_audio/` | GET/POST | Async audio ML job submission & status |
| **Analytics & ML** | `/api/advanced_analytics/` | POST | Cross-sensor correlation, trends & drift analytics |
| **Viz & Video** | `/api/generate_3d/` | POST | 3D spatial sensor trajectory & fusion plots |
| **Viz & Video** | `/api/generate_video/` | POST | Synchronized multi-track FFmpeg scientific video |
| **GIS & Containers** | `/api/gis/filter/` | POST | GeoJSON / KML polygon spatial filtering |
| **GIS & Containers** | `/api/export/hdf5/` | GET | HDF5 scientific container export |
| **GIS & Containers** | `/api/export/netcdf/` | GET | NetCDF4 scientific container export |
| **Reports & Cloud** | `/api/generate_report/` | POST | Synthesized JSON/HTML executive reports |
| **Reports & Cloud** | `/api/report/export/pdf/` | GET/POST | ReportLab PDF report export |
| **Reports & Cloud** | `/api/export/cloud/` | POST | AWS S3 / GCP Cloud Storage export offload |
| **Auth & Sharing** | `/api/dashboard/share/` | POST | Generate expiring dashboard share URL |
| **Auth & Sharing** | `/api/device_info/` | GET | Hardware & device capability diagnostics |
| **Auth & Sharing** | `/api/auth/login/`, `logout/`, `check/` | GET/POST | Session authentication endpoints |

---

## Project File Structure

```text
redvox-python-sdk/
├── redvox/                             # Core RedVox Python SDK (API 900, API 1000/M, Cloud, CLI)
├── redvox_gui/
│   ├── manage.py
│   ├── load_test.py                    # Performance / load test script
│   ├── redvox_gui/                     # Django project config (settings, urls, wsgi, asgi, celery)
│   ├── frontend/                       # Vue 3 + Vite 5 SPA source (App.vue, MultiDeviceStudio.vue, etc.)
│   └── viewer/
│       ├── audio_engine.py             # Unified catalog, SQLite index, selectable years (2015–2026+), WAV DSP
│       ├── multidevice_engine.py       # Overlap discovery, aligned streams, telemetry, delay & holistic merge
│       ├── cloud_audio_sync.py         # RedVox Cloud Server session query & multi-threaded packet sync
│       ├── views_audio.py              # All audio, cloud sync, bulk download & multi-device REST endpoints
│       ├── views.py                    # Core pages, GIS, ML, reports, containers, cloud connect
│       ├── tasks.py                    # Celery background tasks with synchronous fallback
│       ├── urls.py                     # Complete URL routing & OpenAPI schema
│       ├── analytics.py                # Cross-sensor analytics
│       ├── bulk_processing.py          # Tabular bulk export (CSV/Excel/Parquet/JSON)
│       ├── cloud_integration.py        # AWS S3 / GCP Cloud Storage exporter
│       ├── device_manager.py           # Device hardware metadata manager
│       ├── ml_framework.py             # Multi-model ML registry & routing
│       ├── ml_integration.py           # 93-class SensorEventClassifier
│       ├── pdf_export.py               # ReportLab PDF generator
│       ├── report_generator.py         # Synthesized insight reports
│       ├── scientific_containers.py    # HDF5 & NetCDF4 container export
│       ├── video_generator.py          # FFmpeg synchronized multi-track scientific video
│       ├── visualization_3d.py         # 3D spatial sensor plots
│       ├── tests.py & tests_audio.py   # 40 automated unit & integration tests
│       └── templates/viewer/           # All Django HTML templates (incl. nextgen_player.html)
├── docker/                             # Nginx reverse proxy config & container entrypoint
├── Dockerfile & docker-compose.yml     # 5-tier production container stack
├── DEVELOPMENT_AND_IMPLEMENTATION_PLAN.md
├── REDVOX_CAPABILITIES_REPORT.md
├── NEW_FEATURES_SUMMARY.md
├── DOCKER_DEPLOYMENT_GUIDE.md
├── ENVIRONMENT_SETUP.md
├── TROUBLESHOOTING.md
└── README.md
```

---

## Summary Metrics

- **Django Web Pages**: 15 routes (including Next-Gen Suite, Vue 3 SPA, Interactive Map, Swagger/ReDoc)
- **REST API Endpoints**: 32+ documented endpoints
- **Automated Django Tests**: 40 passing (`viewer.tests` + `viewer.tests_audio`)
- **Supported RedVox Formats**: API 900 (`.rdvxz`), API 1000/M (`.rdvxm`), JSON
- **Supported Selectable Years**: All years dynamically (`2015 – 2026 – 2027+` and any future year)
- **Multi-Device Output Formats**: Holistic Mono WAV, Spatial Stereo WAV, N-Channel Synchronized WAV, ZIP + Profile JSON
- **Bulk Export Formats**: ZIP (WAVs / Raw / Both + JSON/CSV Manifest), Continuous Chronological WAV, HDF5, NetCDF4, PDF, CSV, Excel, Parquet

---

## Future Roadmap (Phase 9+)

- Real-time WebSocket live station telemetry & audio streaming.
- 3D TDOA / acoustic source localization heatmaps from calibrated 4+ corner room arrays.
- Pre-trained ONNX / YAMNet weight auto-provisioning with optional GPU acceleration.
- Kubernetes Helm charts for multi-node cloud cluster deployment.
