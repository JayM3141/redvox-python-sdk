# RedVox Django Web Application — Development & Implementation Plan

**Project**: RedVox Python SDK & Next-Gen Django Web Application  
**Repository (Open Access)**: [https://github.com/JayM3141/redvox-python-sdk](https://github.com/JayM3141/redvox-python-sdk)  
**License**: Apache License 2.0 (Open Access)  
**Last Updated**: December 2026  
**Status**: Phases 1–8 Complete & Verified (40 Automated Django Tests Passing)

---

## 1. Executive Summary & Vision

This document serves as the master development and implementation plan for the **RedVox Django Web Application** built on top of the RedVox Python SDK (`redvox` API 900 `.rdvxz` and API 1000/M `.rdvxm`).

The platform transforms raw smartphone and station infrasound/acoustic sensor captures into an interactive, browser-accessible scientific workstation capable of:
1. **Single-Packet & Bulk Inspection, Conversion, Validation, and DataWindow Creation**.
2. **Interactive GIS Mapping, KML/GMZ Spatial Filtering, 3D Sensor Visualization, and Synchronized Scientific Video Generation**.
3. **Machine Learning Classification (YAMNet, Late-Fusion CNN, Activity Graph CNN, AdaBoost, 93-Class Multi-Sensor Event Detection)** and **Scientific Container Exports (HDF5, NetCDF, PDF, CSV, Excel, Parquet, Cloud S3/GCS)**.
4. **RedVox Server Cloud Synchronization & Continuous Chronological Audio Playback** across **all selectable years (2015 through 2026+ and future years)** with **Bulk ZIP/WAV Extraction & Download**.
5. **Dual & Multi-Device RedVox Sensor Array Integration** — allowing a user running multiple RedVox stations/mobile phones concurrently (e.g., 2 phones or 4 room corners / multiple heights) to inspect timestamp-aligned data side-by-side, play all device audio streams simultaneously with per-channel muting/solo/gain/spatial pan, and export **strictly overlapping timestamps across devices as a single merged holistic audio file**.

---

## 2. System Architecture

```mermaid
flowchart TD
    User["Web Browser (Django UI + Vue 3 / Web Audio Multi-Stream Mixer)"]
    Nginx["Nginx 1.25 Reverse Proxy (HTTP 206 Range Streaming, Buffering Off)"]
    Django["Django 6.1 / Gunicorn Backend (redvox_gui)"]
    AudioEng["Audio & Multi-Device DSP Engine (audio_engine.py + multidevice_engine.py)"]
    CloudSync["RedVox Cloud Server Sync (cloud_audio_sync.py -> redvox.io:8080)"]
    Analytics["Analytics, ML, 3D Viz, Video, GIS & Export Modules"]
    PG["PostgreSQL 16 / SQLite + Persistent Packet Index"]
    Redis["Redis 7 + Celery 5 Async Workers"]
    Storage["Media & Audio Cache Storage (samples / uploads / cloud / audio_cache)"]

    User --> Nginx --> Django
    Django --> AudioEng
    Django --> CloudSync
    Django --> Analytics
    Django --> PG
    Django --> Redis
    AudioEng --> Storage
    CloudSync --> Storage
    Redis --> Storage
```

### Core Technology Stack
- **Backend**: Python 3.11–3.13, Django 6.1, Django REST Framework, `drf-yasg` (Swagger/ReDoc), WhiteNoise, Gunicorn.
- **Audio & Scientific DSP**: RedVox Python SDK (`3.8.6`), NumPy, SciPy (polyphase resampling, FFT cross-correlation, spectral analysis), Pandas, PyArrow, LZ4, Protocol Buffers, h5py, netCDF4, ReportLab, Folium, Shapely, FastKML, Matplotlib.
- **Frontend**: Bootstrap 5.3 + Vue 3 (both Django-integrated reactive Next-Gen Console at `/nextgen/` and compiled Vue 3 + Vite 5 SPA at `/nextgen/spa/`), Web Audio API (`AudioContext`, sample-locked `AudioBufferSourceNode`, `GainNode`, `StereoPannerNode`, `AnalyserNode`).
- **Async & Persistence**: PostgreSQL 16 (with automatic SQLite fallback), SQLite WAL persistent packet catalog index, Redis 7 cache & Celery 5 task queue (with synchronous fallback), optional opt-in Sentry APM.
- **Deployment & Continuous Publishing**: Multi-stage unified `Dockerfile` (Node 20 SPA builder + Python 3.11 runtime with FFmpeg, libsndfile, WhiteNoise, unified `/data` volume, dynamic `$PORT`, built-in `HEALTHCHECK`), 5-container `docker-compose.yml` (Nginx, Web, Celery, Redis, PostgreSQL), Windows/Linux launch & deployment scripts, and automated multi-arch (`linux/amd64`, `linux/arm64`) CI/CD publishing to **GHCR** (`ghcr.io/jaym3141/redvox-python-sdk`) and **Docker Hub** via [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml).

---

## 3. Phased Development & Implementation Roadmap

### Phase 1: Core Django Web GUI & SDK Tooling — ✅ Completed
- Dashboard overview, File Inspector (`.rdvxz`, `.rdvxm`, `.json`), API 900 ↔ API 1000/M / JSON File Converter, `.rdvxm` Validator (`validate-m`), Interactive Browser CLI Runner, DataWindow Builder with caching, Signal Analysis (waveform, FFT, spectrogram, multi-sensor plots), Sample File Browser, and RedVox Cloud Connect.

### Phase 2: Mapping, Analytics, Reporting, Auth & OpenAPI — ✅ Completed
- Interactive Leaflet/Folium Map Dashboard (`/map/`).
- Synthesized Report Generator (`/api/generate_report/`) and ReportLab PDF Exporter (`/api/report/export/pdf/`).
- Expiring Dashboard Sharing Links (`DashboardShareToken`, `/api/dashboard/share/`, `/shared/<uuid>/`).
- Session Authentication API (`/api/auth/login/`, `/api/auth/logout/`, `/api/auth/check/`).
- Interactive Swagger UI (`/swagger/`) and ReDoc (`/redoc/`) OpenAPI documentation.
- Advanced Multi-Sensor Analytics (`/api/advanced_analytics/`), 3D Spatial Visualization (`/api/generate_3d/`), and FFmpeg Synchronized Scientific Video Generation (`/api/generate_video/`).

### Phase 3: GIS Spatial Filtering & Scientific Containers — ✅ Completed
- Real KML/GMZ parsing (`fastkml`, `lxml`) and GeoJSON polygon spatial filtering via Shapely (`/api/gis/filter/`).
- Scientific Container Exports: HDF5 (`/api/export/hdf5/`) and NetCDF4 (`/api/export/netcdf/`).
- Expanded integration tests covering GIS filtering, scientific container MIME/content validation, and DataWindow flows.

### Phase 4: Machine Learning, Cloud Export & Caching — ✅ Completed
- Multi-sensor ML Framework (`ml_framework.py`) & 93-class Sensor Event Classification (`ml_integration.py` — accelerometer, gyroscope, magnetometer, light, pressure, location).
- Async Audio ML analysis endpoint (`/api/ml/analyze_audio/`) backed by cache.
- Cloud Storage Offload (`cloud_integration.py` -> AWS S3 & GCP Cloud Storage via `/api/export/cloud/`).
- Redis caching layer with automatic `LocMemCache` fallback when Redis is absent.

### Phase 5: Performance, Database Optimization & Accessibility — ✅ Completed
- PostgreSQL 16 via `DATABASE_URL` with SQLite fallback.
- ARIA roles, semantic landmarks, keyboard navigation, and live regions across templates.
- Load testing harness (`redvox_gui/load_test.py`) and OWASP ZAP security scan profile (`zap.yaml`).

### Phase 6: Full Audit, SEO, Stability & Error Tracking — ✅ Completed
- OpenGraph & SEO meta tags in `base.html`, comprehensive smoke tests across all UI and API routes, and opt-in Sentry SDK integration (`SENTRY_DSN` + `ENABLE_SENTRY=true`).

### Phase 7: Next-Gen Continuous Chronological Audio Engine, RedVox Server Sync, Bulk Extraction & All-Years (2015–2026+) — ✅ Completed
- **Persistent SQLite Metadata Index (`audio_engine.py`)**: Fast incremental cataloguing of API 900 (`.rdvxz`) and API 1000/M (`.rdvxm`) files across `samples/`, `uploads/`, `data_windows/`, `cloud/`, and optional `REDVOX_EXTRA_DATA_DIRS`.
- **Dynamic All-Years Selector (`2015 – 2026 – 2027+`)**: `selectable_years()` dynamically covers the complete RedVox history through `current_year + 1` (guaranteed `>= 2027` in 2026) plus any later or earlier data year, with zero hardcoded year ceilings.
- **RedVox Server Cloud Audio Sync (`cloud_audio_sync.py`)**:
  - Proper `cloud_client(...)` context management with Email/Password or Auth Token authentication shared across `/cloud/` and `/nextgen/`.
  - Remote session discovery across all years (2015–2026+) and automatic detection of multi-device remote overlaps (`/api/audio/cloud/catalog/`).
  - Chunked `request_data_range` queries with deduplicated multi-threaded signed URL downloads directly into `MEDIA_ROOT/cloud/` (`/api/audio/cloud/sync/`), immediately playable and exportable.
- **Continuous Chronological Multi-File Playback**:
  - Track-by-track chronological auto-advance playlist with all 9+ controls (Play/Pause, Rewind -10s, Skip +10s, Prev/Next File, Continuous Play, Repeat Off/One/All, Speed 0.5x–2.0x, Interactive Scrubber, Volume/Mute, Keyboard Shortcuts).
  - Seamless stitched chronological continuous stream endpoint (`/api/audio/continuous/`) with HTTP 206 Partial Content byte-range support and configurable gap handling (`skip` crossfaded join or `pad` real-time silence).
- **Bulk Extraction & Download**:
  - Server-side Celery/local WAV pre-caching (`/api/audio/bulk_extract/`).
  - Downloadable Bulk Extraction (`/api/audio/bulk_download/`): `zip_wav` (chronologically named 16-bit WAVs + `manifest.json` & `manifest.csv`), `zip_raw`, `zip_both`, optional per-station stitched WAVs, or `concat_wav` single chronological WAV.
  - Direct multi-file `.rdvxm`/`.rdvxz` upload endpoint (`/api/audio/upload/`) and single-track WAV download (`/api/audio/download/<file_id>/`).

### Phase 8: Dual & Multi-Device Sensor Array Integration, Simultaneous Multi-Stream Playback & Holistic Overlapping Merged Audio Export — ✅ Completed
- **Multi-Device Overlap Discovery (`multidevice_engine.py` -> `/api/audio/multidevice/overlaps/`)**:
  - Sweep-line interval intersection across 2 to N RedVox stations/devices (e.g., 2 mobile phones or 4 room-corner sensors operated by the same user) discovering all exact overlapping timestamp windows.
- **Side-by-Side Aligned Data & Telemetry (`/api/audio/multidevice/aligned/`)**:
  - Aligns all selected devices onto a single shared UTC master clock.
  - Produces side-by-side aligned waveform envelopes, exact coverage spans, strict common overlap boundaries, acoustic metrics (RMS dB, Peak, Dominant Hz), auxiliary sensor telemetry (barometer, accelerometer, gyroscope, magnetometer, light, GPS), and FFT cross-correlation acoustic arrival lag (in milliseconds) vs. reference station.
- **Simultaneous Multi-Stream Web Audio Mixer (`/api/audio/multidevice/channel_stream/`)**:
  - Renders sample-accurate UTC-aligned per-station WAV streams with HTTP 206 byte-range support and disk caching.
  - Browser Web Audio API engine launches sample-locked simultaneous `AudioBufferSourceNode`s with live per-channel VU meters, **per-channel Mute (`M`)**, **Solo (`S`)**, **Gain (`0%–200%`)**, **Spatial Stereo Pan (`L – C – R`)**, editable room/environment position labels, shared UTC playhead scrubbing, rewind/skip, loop, and playback speed (`0.5x–2.0x`).
- **Holistic Overlapping Merged Audio Export (`/api/audio/multidevice/export_merged/`)**:
  - Strictly trims to **only overlapping timestamps** common to all active (unmuted) devices (`overlap_only=true`, returning a clear diagnostic `400` if selected devices do not overlap).
  - Supports three holistic output formats:
    1. `mono_mix` — Coherent single-channel holistic blend capturing the complete combined room/environment acoustic profile.
    2. `stereo_mix` — 2-channel constant-power spatial stereo mix honoring per-device L/R pans.
    3. `multichannel` — Synchronized N-channel discrete WAV (e.g., 4-channel quadraphonic WAV for 4 room corners).
  - Includes level balancing (`peak`, `rms_match` for near/far room microphones, `none`), optional **cross-correlation delay-and-sum beamforming alignment** (`align_delay=true`), per-channel mute exclusion, and optional ZIP bundle with `holistic_sound_profile.json`.
- **On-Demand 4-Corner 2026 Room Array Demo (`/api/audio/multidevice/demo_array/`)**:
  - Generates 4 realistic overlapping 2026 `.rdvxm` station files (NW Floor, NE Desk, SW Ceiling, SE Wall) with acoustic propagation delays and auxiliary telemetry so anyone can immediately explore simultaneous 4-stream playback, muting, and merged export.

---

## 4. Complete REST API & Web Route Architecture

### Web UI Pages
| Route | View | Description |
|---|---|---|
| `/` | `dashboard` | Main Django SDK Dashboard & Next-Gen Quick Launch |
| `/nextgen/` | `nextgen_player_view` | Next-Gen Continuous Audio & Multi-Device Array Sync Studio |
| `/nextgen/spa/` | `nextgen_spa_view` | Standalone compiled Vue 3 + Vite 5 SPA |
| `/passive-ingest/` | `passive_ingest_view` | **Passive Backend Auto-Ingest, Holistic Sensor DB, Transcription, Diarization & Sound Labeling Console** |
| `/selective-studio/` | `selective_studio_view` | **Selective File Discovery & Date-Range Extraction, Merged Audio/Sensors/Transcript, RedPandas Master Table, YAMNet-521 Waveform & Holistic PDF Studio** |
| `/map/` | `map_dashboard` | **Interactive Vector-Tile GIS Map (MapLibre GL), 3D Spatial Visualization (Plotly WebGL), KML/KMZ/GMZ Import & Export, Polygon/Star Selection & Correlation Heatmaps** |
| `/aggregate-player/` | `nextgen_player_view` | Alias to Next-Gen Audio & Multi-Device Suite |
| `/map/` | `map_dashboard` | Interactive GIS & Station Map |
| `/inspect/` | `inspect` | RedVox Packet File Inspector |
| `/data_window/` | `data_window` | DataWindow Builder & Cache Manager |
| `/analysis/` | `analysis` | Multi-Sensor Signal Analysis (FFT, Spectrogram, Plots) |
| `/converter/` | `converter` | API 900 ↔ API 1000/M ↔ JSON Converter |
| `/validator/` | `validator` | API 1000/M Packet Validator |
| `/cloud/` | `cloud` | RedVox Cloud Connect, Station Stats & Server Audio Sync |
| `/cli/` | `cli_runner` | Browser RedVox CLI Runner |
| `/samples/` | `samples` | Sample RedVox Files Library |
| `/swagger/` & `/redoc/` | `schema_view` | OpenAPI / Swagger & ReDoc Interactive API Documentation |

### Next-Gen Audio, Cloud Sync, Bulk Export & Multi-Device APIs
| Endpoint | Method | Description |
|---|---|---|
| `/api/audio/catalog/` | GET | Indexed catalog, `selectable_years` (2015–2026+), station summaries, filters |
| `/api/audio/stream/<file_id>/` | GET | Single-file WAV stream with HTTP 206 byte-range seeking |
| `/api/audio/download/<file_id>/` | GET | Single-file 16-bit PCM WAV attachment download |
| `/api/audio/continuous/` | GET | Stitched multi-file continuous chronological WAV stream/download (HTTP 206) |
| `/api/audio/metadata/<file_id>/` | GET | Track metadata + 240-point waveform envelope |
| `/api/audio/upload/` | POST | Multi-file `.rdvxm`/`.rdvxz` upload & live re-index |
| `/api/audio/cloud/catalog/` | POST | RedVox Cloud Server auth & remote session/overlap discovery (2015–2026+) |
| `/api/audio/cloud/sync/` | POST | Chunked multi-station packet download from RedVox Server into catalog |
| `/api/audio/bulk_extract/` | POST | Async Celery / local WAV pre-caching |
| `/api/audio/bulk_download/` | GET/POST | Bulk ZIP (`zip_wav`, `zip_raw`, `zip_both`) or single `concat_wav` download |
| `/api/audio/multidevice/overlaps/` | GET | Sweep-line discovery of simultaneous multi-device overlap windows |
| `/api/audio/multidevice/aligned/` | GET | Side-by-side waveforms, auxiliary telemetry, acoustic stats & lag matrix |
| `/api/audio/multidevice/channel_stream/` | GET | Time-aligned per-station WAV stream (HTTP 206) for simultaneous playback |
| `/api/audio/multidevice/export_merged/` | GET/POST | Strictly overlapping holistic merged WAV (`mono_mix`, `stereo_mix`, `multichannel`) or ZIP bundle |
| `/api/audio/multidevice/demo_array/` | POST | Generates 4-corner 2026 Room Sensor Array demo packets |

### Phase 9: Passive Backend Auto-Ingest, Holistic Sensor DB, Transcription, Diarization & RedVox Sound Labeling APIs — ✅ Complete
Built across `models.py` (`0003_passive_ingest_models`), `holistic_processor.py`, `transcription_engine.py`, `passive_ingest.py`, `passive_worker.py`, `views_passive.py`, `tasks.py`, `management/commands/run_passive_ingest.py`, and `templates/viewer/passive_ingest.html`:
- **Automatic Online-Only Incremental Polling**: Polls configured `MonitoredStation` IDs via RedVox Cloud `request_station_statuses` + `request_session_models` (and watches `MEDIA_ROOT/inbox/`), pulling ONLY unseen packets since each station's `last_synced_epoch_s` watermark and skipping duplicates by `source_data_key`, SHA-256 hash, and `(station_id, packet_start_epoch_us)`.
- **Aligned File Retention & 1-to-1 Correlation**: Retains BOTH the original `.rdvxm`/`.rdvxz` AND converted 16-bit PCM `.wav` alongside `.sensors.json`, `.transcript.json`, and `.transcript.txt` under `MEDIA_ROOT/passive_ingest/<station_id>/<YYYY>/<MM>/<DD>/` sharing the identical canonical stem `{YYYY-MM-DD}_{HHMMSS}_{ms}__st-{station_id}__dev-{device}__ts-{epoch_us}`.
- **Holistic Sensor Processing Suite**: Extracts all 20+ RedVox API 1000/M & API 900 channels into `SensorReadingRecord` rows with per-channel statistics and `SensorEventClassifier` multimodal events.
- **Automatic Transcription, Speaker Diarization & RedVox Sound Labeling**: Pluggable ASR cascade (`faster-whisper` → `openai-whisper` → pure-NumPy/SciPy `acoustic_vad`), acoustic spectral-clustering speaker diarization (`SPEAKER_01`, `SPEAKER_02`, ...), and 4-tier RedVox sound labeling (native API 1000 ML `"inference"` EventStreams via `redvox.api1000.wrapped_redvox_packet.ml.extract_ml_from_packet`, non-ML `EventStream`s, cached `YAMNetClassifier`, windowed Acoustic DSP, and `SensorEventClassifier`). Transcripts include complete file correlation, UTC date/time, GPS location, audio metrics, duration, speakers, and sound labels.
- **Always-On Execution**: Runs automatically via the embedded singleton `PassiveIngestDaemon` in standalone single-container deployments (`REDVOX_PASSIVE_INGEST_ENABLED=1`), via Celery Beat (`celery-beat` + `viewer.tasks.passive_ingest_poll_task`) in multi-container Docker Compose, or via CLI `python manage.py run_passive_ingest [--once]`.

| Endpoint | Method | Description |
|---|---|---|
| `/api/passive/status/` | GET | Live daemon & Celery Beat status, DB totals, filter facets, recent `IngestRun`s |
| `/api/passive/control/` | POST | Control daemon (`start`, `stop`, `set_interval`) or trigger immediate `poll_now` |
| `/api/passive/stations/` | GET/POST | List or register/update monitored RedVox Station IDs & per-station toggles |
| `/api/passive/stations/<station_id>/` | GET/PATCH/DELETE | Inspect, pause/resume, reset watermark, or remove a monitored station |
| `/api/passive/ingest_local/` | POST | Process uploaded `.rdvxm`/`.rdvxz` files OR run 2-speaker 2026 demo (`demo=true`) |
| `/api/passive/packets/` | GET | Query correlated packets by station, year (`2015–2026+`), sound label, speaker, or full-text |
| `/api/passive/packets/<id>/` | GET | Full correlated packet detail (holistic sensors, diarized transcript, sound labels & text preview) |
| `/api/passive/packets/<id>/artifact/<kind>/` | GET | Stream/download aligned `rdvxm`, `wav` (HTTP 206 Range), `sensors_json`, `transcript_json`, `transcript_txt` |
| `/api/passive/runs/` | GET | Paginated audit log of passive ingestion poll runs |

### Phase 10: Selective Extraction Studio, RedPandas Master Table, YAMNet-521 Waveform ML, Holistic PDF & 3D Vector-Tile GIS — ✅ Complete
Built across `yamnet_classes.py`, `redpandas_engine.py`, `selective_engine.py`, `holistic_pdf_report.py`, `gis_spatial_engine.py`, `views_selective.py`, `templates/viewer/selective_studio.html`, and upgraded `templates/viewer/map.html`:
- **Selective Discovery & Range Extraction**: Browse available remote RedVox Cloud API files BEFORE downloading (`POST /api/selective/discover/` `mode=remote`) and pull ONLY chosen files (`POST /api/selective/pull_remote/`), or browse local/synced archives across presets (`12h`, `1d`, `3d`, `7d`, `1m`, `all`, `custom`).
- **Individual + Single Merged Audio, Merged Sensor Data & Unified Merged Transcript**: Produces both all individual `.rdvxm`/`.wav`/`.sensors.json` files AND a single merged continuous `.wav`, unified merged multi-sensor dataset, and single diarized merged transcript tagged with exact source `.rdvxm` file boundary offsets (`/api/selective/merged_transcript/`, `/api/selective/bundle/`).
- **RedPandas Master Table & Multi-Format Exports**: Live platform Master Table + Merged Sensors exportable in **CSV**, multi-sheet **Excel (`.xlsx`)**, native **Parquet (`.parquet`)**, and **JSON** (`/api/redpandas/master/`, `/api/redpandas/export/`).
- **Full 521-Class YAMNet AudioSet Waveform ML**: Complete 521-class AudioSet ontology overlaid directly onto interactive audio waveforms (`/api/ml/waveform_yamnet/`).
- **Professionally Formatted Holistic PDF Reports**: Branded 4-page PDF reports for `overall`, `range`, or individual `file` scope (`/api/report/holistic_pdf/`).
- **3D Spatial Intelligence, Vector-Tile Map, KML/KMZ/GMZ, Polygon & Star Selection & Correlation Heatmaps**: MapLibre GL vector tiles, Plotly 3D WebGL `(Lon, Lat, Alt)` + high-DPI PNG, event filters (YAMNet-521, sensor events, date ranges), freeform Polygon & N-point Star Shapely selection, full KML/KMZ/GMZ import & export, and Pearson/Spearman sensor & cross-station correlation heatmaps (`/map/`, `/api/gis/*`, `/api/analytics/correlation_heatmap/`).

| Endpoint | Method | Description |
|---|---|---|
| `/api/selective/discover/` | GET/POST | Browse available remote RedVox Cloud files (no download) or local files by preset (`12h`/`1d`/`3d`/`7d`/`1m`/`all`/`custom`) |
| `/api/selective/pull_remote/` | POST | Selectively download ONLY chosen remote RedVox Cloud `.rdvxm`/`.rdvxz` signed URLs |
| `/api/selective/merged_transcript/` | GET/POST | Single merged continuous `.wav` + unified diarized transcript with source `.rdvxm` boundaries |
| `/api/selective/bundle/` | GET/POST | Zip64 holistic bundle (individual `.rdvxm`/`.wav`/sensors + merged audio/sensors/transcript + RedPandas exports + heatmap + PDF) |
| `/api/redpandas/master/` | GET/POST | Interactive RedPandas Master Table & merged sensor time-series JSON |
| `/api/redpandas/export/` | GET/POST | Export Master Table or Merged Sensors as `csv`, multi-sheet `xlsx`, `parquet`, or `json` |
| `/api/ml/waveform_yamnet/` | GET/POST | Audio waveform peaks + full 521-class YAMNet classification bands (single file or merged range) |
| `/api/report/holistic_pdf/` | GET/POST | Professionally formatted 4-page holistic PDF report (`scope=overall` / `range` / `file`) |
| `/api/analytics/correlation_heatmap/` | GET/POST | Pearson/Spearman multi-sensor & cross-station correlation matrix JSON + high-DPI PNG heatmap |
| `/api/gis/spatial_data/` | GET/POST | Filtered GeoJSON + 3D spatial point cloud + optional 3D PNG (date, YAMNet-521, sensor event, polygon/star filters) |
| `/api/gis/star_polygon/` | POST | Generate N-point geodesic Star polygon & spatially filter matching RedVox packets |
| `/api/gis/kml_import/` | POST | Import `.kml`, `.kmz`, or `.gmz` overlays & spatially filter stations inside imported polygons |
| `/api/gis/kml_export/` | GET/POST | Export filtered RedVox stations, GPS trajectories & regions as `.kml`, `.kmz`, or `.gmz` |

### Phase 11 — Production ONNX INT8 ML Platform, Voice Intelligence, Open-Ended Fine-Tuning, Custom Audio Plugins & Quantum Qiskit Lab (`viewer/ml_framework.py`, `advanced_ml_models.py`, `scientific_dsp_engine.py`, `voice_intelligence.py`, `corpus_alignment.py`, `finetune_engine.py`, `plugin_engine.py`, `quantum_ml_engine.py`, `views_ml_studio.py`, `ml_studio.html`)
- **Phase A (ONNX Runtime INT8 Serving, LRU Pool & 5-Dimension Intelligent Router)**: Unified ~65 MB `onnxruntime` CPU serving runtime inside the standalone Docker container (with optional `INSTALL_GPU_TRAINING=1` / `celery-gpu-ml` profile for PyTorch/TensorFlow/Keras 3 training), retained YAMNet `(T, 1024)` embeddings + `(F, 64)` log-mel spectrograms, RAM-budgeted thread-safe LRU `ModelRegistry`, 5-dimension bandwidth/modality/confidence/hardware/shadow `ModelRouter`, and real binary `RedvoxPacketM` `EventStream.byte_payload` FP16 embedding persistence.
- **Phase B (Real Late-Fusion CNN, Activity Graph CNN, Infrasound CWT CNN & AdaBoost/LightGBM)**: Replaces all legacy placeholders with genuine INT8-quantized ONNX graphs (`late_fusion_cnn_v2_onnx_int8` with modality-dropout & sensor attributions, `activity_graph_cnn_v2_onnx_int8` with GCC-PHAT & MSC 2-hop edge-conditioned GAT, `infrasound_cwt_onnx_int8` powered by `quantum_inferno` Morse CWT + Stockwell S-transform + `obspy` STA/LTA, `adaboost_env_v2_onnx` via `skl2onnx`, and `gbdt_env_tier2` LightGBM/HistGBDT).
- **Phase C (Voice Forensics, Unmasking, Non-Accent Biometrics & Corpus Alignment)**: 192-d speaker recognition (ECAPA-TDNN/CAM++ ONNX adapter + multi-scale spectral pooling), voice unmasking (AASIST ONNX adapter + bispectrum nonlinear coupling + pitch-vs-VTL disguise anomaly + MVDR multi-mic beamforming), accent-invariant acoustic profiling (glottal jitter/shimmer/CPPS/H1–H2, 3–12 kHz sibilance moments M1–M4, LPC formants F1–F5 & VTL, VOT/nPVI), Soft-DTW side-by-side sample alignment with calibrated LLR, `VoiceProfile` & `CorpusDocument` DB models, forced word/sibilant alignment, and CLAP-style natural-language audio search.
- **Phase D (Open-Ended Fine-Tuning Studio, Custom Audio Plugins & MLOps Drift)**: Fully personalized fine-tuning wizard with starting templates + arbitrary custom classes, composable feature blocks, custom plugin features, gold-standard training backends (ONNX Neural Adapter, Keras 3, Logistic Probe, AdaBoost, LightGBM, IsolationForest, Quantum Kernel), strict chronological/station-grouped zero-leakage CV (Macro-F1, PR-AUC, ECE, 95% Bootstrap CI), one-click INT8 ONNX export & live router promotion, sandboxed Audio/Feature Plugin DAG (including Spotify `pedalboard` VST3 adapter), Active Learning queue, and RBF-MMD / PSI drift monitoring.
- **Quantum Computing Lab (`quantum_ml_engine.py`)**: Real **Qiskit** `ZZFeatureMap` Fidelity Quantum Kernel SVM vs. Classical RBF-SVM benchmark and **QAOA / QUBO** combinatorial RedVox sensor-array 3D TDOA placement optimizer.

| Endpoint | Method | Description |
|---|---|---|
| `/ml-studio/` | GET | Interactive 6-tab Vue 3 ML, Voice Intelligence, Fine-Tuning, Plugins & Quantum Studio |
| `/api/ml-studio/status/` | GET | ONNX Runtime providers, LRU pool telemetry, registered models, drift & Qiskit status |
| `/api/ml-studio/route/` | POST | Execute 5-dimension Intelligent Model Router (Auto / Late-Fusion / Activity Graph / Infrasound / AdaBoost) + binary protobuf roundtrip |
| `/api/ml-studio/dsp_analyze/` | POST | Full `quantum_inferno` CWT, Stockwell, Bispectrum, Cyclostationary SCF, ObsPy STA/LTA & YAMNet-1024 diagnostics |
| `/api/ml-studio/voice/profile/` | POST | Non-accent voice forensics (glottal/sibilance/F3–F5/VOT), unmasking analysis & speaker enrollment |
| `/api/ml-studio/voice/compare/` | POST | Side-by-side Soft-DTW voice sample alignment & calibrated LLR scoring against enrolled profiles |
| `/api/ml-studio/corpus/`, `/search/`, `/align/` | GET/POST | Domain text corpus ingestion, ASR hotword extraction, CLAP-style audio-text search & forced sibilant/word alignment |
| `/api/ml-studio/finetune/catalog/`, `/train/` | GET/POST | Open-ended granular fine-tuning presets, feature composer, zero-leakage CV & INT8 ONNX router deployment |
| `/api/ml-studio/plugins/` | GET/POST | Custom Audio/Feature Plugin catalog (JSON Schema) & deterministic DAG pipeline execution |
| `/api/ml-studio/active_learning/`, `/drift/` | GET/POST | Active Learning human review queue & RBF-MMD / PSI MLOps drift monitor |
| `/api/ml-studio/quantum/kernel_benchmark/`, `/array_optimize/` | POST | Qiskit `ZZFeatureMap` Quantum Kernel SVM benchmark & QAOA multi-station placement optimizer |

---

## 5. Verification, Testing & Open-Access Governance

### Automated Test Matrix
Run the full suite via:
```bash
python redvox_gui/manage.py test viewer --verbosity=2
```
Covers (**60+ automated tests**):
- Core Django views, DataWindow caching, CLI converter/validator integration (`viewer.tests`).
- GIS polygon filters, HDF5/NetCDF containers, ML async endpoint, Cloud S3/GCS uploader, Dashboard sharing tokens (`viewer.tests`).
- Catalog SQLite indexing, `2015–2026+` year selection, single & continuous HTTP 206 streaming, bulk ZIP/WAV download, multi-file upload, mocked RedVox Cloud Server session query & download sync, dual-phone & 4-corner room overlap detection, cross-correlation delay estimation, side-by-side telemetry, per-channel muting, and strictly overlapping mono/stereo/4-channel merged holistic export (`viewer.tests_audio`).
- Passive always-on backend service (`viewer.tests_passive`), real-HTTP Cloud E2E full-day 600-packet merge (`viewer.tests_cloud_e2e`), Selective Studio / RedPandas / YAMNet-521 / Holistic PDF / 3D GIS (`viewer.tests_selective`), and the full Phases A–D ML, Voice Forensics, Fine-Tuning, Plugins, Drift & Qiskit Quantum test suite (`viewer.tests_ml_platform`).

### Open-Access & Security Standards
- Published publicly under the **Apache License 2.0** at `https://github.com/JayM3141/redvox-python-sdk`.
- Secrets and runtime artifacts (`.env`, `db.sqlite3`, `redvox_gui/media/`, `node_modules/`, `staticfiles/`) are strictly excluded via `.gitignore`.
- Sentry telemetry is strictly opt-in via environment variables (`SENTRY_DSN` + `ENABLE_SENTRY=true`).

---

## 6. Future Enhancement Backlog (Phase 10+)
- [ ] WebSocket live streaming ingestion for real-time RedVox station feeds.
- [ ] 3D room acoustic localization / TDOA heatmap estimation using 4+ calibrated corner microphones.
- [ ] Pre-trained YAMNet / ONNX Runtime model weights auto-download & GPU acceleration toggle.
- [ ] Kubernetes Helm chart package complementing the production Docker Compose stack.
- [ ] Interactive Jupyter Notebook tutorials for multi-device RedVox acoustic profiling.
