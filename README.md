# RedVox Python SDK & Next-Gen Django Web Application

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB.svg)](pyproject.toml)
[![Django](https://img.shields.io/badge/Django-6.1-092E20.svg)](redvox_gui/)
[![Vue 3](https://img.shields.io/badge/Frontend-Vue_3_%2B_Vite_5-42B883.svg)](redvox_gui/frontend/)
[![Docker](https://img.shields.io/badge/Docker-5--Tier_Compose-2496ED.svg)](DOCKER_DEPLOYMENT_GUIDE.md)

Open-access scientific platform combining the **RedVox Python SDK** (API 900 `.rdvxz` and API 1000/M `.rdvxm` acoustic/infrasound & multi-sensor formats) with a full-featured **Next-Gen Django Web Application** featuring continuous chronological audio playback, RedVox Cloud Server synchronization, bulk extraction/download, and dual/multi-device sensor array synchronization.

> **Open-Access Repository**: [https://github.com/JayM3141/redvox-python-sdk](https://github.com/JayM3141/redvox-python-sdk)  
> Built on the upstream [RedVoxInc/redvox-python-sdk](https://github.com/RedVoxInc/redvox-python-sdk) under the Apache License 2.0.

---

## Key Capabilities

### 1. Next-Gen Continuous Chronological Audio & RedVox Cloud Sync (`/nextgen/` & `/nextgen/spa/`)
- **RedVox Server Audio Sync**: Authenticate via RedVox email/password or auth token (`/cloud/` or `/nextgen/`), query remote sessions across **all selectable years (2015 through 2026+ and future years)**, and pull packets from one or multiple stations directly into the playable catalog.
- **Continuous Chronological Multi-File Playback**: Play across multiple API 900 & API 1000 packets sequentially (auto-advance playlist) OR as a **stitched continuous chronological WAV stream** (`/api/audio/continuous/`) with HTTP 206 byte-range seeking and configurable gap handling (seamless crossfade or real-time silence padding).
- **All Playback Controls**: Play/Pause, Rewind (-10s), Skip (+10s), Previous/Next File, Continuous Auto-Advance, Repeat (Off/One/All), Variable Speed (`0.5x–2.0x`), Interactive Waveform Scrubber, Volume/Mute, and real-time Spectrum/Oscilloscope Visualizer.
- **Bulk Extraction & Download**: Download selected or filtered files (by year, station, API version, or UTC date range) as a **ZIP archive of chronologically named 16-bit WAVs + JSON/CSV manifests**, **ZIP of Raw + WAVs**, or a **single continuous chronological WAV**.

### 2. Dual & Multi-Device RedVox Sensor Array Sync Studio (`/nextgen/` → Multi-Device Tab)
Designed for profiling the same acoustic environment across multiple concurrent RedVox devices (e.g., **2 mobile phones** or **4 corner / multi-height room sensors** run on separate RedVox stations by the same user):
- **Automatic Timestamp Overlap Discovery**: Sweep-line interval intersection automatically identifies every window where 2+ devices recorded simultaneously.
- **Side-by-Side Timestamp-Aligned View**: Displays all selected devices side-by-side along a shared UTC playhead with aligned waveform strips, strict overlap bands, acoustic metrics (RMS dB, peak, dominant frequency), inter-device acoustic arrival lags (FFT cross-correlation in ms), and auxiliary sensor telemetry (barometer, accelerometer, gyroscope, magnetometer, light, GPS).
- **Simultaneous Multi-Stream Web Audio Mixer**: Sample-locked simultaneous playback of separate aligned device streams with **per-channel Mute (`M`)**, **Solo (`S`)**, **Gain (`0–200%`)**, **Spatial Stereo Pan (`L–C–R`)**, live per-channel VU meters, editable location labels, scrubbing, loop, and speed controls.
- **Holistic Overlapping Merged Audio Export**: Exports **strictly the overlapping timestamps** shared across all active (unmuted) devices as a **single merged audio file**:
  - **Holistic Mono Mix** (1-ch combined room/environment sound profile)
  - **Spatial Stereo Mix** (2-ch constant-power panned mix)
  - **Synchronized Multi-Channel WAV** (N discrete channels — e.g. 4-ch quadraphonic for 4 room corners)
  - Optional RMS-matched mic balancing, cross-correlation delay-and-sum alignment, and ZIP bundle with `holistic_sound_profile.json`.
- **One-Click 4-Corner 2026 Room Array Demo**: Instantly generate and test a realistic 4-device overlapping 2026 room sensor array right in the browser.

### 3. Passive Always-On Backend Service: Holistic Sensors, Aligned Retention, Transcription & Diarization (`/passive-ingest/`)
- **Automatic Online-Only Station Polling**: Passively monitors configured RedVox Station IDs (`MonitoredStation` DB table or `REDVOX_MONITORED_STATIONS` env var) via the RedVox Cloud API (`request_station_statuses` + `request_session_models`) and local `MEDIA_ROOT/inbox/` watch folder — automatically processing **only new/unseen packets** via incremental watermarks + SHA-256 / `(station_id, timestamp)` deduplication.
- **Aligned File Retention & 1-to-1 Correlation**: Pulls `.rdvxm`/`.rdvxz` via API, converts audio to 16-bit PCM `.wav`, and **retains BOTH `.rdvxm` and `.wav`** alongside `.sensors.json`, `.transcript.json`, and `.transcript.txt` with identical canonical filenames (`{YYYY-MM-DD}_{HHMMSS}_{ms}__st-{station_id}__dev-{device}__ts-{epoch_us}.*`) correlated directly to relational DB records.
- **Holistic Sensor Processing Suite**: Extracts all 20+ RedVox sensor channels (audio, pressure, accelerometer, gyroscope, magnetometer, light, location, temperature, humidity, gravity, linear accel, orientation, proximity, rotation vector, velocity) plus `SensorEventClassifier` event annotations into PostgreSQL / SQLite.
- **Automatic Transcription, Speaker Diarization & RedVox Sound Labeling**: Transcribes every packet (pluggable `faster-whisper` → `openai-whisper` → built-in pure-NumPy/SciPy `acoustic_vad`), clusters speakers (`SPEAKER_01`, `SPEAKER_02`, ...), attaches existing RedVox sound event annotations (native API 1000 ML `"inference"` EventStreams, custom `EventStream`s, `YAMNetClassifier`, Acoustic DSP, and `SensorEventClassifier`), and embeds complete file, date, UTC time, GPS location, audio metrics, and duration metadata in every transcript.
- **Flexible Always-On Execution**: Runs automatically inside the standalone single container (`PassiveIngestDaemon`), via Celery Beat (`celery-beat`) in Docker Compose, or via CLI (`python manage.py run_passive_ingest`).

### 4. Selective Extraction Studio, RedPandas Master Table, YAMNet-521 Waveform ML, Holistic PDF & 3D Vector-Tile GIS (`/selective-studio/` & `/map/`)
- **Selective File Discovery & Date-Range Extraction**: Browse all available local or **remote RedVox Cloud API files BEFORE downloading**, select individual files or presets (**12 Hours, 1 Day, 3 Days, 7 Days, 1 Month, All Overall, Custom UTC**), and pull only what you want.
- **Individual + Single Merged Outputs**: Export all individual `.rdvxm`/`.wav`/sensor files PLUS a **single merged continuous `.wav`**, **single merged multi-sensor dataset**, and **single unified diarized merged audio transcript** (with source `.rdvxm` boundary markers) in one Zip64 bundle.
- **RedPandas Master Table & Multi-Format Exports**: Live platform Master Table + Merged Sensors exportable as **CSV**, multi-sheet **Excel (`.xlsx`)**, native **Parquet (`.parquet`)**, and **JSON**.
- **Audio Waveform + Full 521-Class YAMNet ML Overlay**: Complete 521-class AudioSet/YAMNet classification overlaid directly onto audio waveforms.
- **Holistic Professionally Formatted PDF Reports**: 4-page branded PDF breakdown for **Overall Archive**, **Selected Date Range**, or **Individual File** (KPI cards, RedPandas table, YAMNet-521 waveform, multi-sensor traces, correlation heatmap, 3D spatial plot, and transcript).
- **3D Spatial Visualization, Vector-Tile Map & Correlation Heatmaps (`/map/`)**: Interactive **MapLibre GL Vector Tiles**, **Plotly 3D WebGL** spatial plots, **KML/KMZ/GMZ import & export**, YAMNet/sensor event filters, **Freeform Polygon & N-Point Star spatial selection**, and **Pearson/Spearman sensor & cross-sensor correlation heatmaps**.

### 5. Complete RedVox Scientific Web Workbench
- **File Inspector, Converter, Validator & CLI Runner** (`/inspect/`, `/converter/`, `/validator/`, `/cli/`)
- **DataWindow Builder & Signal Analysis** (`/data_window/`, `/analysis/`)
- **Interactive GIS Map & KML/GeoJSON Spatial Filtering** (`/map/`, `/api/gis/filter/`)
- **3D Spatial Sensor Visualization & FFmpeg Scientific Video Generation** (`/api/generate_3d/`, `/api/generate_video/`)
- **Multi-Sensor Event Classification (93 event types) & ML Framework** (`/api/classify_sensors/`, `/api/advanced_ml/`, `/api/ml/analyze_audio/`)
- **Scientific & Enterprise Exports**: HDF5, NetCDF4, PDF Reports, CSV, Excel, Parquet, AWS S3 / GCP Cloud Storage, Expiring Share Links, and Swagger/ReDoc OpenAPI (`/swagger/`, `/redoc/`).

---

## Quick Start

### Option A: Single Unified Docker Container (1-Command Pre-Built Image — Recommended)
```bash
docker run -d \
  --name redvox-nextgen \
  --restart unless-stopped \
  -p 8000:8000 \
  -v redvox_data:/data \
  -e SECRET_KEY="change-me-to-a-secure-random-key" \
  ghcr.io/jaym3141/redvox-python-sdk:latest
```
Open [http://localhost:8000/nextgen/](http://localhost:8000/nextgen/), [http://localhost:8000/selective-studio/](http://localhost:8000/selective-studio/), [http://localhost:8000/passive-ingest/](http://localhost:8000/passive-ingest/), or [http://localhost:8000/map/](http://localhost:8000/map/). Multi-architecture images (`linux/amd64` & `linux/arm64`) are automatically built, verified (**53 container tests + live HTTP smoke tests**), and published to **GHCR** (and **Docker Hub** when secrets are configured) on every commit, tag, and weekly security rebuild via [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml).

### Option A: One-Click Launchers (Windows `.bat` & Single-Container Docker)
| Launcher / File | Best For | How to Launch |
|---|---|---|
| **`launch_redvox_gui.bat`** | **One-click local Windows** (auto-creates `.venv`, migrates DB, starts server, opens browser) | Double-click `launch_redvox_gui.bat` |
| **`launch_redvox_docker.bat`** | **One-click standalone Docker** (auto-starts Docker Desktop, pulls GHCR image, opens browser) | Double-click `launch_redvox_docker.bat` |
| **`docker-deploy.bat`** | **One-click full 5-container stack** (Nginx + Django + Celery + Redis + PostgreSQL) | Double-click `docker-deploy.bat` |
| **`docker-compose.standalone.yml`** | Cross-platform single-command standalone Docker (macOS / Linux / Windows) | `docker compose -f docker-compose.standalone.yml up -d` |
| **`Dockerfile`** | Single-command container build or direct `docker run` | `docker run -d --name redvox -p 8000:8000 -v redvox_data:/data ghcr.io/jaym3141/redvox-python-sdk:latest` |

### Option B: Production 5-Tier Docker Compose Stack (Nginx + Gunicorn/Django + Celery + Redis + PostgreSQL)
```bash
cp .env.docker.example .env
docker compose up -d                      # Lean ONNX Runtime INT8 CPU serving stack
docker compose --profile gpu-ml up -d     # Optional GPU / PyTorch + TensorFlow + Keras 3 + Qiskit worker
```
Access the production Nginx gateway at [http://localhost:8080/nextgen/](http://localhost:8080/nextgen/) and the ML, Voice & Quantum Studio at [http://localhost:8080/ml-studio/](http://localhost:8080/ml-studio/). See [DOCKER_DEPLOYMENT_GUIDE.md](DOCKER_DEPLOYMENT_GUIDE.md) for full details.

### Option C: Local Development (Python 3.11–3.13)
```bash
git clone https://github.com/JayM3141/redvox-python-sdk.git
cd redvox-python-sdk
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e .
pip install django djangorestframework drf-yasg whitenoise matplotlib

cd redvox_gui
python manage.py migrate
python manage.py runserver 0.0.0.0:8000
```
Open:
- **Main Dashboard**: [http://localhost:8000/](http://localhost:8000/)
- **Next-Gen Audio & Multi-Device Sync Studio**: [http://localhost:8000/nextgen/](http://localhost:8000/nextgen/)
- **Standalone Vue 3 SPA**: [http://localhost:8000/nextgen/spa/](http://localhost:8000/nextgen/spa/)
- **Interactive OpenAPI / Swagger Docs**: [http://localhost:8000/swagger/](http://localhost:8000/swagger/)

On Windows, you can also run `launch_redvox_gui.bat` directly.

---

## Testing & Verification
```bash
python redvox_gui/manage.py test viewer --verbosity=2
```

---

## Documentation Index

| Document | Purpose |
|---|---|
| [DEVELOPMENT_AND_IMPLEMENTATION_PLAN.md](DEVELOPMENT_AND_IMPLEMENTATION_PLAN.md) | Master 8-phase development plan, architecture, API matrix, and roadmap |
| [REDVOX_CAPABILITIES_REPORT.md](REDVOX_CAPABILITIES_REPORT.md) | Complete up-to-date technical capabilities report & module inventory |
| [NEW_FEATURES_SUMMARY.md](NEW_FEATURES_SUMMARY.md) | Feature implementation changelog & usage examples |
| [DOCKER_DEPLOYMENT_GUIDE.md](DOCKER_DEPLOYMENT_GUIDE.md) | 5-container Docker Compose production deployment & Nginx streaming guide |
| [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md) | Python environment, dependencies, scripts & local configuration |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Common setup, audio, cloud sync, multi-device, and Docker troubleshooting |
| [replit.md](replit.md) | Replit / cloud workspace reference |
| [docs/python_sdk/](docs/python_sdk/README.md) | Upstream RedVox Python SDK User Documentation & [Changelog](docs/changelog.md) |

---

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for full open-access terms.
