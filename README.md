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

### 5. Interactive 2D/3D Signal Analysis Studio, 3D Phone Orientation & ENF Forensics (`/analysis/`)
- **Interactive Plotly 2D & 3D Charts**: Multi-file `.rdvxm`/`.rdvxz` analysis with zoom, box/range selection, 3D rotatable Spectrogram Surface (`Time × Freq × Power dB`), 3D Geospatial (`Lon × Lat × Altitude`), **12 color schemes**, Side-by-Side / Stacked / **Superimposed** comparison, chart remove/restore & reorder, **synchronized time-range selection across all charts**, clicked point + range statistics (`Count`, `Min`, `Max`, `Mean`, `Std Dev`, `RMS`), per-chart device metadata, and browser playback (including 80 Hz infrasound auto-resampled to 16 kHz).
- **3D Device Orientation & Placement Inference (AHRS Sensor Fusion)**: Fuses Gyroscope, Accelerometer/Gravity, Magnetometer, Rotation Vector, Light, and Proximity into a live rotatable **3D Smartphone Model** synchronized to chart clicks, selected time ranges (with Range Excursion metrics & Start-Pose ghost wireframe), and HTML5 audio playback. Integrated into RedPandas tables, Correlation Heatmaps, Multi-Device channel cards, ML feature plugins, and PDF reports.
- **Electric Network Frequency (ENF) 50/60 Hz Forensics**: Auto-detects 50/60 Hz mains grids, tracks multi-harmonic (`1×–5×`) sub-mHz ENF fluctuations & harmonic SNR, detects sudden splice/discontinuity jumps, and computes cross-file ENF simultaneity correlation across devices. Integrated across charts, RedPandas tables, Correlation Heatmaps, Multi-Device telemetry, ML plugins, and PDF reports.
- **Executive Visual & AI LLM PDF Exports**: Per-chart PNG/SVG, all-charts ZIP, single combined 8-panel PNG collage, standalone Heatmap / 3D Pose / ENF PNGs, and succinct 5-page customizable PDF reports with **AI LLM NLP/NLU Executive Summary** (Gemini/OpenAI REST + offline NLU synthesizer) and saved persistent custom report metadata fields.

### 6. Standalone Audio Enhancer & `RedVox-Extensibility` DSP Plugin Rack (`/audio-enhancer/`)
- **Modular ON/OFF Audio Enhancement Control Panel (Separate from ML Studio)**: Integrates 10 DSP & scientific plugins from `RedVox-Extensibility` (EV Spectral Denoiser, Multi-Iteration Adaptive Speech Enhancer, High-Res Wiener+VAD+Formant EQ, Tonal Notch + REPET Foreground Separation + MMSE + Transient Emphasis, Soft-Knee Dynamics/Compressor+EQ, Aggressive Order-16 Toeplitz LPC Extractor, Low-RAM 48 kHz Chunked Enhancer, EV Master Chain, FastICA/EASI Blind Source Separation, and ISLA-UH WWZ Vibroacoustic Metrics).
- **Live A/B Playback, Sequential Merge WAV Export & Isolated Transcription**: Audition Original vs. Enhanced audio in-browser, export individual or continuous merged `.wav` / ZIP+SHA-256 bundles, and optionally transcribe enhanced audio into the strictly isolated `EnhancedAudioTranscript` table (preserving the master `AudioTranscript` single source of truth without duplicates).

### 7. Unified Persistent Profile, Date-Optional Cloud Sync & Multi-Language Swagger Studio (`/cloud/` & `/swagger/`)
- **Persistent Profile & Single Unified Login**: Save RedVox Cloud credentials, multiple Station IDs, custom timestamp format (`DD-MM-YYYY-HHmmss` default, e.g. `1921929064_1791672447852734` → `10-10-2026-224727`), chart layout preferences, and custom report fields across sessions and every page.
- **Date-Optional Cloud Discovery & Future-Proof Data-Driven Years**: Discovers all available sessions & actual data years immediately on login without requiring dates upfront, supporting future years (`2028`, `2029`, `2030`, `2040+`).
- **Multi-Speaker (`>2`) Diarization + Voice-Profile Tracking & Persistent Master Auto-Transcription**: Tracks up to 12+ speakers against enrolled `VoiceProfile` records and automatically preserves/extends the master transcription log across sessions.
- **Interactive Swagger / OpenAPI Explorer & 9-Language SDK Generator**: Live Try-It-Out console, embedded `/swagger/` UI, and live code generation for **Python, cURL, Node.js, R, Julia, Go, Rust, Java, and C#**.

### 8. Complete RedVox Scientific Web Workbench & Live Deployments
- **Live HTTPS Production (Railway + OpenTelemetry Tracing)**: [https://redvox-python-sdk-production.up.railway.app/](https://redvox-python-sdk-production.up.railway.app/)
- **Streamlit Community Cloud Frontend**: [https://share.streamlit.io/user/jaym3141](https://share.streamlit.io/user/jaym3141) (`streamlit_app.py`)
- **Docker Hub (Multi-Arch `amd64`/`arm64`)**: `jaymcarthur510/redvox-python-sdk:latest`
- **GHCR (Multi-Arch `amd64`/`arm64`)**: `ghcr.io/jaym3141/redvox-python-sdk:latest`
- **File Inspector, Converter, Validator, DataWindow & CLI Runner** (`/inspect/`, `/converter/`, `/validator/`, `/data_window/`, `/cli/`)
- **Scientific & Enterprise Exports**: HDF5, NetCDF4, PDF Reports, CSV, Excel, Parquet, AWS S3 / GCP Cloud Storage, Expiring Share Links, and Swagger/ReDoc OpenAPI (`/swagger/`, `/redoc/`).

### 9. All-in-One USB & Wireless Mobile Device Auto-Sync — Android & Apple iOS (`/devices/`)
- **Zero-Install Android Browser WebUSB ADB**: Powered by Tango ADB (`@yume-chan/adb`) compiled straight into Django's own static assets — plug in Android phone(s) in Chrome/Edge/Brave on **Railway HTTPS** or **Docker (`localhost`)** with **no separate `adb` install** required. Pair once; re-plugging auto-pulls unseen `.rdvxm`/`.rdvxz` packets.
- **Bundled Server-Side ADB (USB & Wi-Fi) & Event-Driven Watcher**: The Docker image ships with `adb` built in (and `libimobiledevice-utils` / `ifuse` / `usbmuxd` for iOS). Runs `adb track-devices` locally or on Linux Docker (`--privileged -v /dev/bus/usb:/dev/bus/usb -v /var/run/usbmuxd:/var/run/usbmuxd`) and supports ADB over Wi-Fi (`host:port`).
- **Apple iOS & Cross-Platform Support**: Direct iOS USB via `pymobiledevice3` (optional `--build-arg INSTALL_IOS_PY=1` or local `pip install`) or `libimobiledevice`/`ifuse`, plus zero-install **Folder Sync** (Finder, iCloud Drive, Apple Devices/iTunes), **iPhone/iPad Safari Files app** import, and a one-tap **Apple Shortcuts** webhook (`POST /api/devices/upload/`).
- **Per-Device Folder Isolation & Safety**: Separates every handset into `MEDIA_ROOT/usb_devices/<platform>/<Make>_<Model>_<Serial>/`, filters strictly to `.rdvxm`/`.rdvxz` (never touching app caches/prefs), skips actively recording files (`min_file_age_seconds`), deduplicates via SHA-256 & `(station_id, timestamp)` before transfer, and defaults to **copy-only** (remote deletion only when explicitly enabled *and* verified).
- **Optional Downloadable Host USB Bridge & Auto-Launch**: One-click pure-Python stdlib ZIP (`/api/devices/agent/download/`) pre-configured for the active server URL, plus `install_android_autolaunch.bat` / `scripts/redvox_autolaunch_watcher.py` (starts silently at logon, checks `pm list packages` so **only Android devices with RedVox installed** trigger launching the app and extracting `.rdvxm` files).
- **Recursive Local Filesystem Move / Copy / Scan-in-Place (`/devices/` → Import Tab)**: Browse local or mapped drives (e.g. `G:\My Drive\RedVox\`) or pick individual `.rdvxm`/`.rdvxz` files, preview with dry-run, and either **move/copy** into `passive_ingest/<Device>/<YYYY>/<MM>/<DD>/<HH>/` (using packet metadata or filename Unix timestamp) or **scan & cache in place** via `ExternalLibrarySource` — deduplicating by SHA-256 & `(station_id, timestamp)` even when renamed.
- **Colour-Coded Device Availability Calendar & Overlap Comparison (`/calendar/`)**: Every device receives a fixed persistent colour code (and editable friendly name) across the Month, Week, and 24-hour Day swimlane views, with device-name filtering, zero/single/multi-colour date & hour indicators, and side-by-side comparison of overlapping timestamps with per-device offset adjustment (ms) & FFT auto-align.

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
| **`launch_redvox_gui.bat`** | **One-click local Windows Django App** (auto-creates `.venv`, migrates DB, starts server, opens browser) | Double-click `launch_redvox_gui.bat` |
| **`launch_redvox_docker.bat`** | **One-click standalone Docker** (auto-starts Docker Desktop, pulls GHCR / Docker Hub image, opens browser) | Double-click `launch_redvox_docker.bat` |
| **`launch_redvox_streamlit.bat`** | **One-click local Streamlit Frontend** (Audio, 3D Phone Pose, ENF & Railway HTTPS console) | Double-click `launch_redvox_streamlit.bat` |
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
