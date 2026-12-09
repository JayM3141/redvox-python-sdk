# RedVox Next-Gen Web Application & Multi-Device Streaming Engine
## Production Docker Deployment & Audio Architecture Guide

This guide documents the production deployment architecture for the **RedVox Next-Gen Web Application**, featuring RedVox Cloud Server audio sync, continuous chronological multi-file playback, bulk ZIP/WAV extraction, all-years selection (`2015–2026+`), dual/multi-device sensor array synchronization with simultaneous multi-stream playback, holistic overlapping merged audio export, and a 5-tier Docker Compose stack.

---

## 1. Architectural Overview

The application is deployed as a 5-tier orchestrated container cluster:

```text
                      +-----------------------------------+
                      |   Client Web Browser (Django/Vue) |
                      |  - Chronological Continuous Player|
                      |  - Multi-Device Web Audio Mixer   |
                      +-----------------+-----------------+
                                        |
                                        | HTTP/1.1 (Port 80 / 8080)
                                        v
                      +-----------------------------------+
                      |        Nginx Reverse Proxy        |
                      |  - HTTP 206 Partial Content       |
                      |  - Buffering Disabled for Streams |
                      |  - Static & Media Offload         |
                      +-----------------+-----------------+
                                        |
                                        | Internal Proxy
                                        v
                      +-----------------------------------+
                      |      Gunicorn / Django 6.1        |
                      |  - Audio & Multi-Device DSP Engine|
                      |  - Cloud Server Chunked Sync      |
                      |  - Holistic Overlap Merge / ZIP   |
                      +---------+---------------+---------+
                                |               |
                   +------------+               +------------+
                   |                                         |
                   v                                         v
+-------------------------------+       +-------------------------------+
|     PostgreSQL 16 Engine      |       |      Redis 7 + Celery 5       |
|  - Relational Metadata Store  |       |  - Cache & Async Task Queue   |
|  - Persistent Volume `pgdata` |       |  - Persistent `redisdata`     |
+-------------------------------+       +-------------------------------+
```

### Components & Roles

1. **Nginx Reverse Proxy (`nginx:1.25-alpine`)**:
   - Listens on port `80` (mapped to `HTTP_PORT`, default `8080`).
   - Serves `/static/` and `/media/` directly from shared Docker volumes.
   - Configured with `proxy_buffering off;` and HTTP `Range` / `If-Range` forwarding on **all three** audio streaming endpoints:
     - `/api/audio/stream/<file_id>/`
     - `/api/audio/continuous/`
     - `/api/audio/multidevice/channel_stream/`

2. **Django + Gunicorn Web Service (`redvox_web`)**:
   - Built via multi-stage `Dockerfile` (Stage 1: Node 20 builds the Vue 3 + Vite 5 SPA including `MultiDeviceStudio.vue`; Stage 2: Python runtime with FFmpeg, libsndfile, and RedVox SDK).
   - Indexes API 900 (`.rdvxz`) and API 1000/M (`.rdvxm`) packets with a persistent SQLite WAL metadata index inside `media/audio_cache/`.
   - Automatically resamples low-rate infrasound packets (< 8,000 Hz) to 16,000 Hz 16-bit PCM WAV for seamless HTML5/Web Audio decoding while preserving original rate metadata.

3. **Celery Worker (`redvox_celery`) & Celery Beat Scheduler (`redvox_celery_beat`)**:
   - `redvox_celery` asynchronously runs audio pre-caching and passive packet ingestion pipelines.
   - `redvox_celery_beat` periodically schedules `viewer.tasks.passive_ingest_poll_task` (every `REDVOX_PASSIVE_POLL_SECONDS`, default `60s`) to poll online RedVox stations and process only unseen packets into PostgreSQL and shared `media_data` storage.
   - In **standalone single-container mode**, the embedded singleton `PassiveIngestDaemon` runs automatically in-process (`REDVOX_PASSIVE_INGEST_ENABLED=1`) with no Redis or Celery required!

4. **Redis 7 (`redvox_redis`)**:
   - In-memory cache and Celery broker with AOF persistence (`redisdata`).

5. **PostgreSQL 16 (`redvox_postgres`)**:
   - Relational database with persistent storage volume `pgdata` (Django automatically falls back to SQLite when `DATABASE_URL` is unset in local development).

---

## 2. Audio Engine, Continuous Playback & Multi-Device Array Capabilities

### Continuous Chronological Playback Controls
| Control | Description |
|---|---|
| **Play / Pause** | Toggle playback with Spacebar hotkey or UI button. Synchronized with Web Audio visualizer. |
| **Skip / Rewind (±10s)** | Jump forward/backward within the active file or stitched continuous stream. |
| **Next / Previous File** | Step chronologically across indexed API 900 & API 1000 packets. |
| **Continuous Play & Stitched Stream** | Auto-advance file-by-file OR stream a single stitched chronological WAV across multiple files (`/api/audio/continuous/`). |
| **Repeat Modes** | Cycles between `All`, `One`, and `Off`. |
| **Playback Speed** | Variable playback rate: `0.5x`, `0.75x`, `1.0x`, `1.25x`, `1.5x`, `2.0x`. |
| **All-Years Selector (`2015–2026+`)** | Select any year dynamically (including 2026 and future years), filter by station or UTC date range, and sync remote RedVox Cloud sessions directly. |
| **Bulk Extraction & Download** | Export selected/filtered packets as ZIP (`zip_wav`, `zip_raw`, `zip_both`, with `manifest.json` & `manifest.csv`) or a single continuous WAV (`concat_wav`). |

### Dual & Multi-Device Sensor Array Sync Studio
- **Automatic Overlap Detection**: Sweep-line interval intersection across 2 to N stations.
- **Side-by-Side Aligned Display**: Shared UTC playhead, aligned waveforms, acoustic stats, auxiliary sensor telemetry (barometer, accelerometer, gyroscope, magnetometer, light, GPS), and cross-correlation delay lags (ms).
- **Simultaneous Multi-Stream Web Audio Mixer**: Sample-locked simultaneous playback across all selected devices with **per-channel Mute (`M`)**, **Solo (`S`)**, **Gain (`0–200%`)**, **Spatial Stereo Pan (`L–C–R`)**, and live per-channel VU meters.
- **Holistic Overlapping Merged Audio Export**: Exports **strictly the overlapping timestamps** shared across all active (unmuted) devices as a single merged WAV (`mono_mix`, `stereo_mix`, or N-channel `multichannel`) or ZIP bundle with `holistic_sound_profile.json`.

---

## 3. Quick Start & Deployment Options

### Option A: Single Unified Standalone Container (Recommended Default)
Run the entire application (Django 6.1, Vue 3 SPA, RedVox SDK, Continuous Audio Engine, Multi-Device Sync Studio, FFmpeg, WhiteNoise, SQLite WAL & Local Cache) as **one container** with a single persistent volume `/data`:

```bash
# Pull pre-built multi-arch image (linux/amd64 & linux/arm64) from GHCR
docker pull ghcr.io/jaym3141/redvox-python-sdk:latest

# Launch standalone unified container (persists DB, sessions, uploads, cloud sync, WAV cache & passive_ingest artifacts in /data)
docker run -d \
  --name redvox-nextgen \
  --restart unless-stopped \
  -p 8000:8000 \
  -v redvox_data:/data \
  -e SECRET_KEY="replace-with-a-random-secret" \
  -e REDVOX_PASSIVE_INGEST_ENABLED=1 \
  -e REDVOX_PASSIVE_POLL_SECONDS=60 \
  -e REDVOX_MONITORED_STATIONS="" \
  -e REDVOX_AUTH_TOKEN="" \
  ghcr.io/jaym3141/redvox-python-sdk:latest
```
Open [http://localhost:8000/nextgen/](http://localhost:8000/nextgen/) (Audio & Multi-Device Sync Studio) or [http://localhost:8000/passive-ingest/](http://localhost:8000/passive-ingest/) (Passive Auto-Ingest, Holistic Sensor DB, Transcription & Diarization Console).  
*(To bake offline neural Whisper ASR directly into a custom local image build: `docker build --build-arg INSTALL_ASR=1 -t redvox-nextgen:asr .`)*

To update to the newest published build later (or run automatically with Watchtower via [docker-compose.standalone.yml](docker-compose.standalone.yml)):
```bash
# Option 1: Standalone Compose (manual updates)
docker compose -f docker-compose.standalone.yml pull && docker compose -f docker-compose.standalone.yml up -d

# Option 2: Standalone Compose with Watchtower continual auto-updates every 6 hours
docker compose -f docker-compose.standalone.yml --profile autoupdate up -d
```

### Option B: 5-Tier Production Docker Compose Stack (Lab / Multi-User Scale)
Uses the exact same unified image paired with **Nginx + PostgreSQL 16 + Redis 7 + Celery 5**:

#### Windows
```cmd
docker-deploy.bat
```

#### Linux / macOS
```bash
chmod +x docker-deploy.sh
./docker-deploy.sh
```

#### Manual Docker Compose Commands
```bash
cp .env.docker.example .env
# Edit .env to set SECRET_KEY, POSTGRES_PASSWORD, and optional REDVOX_AUTH_TOKEN / SENTRY_DSN
docker compose pull && docker compose up -d   # Pull pre-built GHCR image
# Or build locally: docker compose up --build -d
docker compose ps
docker compose logs -f
docker compose down
```

---

## 3.1 Continuous Multi-Registry Image Publishing (GHCR & Docker Hub)

The workflow [`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml) automatically keeps public images up to date during ongoing development:

- **Triggers**:
  - Every push to `master` / `main` (publishes `:latest`, `:master`, `:sha-<commit>`)
  - Every release tag `v*` (publishes exact tag + SemVer tags)
  - Pull requests (builds & verifies container without pushing)
  - Weekly Monday 03:00 UTC scheduled rebuild (absorbs upstream Debian/Python/Node security patches)
  - Manual `workflow_dispatch` (with optional custom tag)
- **Pre-Publish Verification Gate**: Runs the full 40-test Django suite **inside the built container** and performs a live standalone single-container HTTP 200 smoke test across `/`, `/nextgen/`, `/nextgen/spa/`, `/cloud/`, `/api/info/`, `/api/audio/catalog/`, `/api/audio/multidevice/overlaps/`, and `/swagger/` before pushing.
- **Multi-Architecture**: Builds & publishes both `linux/amd64` and `linux/arm64` (Apple Silicon, ARM cloud servers, Raspberry Pi) with SBOM & build provenance attestations.
- **Registries**:
  1. **GitHub Container Registry (GHCR)**: `ghcr.io/jaym3141/redvox-python-sdk:latest` — enabled automatically via `GITHUB_TOKEN`.
  2. **Docker Hub**: `<DOCKERHUB_USERNAME>/redvox-python-sdk:latest` — enabled automatically as soon as you add `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` (Personal Access Token with Read & Write scope) under **GitHub Repo → Settings → Secrets and variables → Actions**. Also auto-syncs `README.md` to the Docker Hub description.

---

## 4. Endpoints & Access URLs

Once running (default port `8080` via Nginx, or `8000` in local `runserver` mode):

- **Next-Gen Audio & Multi-Device Array Studio**: `http://localhost:8080/nextgen/`
- **Standalone Vue 3 + Vite SPA**: `http://localhost:8080/nextgen/spa/`
- **RedVox Cloud Connect & Server Sync**: `http://localhost:8080/cloud/`
- **Audio Catalog REST API**: `http://localhost:8080/api/audio/catalog/`
- **Continuous Stitched Stream API**: `http://localhost:8080/api/audio/continuous/`
- **Bulk Extraction & Download API**: `http://localhost:8080/api/audio/bulk_download/`
- **Multi-Device Overlap & Aligned APIs**: `/api/audio/multidevice/overlaps/`, `/api/audio/multidevice/aligned/`, `/api/audio/multidevice/channel_stream/`, `/api/audio/multidevice/export_merged/`
- **Interactive Swagger / ReDoc API Docs**: `http://localhost:8080/swagger/` & `http://localhost:8080/redoc/`
- **Main Django Dashboard**: `http://localhost:8080/`
- **Interactive GIS Map**: `http://localhost:8080/map/`

---

## 5. Verification & Testing

Run the complete automated test suite (core views, GIS, scientific containers, audio engine, continuous playback, bulk ZIP/WAV download, Cloud Server sync, and multi-device array alignment/merge):
```bash
python redvox_gui/manage.py test viewer.tests viewer.tests_audio --verbosity=2
```
Expected result:
```text
Ran 40 tests in ~15s
OK
```
