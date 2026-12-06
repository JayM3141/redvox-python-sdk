# RedVox Python SDK & Next-Gen Django GUI

## Project Overview
Open-access scientific web platform built on top of the RedVox Python SDK (`redvox` 3.8.6 — API 900 `.rdvxz` and API 1000/M `.rdvxm`). Includes full file inspection, conversion, validation, DataWindow building, signal analysis, interactive GIS mapping, 3D visualization, scientific video, ML event classification, HDF5/NetCDF/PDF exports, **RedVox Cloud Server Audio Sync**, **Continuous Chronological Playback & Bulk Extraction (all years including 2026+)**, and **Dual / Multi-Device Sensor Array Sync & Holistic Merged Audio Export**.

## Architecture
- **Language**: Python 3.11–3.13
- **Web Framework**: Django 6.1 + Django REST Framework + `drf-yasg` (Swagger/ReDoc) + WhiteNoise
- **Frontend**: Bootstrap 5.3 + Vue 3 + Vite 5 SPA + Web Audio API Multi-Stream Mixer
- **Database & Cache**: PostgreSQL 16 (via `DATABASE_URL`) or SQLite fallback; Redis 7 + Celery 5 or LocMem/sync fallback
- **Port**: `8000` (local dev), `8080` (Docker Nginx gateway), or `5000` on Replit

## Key Features
- **Next-Gen Audio & Multi-Device Sync Studio (`/nextgen/` & `/nextgen/spa/`)**: Continuous chronological playback, all selectable years (`2015–2026+`), RedVox server audio sync, bulk ZIP/WAV download, side-by-side aligned multi-device display, simultaneous multi-stream playback with per-channel mute/solo/gain/pan, and strictly overlapping holistic merged audio export.
- **Core Workbench**: Dashboard (`/`), Interactive Map (`/map/`), File Inspector (`/inspect/`), DataWindow (`/data_window/`), Signal Analysis (`/analysis/`), File Converter (`/converter/`), Validator (`/validator/`), Cloud Connect (`/cloud/`), CLI Runner (`/cli/`), Samples (`/samples/`), and Swagger/ReDoc (`/swagger/`, `/redoc/`).

## Running
```bash
cd redvox_gui && python manage.py migrate && python manage.py runserver 0.0.0.0:8000
```

## Documentation
See [README.md](README.md), [DEVELOPMENT_AND_IMPLEMENTATION_PLAN.md](DEVELOPMENT_AND_IMPLEMENTATION_PLAN.md), [REDVOX_CAPABILITIES_REPORT.md](REDVOX_CAPABILITIES_REPORT.md), and [DOCKER_DEPLOYMENT_GUIDE.md](DOCKER_DEPLOYMENT_GUIDE.md).
