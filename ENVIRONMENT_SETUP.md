# RedVox Django Web Application — Environment Setup Documentation

**Last Updated**: December 2026  
**Repository**: [https://github.com/JayM3141/redvox-python-sdk](https://github.com/JayM3141/redvox-python-sdk)

---

## 1. Python & Node.js Environments

- **Recommended Python**: Python `3.11`, `3.12`, or `3.13` (active local venv: `.venv`, Python `3.13.12`).
- **Web Framework**: Django `6.1`, Django REST Framework, `drf-yasg`, WhiteNoise.
- **Core Scientific Stack**: `redvox` (`3.8.6`, editable install from `pyproject.toml`), `lz4`, `numpy`, `scipy`, `pandas`, `pyarrow`, `protobuf`, `matplotlib`, `h5py`, `netCDF4`, `shapely`, `fastkml`, `folium`, `reportlab`.
- **Optional Production / Async Stack**: `gunicorn`, `celery`, `redis`, `django-redis`, `psycopg2-binary`, `boto3`, `google-cloud-storage`, `sentry-sdk`.
- **Frontend SPA Toolchain (Optional — pre-built bundle is already committed in `redvox_gui/viewer/static/nextgen/`)**: Node.js `20+` / `24+`, Vue 3, Vite 5.

---

## 2. Quick Local Installation

```bash
git clone https://github.com/JayM3141/redvox-python-sdk.git
cd redvox-python-sdk
python -m venv .venv

# Windows (PowerShell / CMD)
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install --upgrade pip
pip install -e .
pip install django djangorestframework drf-yasg whitenoise matplotlib

cd redvox_gui
python manage.py migrate
python manage.py runserver 0.0.0.0:8000
```

On Windows, you can also run `launch_redvox_gui.bat` (auto-checks dependencies and launches `http://127.0.0.1:8000`).

---

## 3. Rebuilding the Vue 3 + Vite SPA (Optional)

If you edit files inside `redvox_gui/frontend/src/`:
```bash
cd redvox_gui/frontend
npm install
npx vite build
```
Compiled assets are output directly to `redvox_gui/viewer/static/nextgen/` and served at `/nextgen/spa/`.

---

## 4. Environment Configuration (`.env`)

Copy `.env.docker.example` to `.env` for Docker or custom local settings (`.env` is ignored by Git and never committed):

| Variable | Default | Purpose |
|---|---|---|
| `DEBUG` | `True` (`0` in Docker) | Django debug mode |
| `SECRET_KEY` | Dev fallback | Django cryptographic signing key (set securely in production) |
| `ALLOWED_HOSTS` | `*` | Comma-separated hostnames |
| `DATABASE_URL` | SQLite (`db.sqlite3`) | Set `postgresql://...` for PostgreSQL 16 |
| `REDIS_URL` | LocMem fallback | Redis cache & Celery broker URL |
| `REDVOX_CLOUD_HOST` / `PORT` / `PROTOCOL` | `redvox.io` / `8080` / `https` | Default RedVox Cloud Server endpoint |
| `REDVOX_AUTH_TOKEN` | *(optional)* | Pre-configured RedVox Cloud bearer token |
| `REDVOX_FIRST_YEAR` | `2015` | Earliest year in dynamic year selectors (extends automatically to `current_year + 1`, i.e., `2026`, `2027+`) |
| `REDVOX_EXTRA_DATA_DIRS` | *(optional)* | Extra local directories (OS path-separated) to index in the audio catalog |
| `SENTRY_DSN` & `ENABLE_SENTRY` | Disabled | Opt-in Sentry error monitoring |

---

## 5. Utility Scripts (Windows)

- `launch_redvox_gui.bat` — Main launcher (`http://127.0.0.1:8000`)
- `diagnose_redvox_gui.bat` — System, venv, dependency & Django check
- `install_dependencies.bat` — Automated dependency setup
- `docker-deploy.bat` / `docker-deploy.sh` — 5-container Docker Compose production deployment
- `cleanup_environment.bat` — Cache & temporary file cleanup

---

## 6. Verification

```bash
cd redvox_gui
python manage.py check
python manage.py test viewer.tests viewer.tests_audio --verbosity=2
```
