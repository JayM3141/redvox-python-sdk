# RedVox Django Web Application — Troubleshooting Guide

**Last Updated**: December 2026

---

## Common Issues & Solutions

### 1. `ModuleNotFoundError: No module named 'lz4'` or Missing Core Packages
- **Cause**: The active virtual environment is missing required RedVox dependencies.
- **Solutions**:
  1. Activate `.venv` and run `pip install -e .` from the repository root.
  2. On Windows, run `install_dependencies.bat` or `quick_fix_lz4.bat`.
  3. Verify with `diagnose_redvox_gui.bat` or `python redvox_gui/manage.py check`.

### 2. RedVox Cloud Server Sync Returns Unauthenticated (401) or Empty Sessions
- **Cause**: Missing/expired RedVox bearer token or querying a year/time range where your account has no uploaded station data.
- **Solutions**:
  1. Sign in via `/cloud/` or the **RedVox Server Sync** modal in `/nextgen/` using your `redvox.io` email + password or a valid bearer auth token.
  2. Verify your **Station IDs** (comma-separated for multi-device setups, e.g., `1637681016, 1637681017`) and selected **Year** (all years including `2026+` are supported).
  3. Ensure outbound HTTPS to `redvox.io:8080` is permitted by your firewall/proxy.

### 3. Multi-Device Merge Returns "No overlapping timestamps found" (HTTP 400)
- **Cause**: Strict overlap mode (`overlap_only=true`) requires all active (unmuted) selected stations to have recorded audio during at least one common UTC time interval.
- **Solutions**:
  1. Open the **Multi-Device Array & Simultaneous Sync Studio** tab in `/nextgen/` and click **Scan Overlaps** to see exact windows where 2+ stations overlap.
  2. Mute or deselect any station that recorded on a different date/hour.
  3. To test the workflow immediately without physical multi-phone captures, click **Load 4-Corner 2026 Room Array Demo**.

### 4. Browser Does Not Play Simultaneous Multi-Stream Audio Immediately
- **Cause**: Modern browsers require a direct user click gesture to unlock Web Audio `AudioContext`, and channels decode asynchronously before playback unlocks.
- **Solutions**:
  1. Wait until the badge shows **SAMPLE-LOCKED READY** (typically < 1 second) before clicking **Play All Simultaneously**.
  2. Verify not all channels are muted (`M`) and Master Volume is > 0.
  3. If testing very low-rate infrasound packets (e.g. 80 Hz), note that the backend automatically resamples to 16,000 Hz for standard browser decoding compatibility.

### 5. Bulk Download or Continuous Stream Fails with Large Time Ranges
- **Cause**: Rendering an extremely long multi-hour uncompressed 48 kHz WAV exceeds the safety limit (`MAX_TIMELINE_SAMPLES` in `multidevice_engine.py`).
- **Solutions**:
  1. Narrow the **Year / Date Range** or select specific tracks with checkboxes.
  2. For large multi-day archives, use **Bulk Download ZIP (WAVs + Manifest)** instead of a single concatenated WAV.

### 6. Signal Analysis Missing `matplotlib`
- **Solution**: Run `pip install matplotlib` in `.venv`.

### 7. Windows SQLite File Lock or Stale Audio Catalog
- **Solution**: Click **Refresh Catalog** in `/nextgen/` (calls `/api/audio/catalog/?refresh=1`), or delete `redvox_gui/media/audio_cache/catalog_index.sqlite3` to rebuild the persistent index cleanly.

### 8. Docker Deployment Issues
- Ensure `.env` exists (`cp .env.docker.example .env`) and Docker Desktop / Engine is running.
- Check container logs: `docker compose logs -f web nginx celery`.
- Ensure port `8080` (or custom `HTTP_PORT` in `.env`) is free.

### 9. Running Diagnostics & Automated Tests
```bash
python redvox_gui/manage.py check
python redvox_gui/manage.py test viewer.tests viewer.tests_audio --verbosity=2
```
