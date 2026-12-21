"""
Multi-Device Synchronization, Continuous Chronological Stitching, Bulk Extraction,
and Holistic Overlapping Audio Merge Engine for the RedVox Django Web GUI.

Designed for dual-phone and multi-device RedVox sensor arrays (e.g., 2 mobile phones
or 4 room-corner / multi-height sensors operated on separate RedVox stations by the
same user):
- Discovers timestamp-aligned multi-device overlap windows across stations.
- Extracts side-by-side aligned audio waveforms, acoustic metrics, auxiliary sensor
  telemetry (barometer, accelerometer, gyroscope, magnetometer, light, location), and
  inter-device cross-correlation time delays (lags in ms).
- Renders sample-accurate time-aligned per-station WAV streams for simultaneous
  multi-stream playback with per-channel muting/solo/gain/pan.
- Exports strictly overlapping timestamps across multiple devices/channels as a single
  merged holistic audio file (mono mix, spatial stereo mix, or N-channel synchronized WAV),
  optionally bundled with acoustic profile metadata.
- Provides continuous chronological audio stitching and ZIP bulk extraction/download.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import tempfile
import wave
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io.wavfile as wavfile

from .audio_engine import (
    AudioPacketMetadata,
    MIN_BROWSER_AUDIO_SAMPLE_RATE,
    TARGET_RESAMPLE_RATE,
    audio_cache_dir,
    format_duration,
    load_normalized_samples,
    load_resampled_samples,
    packet_wav_bytes,
    parse_time_param,
    resample_audio,
    to_pcm16,
)

logger = logging.getLogger(__name__)

# Maximum single render duration guard for in-memory multi-device mixing (30 min at 48 kHz / 90 min at 16 kHz)
MAX_TIMELINE_SAMPLES = 48000 * 60 * 30
# Maximum streamed single-file RIFF WAV duration (standard 32-bit RIFF limit ~3.72 GB PCM16:
# 69+ hours at 8 kHz, 34+ hours at 16 kHz, 11.5 hours at 48 kHz — easily holds a full 24-hour day!)
MAX_CONTINUOUS_WAV_SAMPLES = 2_000_000_000


def _iso(epoch_s: float) -> str:
    return datetime.fromtimestamp(float(epoch_s), tz=timezone.utc).isoformat()


def _display_dt(epoch_s: float) -> str:
    return datetime.fromtimestamp(float(epoch_s), tz=timezone.utc).strftime("%b %d, %Y %H:%M:%S UTC")


def choose_common_sample_rate(
    packets: Sequence[AudioPacketMetadata],
    requested_rate: Optional[float] = None,
    browser_safe: bool = True,
) -> int:
    """Pick a clean common sample rate for rendering / merging multiple stations."""
    if requested_rate is not None and requested_rate > 0:
        rate = int(round(float(requested_rate)))
    else:
        rates = [p.sample_rate_hz for p in packets if p.sample_rate_hz > 0]
        max_rate = max(rates) if rates else float(TARGET_RESAMPLE_RATE)
        rate = int(round(max_rate))
    if browser_safe and rate < MIN_BROWSER_AUDIO_SAMPLE_RATE:
        rate = TARGET_RESAMPLE_RATE
    return max(80, min(rate, 48000))


# ---------------------------------------------------------------------------------------------
# 1. Multi-Device Coverage Segments & Overlap Discovery
# ---------------------------------------------------------------------------------------------


def compute_station_segments(
    items: Sequence[AudioPacketMetadata],
    gap_tolerance_s: float = 5.0,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Group chronologically sorted packets per station into contiguous coverage segments
    whenever consecutive packets are separated by <= ``gap_tolerance_s``.
    """
    by_station: Dict[str, List[AudioPacketMetadata]] = defaultdict(list)
    for m in items:
        if m.duration_s > 0:
            by_station[m.station_id].append(m)

    segments_by_station: Dict[str, List[Dict[str, Any]]] = {}
    for sid, pkts in by_station.items():
        pkts.sort(key=lambda p: p.epoch_s)
        segs: List[Dict[str, Any]] = []
        for p in pkts:
            if not segs or p.epoch_s > segs[-1]["end_epoch_s"] + gap_tolerance_s:
                segs.append({
                    "station_id": sid,
                    "start_epoch_s": p.epoch_s,
                    "end_epoch_s": p.end_epoch_s,
                    "packets": [p],
                })
            else:
                segs[-1]["end_epoch_s"] = max(segs[-1]["end_epoch_s"], p.end_epoch_s)
                segs[-1]["packets"].append(p)
        segments_by_station[sid] = segs
    return segments_by_station


def find_aligned_windows(
    items: Sequence[AudioPacketMetadata],
    stations: Optional[Sequence[str]] = None,
    min_devices: int = 2,
    gap_tolerance_s: float = 5.0,
    start: Any = None,
    end: Any = None,
) -> List[Dict[str, Any]]:
    """
    Sweep-line interval intersection discovering all time windows where at least
    ``min_devices`` distinct RedVox stations have overlapping audio data.

    Returns a list of aligned overlap window dicts sorted chronologically, each
    including the exact intersection interval, union cluster bounds, and per-station
    summaries.
    """
    station_filter = set(stations) if stations else None
    start_s = parse_time_param(start)
    end_s = parse_time_param(end)

    filtered = [
        m for m in items
        if m.duration_s > 0
        and (not station_filter or m.station_id in station_filter)
        and (start_s is None or m.end_epoch_s > start_s)
        and (end_s is None or m.epoch_s < end_s)
    ]
    if not filtered:
        return []

    segments_by_station = compute_station_segments(filtered, gap_tolerance_s=gap_tolerance_s)

    # Sweep-line events: (timestamp, delta, station_id)
    # Process end (-1) before start (+1) at equal timestamps so touching endpoints don't create 0-dur overlaps
    events: List[Tuple[float, int, str]] = []
    for sid, segs in segments_by_station.items():
        for seg in segs:
            s0 = max(seg["start_epoch_s"], start_s) if start_s is not None else seg["start_epoch_s"]
            s1 = min(seg["end_epoch_s"], end_s) if end_s is not None else seg["end_epoch_s"]
            if s1 > s0:
                events.append((s0, 1, sid))
                events.append((s1, -1, sid))

    events.sort(key=lambda e: (e[0], e[1]))

    active: Dict[str, int] = defaultdict(int)
    raw_overlaps: List[Tuple[float, float, Tuple[str, ...]]] = []
    prev_t: Optional[float] = None

    for t, delta, sid in events:
        if prev_t is not None and t > prev_t + 1e-6:
            active_sids = tuple(sorted(k for k, v in active.items() if v > 0))
            if len(active_sids) >= min_devices:
                if raw_overlaps and raw_overlaps[-1][2] == active_sids and abs(raw_overlaps[-1][1] - prev_t) <= 1e-3:
                    raw_overlaps[-1] = (raw_overlaps[-1][0], t, active_sids)
                else:
                    raw_overlaps.append((prev_t, t, active_sids))
        active[sid] += delta
        if active[sid] <= 0:
            active.pop(sid, None)
        prev_t = t

    windows: List[Dict[str, Any]] = []
    for idx, (w_start, w_end, active_sids) in enumerate(raw_overlaps):
        dur = w_end - w_start
        if dur <= 0.05:
            continue

        # Also determine full cluster union bounds for these stations around this window
        station_summaries = []
        union_start = w_start
        union_end = w_end
        for sid in active_sids:
            matching_pkts = [
                p for p in filtered
                if p.station_id == sid and p.end_epoch_s > w_start and p.epoch_s < w_end
            ]
            matching_pkts.sort(key=lambda p: p.epoch_s)
            if matching_pkts:
                union_start = min(union_start, matching_pkts[0].epoch_s)
                union_end = max(union_end, matching_pkts[-1].end_epoch_s)
            first_pkt = matching_pkts[0] if matching_pkts else None
            rates = sorted({round(p.sample_rate_hz, 2) for p in matching_pkts})
            devices = sorted({
                " ".join(x for x in (p.make, p.model) if x and x != "n/a")
                for p in matching_pkts
            } - {""})
            station_summaries.append({
                "station_id": sid,
                "device": ", ".join(devices) or "RedVox Station",
                "api_version": first_pkt.api_version if first_pkt else "",
                "sample_rates": rates,
                "sample_rate_hz": rates[-1] if rates else 0.0,
                "packet_count": len(matching_pkts),
                "first_packet_epoch_s": matching_pkts[0].epoch_s if matching_pkts else w_start,
                "last_packet_epoch_s": matching_pkts[-1].end_epoch_s if matching_pkts else w_end,
                "packet_ids": [p.file_id for p in matching_pkts],
            })

        dt = datetime.fromtimestamp(w_start, tz=timezone.utc)
        wid_raw = f"{'_'.join(active_sids)}_{w_start:.3f}_{w_end:.3f}"
        window_id = hashlib.md5(wid_raw.encode("utf-8")).hexdigest()[:12]
        windows.append({
            "window_id": window_id,
            "index": idx + 1,
            "station_ids": list(active_sids),
            "device_count": len(active_sids),
            "start_epoch_s": round(w_start, 6),
            "end_epoch_s": round(w_end, 6),
            "duration_s": round(dur, 3),
            "duration_formatted": format_duration(dur),
            "start_iso": _iso(w_start),
            "end_iso": _iso(w_end),
            "display_start": _display_dt(w_start),
            "display_end": _display_dt(w_end),
            "year": dt.year,
            "formatted_date": dt.strftime("%Y-%m-%d"),
            "union_start_epoch_s": round(union_start, 6),
            "union_end_epoch_s": round(union_end, 6),
            "union_duration_s": round(union_end - union_start, 3),
            "stations": station_summaries,
        })

    return windows


def compute_strict_overlap(
    items: Sequence[AudioPacketMetadata],
    stations: Sequence[str],
    start: Any = None,
    end: Any = None,
    gap_tolerance_s: float = 5.0,
) -> Optional[Tuple[float, float]]:
    """
    Compute the longest exact time interval ``(overlap_start, overlap_end)`` where ALL
    specified ``stations`` simultaneously have recorded audio data (optionally bounded
    by ``[start, end]``). Returns ``None`` if no common overlap exists.
    """
    unique_stations = list(dict.fromkeys(str(s) for s in stations))
    if not unique_stations:
        return None

    windows = find_aligned_windows(
        items,
        stations=unique_stations,
        min_devices=len(unique_stations),
        gap_tolerance_s=gap_tolerance_s,
        start=start,
        end=end,
    )
    if not windows:
        return None
    best = max(windows, key=lambda w: w["duration_s"])
    return float(best["start_epoch_s"]), float(best["end_epoch_s"])


# ---------------------------------------------------------------------------------------------
# 2. Sample-Accurate Per-Station Timeline Rendering & Continuous Stitching
# ---------------------------------------------------------------------------------------------


def render_station_timeline(
    packets: Sequence[AudioPacketMetadata],
    start_epoch_s: float,
    end_epoch_s: float,
    target_rate: int,
    norm: str = "none",
) -> Tuple[np.ndarray, float, int]:
    """
    Render a single station's packets onto a sample-accurate UTC timeline
    ``[start_epoch_s, end_epoch_s]`` at ``target_rate`` Hz.

    Returns ``(float32_samples, coverage_ratio, used_packet_count)``.
    """
    duration_s = max(0.0, float(end_epoch_s) - float(start_epoch_s))
    total_samples = int(round(duration_s * target_rate))
    if total_samples <= 0:
        return np.zeros(0, dtype=np.float32), 0.0, 0
    if total_samples > MAX_TIMELINE_SAMPLES:
        raise ValueError(
            f"Requested window ({duration_s:.1f}s @ {target_rate} Hz = {total_samples:,} samples) "
            f"exceeds maximum render size ({MAX_TIMELINE_SAMPLES:,} samples). "
            "Please narrow the time range or lower the target sample rate."
        )

    out = np.zeros(total_samples, dtype=np.float32)
    covered = np.zeros(total_samples, dtype=np.bool_)
    used = 0
    fade_len = max(4, min(int(round(target_rate * 0.002)), 64))

    ordered = sorted(packets, key=lambda p: p.epoch_s)
    for pkt in ordered:
        if pkt.end_epoch_s <= start_epoch_s or pkt.epoch_s >= end_epoch_s:
            continue
        samples = load_resampled_samples(pkt, target_rate)
        if samples.size == 0:
            continue

        # Offset of pkt.epoch_s relative to start_epoch_s in samples
        pkt_start_idx = int(round((pkt.epoch_s - start_epoch_s) * target_rate))
        src_start = max(0, -pkt_start_idx)
        dst_start = max(0, pkt_start_idx)
        avail = samples.size - src_start
        space = total_samples - dst_start
        copy_len = min(avail, space)
        if copy_len <= 0:
            continue

        chunk = samples[src_start : src_start + copy_len]
        dst_slice = slice(dst_start, dst_start + copy_len)

        # Smooth tiny boundary overlap if adjacent packets jitter by a few milliseconds
        overlap_mask = covered[dst_slice]
        if np.any(overlap_mask):
            ov_count = int(np.sum(overlap_mask))
            if ov_count <= fade_len * 4:
                # Linear crossfade across overlapping prefix
                ov_indices = np.flatnonzero(overlap_mask)
                blend_len = ov_indices.size
                w = np.linspace(0.0, 1.0, blend_len, dtype=np.float32)
                out_seg = out[dst_slice]
                out_seg[ov_indices] = out_seg[ov_indices] * (1.0 - w) + chunk[ov_indices] * w
                non_ov = ~overlap_mask
                out_seg[non_ov] = chunk[non_ov]
                out[dst_slice] = out_seg
            else:
                out[dst_slice] = chunk
        else:
            out[dst_slice] = chunk

        covered[dst_slice] = True
        used += 1

    if norm == "channel" and out.size:
        peak = float(np.max(np.abs(out)))
        if peak > 0:
            out = out / peak

    coverage_ratio = float(np.mean(covered)) if total_samples > 0 else 0.0
    return out, coverage_ratio, used


def render_station_channel_wav(
    packets: Sequence[AudioPacketMetadata],
    start_epoch_s: float,
    end_epoch_s: float,
    target_rate: int,
    norm: str = "channel",
    cache_key_extra: str = "",
) -> Tuple[Path, Dict[str, Any]]:
    """
    Render and disk-cache a single station's aligned channel WAV over ``[start_epoch_s, end_epoch_s]``.
    """
    pkt_sig = ",".join(p.file_id for p in sorted(packets, key=lambda x: x.epoch_s))
    raw_key = f"ch_{pkt_sig}_{start_epoch_s:.4f}_{end_epoch_s:.4f}_{target_rate}_{norm}_{cache_key_extra}"
    h = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:20]
    out_path = audio_cache_dir() / f"aligned_{h}.wav"

    if not out_path.exists():
        samples, cov, used = render_station_timeline(packets, start_epoch_s, end_epoch_s, target_rate, norm=norm)
        buf = io.BytesIO()
        wavfile.write(buf, target_rate, to_pcm16(samples))
        out_path.write_bytes(buf.getvalue())
    else:
        cov = 1.0
        used = len(packets)

    return out_path, {
        "cache_file": str(out_path),
        "sample_rate_hz": target_rate,
        "duration_s": round(end_epoch_s - start_epoch_s, 3),
        "coverage_ratio": round(cov, 4),
        "used_packets": used,
    }


def render_continuous_chronological_wav(
    items: Sequence[AudioPacketMetadata],
    target_rate: Optional[int] = None,
    gap_mode: str = "skip",
    max_gap_pad_s: float = 30.0,
    norm: str = "file",
) -> Tuple[Path, Dict[str, Any]]:
    """
    Stream-stitch multiple RedVox audio packets chronologically into a single continuous
    16-bit PCM WAV file on disk using O(1) memory (scales cleanly to an entire 24-hour day
    of 1,440–8,640+ `.rdvxm` files).

    - ``gap_mode='skip'``: back-to-back continuous chronological join with 5ms crossfade.
    - ``gap_mode='pad'``: preserves real-time clock gaps as silence (clamped per gap to ``max_gap_pad_s``).
    """
    ordered = sorted((m for m in items if m.duration_s > 0), key=lambda m: (m.epoch_s, m.station_id))
    if not ordered:
        raise ValueError("No audio packets available to build continuous chronological stream.")

    rate = choose_common_sample_rate(ordered, requested_rate=target_rate, browser_safe=True)
    sig = "|".join(m.file_id for m in ordered)
    key = hashlib.sha256(f"cont_v2_{sig}_{rate}_{gap_mode}_{max_gap_pad_s}_{norm}".encode("utf-8")).hexdigest()[:20]
    cache_path = audio_cache_dir() / f"continuous_{key}.wav"

    if cache_path.exists() and cache_path.stat().st_size > 44:
        try:
            with wave.open(str(cache_path), "rb") as wf:
                r = wf.getframerate()
                n_frames = wf.getnframes()
                total_dur_s = n_frames / float(r) if r > 0 else 0.0
        except Exception:  # noqa: BLE001
            total_dur_s = sum(m.duration_s for m in ordered)
        return cache_path, {
            "sample_rate_hz": rate,
            "packet_count": len(ordered),
            "packets_included": len(ordered),
            "truncated": False,
            "duration_s": round(total_dur_s, 3),
            "duration_formatted": format_duration(total_dur_s),
            "gap_mode": gap_mode,
            "first_iso": _iso(ordered[0].epoch_s),
            "last_iso": _iso(ordered[-1].end_epoch_s),
        }

    # Optional streaming peak pass for global normalization (zero full-day RAM buffering)
    global_peak = 0.0
    if norm == "global":
        for pkt in ordered:
            arr_scan = load_resampled_samples(pkt, rate)
            if arr_scan.size:
                pk = float(np.max(np.abs(arr_scan)))
                if pk > global_peak:
                    global_peak = pk

    fade_samples = max(4, min(int(round(rate * 0.005)), 128))
    prev_end_s: Optional[float] = None
    pending_tail: Optional[np.ndarray] = None
    written_samples = 0
    packets_included = 0
    truncated = False

    tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp.wav")
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(rate))

            def _write_pcm(arr_f32: np.ndarray) -> None:
                nonlocal written_samples
                if arr_f32.size == 0:
                    return
                wf.writeframes(to_pcm16(arr_f32).tobytes())
                written_samples += int(arr_f32.size)

            for pkt in ordered:
                arr = load_resampled_samples(pkt, rate)
                if arr.size == 0:
                    continue
                if norm == "file":
                    pk = float(np.max(np.abs(arr)))
                    if pk > 0:
                        arr = arr / pk
                elif norm == "global" and global_peak > 0:
                    arr = arr / global_peak

                if prev_end_s is not None and gap_mode == "pad":
                    if pending_tail is not None:
                        _write_pcm(pending_tail)
                        pending_tail = None
                    gap_s = max(0.0, pkt.epoch_s - prev_end_s)
                    if gap_s > 0.02:
                        pad_s = min(gap_s, max_gap_pad_s)
                        pad_n = min(int(round(pad_s * rate)), max(0, MAX_CONTINUOUS_WAV_SAMPLES - written_samples))
                        chunk_zeros = np.zeros(min(65536, max(1, pad_n)), dtype=np.int16).tobytes()
                        rem = pad_n
                        while rem > 0:
                            take = min(rem, 65536)
                            wf.writeframes(chunk_zeros[: take * 2])
                            written_samples += take
                            rem -= take
                elif pending_tail is not None:
                    if fade_samples > 0 and arr.size > fade_samples and pending_tail.size == fade_samples:
                        w = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
                        blended = pending_tail * (1.0 - w) + arr[:fade_samples] * w
                        _write_pcm(blended)
                        arr = arr[fade_samples:]
                    else:
                        _write_pcm(pending_tail)
                    pending_tail = None

                avail = MAX_CONTINUOUS_WAV_SAMPLES - written_samples
                if avail <= 0:
                    truncated = True
                    break
                if arr.size > avail:
                    arr = arr[:avail]
                    truncated = True

                if gap_mode != "pad" and fade_samples > 0 and not truncated and arr.size > fade_samples:
                    _write_pcm(arr[:-fade_samples])
                    pending_tail = arr[-fade_samples:].copy()
                else:
                    _write_pcm(arr)
                    pending_tail = None

                packets_included += 1
                prev_end_s = max(prev_end_s or pkt.end_epoch_s, pkt.end_epoch_s)
                if truncated:
                    break

            if pending_tail is not None:
                avail = MAX_CONTINUOUS_WAV_SAMPLES - written_samples
                if avail > 0:
                    _write_pcm(pending_tail[:avail])
                pending_tail = None

        tmp_path.replace(cache_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    final_dur = written_samples / float(rate) if rate > 0 else 0.0
    return cache_path, {
        "sample_rate_hz": rate,
        "packet_count": len(ordered),
        "packets_included": packets_included,
        "truncated": truncated,
        "duration_s": round(final_dur, 3),
        "duration_formatted": format_duration(final_dur),
        "gap_mode": gap_mode,
        "first_iso": _iso(ordered[0].epoch_s),
        "last_iso": _iso(ordered[-1].end_epoch_s),
    }


# ---------------------------------------------------------------------------------------------
# 3. Side-by-Side Multi-Device Telemetry & Inter-Device Cross-Correlation
# ---------------------------------------------------------------------------------------------


def _xyz_mag_stats(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Optional[Dict[str, float]]:
    n = min(len(x), len(y), len(z))
    if n == 0:
        return None
    mag = np.sqrt(
        np.asarray(x[:n], dtype=np.float64) ** 2
        + np.asarray(y[:n], dtype=np.float64) ** 2
        + np.asarray(z[:n], dtype=np.float64) ** 2
    )
    return {
        "mean": round(float(np.mean(mag)), 4),
        "max": round(float(np.max(mag)), 4),
        "min": round(float(np.min(mag)), 4),
        "samples": int(n),
    }


def extract_packet_aux_telemetry(packets: Sequence[AudioPacketMetadata]) -> Dict[str, Any]:
    """
    Aggregate auxiliary non-audio sensor telemetry (barometer, accelerometer, gyroscope,
    magnetometer, light, location) from a station's overlapping RedVox packets for
    side-by-side multi-device comparison.
    """
    pressures: List[np.ndarray] = []
    lights: List[np.ndarray] = []
    acc_x, acc_y, acc_z = [], [], []
    gyr_x, gyr_y, gyr_z = [], [], []
    mag_x, mag_y, mag_z = [], [], []
    lats, lons, alts = [], [], []

    # Cap per-station packet inspection to keep side-by-side API super responsive
    for meta in list(packets)[:12]:
        try:
            if meta.api_version == "API 1000":
                from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

                p = WrappedRedvoxPacketM.from_compressed_path(str(meta.file_path))
                s = p.get_sensors()
                if s.has_pressure():
                    pressures.append(np.asarray(s.get_pressure().get_samples().get_values(), dtype=np.float64))
                if s.has_light():
                    lights.append(np.asarray(s.get_light().get_samples().get_values(), dtype=np.float64))
                if s.has_accelerometer():
                    a = s.get_accelerometer()
                    acc_x.append(a.get_x_samples().get_values())
                    acc_y.append(a.get_y_samples().get_values())
                    acc_z.append(a.get_z_samples().get_values())
                if s.has_gyroscope():
                    g = s.get_gyroscope()
                    gyr_x.append(g.get_x_samples().get_values())
                    gyr_y.append(g.get_y_samples().get_values())
                    gyr_z.append(g.get_z_samples().get_values())
                if s.has_magnetometer():
                    mg = s.get_magnetometer()
                    mag_x.append(mg.get_x_samples().get_values())
                    mag_y.append(mg.get_y_samples().get_values())
                    mag_z.append(mg.get_z_samples().get_values())
                if s.has_location():
                    loc = s.get_location()
                    lat_v = loc.get_latitude_samples().get_values()
                    lon_v = loc.get_longitude_samples().get_values()
                    alt_v = loc.get_altitude_samples().get_values()
                    if len(lat_v) and len(lon_v):
                        lats.append(np.asarray(lat_v, dtype=np.float64))
                        lons.append(np.asarray(lon_v, dtype=np.float64))
                    if len(alt_v):
                        alts.append(np.asarray(alt_v, dtype=np.float64))
            else:
                from redvox.api900 import reader

                p = reader.read_rdvxz_file(str(meta.file_path))
                if p.has_barometer_sensor():
                    pressures.append(np.asarray(p.barometer_sensor().payload_values(), dtype=np.float64))
                if p.has_light_sensor():
                    lights.append(np.asarray(p.light_sensor().payload_values(), dtype=np.float64))
                if p.has_accelerometer_sensor():
                    a = p.accelerometer_sensor()
                    acc_x.append(a.payload_values_x())
                    acc_y.append(a.payload_values_y())
                    acc_z.append(a.payload_values_z())
                if p.has_gyroscope_sensor():
                    g = p.gyroscope_sensor()
                    gyr_x.append(g.payload_values_x())
                    gyr_y.append(g.payload_values_y())
                    gyr_z.append(g.payload_values_z())
                if p.has_magnetometer_sensor():
                    mg = p.magnetometer_sensor()
                    mag_x.append(mg.payload_values_x())
                    mag_y.append(mg.payload_values_y())
                    mag_z.append(mg.payload_values_z())
                if p.has_location_sensor():
                    loc = p.location_sensor()
                    lat_v = loc.payload_values_latitude()
                    lon_v = loc.payload_values_longitude()
                    alt_v = loc.payload_values_altitude()
                    if len(lat_v) and len(lon_v):
                        lats.append(np.asarray(lat_v, dtype=np.float64))
                        lons.append(np.asarray(lon_v, dtype=np.float64))
                    if len(alt_v):
                        alts.append(np.asarray(alt_v, dtype=np.float64))
        except Exception as e:  # noqa: BLE001
            logger.debug("Telemetry read skipped for %s: %s", meta.file_id, e)

    telemetry: Dict[str, Any] = {}
    if pressures:
        pv = np.concatenate(pressures)
        pv = pv[np.isfinite(pv)]
        if pv.size:
            from .spl_metrology_engine import summarize_pressure_stats_to_spl
            p_mean = float(np.mean(pv))
            p_std = float(np.std(pv))
            p_min = float(np.min(pv))
            p_max = float(np.max(pv))
            spl_m = summarize_pressure_stats_to_spl(p_mean, p_std, p_min, p_max)
            telemetry["pressure_kpa"] = {
                "mean": round(p_mean, 4),
                "std": round(p_std, 6),
                "min": round(p_min, 4),
                "max": round(p_max, 4),
                "samples": int(pv.size),
                "delta_p_rms_pa": spl_m.get("delta_p_rms_pa"),
                "db_spl_rms": spl_m.get("db_spl_rms"),
                "db_spl_peak": spl_m.get("db_spl_peak"),
                "static_equiv_db": spl_m.get("static_baro_equiv_db_re_20upa"),
            }
    if lights:
        lv = np.concatenate(lights)
        if lv.size:
            telemetry["light_lux"] = {
                "mean": round(float(np.mean(lv)), 2),
                "max": round(float(np.max(lv)), 2),
                "samples": int(lv.size),
            }
    if acc_x:
        st = _xyz_mag_stats(np.concatenate(acc_x), np.concatenate(acc_y), np.concatenate(acc_z))
        if st:
            telemetry["accelerometer_m_s2"] = st
    if gyr_x:
        st = _xyz_mag_stats(np.concatenate(gyr_x), np.concatenate(gyr_y), np.concatenate(gyr_z))
        if st:
            telemetry["gyroscope_rad_s"] = st
    if mag_x:
        st = _xyz_mag_stats(np.concatenate(mag_x), np.concatenate(mag_y), np.concatenate(mag_z))
        if st:
            telemetry["magnetometer_ut"] = st
    if lats and lons:
        lat_all = np.concatenate(lats)
        lon_all = np.concatenate(lons)
        alt_all = np.concatenate(alts) if alts else np.array([], dtype=np.float64)
        telemetry["location"] = {
            "lat": round(float(np.mean(lat_all)), 6),
            "lon": round(float(np.mean(lon_all)), 6),
            "alt_m": round(float(np.mean(alt_all)), 2) if alt_all.size else None,
        }

    # Infer 3D Device Orientation & Placement for each device in a multi-phone array!
    try:
        from .device_orientation_engine import infer_device_orientation

        ml_sd: Dict[str, Any] = {}
        if acc_x:
            ml_sd["accelerometer"] = {"x": np.concatenate(acc_x), "y": np.concatenate(acc_y), "z": np.concatenate(acc_z)}
        if gyr_x:
            ml_sd["gyroscope"] = {"x": np.concatenate(gyr_x), "y": np.concatenate(gyr_y), "z": np.concatenate(gyr_z)}
        if mag_x:
            ml_sd["magnetometer"] = {"x": np.concatenate(mag_x), "y": np.concatenate(mag_y), "z": np.concatenate(mag_z)}
        if ml_sd:
            dur_est = sum(float(getattr(m, "duration_s", 1.0) or 1.0) for m in list(packets)[:12])
            ori = infer_device_orientation({"ml_sensor_data": ml_sd, "duration_s": max(dur_est, 1.0)}, max_points=90)
            if ori.get("available"):
                telemetry["device_orientation"] = ori["summary"]
    except Exception as exc:  # noqa: BLE001
        logger.debug("Multi-device orientation inference skipped: %s", exc)

    return telemetry


def estimate_delay_ms(
    ref: np.ndarray,
    sig: np.ndarray,
    sample_rate: int,
    max_lag_ms: float = 250.0,
) -> Tuple[float, float]:
    """
    Estimate the time lag (in milliseconds) of ``sig`` relative to ``ref`` via FFT
    normalized cross-correlation, clamped to ``±max_lag_ms``.
    Positive lag means ``sig`` arrives *after* ``ref``.
    Returns ``(lag_ms, peak_correlation)``.
    """
    n = min(ref.size, sig.size)
    if n < 16 or sample_rate <= 0:
        return 0.0, 0.0

    # Cap FFT analysis length to first 30 seconds for fast interactive response
    max_n = min(n, sample_rate * 30)
    a = np.asarray(ref[:max_n], dtype=np.float64)
    b = np.asarray(sig[:max_n], dtype=np.float64)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0, 0.0

    nfft = 1 << int(math.ceil(math.log2(2 * max_n - 1)))
    fa = np.fft.rfft(a, n=nfft)
    fb = np.fft.rfft(b, n=nfft)
    # Cross-correlation cc[k] = sum_n b[n + k] * a[n] -> positive k means b is delayed after a
    cc = np.fft.irfft(fb * np.conj(fa), n=nfft) / denom

    max_lag_samples = min(max_n - 1, max(1, int(round(max_lag_ms * sample_rate / 1000.0))))
    # Build lag vector [-max_lag_samples .. +max_lag_samples]
    pos_part = cc[: max_lag_samples + 1]
    neg_part = cc[-max_lag_samples:]
    window_cc = np.concatenate([neg_part, pos_part])
    peak_idx = int(np.argmax(np.abs(window_cc)))
    peak_corr = float(window_cc[peak_idx])
    lag_samples = float(peak_idx - max_lag_samples)

    # Sub-sample parabolic interpolation around peak
    if 0 < peak_idx < window_cc.size - 1:
        y0, y1, y2 = abs(window_cc[peak_idx - 1]), abs(window_cc[peak_idx]), abs(window_cc[peak_idx + 1])
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-12:
            delta = 0.5 * (y0 - y2) / d
            if -0.5 <= delta <= 0.5:
                lag_samples += delta

    lag_ms = (lag_samples / float(sample_rate)) * 1000.0
    return round(lag_ms, 3), round(peak_corr, 4)


def _envelope_bins(samples: np.ndarray, num_points: int) -> List[float]:
    if samples.size == 0:
        return [0.0] * num_points
    peak = float(np.max(np.abs(samples)))
    if peak <= 0:
        return [0.0] * num_points
    norm = np.abs(samples) / peak
    edges = np.linspace(0, norm.size, num_points + 1, dtype=np.int64)
    out: List[float] = []
    for i in range(num_points):
        s0, s1 = int(edges[i]), int(edges[i + 1])
        if s1 > s0:
            out.append(round(float(np.max(norm[s0:s1])), 4))
        elif s0 < norm.size:
            out.append(round(float(norm[s0]), 4))
        else:
            out.append(0.0)
    return out


def _dominant_freq_hz(samples: np.ndarray, rate: int) -> float:
    if samples.size < 32 or rate <= 0:
        return 0.0
    seg = np.asarray(samples[: min(samples.size, rate * 10)], dtype=np.float64)
    seg = seg - np.mean(seg)
    if np.allclose(seg, 0.0):
        return 0.0
    win = np.hanning(seg.size)
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(rate))
    if spec.size <= 1:
        return 0.0
    idx = int(np.argmax(spec[1:])) + 1
    return round(float(freqs[idx]), 2)


def extract_side_by_side_telemetry(
    items: Sequence[AudioPacketMetadata],
    stations: Sequence[str],
    start_epoch_s: float,
    end_epoch_s: float,
    waveform_points: int = 240,
    target_rate: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build the complete side-by-side aligned multi-device payload for the selected
    ``stations`` over ``[start_epoch_s, end_epoch_s]`` on a single shared UTC clock.
    """
    selected_sids = list(dict.fromkeys(str(s) for s in stations))
    matching_all = [
        m for m in items
        if m.station_id in selected_sids and m.end_epoch_s > start_epoch_s and m.epoch_s < end_epoch_s
    ]
    rate = choose_common_sample_rate(matching_all, requested_rate=target_rate, browser_safe=True)
    duration_s = max(0.0, end_epoch_s - start_epoch_s)

    strict = compute_strict_overlap(matching_all, selected_sids, start=start_epoch_s, end=end_epoch_s)
    rendered_arrays: Dict[str, np.ndarray] = {}
    channels_payload: List[Dict[str, Any]] = []

    for idx, sid in enumerate(selected_sids):
        st_pkts = sorted([m for m in matching_all if m.station_id == sid], key=lambda p: p.epoch_s)
        samples, cov, used = render_station_timeline(st_pkts, start_epoch_s, end_epoch_s, rate, norm="none")
        rendered_arrays[sid] = samples

        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
        rms_db = round(20.0 * math.log10(max(rms, 1e-7)), 2)
        peak = round(float(np.max(np.abs(samples))), 6) if samples.size else 0.0
        dom_hz = _dominant_freq_hz(samples, rate)
        peaks = _envelope_bins(samples, waveform_points)

        # Exact relative coverage spans within [0, duration_s]
        spans = []
        for p in st_pkts:
            s0 = max(0.0, p.epoch_s - start_epoch_s)
            s1 = min(duration_s, p.end_epoch_s - start_epoch_s)
            if s1 > s0:
                if spans and s0 <= spans[-1]["end_rel_s"] + 0.15:
                    spans[-1]["end_rel_s"] = round(max(spans[-1]["end_rel_s"], s1), 3)
                else:
                    spans.append({"start_rel_s": round(s0, 3), "end_rel_s": round(s1, 3)})

        devices = sorted({" ".join(x for x in (p.make, p.model) if x and x != "n/a") for p in st_pkts} - {""})
        native_rates = sorted({round(p.sample_rate_hz, 2) for p in st_pkts})
        aux = extract_packet_aux_telemetry(st_pkts)

        # Extract per-device ENF summary for simultaneous grid verification across phones
        enf_ch: Dict[str, Any] = {"available": False, "summary": {}}
        try:
            from .enf_engine import extract_enf_fluctuations
            if samples.size >= 64 and rate >= 110:
                enf_ch = extract_enf_fluctuations(samples, float(rate), max_points=90)
                if enf_ch.get("available"):
                    aux["enf"] = enf_ch["summary"]
        except Exception:  # noqa: BLE001
            pass

        # Default balanced pan across L (-0.8) .. R (+0.8) when >= 2 channels
        default_pan = 0.0 if len(selected_sids) == 1 else round(-0.8 + 1.6 * idx / (len(selected_sids) - 1), 2)

        channels_payload.append({
            "station_id": sid,
            "channel_index": idx,
            "default_label": f"Device {idx + 1} (St {sid})",
            "device": ", ".join(devices) or "RedVox Device",
            "api_version": st_pkts[0].api_version if st_pkts else "",
            "native_sample_rates": native_rates,
            "stream_sample_rate_hz": rate,
            "packet_count": used,
            "coverage_pct": round(cov * 100.0, 1),
            "coverage_spans": spans,
            "rms": round(rms, 6),
            "rms_db": rms_db,
            "peak": peak,
            "dominant_freq_hz": dom_hz,
            "default_pan": default_pan,
            "waveform_peaks": peaks,
            "telemetry": aux,
            "enf": enf_ch,
            "stream_url": (
                f"/api/audio/multidevice/channel_stream/?station_id={sid}"
                f"&start={start_epoch_s:.6f}&end={end_epoch_s:.6f}&rate={rate}"
            ),
            "packets": [p.to_dict() for p in st_pkts],
        })

    # Compute cross-correlation lags vs reference channel over strict overlap (or full window)
    cross_corr = []
    if len(selected_sids) >= 2:
        ref_sid = selected_sids[0]
        if strict:
            ov_start, ov_end = strict
            s0 = max(0, int(round((ov_start - start_epoch_s) * rate)))
            s1 = min(rendered_arrays[ref_sid].size, int(round((ov_end - start_epoch_s) * rate)))
        else:
            s0, s1 = 0, rendered_arrays[ref_sid].size
        ref_slice = rendered_arrays[ref_sid][s0:s1]
        for ch in channels_payload:
            sid = ch["station_id"]
            if sid == ref_sid:
                lag_ms, corr = 0.0, 1.0
            else:
                lag_ms, corr = estimate_delay_ms(ref_slice, rendered_arrays[sid][s0:s1], rate)
            ch["lag_vs_ref_ms"] = lag_ms
            ch["corr_vs_ref"] = corr
            cross_corr.append({
                "reference_station": ref_sid,
                "station_id": sid,
                "lag_ms": lag_ms,
                "correlation": corr,
            })

    strict_info = None
    if strict:
        ov_s, ov_e = strict
        strict_info = {
            "start_epoch_s": round(ov_s, 6),
            "end_epoch_s": round(ov_e, 6),
            "start_rel_s": round(ov_s - start_epoch_s, 3),
            "end_rel_s": round(ov_e - start_epoch_s, 3),
            "duration_s": round(ov_e - ov_s, 3),
            "duration_formatted": format_duration(ov_e - ov_s),
            "start_iso": _iso(ov_s),
            "end_iso": _iso(ov_e),
        }

    # Cross-device ENF simultaneity verification across overlapping phones
    cross_enf = []
    try:
        from .enf_engine import compute_cross_file_enf_correlation
        cross_enf = compute_cross_file_enf_correlation([
            {"filename": ch["default_label"], "metadata": {"station_id": ch["station_id"]}, "enf": ch.get("enf")}
            for ch in channels_payload
        ])
    except Exception:  # noqa: BLE001
        pass

    return {
        "start_epoch_s": round(start_epoch_s, 6),
        "end_epoch_s": round(end_epoch_s, 6),
        "start_iso": _iso(start_epoch_s),
        "end_iso": _iso(end_epoch_s),
        "display_start": _display_dt(start_epoch_s),
        "display_end": _display_dt(end_epoch_s),
        "duration_s": round(duration_s, 3),
        "duration_formatted": format_duration(duration_s),
        "sample_rate_hz": rate,
        "station_count": len(selected_sids),
        "station_ids": selected_sids,
        "strict_overlap": strict_info,
        "channels": channels_payload,
        "cross_correlation": cross_corr,
        "cross_device_enf": cross_enf,
    }


# ---------------------------------------------------------------------------------------------
# 4. Holistic Overlapping Merged Audio Export
# ---------------------------------------------------------------------------------------------


def _shift_signal(sig: np.ndarray, shift_samples: int) -> np.ndarray:
    """Shift signal in time without wrap-around (negative shift advances signal earlier)."""
    if shift_samples == 0 or sig.size == 0:
        return sig
    out = np.zeros_like(sig)
    if shift_samples > 0:
        if shift_samples < sig.size:
            out[shift_samples:] = sig[:-shift_samples]
    else:
        k = -shift_samples
        if k < sig.size:
            out[:-k] = sig[k:]
    return out


def merge_overlapping_audio(
    items: Sequence[AudioPacketMetadata],
    stations: Sequence[str],
    start: Any = None,
    end: Any = None,
    overlap_only: bool = True,
    mix_mode: str = "mono_mix",
    gains: Optional[Dict[str, float]] = None,
    pans: Optional[Dict[str, float]] = None,
    muted: Optional[Sequence[str]] = None,
    target_rate: Optional[int] = None,
    norm: str = "peak",
    align_delay: bool = False,
    channel_labels: Optional[Dict[str, str]] = None,
    gap_tolerance_s: float = 5.0,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Merge audio across multiple RedVox stations/devices into a single holistic audio file.

    When ``overlap_only=True`` (the default), strictly restricts the export to ONLY the
    exact overlapping timestamps where all active (unmuted) devices recorded simultaneously.

    Supported ``mix_mode`` values:
    - ``mono_mix``: single-channel holistic blend combining all active devices.
    - ``stereo_mix``: 2-channel constant-power stereo spatial mix honoring per-device pans.
    - ``multichannel``: N-channel synchronized WAV with one discrete channel per device
      (e.g. 4-channel quadraphonic WAV for 4 room corners).
    """
    gains = {str(k): float(v) for k, v in (gains or {}).items()}
    pans = {str(k): max(-1.0, min(1.0, float(v))) for k, v in (pans or {}).items()}
    muted_set = {str(s) for s in (muted or [])}
    labels = {str(k): str(v) for k, v in (channel_labels or {}).items()}

    requested = list(dict.fromkeys(str(s) for s in stations))
    if not requested:
        raise ValueError("Please select at least one RedVox station/device to export.")

    active_stations = [
        sid for sid in requested
        if sid not in muted_set and gains.get(sid, 1.0) > 0.0
    ]
    if not active_stations:
        raise ValueError("All selected channels are muted or have zero gain; unmute at least one device.")

    start_s = parse_time_param(start)
    end_s = parse_time_param(end)

    if overlap_only:
        strict = compute_strict_overlap(
            items, active_stations, start=start_s, end=end_s, gap_tolerance_s=gap_tolerance_s
        )
        if strict is None:
            # Build a helpful diagnostic explaining each station's time span
            spans_desc = []
            for sid in active_stations:
                st_pkts = [m for m in items if m.station_id == sid]
                if not st_pkts:
                    spans_desc.append(f"{sid}: no packets found")
                else:
                    spans_desc.append(f"{sid}: {_iso(min(p.epoch_s for p in st_pkts))} .. {_iso(max(p.end_epoch_s for p in st_pkts))}")
            raise ValueError(
                "No overlapping timestamps found across all active stations ("
                + "; ".join(spans_desc)
                + ")."
            )
        export_start, export_end = strict
    else:
        matching = [
            m for m in items
            if m.station_id in active_stations
            and (start_s is None or m.end_epoch_s > start_s)
            and (end_s is None or m.epoch_s < end_s)
        ]
        if not matching:
            raise ValueError("No audio data found for the selected stations in the requested time range.")
        export_start = start_s if start_s is not None else min(m.epoch_s for m in matching)
        export_end = end_s if end_s is not None else max(m.end_epoch_s for m in matching)
        if export_end <= export_start:
            raise ValueError("End timestamp must be strictly greater than start timestamp.")

    relevant_pkts = [
        m for m in items
        if m.station_id in active_stations and m.end_epoch_s > export_start and m.epoch_s < export_end
    ]
    rate = choose_common_sample_rate(relevant_pkts, requested_rate=target_rate, browser_safe=True)

    # Render each active station onto the exact common sample grid
    tracks: List[np.ndarray] = []
    track_rms: List[float] = []
    for sid in active_stations:
        st_pkts = [m for m in relevant_pkts if m.station_id == sid]
        arr, _, _ = render_station_timeline(st_pkts, export_start, export_end, rate, norm="none")
        tracks.append(arr)
        track_rms.append(float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) if arr.size else 0.0)

    n_samples = min(t.size for t in tracks)
    if n_samples == 0:
        raise ValueError("Overlapping window contains zero audio samples.")
    tracks = [t[:n_samples] for t in tracks]

    # Optional cross-correlation delay-and-sum alignment (compensates acoustic propagation delay)
    lags_ms: Dict[str, float] = {active_stations[0]: 0.0}
    if len(tracks) >= 2:
        ref = tracks[0]
        for i in range(1, len(tracks)):
            lag_ms, _ = estimate_delay_ms(ref, tracks[i], rate)
            lags_ms[active_stations[i]] = lag_ms
            if align_delay and abs(lag_ms) > 0.05:
                shift = -int(round(lag_ms * rate / 1000.0))
                tracks[i] = _shift_signal(tracks[i], shift)

    # Optional RMS matching across microphones at different room locations/heights
    if norm == "rms_match":
        nonzero_rms = [r for r in track_rms if r > 1e-7]
        target_rms = float(np.median(nonzero_rms)) if nonzero_rms else 0.1
        for i, r in enumerate(track_rms):
            if r > 1e-7:
                tracks[i] = tracks[i] * (target_rms / r)

    # Apply per-channel user gains
    for i, sid in enumerate(active_stations):
        g = gains.get(sid, 1.0)
        if abs(g - 1.0) > 1e-6:
            tracks[i] = tracks[i] * float(g)

    mix_mode = (mix_mode or "mono_mix").lower().strip()
    channel_map: List[Dict[str, Any]] = []
    n_active = len(active_stations)

    if mix_mode == "multichannel":
        # Shape: (n_samples, n_channels)
        stacked = np.column_stack(tracks).astype(np.float32)
        if norm in ("peak", "rms_match"):
            pk = float(np.max(np.abs(stacked)))
            if pk > 0:
                stacked = stacked * (0.98 / pk)
        pcm = to_pcm16(stacked)
        out_channels = n_active
        for i, sid in enumerate(active_stations):
            channel_map.append({
                "channel": i + 1,
                "station_id": sid,
                "label": labels.get(sid, f"Station {sid}"),
                "gain": gains.get(sid, 1.0),
                "lag_ms": lags_ms.get(sid, 0.0),
            })

    elif mix_mode == "stereo_mix":
        left = np.zeros(n_samples, dtype=np.float64)
        right = np.zeros(n_samples, dtype=np.float64)
        for i, sid in enumerate(active_stations):
            default_pan = 0.0 if n_active == 1 else (-0.8 + 1.6 * i / (n_active - 1))
            pan = pans.get(sid, default_pan)  # -1 (L) .. +1 (R)
            angle = (pan + 1.0) * (math.pi / 4.0)  # constant-power pan law
            l_gain = math.cos(angle)
            r_gain = math.sin(angle)
            left += tracks[i].astype(np.float64) * l_gain
            right += tracks[i].astype(np.float64) * r_gain
            channel_map.append({
                "station_id": sid,
                "label": labels.get(sid, f"Station {sid}"),
                "gain": gains.get(sid, 1.0),
                "pan": round(pan, 3),
                "lag_ms": lags_ms.get(sid, 0.0),
            })
        stereo = np.column_stack([left, right]) / max(1.0, math.sqrt(n_active))
        if norm in ("peak", "rms_match"):
            pk = float(np.max(np.abs(stereo)))
            if pk > 0:
                stereo = stereo * (0.98 / pk)
        pcm = to_pcm16(stereo.astype(np.float32))
        out_channels = 2

    else:
        # Default: 'mono_mix' — coherent holistic blend across all overlapping devices
        mix_mode = "mono_mix"
        blended = np.zeros(n_samples, dtype=np.float64)
        for i, sid in enumerate(active_stations):
            blended += tracks[i].astype(np.float64)
            channel_map.append({
                "station_id": sid,
                "label": labels.get(sid, f"Station {sid}"),
                "gain": gains.get(sid, 1.0),
                "lag_ms": lags_ms.get(sid, 0.0),
            })
        blended = blended / float(n_active)
        if norm in ("peak", "rms_match"):
            pk = float(np.max(np.abs(blended)))
            if pk > 0:
                blended = blended * (0.98 / pk)
        pcm = to_pcm16(blended.astype(np.float32))
        out_channels = 1

    buf = io.BytesIO()
    wavfile.write(buf, rate, pcm)
    wav_bytes = buf.getvalue()

    duration_s = n_samples / float(rate)
    dt_tag = datetime.fromtimestamp(export_start, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    st_tag = "-".join(active_stations[:4]) + (f"_plus{len(active_stations)-4}" if len(active_stations) > 4 else "")
    filename = f"redvox_merged_overlap_{st_tag}_{dt_tag}_{mix_mode}.wav"

    metadata = {
        "filename": filename,
        "mix_mode": mix_mode,
        "overlap_only": bool(overlap_only),
        "norm": norm,
        "align_delay": bool(align_delay),
        "sample_rate_hz": rate,
        "channels": out_channels,
        "num_samples": int(n_samples),
        "duration_s": round(duration_s, 3),
        "duration_formatted": format_duration(duration_s),
        "overlap_start_epoch_s": round(export_start, 6),
        "overlap_end_epoch_s": round(export_end, 6),
        "overlap_start_iso": _iso(export_start),
        "overlap_end_iso": _iso(export_end),
        "stations_included": active_stations,
        "stations_muted": [s for s in requested if s not in active_stations],
        "lags_ms": lags_ms,
        "channel_map": channel_map,
    }
    return wav_bytes, metadata


# ---------------------------------------------------------------------------------------------
# 5. Bulk Extraction & Download Archive Builder
# ---------------------------------------------------------------------------------------------


def build_bulk_export_zip_file(
    items: Sequence[AudioPacketMetadata],
    mode: str = "zip_wav",
    norm: str = "file",
    target_rate: Optional[int] = None,
    include_continuous: bool = False,
    gap_mode: str = "skip",
    dest_path: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """
    Stream-build a disk-backed ZIP64 archive containing bulk-extracted WAV files and/or raw
    RedVox packets in strict chronological order, accompanied by ``manifest.json`` and
    ``manifest.csv`` (and optionally full continuous per-station merged WAVs).

    Writing directly to disk with ``allowZip64=True`` avoids multi-GB RAM spikes when
    archiving an entire 24-hour day of `.rdvxm` + `.wav` + continuous merged WAVs.
    """
    ordered = sorted((m for m in items if m.duration_s > 0), key=lambda m: (m.epoch_s, m.station_id))
    if not ordered:
        raise ValueError("No audio files matched the selected filters for bulk download.")

    mode = (mode or "zip_wav").lower().strip()
    if dest_path is None:
        fd, tmp_name = tempfile.mkstemp(prefix="rv_bulk_", suffix=".zip", dir=str(audio_cache_dir()))
        os.close(fd)
        out_path = Path(tmp_name)
    else:
        out_path = Path(dest_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_entries: List[Dict[str, Any]] = []
    continuous_summary: Dict[str, Any] = {}

    with zipfile.ZipFile(str(out_path), mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for idx, meta in enumerate(ordered, start=1):
            ts_prefix = meta.dt.strftime("%Y-%m-%d_%H%M%S")
            stem = Path(meta.filename).stem
            base_name = f"{idx:04d}_{ts_prefix}_st-{meta.station_id}_{stem}"
            entry = meta.to_dict()
            entry["archive_index"] = idx

            if mode in ("zip_wav", "zip_both"):
                rate = target_rate
                if rate is None and meta.sample_rate_hz < MIN_BROWSER_AUDIO_SAMPLE_RATE:
                    rate = TARGET_RESAMPLE_RATE
                wav_bytes = packet_wav_bytes(meta, norm=norm, rate=rate)
                wav_arc = f"wav/{meta.year}/{meta.month:02d}/{base_name}.wav"
                zf.writestr(wav_arc, wav_bytes)
                entry["wav_archive_path"] = wav_arc

            if mode in ("zip_raw", "zip_both") and meta.file_path.exists():
                raw_arc = f"raw/{meta.year}/{meta.month:02d}/{meta.filename}"
                zf.write(str(meta.file_path), arcname=raw_arc)
                entry["raw_archive_path"] = raw_arc

            manifest_entries.append(entry)

        if include_continuous:
            by_station: Dict[str, List[AudioPacketMetadata]] = defaultdict(list)
            for m in ordered:
                by_station[m.station_id].append(m)
            for sid, st_pkts in sorted(by_station.items()):
                cont_path, cont_info = render_continuous_chronological_wav(
                    st_pkts, target_rate=target_rate, gap_mode=gap_mode, norm=norm
                )
                cont_arc = f"continuous/station_{sid}_continuous.wav"
                zf.write(str(cont_path), arcname=cont_arc)
                continuous_summary[sid] = {"archive_path": cont_arc, **cont_info}

        summary = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "export_mode": mode,
            "file_count": len(ordered),
            "stations": sorted({m.station_id for m in ordered}),
            "years": sorted({m.year for m in ordered}),
            "total_duration_s": round(sum(m.duration_s for m in ordered), 3),
            "total_duration_formatted": format_duration(sum(m.duration_s for m in ordered)),
            "continuous": continuous_summary,
            "files": manifest_entries,
        }
        zf.writestr("manifest.json", json.dumps(summary, indent=2))

        csv_buf = io.StringIO()
        fieldnames = [
            "archive_index", "station_id", "device", "api_version", "source",
            "timestamp_iso", "duration_s", "sample_rate_hz", "num_samples",
            "filename", "wav_archive_path", "raw_archive_path",
        ]
        writer = csv.DictWriter(csv_buf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for e in manifest_entries:
            writer.writerow(e)
        zf.writestr("manifest.csv", csv_buf.getvalue())

    return out_path, {
        "file_count": len(ordered),
        "stations": sorted({m.station_id for m in ordered}),
        "mode": mode,
        "continuous": continuous_summary,
    }


def build_bulk_export_zip(
    items: Sequence[AudioPacketMetadata],
    mode: str = "zip_wav",
    norm: str = "file",
    target_rate: Optional[int] = None,
    include_continuous: bool = False,
    gap_mode: str = "skip",
) -> Tuple[bytes, Dict[str, Any]]:
    """Backwards-compatible in-memory bytes wrapper around ``build_bulk_export_zip_file``."""
    zip_path, info = build_bulk_export_zip_file(
        items,
        mode=mode,
        norm=norm,
        target_rate=target_rate,
        include_continuous=include_continuous,
        gap_mode=gap_mode,
    )
    try:
        return zip_path.read_bytes(), info
    finally:
        try:
            zip_path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------
# 6. Realistic 2026 4-Corner Room Multi-Device Demo Array Generator (Optional User Action)
# ---------------------------------------------------------------------------------------------


def generate_demo_room_array(output_dir: Path, year: int = 2026) -> List[Path]:
    """
    Create 4 overlapping API 1000 (.rdvxm) packets recorded in ``year`` simulating 4 phones
    placed at the 4 corners of a room (NW Floor, NE Desk, SW Ceiling, SE Wall) profiling
    the same acoustic event with realistic propagation delays, distance attenuation, room
    corner resonances, barometer, accelerometer, and location telemetry.

    Includes a slight staggered start/end across corners so strict overlap trimming can
    also be visibly demonstrated!
    """
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rate = 8000.0
    base_dt = datetime(year, 6, 15, 14, 30, 0, tzinfo=timezone.utc)
    base_epoch_s = base_dt.timestamp()

    # Shared sound source timeline spanning 12 seconds at 8000 Hz:
    # A clean musical chord + pulsed low-frequency acoustic sweep + transient clap at t=4s & t=8s
    master_dur = 12.0
    n_master = int(rate * master_dur)
    t_master = np.arange(n_master, dtype=np.float64) / rate

    # Base room acoustic scene (pleasantly audible in browser!)
    f_sweep = 110.0 + 220.0 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t_master / 4.0))
    phase_sweep = 2.0 * np.pi * np.cumsum(f_sweep) / rate
    base_sig = (
        0.35 * np.sin(phase_sweep)
        + 0.20 * np.sin(2.0 * np.pi * 440.0 * t_master) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.5 * t_master))
        + 0.15 * np.sin(2.0 * np.pi * 660.0 * t_master) * np.exp(-0.5 * ((t_master - 6.0) / 2.0) ** 2)
    )
    # Add two sharp acoustic hand-clap impulses (for crisp cross-correlation delay detection!)
    for clap_t in (3.0, 7.5):
        env = np.exp(-np.maximum(0.0, t_master - clap_t) * 35.0) * (t_master >= clap_t)
        base_sig += 0.55 * env * np.sin(2.0 * np.pi * 1200.0 * (t_master - clap_t))

    corner_specs = [
        # (station_id, make, model, desc, start_offset_s, dur_s, delay_ms, gain, corner_freq_hz, pressure_kpa, alt_m)
        ("20260001", "Google", "Pixel 9 (NW Floor)", "Corner 1 - NW Floor Mic", 0.0, 10.0, 0.0, 0.90, 261.63, 101.32, 12.1),
        ("20260002", "Apple", "iPhone 16 (NE Desk)", "Corner 2 - NE Desk Mic", 1.0, 10.0, 6.5, 0.78, 329.63, 101.31, 13.0),
        ("20260003", "Samsung", "Galaxy S25 (SW Ceiling)", "Corner 3 - SW Ceiling Mic", 1.5, 9.5, 11.2, 0.65, 392.00, 101.29, 14.8),
        ("20260004", "Google", "Pixel 9 Pro (SE Wall)", "Corner 4 - SE Wall Mic", 0.5, 11.0, 14.8, 0.72, 523.25, 101.30, 13.6),
    ]

    rng = np.random.default_rng(2026)
    created: List[Path] = []

    for sid, make, model, desc, off_s, dur_s, delay_ms, gain, corner_hz, press_kpa, alt_m in corner_specs:
        pkt_start_s = base_epoch_s + off_s
        n_pkt = int(round(dur_s * rate))
        t_local = np.arange(n_pkt, dtype=np.float64) / rate
        # Sample master scene shifted by propagation delay
        t_src = off_s + t_local - (delay_ms / 1000.0)
        sig = np.interp(t_src, t_master, base_sig, left=0.0, right=0.0) * gain
        # Distinct subtle local corner tone so per-channel muting & soloing are immediately audible!
        sig += 0.14 * np.sin(2.0 * np.pi * corner_hz * t_local) * (0.4 + 0.6 * (np.sin(2.0 * np.pi * 1.0 * t_local) > 0))
        sig += rng.normal(0.0, 0.008, size=n_pkt)
        sig = np.clip(sig, -0.95, 0.95).astype(np.float32)

        pkt = WrappedRedvoxPacketM.new()
        pkt.set_api(1000.0)
        pkt.get_station_information().set_id(sid).set_uuid(f"demo-{sid}").set_make(make).set_model(model)
        pkt.get_timing_information().set_packet_start_mach_timestamp(pkt_start_s * 1e6)

        sensors = pkt.get_sensors()
        audio = sensors.new_audio()
        audio.set_sample_rate(rate).set_first_sample_timestamp(pkt_start_s * 1e6).set_sensor_description(desc)
        audio.get_samples().set_values(sig)

        # Barometer (10 Hz)
        n_aux = int(round(dur_s * 10))
        ts_aux = (pkt_start_s + np.arange(n_aux) / 10.0) * 1e6
        baro = sensors.new_pressure()
        baro.set_sensor_description(f"{desc} Barometer")
        baro.get_timestamps().set_timestamps(ts_aux)
        baro.get_samples().set_values(press_kpa + rng.normal(0.0, 0.003, size=n_aux))

        # Accelerometer (10 Hz)
        acc = sensors.new_accelerometer()
        acc.set_sensor_description(f"{desc} Accelerometer")
        acc.get_timestamps().set_timestamps(ts_aux)
        acc.get_x_samples().set_values(rng.normal(0.02, 0.015, size=n_aux))
        acc.get_y_samples().set_values(rng.normal(-0.01, 0.015, size=n_aux))
        acc.get_z_samples().set_values(9.81 + rng.normal(0.0, 0.02, size=n_aux))

        # Location (1 Hz)
        n_loc = max(1, int(round(dur_s)))
        ts_loc = (pkt_start_s + np.arange(n_loc)) * 1e6
        loc = sensors.new_location()
        loc.set_sensor_description(f"{desc} Location")
        loc.get_timestamps().set_timestamps(ts_loc)
        loc.get_latitude_samples().set_values(np.full(n_loc, 21.2969 + (int(sid[-1]) * 0.00002)))
        loc.get_longitude_samples().set_values(np.full(n_loc, -157.8171 + (int(sid[-1]) * 0.00002)))
        loc.get_altitude_samples().set_values(np.full(n_loc, alt_m))

        fname = f"{sid}_{int(round(pkt_start_s * 1e6))}.rdvxm"
        out_path = Path(pkt.write_compressed_to_file(str(output_dir), filename=fname))
        created.append(out_path)

    return created
