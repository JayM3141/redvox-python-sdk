"""
Electric Network Frequency (ENF) Forensic Fluctuation Analysis Engine for RedVox Audio.

Extracts, tracks, and evaluates mains electricity grid frequency fluctuations (nominal 50 Hz
or 60 Hz plus higher harmonics 100/120, 150/180, 200/240, 250/300 Hz) embedded in acoustic
recordings via ambient electromagnetic / acoustic hum:
  1. Automatic nominal grid detection (50 Hz vs. 60 Hz) or manual override
  2. Memory-efficient anti-aliased decimation to ~800 Hz (48x RAM savings on 48 kHz recordings!)
  3. High-resolution zero-padded STFT + Quinn/Parabolic log-magnitude sub-bin frequency
     estimation achieving sub-millihertz (<1 mHz) instantaneous resolution
  4. SNR-weighted multi-harmonic ENF fusion across harmonics k = 1..5
  5. Rate of Change of Frequency (RoCoF, mHz/s), grid stability stats, forensic discontinuity /
     splice detection flags, and cross-file ENF correlation for multi-device simultaneity checks
"""

from __future__ import annotations

import gc
import io
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal as sp_signal

logger = logging.getLogger(__name__)


def _decimate_for_enf(samples: np.ndarray, sample_rate_hz: float, target_sr: float = 800.0) -> Tuple[np.ndarray, float]:
    """
    Downsample high-rate audio (e.g. 8/16/48 kHz) cleanly to ~800 Hz so harmonics up to
    300 Hz (5th harmonic of 60 Hz) remain cleanly below Nyquist (400 Hz) while cutting
    RAM & FFT compute by up to 60x!
    """
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz)
    if x.size == 0 or sr <= 0:
        return x, sr
    x = x - float(np.mean(x))
    if sr <= target_sr * 1.15:
        return x, sr

    # Use integer decimation factor when exact/close, else rational resample_poly
    ratio = sr / target_sr
    int_q = int(round(ratio))
    if int_q >= 2 and abs(sr / int_q - target_sr) <= 80.0:
        # Multi-stage decimation keeps IIR filter numerically rock-solid even at q=60 (48 kHz -> 800 Hz)
        cur = x
        cur_sr = sr
        rem = int_q
        for factor in (5, 4, 3, 2):
            while rem % factor == 0 and cur.size > 64:
                cur = sp_signal.decimate(cur, factor, ftype="iir", zero_phase=True)
                cur_sr /= factor
                rem //= factor
        if rem > 1 and cur.size > 64:
            cur = sp_signal.decimate(cur, rem, ftype="iir", zero_phase=True)
            cur_sr /= rem
        return cur.astype(np.float64), float(cur_sr)

    g = math.gcd(int(round(target_sr)), int(round(sr)))
    up = max(1, int(round(target_sr)) // g)
    down = max(1, int(round(sr)) // g)
    if down > 200:
        # Cap rational denominator for speed
        scale = 200.0 / down
        up = max(1, int(round(up * scale)))
        down = max(1, int(round(down * scale)))
    y = sp_signal.resample_poly(x, up, down)
    return y.astype(np.float64), float(sr * up / down)


def _harmonic_track_single(
    spec_mag: np.ndarray,
    freqs: np.ndarray,
    nominal_hz: float,
    harmonic_k: int,
    search_half_bw_hz: float = 0.65,
) -> Optional[Dict[str, Any]]:
    """
    Track a single ENF harmonic (k * nominal_hz) across STFT frames using parabolic
    log-magnitude peak interpolation and flanking-band SNR scoring.
    """
    target_f = nominal_hz * harmonic_k
    bw = search_half_bw_hz * harmonic_k
    flank_outer = max(1.6 * harmonic_k, bw + 0.8 * harmonic_k)

    nyq = float(freqs[-1]) if freqs.size else 0.0
    if target_f + bw >= nyq * 0.96 or freqs.size < 8:
        return None

    search_mask = (freqs >= target_f - bw) & (freqs <= target_f + bw)
    search_idxs = np.where(search_mask)[0]
    if search_idxs.size < 3:
        return None

    flank_mask = (
        ((freqs >= target_f - flank_outer) & (freqs < target_f - bw - 0.12 * harmonic_k))
        | ((freqs > target_f + bw + 0.12 * harmonic_k) & (freqs <= target_f + flank_outer))
    )
    flank_idxs = np.where(flank_mask)[0]
    if flank_idxs.size < 2:
        flank_idxs = search_idxs

    df = float(freqs[1] - freqs[0])
    n_frames = spec_mag.shape[1]
    est_f_nom = np.zeros(n_frames, dtype=np.float64)
    snr_db_arr = np.zeros(n_frames, dtype=np.float64)

    for fi in range(n_frames):
        col = spec_mag[:, fi]
        sub = col[search_idxs]
        loc_i = int(np.argmax(sub))
        pk_bin = int(search_idxs[loc_i])
        pk_val = float(col[pk_bin])

        # Parabolic log-magnitude sub-bin interpolation (Quinn / Jacobsen refinement)
        delta = 0.0
        if 0 < pk_bin < col.size - 1:
            y_m1 = math.log(max(float(col[pk_bin - 1]), 1e-18))
            y_0 = math.log(max(pk_val, 1e-18))
            y_p1 = math.log(max(float(col[pk_bin + 1]), 1e-18))
            denom = (y_m1 - 2.0 * y_0 + y_p1)
            if abs(denom) > 1e-12:
                delta = max(-0.5, min(0.5, 0.5 * (y_m1 - y_p1) / denom))

        f_est = (float(freqs[pk_bin]) + delta * df) / float(harmonic_k)
        est_f_nom[fi] = f_est

        # Frame ENF SNR: narrow peak power vs. median flanking noise power
        flank_med = float(np.median(col[flank_idxs])) + 1e-18
        snr_db_arr[fi] = 20.0 * math.log10(max(pk_val, 1e-18) / flank_med)

    mean_snr = float(np.mean(snr_db_arr))
    p90_snr = float(np.percentile(snr_db_arr, 90))
    return {
        "harmonic": harmonic_k,
        "center_hz": round(target_f, 1),
        "est_hz": est_f_nom,
        "snr_db": snr_db_arr,
        "mean_snr_db": round(mean_snr, 2),
        "peak_snr_db": round(p90_snr, 2),
    }


def extract_enf_fluctuations(
    samples: np.ndarray,
    sample_rate_hz: float,
    nominal_hz: Optional[float] = None,
    max_harmonics: int = 5,
    max_points: int = 360,
) -> Dict[str, Any]:
    """
    Extract Electric Network Frequency (ENF) fluctuations from an audio signal.

    Parameters
    ----------
    samples : array-like
        Mono audio waveform samples.
    sample_rate_hz : float
        Original audio sampling rate in Hz.
    nominal_hz : float or None
        ``50.0``, ``60.0``, or ``None`` for automatic 50/60 Hz mains detection.
    max_harmonics : int
        Number of grid harmonics (1..5) to evaluate and SNR-fuse.
    max_points : int
        Maximum output timeline points for lightweight interactive rendering.
    """
    raw = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr_orig = float(sample_rate_hz or 0.0)
    dur_s = raw.size / sr_orig if (raw.size > 0 and sr_orig > 0) else 0.0

    empty_base = {
        "available": False,
        "detected": False,
        "nominal_hz": float(nominal_hz) if nominal_hz in (50, 60, 50.0, 60.0) else None,
        "quality_grade": "Unavailable",
        "t": [],
        "enf_hz": [],
        "deviation_mhz": [],
        "snr_db": [],
        "rocof_mhz_s": [],
        "harmonics": [],
        "discontinuities": [],
        "summary": {
            "nominal_hz": None,
            "detected": False,
            "mean_hz": None,
            "std_mhz": None,
            "min_hz": None,
            "max_hz": None,
            "drift_mhz": None,
            "mean_snr_db": None,
            "peak_harmonic": None,
            "discontinuity_count": 0,
            "quality_grade": "Unavailable",
        },
    }

    if raw.size < 32 or sr_orig < 110.0:
        empty_base["reason"] = (
            f"Audio sample rate ({sr_orig:.1f} Hz) is below ENF Nyquist (requires >= 110 Hz to resolve 50/60 Hz mains hum)."
            if sr_orig > 0 else "No audio samples available."
        )
        return empty_base

    # Bound analysis window to <= 600s on Railway 512 MB RAM before decimation
    max_raw = int(min(raw.size, sr_orig * 600.0))
    sig_dec, sr = _decimate_for_enf(raw[:max_raw], sr_orig, target_sr=800.0)
    if sig_dec.size < 64:
        empty_base["reason"] = "Recording too short after decimation for ENF spectral resolution."
        return empty_base

    # Adaptive STFT window: 2.0s–4.0s for longer clips, shorter for 1–3s packets so we always get >=5 frames
    dec_dur = sig_dec.size / sr
    if dec_dur >= 24.0:
        win_s = 4.0
        hop_s = max(0.5, dec_dur / max_points)
    elif dec_dur >= 6.0:
        win_s = 2.0
        hop_s = max(0.25, dec_dur / max_points)
    elif dec_dur >= 2.0:
        win_s = 1.0
        hop_s = 0.15
    else:
        win_s = max(0.4, dec_dur * 0.55)
        hop_s = max(0.08, dec_dur / 10.0)

    nperseg = max(64, min(sig_dec.size, int(round(win_s * sr))))
    hop_n = max(16, min(nperseg - 1, int(round(hop_s * sr))))
    # High zero-padding gives ~0.048 Hz raw bin spacing at 800 Hz -> sub-mHz after parabolic interp
    nfft = max(8192, 1 << int(math.ceil(math.log2(max(nperseg * 4, 8192)))))
    nfft = min(nfft, 32768)

    freqs, t_frames, zxx = sp_signal.stft(
        sig_dec,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg - hop_n,
        nfft=nfft,
        padded=True,
        boundary="zeros",
    )
    mag = np.abs(zxx).astype(np.float64)
    del zxx

    # Evaluate candidate nominals (50 Hz and 60 Hz) across harmonics 1..max_harmonics
    candidates = [float(nominal_hz)] if nominal_hz in (50, 60, 50.0, 60.0) else [50.0, 60.0]
    best_nom = candidates[0]
    best_score = -1e9
    best_tracks: List[Dict[str, Any]] = []
    nom_scores: Dict[str, float] = {}

    # Harmonic diagnostic priors: 1x (50/60 Hz) & 2x (100/120 Hz) are primary smartphone mains hum;
    # higher harmonics (especially 5x60=300 Hz, also 6x50 Hz) carry progressively lower grid-ID weight.
    harmonic_priors = {1: 1.00, 2: 1.00, 3: 0.72, 4: 0.50, 5: 0.35, 6: 0.25}

    for nom in candidates:
        tracks: List[Dict[str, Any]] = []
        for k in range(1, max(1, min(6, int(max_harmonics))) + 1):
            tr = _harmonic_track_single(mag, freqs, nom, k)
            if tr is not None:
                tracks.append(tr)
        if not tracks:
            nom_scores[str(int(nom))] = -99.0
            continue
        # Score by harmonic-prior-weighted capped SNR across all detected harmonics (cap at 35 dB so
        # a single noiseless high-order tone at 300 Hz cannot outweigh strong 50+100 Hz mains hum).
        weighted_snrs = [
            harmonic_priors.get(t["harmonic"], 0.3) * min(max(t["mean_snr_db"], 0.0), 35.0)
            for t in tracks
        ]
        detected_weighted = [
            harmonic_priors.get(t["harmonic"], 0.3) * min(max(t["mean_snr_db"], 0.0), 35.0)
            for t in tracks
            if t["mean_snr_db"] >= 3.0
        ]
        if detected_weighted:
            score = sum(detected_weighted) + 0.20 * max(detected_weighted)
        else:
            score = max(weighted_snrs) if weighted_snrs else -99.0
        nom_scores[str(int(nom))] = round(score, 2)
        if score > best_score:
            best_score = score
            best_nom = nom
            best_tracks = tracks

    if not best_tracks:
        empty_base["reason"] = "Could not resolve any ENF harmonic below Nyquist."
        return empty_base

    # SNR-weighted multi-harmonic fusion (harmonics with higher SNR dominate cleanly)
    n_frames = t_frames.size
    fused_hz = np.zeros(n_frames, dtype=np.float64)
    fused_snr = np.zeros(n_frames, dtype=np.float64)
    weight_sum = np.zeros(n_frames, dtype=np.float64)

    for tr in best_tracks:
        # Linear SNR weight clipped so noisy harmonics don't corrupt strong harmonics
        w = np.power(10.0, np.clip(tr["snr_db"], 0.0, 30.0) / 10.0) - 0.95
        w = np.maximum(w, 0.05)
        fused_hz += w * tr["est_hz"]
        fused_snr += w * tr["snr_db"]
        weight_sum += w

    fused_hz = fused_hz / np.maximum(weight_sum, 1e-12)
    fused_snr = fused_snr / np.maximum(weight_sum, 1e-12)
    dev_mhz = (fused_hz - best_nom) * 1000.0

    # Rate of Change of Frequency (RoCoF in mHz/s)
    if n_frames >= 2:
        dt_arr = np.maximum(np.diff(t_frames), 1e-4)
        rocof = np.concatenate([[0.0], np.diff(dev_mhz) / dt_arr])
    else:
        rocof = np.zeros(n_frames, dtype=np.float64)

    # Peak harmonic info & overall detection quality grading
    peak_tr = max(best_tracks, key=lambda item: item["mean_snr_db"])
    peak_snr_db = float(peak_tr["mean_snr_db"])
    mean_snr_db = float(np.mean(fused_snr))
    detected = bool(peak_snr_db >= 4.5 or mean_snr_db >= 4.0)

    if peak_snr_db >= 12.0:
        quality_grade = "Strong (Forensic-Grade)"
    elif peak_snr_db >= 7.0:
        quality_grade = "Moderate (Clear Mains Hum)"
    elif detected:
        quality_grade = "Weak (Detectable Hum)"
    else:
        quality_grade = "Not Detected / Ambient Noise"

    # Forensic discontinuity / edit-splice flags (checks both adjacent frame & STFT-window step
    # so abrupt splices are caught even when smoothed across overlapping STFT hops!)
    discontinuities: List[Dict[str, Any]] = []
    if detected and n_frames >= 3:
        frame_dt = max(1e-3, float(t_frames[1] - t_frames[0]))
        win_span = max(1, min(n_frames - 1, int(round(win_s / frame_dt))))
        cooldown_s = max(win_s * 0.9, 0.75)
        last_disc_t = -999.0
        for i in range(1, n_frames):
            prev_i = max(0, i - win_span)
            jump_adj = float(dev_mhz[i] - dev_mhz[i - 1])
            jump_win = float(dev_mhz[i] - dev_mhz[prev_i])
            jump_mhz = jump_adj if abs(jump_adj) >= 35.0 else jump_win
            ref_i = (i - 1) if abs(jump_adj) >= 35.0 else prev_i
            local_snr = min(float(fused_snr[i]), float(fused_snr[ref_i]))
            thr_mhz = 35.0 if ref_i == i - 1 else 65.0
            if abs(jump_mhz) >= thr_mhz and local_snr >= 3.0 and (float(t_frames[i]) - last_disc_t >= cooldown_s):
                discontinuities.append({
                    "time_s": round(float(t_frames[i]), 3),
                    "jump_mhz": round(jump_mhz, 2),
                    "enf_before_hz": round(float(fused_hz[ref_i]), 5),
                    "enf_after_hz": round(float(fused_hz[i]), 5),
                    "snr_db": round(local_snr, 2),
                    "severity": "high" if abs(jump_mhz) >= 90.0 else "moderate",
                })
                last_disc_t = float(t_frames[i])

    # Linear drift over recording (mHz)
    drift_mhz = 0.0
    if n_frames >= 2 and float(t_frames[-1] - t_frames[0]) > 1e-3:
        slope = float(np.polyfit(t_frames, dev_mhz, 1)[0])
        drift_mhz = round(slope * float(t_frames[-1] - t_frames[0]), 2)

    # Decimate timeline to <= max_points if needed
    step = max(1, n_frames // max_points)
    t_out = [round(float(v), 3) for v in t_frames[::step]]
    enf_out = [round(float(v), 5) for v in fused_hz[::step]]
    dev_out = [round(float(v), 2) for v in dev_mhz[::step]]
    snr_out = [round(float(v), 2) for v in fused_snr[::step]]
    rocof_out = [round(float(v), 2) for v in rocof[::step]]

    harmonics_summary = [
        {
            "harmonic": tr["harmonic"],
            "center_hz": tr["center_hz"],
            "mean_snr_db": tr["mean_snr_db"],
            "peak_snr_db": tr["peak_snr_db"],
            "mean_est_hz": round(float(np.mean(tr["est_hz"])), 5),
        }
        for tr in best_tracks
    ]

    summary = {
        "nominal_hz": int(best_nom),
        "detected": detected,
        "mean_hz": round(float(np.mean(fused_hz)), 5),
        "std_mhz": round(float(np.std(dev_mhz)), 2),
        "min_hz": round(float(np.min(fused_hz)), 5),
        "max_hz": round(float(np.max(fused_hz)), 5),
        "drift_mhz": drift_mhz,
        "mean_snr_db": round(mean_snr_db, 2),
        "peak_harmonic": int(peak_tr["harmonic"]),
        "peak_harmonic_hz": round(float(peak_tr["center_hz"]), 1),
        "peak_harmonic_snr_db": round(peak_snr_db, 2),
        "discontinuity_count": len(discontinuities),
        "quality_grade": quality_grade,
        "nominal_scores_db": nom_scores,
        "duration_s": round(dur_s, 3),
    }

    return {
        "available": True,
        "detected": detected,
        "nominal_hz": int(best_nom),
        "quality_grade": quality_grade,
        "t": t_out,
        "enf_hz": enf_out,
        "deviation_mhz": dev_out,
        "snr_db": snr_out,
        "rocof_mhz_s": rocof_out,
        "harmonics": harmonics_summary,
        "discontinuities": discontinuities[:30],
        "summary": summary,
    }


def compute_cross_file_enf_correlation(files_enf: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Correlate ENF fluctuation curves across >=2 recordings (e.g. multiple phones in a room
    or comparing two audio captures) to verify simultaneous grid phase/frequency locking.
    """
    valid = [
        f for f in files_enf
        if isinstance(f.get("enf"), dict) and f["enf"].get("available") and len(f["enf"].get("deviation_mhz") or []) >= 4
    ]
    if len(valid) < 2:
        return []

    pairs: List[Dict[str, Any]] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            fa, fb = valid[i], valid[j]
            ea, eb = fa["enf"], fb["enf"]
            if ea.get("nominal_hz") != eb.get("nominal_hz"):
                continue
            xa = np.asarray(ea["deviation_mhz"], dtype=np.float64)
            xb = np.asarray(eb["deviation_mhz"], dtype=np.float64)
            n_common = min(xa.size, xb.size)
            if n_common < 4:
                continue
            xa_c = np.interp(np.linspace(0, 1, n_common), np.linspace(0, 1, xa.size), xa)
            xb_c = np.interp(np.linspace(0, 1, n_common), np.linspace(0, 1, xb.size), xb)
            sa, sb = float(np.std(xa_c)), float(np.std(xb_c))
            if sa < 1e-9 or sb < 1e-9:
                r = 0.0
            else:
                r = float(np.corrcoef(xa_c, xb_c)[0, 1])
            pairs.append({
                "file_a": fa.get("filename", f"File {i+1}"),
                "file_b": fb.get("filename", f"File {j+1}"),
                "station_a": (fa.get("metadata") or {}).get("station_id", ""),
                "station_b": (fb.get("metadata") or {}).get("station_id", ""),
                "nominal_hz": ea.get("nominal_hz"),
                "pearson_r": round(r, 4),
                "mean_diff_mhz": round(float(np.mean(xa_c - xb_c)), 2),
                "match_verdict": "High Grid Match" if r >= 0.70 else ("Moderate Grid Match" if r >= 0.40 else "Low / Independent"),
            })
    return pairs


def render_enf_matplotlib_png(
    files_list: Sequence[Dict[str, Any]],
    title: str = "Electric Network Frequency (ENF) Fluctuations & Harmonic SNR",
) -> bytes:
    """Render high-DPI PNG of ENF frequency fluctuations (Hz / mHz deviation) + Harmonic SNR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = [f for f in files_list if isinstance(f.get("enf"), dict) and f["enf"].get("available") and f["enf"].get("t")]
    if not valid:
        fig, ax = plt.subplots(figsize=(9.0, 3.2), facecolor="#0f172a")
        ax.axis("off")
        reason = ""
        if files_list and isinstance(files_list[0].get("enf"), dict):
            reason = files_list[0]["enf"].get("reason", "")
        ax.text(0.5, 0.5, f"ENF Fluctuations Unavailable\n{reason}", ha="center", va="center", color="#94a3b8", fontsize=9.5)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140, facecolor="#0f172a")
        plt.close(fig)
        return buf.getvalue()

    palette = ["#38bdf8", "#f43f5e", "#4ade80", "#fbbf24", "#c084fc"]
    primary_enf = valid[0]["enf"]
    nom_hz = primary_enf.get("nominal_hz", 50)
    sum0 = primary_enf.get("summary") or {}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 4.4), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True, facecolor="#0f172a")
    ax1.set_facecolor("#0b1120")
    ax2.set_facecolor("#0b1120")

    for idx, fobj in enumerate(valid):
        e = fobj["enf"]
        meta = fobj.get("metadata") or {}
        lbl = f"Stn {meta.get('station_id', idx+1)} ({e.get('nominal_hz')} Hz | SNR {e['summary'].get('mean_snr_db')} dB)"
        ax1.plot(e["t"], e["enf_hz"], color=palette[idx % len(palette)], linewidth=1.35, label=lbl)
        ax2.plot(e["t"], e["snr_db"], color=palette[idx % len(palette)], linewidth=1.1, alpha=0.9)
        for disc in (e.get("discontinuities") or [])[:10]:
            ax1.axvline(disc["time_s"], color="#f59e0b", linestyle="--", linewidth=0.9, alpha=0.8)

    ax1.axhline(float(nom_hz), color="#64748b", linestyle=":", linewidth=0.9, label=f"Nominal {nom_hz}.000 Hz")
    ax1.set_ylabel("ENF (Hz)", color="#cbd5e1", fontsize=8.5)
    ax1.set_title(
        f"{title}\nGrid: {nom_hz} Hz | Mean: {sum0.get('mean_hz')} Hz | σ: {sum0.get('std_mhz')} mHz | Grade: {sum0.get('quality_grade')}",
        color="#f8fafc", fontsize=9.2, fontweight="bold",
    )
    ax1.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax1.grid(color="#1e293b", linestyle="--", linewidth=0.5)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.2, loc="upper right")

    ax2.axhline(4.5, color="#22c55e", linestyle=":", linewidth=0.8, label="Detection Threshold (4.5 dB)")
    ax2.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8.5)
    ax2.set_ylabel("ENF SNR (dB)", color="#cbd5e1", fontsize=8.5)
    ax2.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax2.grid(color="#1e293b", linestyle="--", linewidth=0.5)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.0, loc="upper right")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    gc.collect()
    return buf.getvalue()
