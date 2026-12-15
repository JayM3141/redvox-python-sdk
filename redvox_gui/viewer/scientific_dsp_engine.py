"""
Advanced Scientific Signal Processing, Statistical Audio Analysis & Multi-Microphone
Spatial Array Engine for the RedVox ML Platform.

Harnesses the gold-standard scientific packages installed alongside RedVox:
- ``quantum_inferno`` (dyadic Morse/Gabor CWT, Stockwell S-Transform, FFT/STFT)
- ``obspy`` (classic STA/LTA seismic/infrasound triggering)
- ``redpandas`` (time-frequency representations & coherence, with compatibility shim for
  ``quantum_inferno >= 1.1.3``)
- ``scipy.signal`` & ``numpy`` (GCC-PHAT reverberation-robust TDOA, MVDR adaptive
  beamforming for multi-phone acoustic unmasking, Bispectrum/Bicoherence non-linear
  phase-coupling detection, Cyclostationary Spectral Correlation Function, Wiener/MMSE
  enhancement, and Bayesian regime changepoint detection).
"""

from __future__ import annotations

import logging
import math
import sys
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import kurtosis, skew

logger = logging.getLogger(__name__)


def ensure_redpandas_quantum_inferno_compat() -> bool:
    """
    Install a lightweight runtime compatibility shim when ``redvox-pandas==1.5.1``
    attempts ``from quantum_inferno.utilities import log2epsilon`` against
    ``quantum_inferno>=1.1.3`` (where ``utilities`` was reorganized).
    """
    try:
        import quantum_inferno  # noqa: F401
        if "quantum_inferno.utilities" not in sys.modules:
            try:
                __import__("quantum_inferno.utilities")
            except ImportError:
                shim = types.ModuleType("quantum_inferno.utilities")
                shim.log2epsilon = lambda x: np.log2(np.maximum(np.asarray(x, dtype=np.float64), 1e-16))
                shim.EPSILON = 1e-16
                sys.modules["quantum_inferno.utilities"] = shim
                setattr(quantum_inferno, "utilities", shim)
        else:
            mod = sys.modules["quantum_inferno.utilities"]
            if not hasattr(mod, "log2epsilon"):
                mod.log2epsilon = lambda x: np.log2(np.maximum(np.asarray(x, dtype=np.float64), 1e-16))
        return True
    except Exception as e:  # noqa: BLE001
        logger.debug("quantum_inferno compat shim note: %s", e)
        return False


# ---------------------------------------------------------------------------------------------
# 1. Stage-0 Microsecond DSP Gate (SNR, Activity, Clipping, Bandwidth Regime)
# ---------------------------------------------------------------------------------------------


def evaluate_stage0_dsp_gate(samples: np.ndarray, sample_rate_hz: float) -> Dict[str, Any]:
    """
    Ultra-fast (<1 ms) Stage-0 signal quality & physical bandwidth gate used by
    the Intelligent ML Model Router before invoking heavy neural models.
    """
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz or 0.0)
    if x.size < 16 or sr <= 0:
        return {
            "pass_gate": False,
            "gated_reason": "empty_or_invalid_signal",
            "bandwidth_regime": "invalid",
            "rms_db": -120.0,
            "snr_db_est": -40.0,
            "crest_factor": 0.0,
            "clipping_ratio": 0.0,
            "is_speech_candidate": False,
            "is_transient_candidate": False,
        }

    x0 = x - np.mean(x)
    rms = float(np.sqrt(np.mean(x0 ** 2)))
    peak = float(np.max(np.abs(x0)))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    crest = peak / max(rms, 1e-9)
    clipping_ratio = float(np.mean(np.abs(x) >= 0.995))

    # Frame-level SNR estimate (90th percentile signal vs 15th percentile noise floor)
    n_sub = max(4, min(32, x0.size // 32))
    sub_rms = np.array([float(np.sqrt(np.mean(c ** 2))) for c in np.array_split(x0, n_sub)])
    noise_floor = max(float(np.percentile(sub_rms, 15)), 1e-9)
    sig_level = max(float(np.percentile(sub_rms, 90)), 1e-9)
    snr_db = 20.0 * math.log10(sig_level / noise_floor)

    # Bandwidth regime classification (physical basis for RedVox routing)
    if sr <= 800.0:
        regime = "infrasound"
    elif sr <= 24000.0:
        regime = "audible_standard"
    else:
        regime = "wideband_high_res"

    # Vocal-band & infrasound energy ratios via fast single FFT on capped segment
    seg = x0[: min(x0.size, max(256, int(sr * 4)))]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2 + 1e-18
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    total_e = float(np.sum(spec))
    infra_ratio = float(np.sum(spec[freqs < 20.0]) / total_e)
    vocal_ratio = float(np.sum(spec[(freqs >= 120.0) & (freqs <= 3600.0)]) / total_e)
    hf_ratio = float(np.sum(spec[freqs >= 3600.0]) / total_e)
    flatness = float(np.exp(np.mean(np.log(spec))) / max(float(np.mean(spec)), 1e-18))

    is_silent = rms_db < -62.0
    is_speech_candidate = (
        not is_silent
        and sr >= 4000.0
        and vocal_ratio >= 0.35
        and flatness < 0.45
    )
    is_transient_candidate = (not is_silent) and (crest >= 5.5 or snr_db >= 14.0)

    return {
        "pass_gate": not is_silent,
        "gated_reason": "near_silence_below_-62dbfs" if is_silent else "active_signal",
        "bandwidth_regime": regime,
        "sample_rate_hz": sr,
        "duration_s": round(float(x.size / sr), 4),
        "rms_db": round(rms_db, 2),
        "snr_db_est": round(snr_db, 2),
        "crest_factor": round(crest, 3),
        "clipping_ratio": round(clipping_ratio, 5),
        "infra_energy_ratio": round(infra_ratio, 4),
        "vocal_energy_ratio": round(vocal_ratio, 4),
        "high_freq_energy_ratio": round(hf_ratio, 4),
        "spectral_flatness": round(flatness, 5),
        "is_speech_candidate": bool(is_speech_candidate),
        "is_transient_candidate": bool(is_transient_candidate),
    }


# ---------------------------------------------------------------------------------------------
# 2. Time-Frequency Representations (quantum_inferno CWT, Stockwell S-Transform, CQT)
# ---------------------------------------------------------------------------------------------


def compute_cwt_morse_tfr(
    samples: np.ndarray,
    sample_rate_hz: float,
    order_number: float = 6.0,
    max_samples: int = 16384,
) -> Dict[str, Any]:
    """
    Compute dyadic Continuous Wavelet Transform (CWT) using RedVox's installed
    ``quantum_inferno`` library (with Scipy analytic wavelet fallback).
    Ideal for infrasound (0.05–20 Hz), blasts, seismic-acoustic waves, and transients.
    """
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz or 0.0)
    if x.size < 32 or sr <= 0:
        return {"engine": "empty", "peak_freq_hz": 0.0, "band_energies": [0.0] * 8, "tfr_entropy": 0.0}

    # Decimate gracefully if longer than max_samples to keep latency fast
    if x.size > max_samples:
        step = max(1, x.size // max_samples)
        x = x[::step]
        sr = sr / step
    x = x - np.mean(x)

    freqs_hz: Optional[np.ndarray] = None
    power_2d: Optional[np.ndarray] = None
    engine = "scipy_stft_wavelet_fallback"

    try:
        from quantum_inferno import styx_cwt

        t_s, f_hz, cwt_pow, _ = styx_cwt.cwt_chirp_from_sig(
            sig_wf=x,
            frequency_sample_rate_hz=sr,
            band_order_nth=order_number,
        )
        freqs_hz = np.asarray(f_hz, dtype=np.float64)
        power_2d = np.abs(np.asarray(cwt_pow, dtype=np.float64))
        if power_2d.ndim == 2 and power_2d.size > 0:
            engine = "quantum_inferno_cwt"
    except Exception as e:  # noqa: BLE001
        logger.debug("quantum_inferno CWT fallback engaged: %s", e)
        freqs_hz = None
        power_2d = None

    if power_2d is None or freqs_hz is None or power_2d.size == 0:
        nperseg = max(32, min(256, x.size // 2))
        f_hz, _, sxx = sp_signal.spectrogram(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        freqs_hz = np.asarray(f_hz, dtype=np.float64)
        power_2d = np.asarray(sxx, dtype=np.float64)

    power_2d = np.maximum(np.nan_to_num(power_2d, copy=False), 1e-18)
    mean_profile = np.mean(power_2d, axis=1)
    peak_idx = int(np.argmax(mean_profile))
    peak_freq = float(freqs_hz[min(peak_idx, freqs_hz.size - 1)]) if freqs_hz.size else 0.0

    # 8 octave/log-spaced scale energy bands normalized to unit sum
    splits = np.array_split(mean_profile, 8)
    band_raw = np.array([float(np.sum(s)) for s in splits], dtype=np.float64)
    band_sum = float(np.sum(band_raw)) + 1e-18
    band_energies = [round(float(v / band_sum), 5) for v in band_raw]

    # Normalized Shannon spectral-temporal entropy of TFR
    p_flat = power_2d.ravel()
    p_norm = p_flat / (float(np.sum(p_flat)) + 1e-18)
    tfr_entropy = float(-np.sum(p_norm * np.log(p_norm + 1e-18)) / max(math.log(p_norm.size), 1.0))

    return {
        "engine": engine,
        "effective_sample_rate_hz": round(sr, 2),
        "num_freq_bins": int(power_2d.shape[0]),
        "num_time_bins": int(power_2d.shape[1]),
        "peak_freq_hz": round(peak_freq, 3),
        "band_energies": band_energies,
        "tfr_entropy": round(tfr_entropy, 5),
        "max_power": round(float(np.max(power_2d)), 6),
    }


def compute_stockwell_tfr(
    samples: np.ndarray,
    sample_rate_hz: float,
    max_samples: int = 4096,
) -> Dict[str, Any]:
    """
    Compute Stockwell S-Transform time-frequency summary via ``quantum_inferno.styx_stx``
    (or adaptive Gaussian STFT fallback). Preserves absolute phase reference while giving
    frequency-dependent time resolution.
    """
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz or 0.0)
    if x.size < 32 or sr <= 0:
        return {"engine": "empty", "peak_freq_hz": 0.0, "spectral_concentration": 0.0}

    if x.size > max_samples:
        step = max(1, x.size // max_samples)
        x = x[::step]
        sr = sr / step
    x = x - np.mean(x)

    engine = "adaptive_stx_fallback"
    stx_pow: Optional[np.ndarray] = None
    f_hz: Optional[np.ndarray] = None
    try:
        from quantum_inferno import styx_stx

        # Use quantum_inferno's S-transform entry point if available
        if hasattr(styx_stx, "stx_complex_any_scale_pow2"):
            n_pow2 = 1 << int(math.floor(math.log2(max(32, x.size))))
            x2 = x[:n_pow2]
            t_s, f_arr, stx_mat, _ = styx_stx.stx_complex_any_scale_pow2(
                band_order_nth=3.0,
                sig_wf=x2,
                frequency_sample_rate_hz=sr,
            )
            f_hz = np.asarray(f_arr, dtype=np.float64)
            stx_pow = np.abs(np.asarray(stx_mat)) ** 2
            engine = "quantum_inferno_stockwell"
    except Exception as e:  # noqa: BLE001
        logger.debug("Stockwell styx_stx fallback: %s", e)

    if stx_pow is None or f_hz is None or stx_pow.size == 0:
        nperseg = max(32, min(128, x.size // 2))
        f_hz, _, stx_pow = sp_signal.spectrogram(x, fs=sr, window=("gaussian", max(4.0, nperseg / 6.0)), nperseg=nperseg)

    stx_pow = np.maximum(np.nan_to_num(stx_pow, copy=False), 1e-18)
    prof = np.mean(stx_pow, axis=1)
    peak_hz = float(f_hz[int(np.argmax(prof))]) if f_hz.size else 0.0
    # Spectral concentration (L4/L2^2 kurtosis-like sparsity of time-frequency energy)
    concentration = float(np.sum(stx_pow ** 2) / ((np.sum(stx_pow) ** 2) + 1e-18) * stx_pow.size)
    return {
        "engine": engine,
        "peak_freq_hz": round(peak_hz, 3),
        "spectral_concentration": round(concentration, 4),
    }


# ---------------------------------------------------------------------------------------------
# 3. Higher-Order Spectral Analysis (Bispectrum / Bicoherence) & Cyclostationary SCF
# ---------------------------------------------------------------------------------------------


def compute_bispectrum_bicoherence(
    samples: np.ndarray,
    sample_rate_hz: float,
    n_fft: int = 128,
) -> Dict[str, Any]:
    """
    Estimate squared bicoherence ``b^2(f1, f2) in [0, 1]`` across overlapping Welch segments.
    Because the bispectrum of any linear Gaussian noise process is identically zero, elevated
    bicoherence reliably detects non-linear quadratic phase coupling in:
      - Acoustic shockwaves / blasts / harmonic distortion
      - Rotating machinery & bearing defects
      - Synthetic neural vocoders (voice anti-spoofing cue!)
    """
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz or 0.0)
    if x.size < n_fft * 2 or sr <= 0:
        return {
            "mean_bicoherence": 0.0,
            "max_bicoherence": 0.0,
            "p95_bicoherence": 0.0,
            "nonlinear_phase_coupling_index": 0.0,
            "peak_bifreq_hz": [0.0, 0.0],
        }

    x = x - np.mean(x)
    hop = n_fft // 2
    n_seg = min(64, max(2, (x.size - n_fft) // hop + 1))
    win = np.hanning(n_fft)
    half = n_fft // 4  # f1 + f2 <= Nyquist/2 (principal triangle)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    B = np.zeros((half, half), dtype=np.complex128)
    P12 = np.zeros((half, half), dtype=np.float64)
    P3 = np.zeros((half, half), dtype=np.float64)

    f1_idx = np.arange(half)[:, None]
    f2_idx = np.arange(half)[None, :]
    f3_idx = f1_idx + f2_idx

    for k in range(n_seg):
        seg = x[k * hop : k * hop + n_fft]
        if seg.size < n_fft:
            break
        X = np.fft.rfft(seg * win)
        prod = X[f1_idx] * X[f2_idx]
        X3 = X[f3_idx]
        B += prod * np.conj(X3)
        P12 += np.abs(prod) ** 2
        P3 += np.abs(X3) ** 2

    denom = P12 * P3 + 1e-18
    bicoh = (np.abs(B) ** 2) / denom
    # Restrict to non-DC principal triangle f1 >= f2 >= 1
    mask = np.tril(np.ones((half, half), dtype=bool))
    mask[0, :] = False
    mask[:, 0] = False
    vals = np.clip(bicoh[mask], 0.0, 1.0)
    if vals.size == 0:
        return {
            "mean_bicoherence": 0.0,
            "max_bicoherence": 0.0,
            "p95_bicoherence": 0.0,
            "nonlinear_phase_coupling_index": 0.0,
            "peak_bifreq_hz": [0.0, 0.0],
        }

    masked_bicoh = np.where(mask, bicoh, -1.0)
    pi, pj = np.unravel_index(int(np.argmax(masked_bicoh)), masked_bicoh.shape)
    return {
        "mean_bicoherence": round(float(np.mean(vals)), 5),
        "max_bicoherence": round(float(np.max(vals)), 5),
        "p95_bicoherence": round(float(np.percentile(vals, 95)), 5),
        "nonlinear_phase_coupling_index": round(float(np.mean(vals > 0.35)), 5),
        "peak_bifreq_hz": [round(float(freqs[pi]), 2), round(float(freqs[pj]), 2)],
    }


def compute_cyclostationary_scf(
    samples: np.ndarray,
    sample_rate_hz: float,
    n_fft: int = 256,
) -> Dict[str, Any]:
    """
    Compute Envelope Modulation / Cyclostationary Spectral Correlation summary:
    extracts periodic modulation rates (cyclic frequencies ``alpha``) such as drone
    rotors, turbine blade-pass, bearing outer/inner race faults, and 3–8 Hz human
    syllabic speech rhythms even in low-SNR recordings.
    """
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz or 0.0)
    if x.size < n_fft * 2 or sr <= 0:
        return {
            "dominant_cyclic_hz": 0.0,
            "cyclic_peak_to_mean": 0.0,
            "syllabic_band_modulation": 0.0,
            "machinery_band_modulation": 0.0,
        }

    x = x - np.mean(x)
    # Hilbert analytic envelope squared -> modulation spectrum (equivalent to integrated SCF across carrier f)
    env = np.abs(sp_signal.hilbert(x[: min(x.size, int(sr * 8))])) ** 2
    env = env - np.mean(env)
    # Anti-aliased moving-average decimation of Hilbert envelope to ~200 Hz for sharp cyclic resolution in [0.5, 100] Hz
    decim = max(1, int(sr // 200.0))
    if decim > 1 and env.size > decim * 16:
        kernel = np.ones(decim, dtype=np.float64) / float(decim)
        env_smooth = np.convolve(env, kernel, mode="valid")
        env_ds = env_smooth[::decim]
        fs_env = sr / decim
    else:
        env_ds = env
        fs_env = sr

    if env_ds.size < 16:
        return {
            "dominant_cyclic_hz": 0.0,
            "cyclic_peak_to_mean": 0.0,
            "syllabic_band_modulation": 0.0,
            "machinery_band_modulation": 0.0,
        }

    spec = np.abs(np.fft.rfft(env_ds * np.hanning(env_ds.size))) ** 2 + 1e-18
    alphas = np.fft.rfftfreq(env_ds.size, d=1.0 / fs_env)
    valid = alphas >= 0.5
    if not np.any(valid):
        return {
            "dominant_cyclic_hz": 0.0,
            "cyclic_peak_to_mean": 0.0,
            "syllabic_band_modulation": 0.0,
            "machinery_band_modulation": 0.0,
        }

    v_spec = spec[valid]
    v_alpha = alphas[valid]
    total = float(np.sum(v_spec)) + 1e-18
    dom_alpha = float(v_alpha[int(np.argmax(v_spec))])
    p2m = float(np.max(v_spec) / (float(np.mean(v_spec)) + 1e-18))
    syllabic = float(np.sum(v_spec[(v_alpha >= 2.0) & (v_alpha <= 9.0)]) / total)
    machinery = float(np.sum(v_spec[(v_alpha >= 12.0) & (v_alpha <= 95.0)]) / total)

    return {
        "dominant_cyclic_hz": round(dom_alpha, 3),
        "cyclic_peak_to_mean": round(p2m, 3),
        "syllabic_band_modulation": round(syllabic, 4),
        "machinery_band_modulation": round(machinery, 4),
    }


# ---------------------------------------------------------------------------------------------
# 4. STA/LTA Triggering (ObsPy), Changepoint Detection & Acoustic Enhancement
# ---------------------------------------------------------------------------------------------


def compute_sta_lta_triggers(
    samples: np.ndarray,
    sample_rate_hz: float,
    sta_s: float = 0.25,
    lta_s: float = 2.0,
    threshold: float = 2.8,
) -> Dict[str, Any]:
    """
    Seismic/infrasound/acoustic STA/LTA transient trigger detector leveraging installed
    ``obspy.signal.trigger.classic_sta_lta`` (with exact NumPy cumulative-sum fallback).
    """
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz or 0.0)
    if x.size < 32 or sr <= 0:
        return {"engine": "empty", "max_sta_lta": 0.0, "trigger_count": 0, "triggers_s": []}

    x = x - np.mean(x)
    nsta = max(4, min(x.size // 4, int(round(sta_s * sr))))
    nlta = max(nsta * 2, min(x.size // 2, int(round(lta_s * sr))))
    if nlta >= x.size:
        nlta = max(8, x.size // 2)
        nsta = max(2, nlta // 4)

    engine = "numpy_sta_lta"
    cft: Optional[np.ndarray] = None
    try:
        from obspy.signal.trigger import classic_sta_lta

        cft = np.asarray(classic_sta_lta(x, nsta, nlta), dtype=np.float64)
        engine = "obspy_classic_sta_lta"
    except Exception:  # noqa: BLE001
        sq = np.concatenate([[0.0], np.cumsum(x ** 2)])
        sta = (sq[nsta:] - sq[:-nsta]) / float(nsta)
        lta = (sq[nlta:] - sq[:-nlta]) / float(nlta)
        pad_len = nlta - nsta
        cft = np.zeros(x.size, dtype=np.float64)
        valid_len = min(sta.size - pad_len, lta.size)
        if valid_len > 0:
            cft[nlta - 1 : nlta - 1 + valid_len] = sta[pad_len : pad_len + valid_len] / (lta[:valid_len] + 1e-18)

    cft = np.nan_to_num(cft, copy=False)
    above = cft >= threshold
    triggers: List[Dict[str, float]] = []
    in_trig = False
    t_start = 0
    for idx, flag in enumerate(above):
        if flag and not in_trig:
            in_trig = True
            t_start = idx
        elif not flag and in_trig:
            in_trig = False
            triggers.append({
                "start_s": round(t_start / sr, 3),
                "end_s": round(idx / sr, 3),
                "peak_ratio": round(float(np.max(cft[t_start:idx])), 3),
            })
    if in_trig:
        triggers.append({
            "start_s": round(t_start / sr, 3),
            "end_s": round(x.size / sr, 3),
            "peak_ratio": round(float(np.max(cft[t_start:])), 3),
        })

    return {
        "engine": engine,
        "max_sta_lta": round(float(np.max(cft)) if cft.size else 0.0, 3),
        "trigger_count": len(triggers),
        "triggers_s": triggers[:25],
    }


def compute_bayesian_changepoints(series: np.ndarray, window: int = 16, z_thresh: float = 3.0) -> List[int]:
    """Fast streaming mean/variance regime changepoint indices for audio envelopes or sensors."""
    arr = np.nan_to_num(np.asarray(series, dtype=np.float64), copy=False)
    if arr.size < window * 2 + 2:
        return []
    cps: List[int] = []
    last_cp = -window
    for i in range(window, arr.size - window):
        left = arr[i - window : i]
        right = arr[i : i + window]
        pooled_std = math.sqrt(0.5 * (float(np.var(left)) + float(np.var(right))) + 1e-12)
        z = abs(float(np.mean(right)) - float(np.mean(left))) / pooled_std
        if z >= z_thresh and (i - last_cp) >= window:
            cps.append(int(i))
            last_cp = i
    return cps


def enhance_audio_signal(
    samples: np.ndarray,
    sample_rate_hz: float,
    mode: str = "wiener_mmse",
    highpass_hz: float = 0.0,
    noise_floor_percentile: float = 15.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Statistical & neural-ready acoustic enhancement:
      - ``wiener_mmse``: Ephraim-Malah-style decision-directed Wiener spectral gain
      - ``spectral_gate``: Soft spectral noise-floor attenuation
      - ``wind_highpass``: Zero-phase 4th-order Butterworth high-pass wind rejection
    """
    x = np.nan_to_num(np.asarray(samples, dtype=np.float32), copy=False)
    sr = float(sample_rate_hz or 0.0)
    if x.size < 64 or sr <= 0:
        return x, {"mode": mode, "snr_gain_db_est": 0.0}

    out = x.astype(np.float64)
    if highpass_hz > 0.0 and highpass_hz < sr * 0.45:
        sos = sp_signal.butter(4, highpass_hz / (0.5 * sr), btype="highpass", output="sos")
        out = sp_signal.sosfiltfilt(sos, out)

    if mode in ("wiener_mmse", "spectral_gate"):
        nperseg = max(64, min(512, out.size // 2))
        f, t, Zxx = sp_signal.stft(out, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        mag = np.abs(Zxx)
        pwr = mag ** 2 + 1e-18
        noise_psd = np.percentile(pwr, noise_floor_percentile, axis=1, keepdims=True)
        if mode == "wiener_mmse":
            # Decision-directed a-priori SNR estimate (Ephraim-Malah style)
            alpha_dd = 0.85
            gain = np.ones_like(pwr)
            prev_post = np.maximum(pwr[:, 0:1] / (noise_psd + 1e-18) - 1.0, 0.0)
            for ti in range(pwr.shape[1]):
                post_snr = pwr[:, ti : ti + 1] / (noise_psd + 1e-18)
                prior_snr = alpha_dd * prev_post + (1.0 - alpha_dd) * np.maximum(post_snr - 1.0, 0.0)
                g = np.clip(prior_snr / (1.0 + prior_snr), 0.08, 1.0)
                gain[:, ti : ti + 1] = g
                prev_post = (g ** 2) * post_snr
            Z_enh = Zxx * gain
        else:
            ratio = pwr / (noise_psd + 1e-18)
            gain = np.clip((ratio - 1.2) / (ratio + 1e-6), 0.06, 1.0)
            Z_enh = Zxx * gain
        _, out_rec = sp_signal.istft(Z_enh, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        out = out_rec[: out.size]

    before_gate = evaluate_stage0_dsp_gate(x, sr)
    after_gate = evaluate_stage0_dsp_gate(out, sr)
    return out.astype(np.float32), {
        "mode": mode,
        "highpass_hz": highpass_hz,
        "snr_before_db": before_gate["snr_db_est"],
        "snr_after_db": after_gate["snr_db_est"],
        "snr_gain_db_est": round(after_gate["snr_db_est"] - before_gate["snr_db_est"], 2),
    }


# ---------------------------------------------------------------------------------------------
# 5. Spatial Multi-Phone Array Acoustics (GCC-PHAT, Coherence, MVDR Adaptive Beamforming)
# ---------------------------------------------------------------------------------------------


def estimate_gcc_phat_delay(
    sig_ref: np.ndarray,
    sig_other: np.ndarray,
    sample_rate_hz: float,
    max_delay_s: float = 0.25,
) -> Dict[str, float]:
    """
    Generalized Cross-Correlation with Phase Transform (GCC-PHAT) between two RedVox
    stations. Whitening the cross-power spectrum yields sharp delta-like peaks even in
    reverberant rooms where raw cross-correlation smears out.
    """
    a = np.nan_to_num(np.asarray(sig_ref, dtype=np.float64), copy=False)
    b = np.nan_to_num(np.asarray(sig_other, dtype=np.float64), copy=False)
    n = min(a.size, b.size)
    sr = float(sample_rate_hz or 0.0)
    if n < 32 or sr <= 0:
        return {"delay_s": 0.0, "delay_ms": 0.0, "gcc_phat_peak": 0.0}

    a = a[:n] - np.mean(a[:n])
    b = b[:n] - np.mean(b[:n])
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    SIG_A = np.fft.rfft(a, n=nfft)
    SIG_B = np.fft.rfft(b, n=nfft)
    R = SIG_A * np.conj(SIG_B)
    cc = np.fft.irfft(R / (np.abs(R) + 1e-12), n=nfft)

    max_shift = min(nfft // 2 - 1, max(1, int(round(max_delay_s * sr))))
    cc_shifted = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    peak_idx = int(np.argmax(np.abs(cc_shifted)))
    shift = peak_idx - max_shift
    # Parabolic subsample interpolation for microsecond TDOA precision
    if 0 < peak_idx < cc_shifted.size - 1:
        y0, y1, y2 = abs(cc_shifted[peak_idx - 1]), abs(cc_shifted[peak_idx]), abs(cc_shifted[peak_idx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            shift = shift + 0.5 * (y0 - y2) / denom

    delay_s = float(shift / sr)
    peak_val = float(np.abs(cc_shifted[peak_idx]))
    # Normalize relative to mean off-peak energy
    noise_rms = float(np.sqrt(np.mean(cc_shifted ** 2))) + 1e-12
    sharpness = min(1.0, peak_val / max(noise_rms * 8.0, 1e-9))
    return {
        "delay_s": round(delay_s, 6),
        "delay_ms": round(delay_s * 1000.0, 3),
        "gcc_phat_peak": round(float(sharpness), 4),
    }


def compute_magnitude_squared_coherence(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    sample_rate_hz: float,
) -> Dict[str, float]:
    """Magnitude-Squared Coherence (MSC) between two sensor channels or two RedVox stations."""
    a = np.nan_to_num(np.asarray(sig_a, dtype=np.float64), copy=False)
    b = np.nan_to_num(np.asarray(sig_b, dtype=np.float64), copy=False)
    n = min(a.size, b.size)
    if n < 32 or sample_rate_hz <= 0:
        return {"mean_msc": 0.0, "max_msc": 0.0, "peak_msc_hz": 0.0}
    nperseg = max(16, min(256, n // 2))
    freqs, Cxy = sp_signal.coherence(a[:n], b[:n], fs=sample_rate_hz, nperseg=nperseg)
    Cxy = np.clip(np.nan_to_num(Cxy, copy=False), 0.0, 1.0)
    idx = int(np.argmax(Cxy))
    return {
        "mean_msc": round(float(np.mean(Cxy)), 4),
        "max_msc": round(float(np.max(Cxy)), 4),
        "peak_msc_hz": round(float(freqs[idx]), 2),
    }


def mvdr_beamform_array(
    channels: Sequence[np.ndarray],
    sample_rate_hz: float,
    steering_delays_s: Optional[Sequence[float]] = None,
    diag_load: float = 1e-3,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Frequency-domain MVDR (Minimum Variance Distortionless Response) adaptive beamformer
    for multi-phone RedVox arrays (2–8+ devices). Steers a unity-gain acoustic beam toward
    the target delay vector (estimated via GCC-PHAT if omitted) while placing spatial nulls
    on competing directional noise/interferers ("cocktail-party acoustic unmasking").
    """
    if not channels:
        return np.zeros(0, dtype=np.float32), {"num_channels": 0}
    min_len = min(len(c) for c in channels)
    M = len(channels)
    if M == 1 or min_len < 64:
        arr = np.asarray(channels[0][:min_len], dtype=np.float32) if min_len > 0 else np.zeros(0, dtype=np.float32)
        return arr, {"num_channels": M, "method": "passthrough"}

    X = np.vstack([np.nan_to_num(np.asarray(c[:min_len], dtype=np.float64), copy=False) for c in channels])
    sr = float(sample_rate_hz)

    if steering_delays_s is None:
        delays = [0.0]
        for m in range(1, M):
            est = estimate_gcc_phat_delay(X[0], X[m], sr, max_delay_s=0.05)
            delays.append(est["delay_s"])
    else:
        delays = [float(d) for d in steering_delays_s[:M]]
        while len(delays) < M:
            delays.append(0.0)

    nperseg = max(64, min(512, min_len // 2))
    freqs, _, Z = sp_signal.stft(X, fs=sr, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    # Z shape: (M, F, T)
    F, T = Z.shape[1], Z.shape[2]
    Y = np.zeros((F, T), dtype=np.complex128)
    delays_arr = np.asarray(delays, dtype=np.float64)

    for fi in range(F):
        # Spatial covariance matrix R_f (M x M) with diagonal loading for stability
        Zf = Z[:, fi, :]  # (M, T)
        R = (Zf @ Zf.conj().T) / max(T, 1)
        tr = float(np.real(np.trace(R))) / M
        R_reg = R + np.eye(M) * max(diag_load * tr, 1e-8)
        # Steering vector d(f) = exp(-j * 2*pi*f * tau)
        d = np.exp(-2j * np.pi * freqs[fi] * delays_arr)
        try:
            R_inv_d = np.linalg.solve(R_reg, d)
            denom = np.vdot(d, R_inv_d)
            w = R_inv_d / (denom if abs(denom) > 1e-12 else M)
        except np.linalg.LinAlgError:
            w = d / M
        Y[fi, :] = w.conj().T @ Zf

    _, out = sp_signal.istft(Y, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    out = np.nan_to_num(out[:min_len], copy=False)
    pk = float(np.max(np.abs(out)))
    if pk > 1.0:
        out = out * (0.98 / pk)

    return out.astype(np.float32), {
        "num_channels": M,
        "method": "mvdr_adaptive_beamformer",
        "steering_delays_ms": [round(d * 1000.0, 3) for d in delays],
    }


# ---------------------------------------------------------------------------------------------
# 6. Unified Comprehensive Scientific Audio + Sensor Feature Vector
# ---------------------------------------------------------------------------------------------


def extract_comprehensive_dsp_features(
    audio_samples: np.ndarray,
    sample_rate_hz: float,
    sensor_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extract a rich, physically interpretable feature dictionary combining Stage-0 gate,
    statistical moments, CWT wavelet bands, Stockwell concentration, bispectrum/bicoherence,
    cyclostationary SCF, ObsPy STA/LTA, and auxiliary RedVox sensor statistics.
    """
    x = np.nan_to_num(np.asarray(audio_samples, dtype=np.float64), copy=False)
    gate = evaluate_stage0_dsp_gate(x, sample_rate_hz)
    cwt = compute_cwt_morse_tfr(x, sample_rate_hz)
    stx = compute_stockwell_tfr(x, sample_rate_hz)
    bicoh = compute_bispectrum_bicoherence(x, sample_rate_hz)
    scf = compute_cyclostationary_scf(x, sample_rate_hz)
    stalta = compute_sta_lta_triggers(x, sample_rate_hz)

    if x.size >= 8:
        x0 = x - np.mean(x)
        audio_kurt = float(kurtosis(x0, fisher=True, bias=False)) if np.std(x0) > 1e-12 else 0.0
        audio_skew = float(skew(x0, bias=False)) if np.std(x0) > 1e-12 else 0.0
        zcr = float(np.mean(np.abs(np.diff(np.signbit(x0))))) * (float(sample_rate_hz) / 2.0)
    else:
        audio_kurt, audio_skew, zcr = 0.0, 0.0, 0.0

    flat_numeric: Dict[str, float] = {
        "rms_db": float(gate["rms_db"]),
        "snr_db_est": float(gate["snr_db_est"]),
        "crest_factor": float(gate["crest_factor"]),
        "clipping_ratio": float(gate["clipping_ratio"]),
        "infra_energy_ratio": float(gate.get("infra_energy_ratio", 0.0)),
        "vocal_energy_ratio": float(gate.get("vocal_energy_ratio", 0.0)),
        "high_freq_energy_ratio": float(gate.get("high_freq_energy_ratio", 0.0)),
        "spectral_flatness": float(gate.get("spectral_flatness", 0.0)),
        "audio_kurtosis": round(audio_kurt, 4),
        "audio_skewness": round(audio_skew, 4),
        "zcr_hz": round(zcr, 2),
        "cwt_peak_freq_hz": float(cwt["peak_freq_hz"]),
        "cwt_tfr_entropy": float(cwt["tfr_entropy"]),
        "stockwell_peak_hz": float(stx["peak_freq_hz"]),
        "stockwell_concentration": float(stx["spectral_concentration"]),
        "bicoherence_mean": float(bicoh["mean_bicoherence"]),
        "bicoherence_max": float(bicoh["max_bicoherence"]),
        "bicoherence_p95": float(bicoh["p95_bicoherence"]),
        "nonlinear_coupling_idx": float(bicoh["nonlinear_phase_coupling_index"]),
        "cyclic_dominant_hz": float(scf["dominant_cyclic_hz"]),
        "cyclic_peak_to_mean": float(scf["cyclic_peak_to_mean"]),
        "syllabic_modulation": float(scf["syllabic_band_modulation"]),
        "machinery_modulation": float(scf["machinery_band_modulation"]),
        "sta_lta_max": float(stalta["max_sta_lta"]),
        "sta_lta_triggers": float(stalta["trigger_count"]),
    }
    for bi, val in enumerate(cwt.get("band_energies", [0.0] * 8)):
        flat_numeric[f"cwt_band_{bi}"] = float(val)

    # Fold in optional RedVox auxiliary sensor channels
    if isinstance(sensor_data, dict):
        for s_name in ("accelerometer", "gyroscope", "magnetometer"):
            sd = sensor_data.get(s_name)
            if isinstance(sd, dict) and all(k in sd for k in ("x", "y", "z")):
                xa = np.asarray(sd["x"], dtype=np.float64)
                ya = np.asarray(sd["y"], dtype=np.float64)
                za = np.asarray(sd["z"], dtype=np.float64)
                n = min(xa.size, ya.size, za.size)
                if n > 0:
                    mag = np.sqrt(xa[:n] ** 2 + ya[:n] ** 2 + za[:n] ** 2)
                    flat_numeric[f"{s_name}_mag_mean"] = round(float(np.mean(mag)), 5)
                    flat_numeric[f"{s_name}_mag_std"] = round(float(np.std(mag)), 5)
                    flat_numeric[f"{s_name}_mag_max"] = round(float(np.max(mag)), 5)
        for s_name in ("pressure", "temperature", "humidity", "light"):
            sd = sensor_data.get(s_name)
            arr = sd.get("samples") if isinstance(sd, dict) else sd
            if arr is not None:
                a = np.asarray(arr, dtype=np.float64)
                a = a[np.isfinite(a)]
                if a.size > 0:
                    flat_numeric[f"{s_name}_mean"] = round(float(np.mean(a)), 5)
                    flat_numeric[f"{s_name}_std"] = round(float(np.std(a)), 5)
                    flat_numeric[f"{s_name}_trend"] = round(
                        float(np.polyfit(np.arange(a.size), a, 1)[0]) if a.size > 2 else 0.0,
                        6,
                    )

    return {
        "stage0_gate": gate,
        "cwt": cwt,
        "stockwell": stx,
        "bispectrum": bicoh,
        "cyclostationary": scf,
        "sta_lta": stalta,
        "numeric_features": flat_numeric,
    }
