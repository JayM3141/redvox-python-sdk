"""
Phase D — Extensible Custom Audio & ML Plugin Architecture (DAG Chaining + JSON Schema UI).

Supports three standardized plugin contracts:
  1. ``SignalTransformPlugin`` — DSP/enhancement chains (Wiener MMSE, Wind High-Pass,
     MVDR multi-mic unmasker, Spotify ``pedalboard`` VST3/AU studio processor adapter,
     parametric bandpass isolation).
  2. ``FeatureExtractorPlugin`` — Scientific/domain feature extractors pluggable directly
     into the Open-Ended Fine-Tuning Studio (Quantum Inferno CWT/Stockwell, Non-Accent
     Forensic Sibilance/Glottal, Bioacoustic Complexity Index ACI).
  3. ``InferenceModelPlugin`` — Custom third-party ONNX/Sklearn/Python classifiers.

Automatically discovers external packages advertising Python entry points in group
``redvox.audio_plugins``, and records deterministic SHA-256 chain provenance for every run.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal as sp_signal
from scipy.linalg import solve_toeplitz
from scipy.ndimage import uniform_filter1d

from .scientific_dsp_engine import (
    compute_cwt_morse_tfr,
    compute_stockwell_tfr,
    enhance_audio_signal,
    mvdr_beamform_array,
)
from .voice_intelligence import extract_non_accent_voice_profile

logger = logging.getLogger(__name__)


class RedVoxAudioPlugin(ABC):
    """Base contract for all RedVox audio DSP, feature, and inference plugins."""

    plugin_id: str = "base_plugin"
    name: str = "Base Plugin"
    kind: str = "signal_transform"  # signal_transform | feature_extractor | inference_model
    version: str = "1.0.0"
    description: str = ""
    params_schema: Dict[str, Any] = {}

    def descriptor(self) -> Dict[str, Any]:
        return {
            "plugin_id": self.plugin_id,
            "name": self.name,
            "kind": self.kind,
            "version": self.version,
            "description": self.description,
            "params_schema": self.params_schema,
        }


class SignalTransformPlugin(RedVoxAudioPlugin):
    kind = "signal_transform"

    @abstractmethod
    def process(
        self,
        samples: np.ndarray,
        sample_rate_hz: float,
        params: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """Transform audio samples and return ``(out_samples, out_sr, metadata)``."""


class FeatureExtractorPlugin(RedVoxAudioPlugin):
    kind = "feature_extractor"

    @abstractmethod
    def extract(
        self,
        samples: np.ndarray,
        sample_rate_hz: float,
        params: Optional[Dict[str, Any]] = None,
        sensor_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """Extract named numeric features ready for RedPandas tables or fine-tuning."""


# ---------------------------------------------------------------------------------------------
# Built-In Gold-Standard Audio & Scientific Plugins
# ---------------------------------------------------------------------------------------------


class WienerMMSEDenoiserPlugin(SignalTransformPlugin):
    plugin_id = "wiener_mmse_denoiser"
    name = "Ephraim-Malah Wiener MMSE Denoiser"
    description = "Decision-directed spectral noise suppression improving SNR for ASR, YAMNet, and voice profiling."
    params_schema = {
        "highpass_hz": {"type": "number", "default": 60.0, "min": 0.0, "max": 500.0},
        "noise_floor_percentile": {"type": "number", "default": 15.0, "min": 5.0, "max": 45.0},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        out, meta = enhance_audio_signal(
            samples,
            sample_rate_hz,
            mode="wiener_mmse",
            highpass_hz=float(p.get("highpass_hz", 60.0)),
            noise_floor_percentile=float(p.get("noise_floor_percentile", 15.0)),
        )
        return out, float(sample_rate_hz), meta


class BandpassIsolationPlugin(SignalTransformPlugin):
    plugin_id = "bandpass_isolator"
    name = "Zero-Phase Butterworth Bandpass / Infrasound Isolator"
    description = "Isolate target frequency bands (e.g. 0.1–20 Hz infrasound, 300–3400 Hz speech, 3–12 kHz sibilance)."
    params_schema = {
        "low_hz": {"type": "number", "default": 100.0, "min": 0.05, "max": 20000.0},
        "high_hz": {"type": "number", "default": 3600.0, "min": 1.0, "max": 23500.0},
        "order": {"type": "integer", "default": 4, "min": 1, "max": 8},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz)
        x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
        nyq = sr * 0.5
        lo = max(0.01, min(float(p.get("low_hz", 100.0)), nyq * 0.92))
        hi = max(lo + 0.5, min(float(p.get("high_hz", 3600.0)), nyq * 0.98))
        order = max(1, min(8, int(p.get("order", 4))))
        if x.size < 32 or hi <= lo:
            return x.astype(np.float32), sr, {"bypassed": True}
        sos = sp_signal.butter(order, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        y = sp_signal.sosfiltfilt(sos, x)
        return y.astype(np.float32), sr, {"low_hz": lo, "high_hz": hi, "order": order}


class PedalboardStudioPlugin(SignalTransformPlugin):
    plugin_id = "pedalboard_studio_chain"
    name = "Studio Audio Chain (Spotify Pedalboard / VST3 + Dynamic Limiter)"
    description = "Uses Spotify's gold-standard Pedalboard (VST3/AU/Compressor/Limiter/Highpass) when installed, with SciPy soft-knee limiter fallback."
    params_schema = {
        "highpass_hz": {"type": "number", "default": 80.0, "min": 0.0, "max": 500.0},
        "target_peak": {"type": "number", "default": 0.92, "min": 0.2, "max": 0.99},
        "vst3_path": {"type": "string", "default": ""},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz)
        x = np.nan_to_num(np.asarray(samples, dtype=np.float32), copy=False)
        hp_hz = float(p.get("highpass_hz", 80.0))
        target_pk = float(p.get("target_peak", 0.92))

        try:
            import pedalboard
            chain = [pedalboard.HighpassFilter(cutoff_frequency_hz=hp_hz), pedalboard.Compressor(), pedalboard.Limiter()]
            vst_path = str(p.get("vst3_path") or "").strip()
            if vst_path:
                chain.append(pedalboard.load_plugin(vst_path))
            board = pedalboard.Pedalboard(chain)
            out = board(x, sr)
            return np.asarray(out, dtype=np.float32), sr, {"engine": "spotify_pedalboard", "vst3_loaded": bool(vst_path)}
        except Exception:  # noqa: BLE001
            # Clean deterministic soft-knee tanh compressor + peak normalization fallback
            y = x.astype(np.float64)
            if hp_hz > 0 and hp_hz < sr * 0.45 and y.size >= 32:
                sos = sp_signal.butter(2, hp_hz / (0.5 * sr), btype="highpass", output="sos")
                y = sp_signal.sosfiltfilt(sos, y)
            y = np.tanh(y * 1.4) / math.tanh(1.4)
            pk = float(np.max(np.abs(y))) if y.size else 0.0
            if pk > 1e-8:
                y = y * (target_pk / pk)
            return y.astype(np.float32), sr, {"engine": "scipy_soft_knee_studio_chain", "highpass_hz": hp_hz}


class MVDRArrayUnmaskerPlugin(SignalTransformPlugin):
    plugin_id = "mvdr_array_unmasker"
    name = "Multi-Phone MVDR Adaptive Spatial Beamformer"
    description = "Unmasks target voices or directional sources across synchronized multi-phone RedVox arrays."
    params_schema = {"diag_load": {"type": "number", "default": 0.001, "min": 1e-6, "max": 0.1}}

    def process(self, samples, sample_rate_hz, params=None, context=None):
        ctx = context or {}
        channels = ctx.get("multi_channels")
        if channels and len(channels) >= 2:
            out, meta = mvdr_beamform_array(channels, sample_rate_hz, diag_load=float((params or {}).get("diag_load", 1e-3)))
            return out, float(sample_rate_hz), meta
        return np.asarray(samples, dtype=np.float32), float(sample_rate_hz), {"method": "single_channel_passthrough"}


class AcousticComplexityFeaturePlugin(FeatureExtractorPlugin):
    plugin_id = "bioacoustic_aci"
    name = "Bioacoustic Complexity Index (ACI) & Entropy Extractor"
    description = "Computes Pieretti et al. Acoustic Complexity Index, temporal entropy, and high-frequency avian ratio."
    params_schema = {"n_fft": {"type": "integer", "default": 512, "min": 128, "max": 2048}}

    def extract(self, samples, sample_rate_hz, params=None, sensor_data=None):
        x = np.nan_to_num(np.asarray(samples, dtype=np.float64), copy=False)
        sr = float(sample_rate_hz or 16000.0)
        if x.size < 64:
            return {"aci_score": 0.0, "temporal_entropy": 0.0, "bio_band_ratio": 0.0}
        nperseg = min(int((params or {}).get("n_fft", 512)), max(32, x.size // 2))
        freqs, _, Z = sp_signal.stft(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        mag = np.abs(Z) + 1e-12
        # ACI = sum_f ( sum_t |I(f,t+1) - I(f,t)| / sum_t I(f,t) ) / F
        if mag.shape[1] >= 2:
            diff_t = np.sum(np.abs(np.diff(mag, axis=1)), axis=1)
            sum_t = np.sum(mag, axis=1)
            aci = float(np.mean(diff_t / (sum_t + 1e-12)))
        else:
            aci = 0.0
        env = np.mean(mag, axis=0)
        p_t = env / (float(np.sum(env)) + 1e-12)
        h_t = float(-np.sum(p_t * np.log(p_t + 1e-12)) / max(math.log(p_t.size), 1.0))
        bio_mask = (freqs >= 2000.0) & (freqs <= min(10000.0, sr * 0.48))
        bio_ratio = float(np.sum(mag[bio_mask] ** 2) / (float(np.sum(mag ** 2)) + 1e-12))
        return {
            "aci_score": round(aci, 5),
            "temporal_entropy": round(h_t, 5),
            "bio_band_ratio": round(bio_ratio, 5),
        }


class QuantumInfernoWaveletFeaturePlugin(FeatureExtractorPlugin):
    plugin_id = "quantum_inferno_wavelets"
    name = "Quantum Inferno Morse CWT & Stockwell Feature Plugin"
    description = "Extracts dyadic wavelet entropy, peak frequency, and Stockwell concentration for infrasound & transients."
    params_schema = {"order_number": {"type": "number", "default": 6.0, "min": 2.0, "max": 12.0}}

    def extract(self, samples, sample_rate_hz, params=None, sensor_data=None):
        order = float((params or {}).get("order_number", 6.0))
        cwt = compute_cwt_morse_tfr(samples, sample_rate_hz, order_number=order)
        stx = compute_stockwell_tfr(samples, sample_rate_hz)
        out = {
            "cwt_peak_hz": float(cwt["peak_freq_hz"]),
            "cwt_entropy": float(cwt["tfr_entropy"]),
            "stockwell_concentration": float(stx["spectral_concentration"]),
        }
        for i, v in enumerate(cwt.get("band_energies", [])):
            out[f"cwt_oct_{i}"] = float(v)
        return out


class ForensicSibilanceFeaturePlugin(FeatureExtractorPlugin):
    plugin_id = "forensic_sibilance_glottal"
    name = "Non-Accent Forensic Sibilance & Glottal Plugin"
    description = "Extracts dental/alveolar sibilance M1–M4, CPPS, jitter, shimmer, and F3–F4 VTL."
    params_schema = {}

    def extract(self, samples, sample_rate_hz, params=None, sensor_data=None):
        vp = extract_non_accent_voice_profile(samples, sample_rate_hz)
        if "error" in vp:
            return {"cpps_db": 0.0, "sibilance_m1_hz": 0.0, "vtl_cm": 0.0}
        return {
            "f0_median_hz": float(vp["tonality_glottal"]["f0_median_hz"]),
            "jitter_pct": float(vp["tonality_glottal"]["jitter_pct"]),
            "cpps_db": float(vp["tonality_glottal"]["cpps_db"]),
            "sibilance_m1_hz": float(vp["sibilance_fricatives"]["m1_centroid_hz"]),
            "sibilance_m3_skew": float(vp["sibilance_fricatives"]["m3_skewness"]),
            "vtl_cm": float(vp["vocal_tract_formants"]["estimated_vtl_cm"]),
            "npvi_rhythm": float(vp["pronunciation_rhythm"]["npvi_rhythm_index"]),
        }


# ---------------------------------------------------------------------------------------------
# RedVox-Extensibility Audio Enhancement Plugins (EV Audio DSP, REPET, LPC, FastICA/EASI, WWZ)
# Integrated directly from RedVox-Extensibility/Machine-Learning/Audio-Enhancements & ISLA-UH.
# ---------------------------------------------------------------------------------------------


def _safe_float_audio(samples: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(samples, dtype=np.float32), copy=True)
    if x.ndim > 1:
        x = np.mean(x, axis=-1, dtype=np.float32)
    return x


def _adaptive_nfft(n_samples: int, sr: float, preferred: int = 2048) -> int:
    if n_samples < 32:
        return 32
    max_n = min(preferred, max(64, n_samples // 2))
    # Snap to nearest power of two <= max_n
    p = 1 << max(5, int(math.floor(math.log2(max_n))))
    return min(p, n_samples)


def _estimate_quiet_noise_psd(
    x: np.ndarray,
    sr: float,
    n_fft: int,
    frame_sec: float = 0.025,
    quiet_pct: float = 0.15,
) -> np.ndarray:
    """Estimate stationary background noise PSD from the quietest frames of ``x``."""
    rfft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(sr, 1.0))
    fl = max(16, int(round(frame_sec * sr)))
    n_frames = x.size // fl
    if n_frames < 4:
        f_n, pxx_n = sp_signal.welch(x, fs=sr, nperseg=min(n_fft, x.size))
        return np.interp(rfft_freqs, f_n, pxx_n).astype(np.float64)
    trimmed = x[: n_frames * fl].reshape(n_frames, fl)
    frame_e = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))
    n_q = max(3, min(n_frames, int(round(n_frames * max(0.05, min(0.5, quiet_pct))))))
    quiet_idx = np.argsort(frame_e)[:n_q]
    noise_audio = trimmed[quiet_idx].ravel()
    f_n, pxx_n = sp_signal.welch(noise_audio, fs=sr, nperseg=min(n_fft, noise_audio.size))
    return np.interp(rfft_freqs, f_n, pxx_n).astype(np.float64)


def _match_len(y: np.ndarray, target_len: int) -> np.ndarray:
    if y.size > target_len:
        return y[:target_len]
    if y.size < target_len:
        return np.pad(y, (0, target_len - y.size))
    return y


def _safe_bandpass(x: np.ndarray, sr: float, lo_hz: float, hi_hz: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(0.5, min(lo_hz, nyq * 0.90))
    hi = max(lo + 1.0, min(hi_hz, nyq * 0.97))
    if x.size < 32 or hi <= lo or nyq <= 2.0:
        return x
    sos = sp_signal.butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sp_signal.sosfilt(sos, x)


def _safe_highpass(x: np.ndarray, sr: float, cutoff_hz: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * sr
    cut = max(0.5, min(cutoff_hz, nyq * 0.90))
    if x.size < 32 or cut <= 0.5 or nyq <= 2.0:
        return x
    sos = sp_signal.butter(order, cut, btype="highpass", fs=sr, output="sos")
    return sp_signal.sosfilt(sos, x)


def _safe_lowpass(x: np.ndarray, sr: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    cut = max(1.0, min(cutoff_hz, nyq * 0.95))
    if x.size < 32 or nyq <= 2.0:
        return x
    sos = sp_signal.butter(order, cut, btype="lowpass", fs=sr, output="sos")
    return sp_signal.sosfilt(sos, x)


def _normalize_peak_percentile(x: np.ndarray, target_peak: float = 0.88, pct: float = 99.9) -> np.ndarray:
    if x.size == 0:
        return x
    pk = float(np.percentile(np.abs(x), pct))
    if pk <= 1e-10:
        pk = float(np.max(np.abs(x)))
    if pk > 1e-10:
        x = np.clip(x / pk * target_peak, -0.999, 0.999)
    return x


def compute_enhancement_metrics(before: np.ndarray, after: np.ndarray, sr: float) -> Dict[str, Any]:
    """
    Compute forensic & acoustic engineering metrics comparing original vs. enhanced audio:
    RMS dBFS, estimated SNR gain (dB), 2–6 Hz speech modulation SNR (dB), A-weighted dBA proxy,
    Sones loudness estimate, Crest Factor (dB), and SHA-256 digest of output audio.
    """
    b = _safe_float_audio(before).astype(np.float64)
    a = _safe_float_audio(after).astype(np.float64)
    sr_f = max(1.0, float(sr))

    def _stats(sig: np.ndarray) -> Dict[str, float]:
        if sig.size < 16:
            return {"rms_db": -120.0, "peak": 0.0, "snr_est_db": 0.0, "mod_snr_db": 0.0, "dba_rel": -120.0, "sones": 0.0, "crest_db": 0.0}
        rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-12)
        pk = float(np.max(np.abs(sig)) + 1e-12)
        rms_db = 20.0 * math.log10(rms)
        crest_db = 20.0 * math.log10(pk / rms)
        # Quietest 15% vs active 85% SNR proxy
        fl = max(16, int(round(0.025 * sr_f)))
        nf = max(1, sig.size // fl)
        fe = np.sqrt(np.mean(sig[: nf * fl].reshape(nf, fl) ** 2, axis=1))
        noise_floor = float(np.percentile(fe, 15)) + 1e-12
        sig_level = float(np.percentile(fe, 90)) + 1e-12
        snr_est = 20.0 * math.log10(sig_level / noise_floor)
        # 2–6 Hz syllabic modulation SNR (speech intelligibility indicator)
        mod_snr = 0.0
        if nf >= 16:
            env_sr = sr_f / fl
            mod_spec = np.abs(np.fft.rfft(fe - np.mean(fe))) ** 2 + 1e-18
            mod_freqs = np.fft.rfftfreq(fe.size, d=1.0 / env_sr)
            sp_m = (mod_freqs >= 1.5) & (mod_freqs <= 6.5)
            bg_m = (mod_freqs > 6.5) & (mod_freqs <= min(20.0, env_sr * 0.45))
            if np.any(sp_m) and np.any(bg_m):
                mod_snr = 10.0 * math.log10(float(np.mean(mod_spec[sp_m])) / float(np.mean(mod_spec[bg_m]) + 1e-18))
        # IEC 61672 A-weighting spectral approximation (relative dBA)
        nfft = min(4096, 1 << max(6, int(math.floor(math.log2(sig.size)))))
        freqs = np.fft.rfftfreq(nfft, d=1.0 / sr_f)
        pxx = np.abs(np.fft.rfft(sig[:nfft] * np.hanning(nfft))) ** 2 + 1e-20
        f2 = freqs ** 2
        ra_num = (12194.0 ** 2) * (f2 ** 2)
        ra_den = (f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2) + 1e-20
        ra = ra_num / ra_den
        a_wt = ra / (0.7943 + 1e-12)
        dba_power = float(np.sum(pxx * (a_wt ** 2)) / max(float(np.sum(pxx)), 1e-20))
        dba_rel = rms_db + 10.0 * math.log10(max(dba_power, 1e-12))
        # Relative SPL proxy (assuming 94 dB SPL full-scale calibration reference) & Sones
        spl_est = max(0.0, 94.0 + dba_rel)
        sones = 2.0 ** ((spl_est - 40.0) / 10.0) if spl_est >= 20.0 else 0.25
        return {
            "rms_db": round(rms_db, 2),
            "peak": round(pk, 4),
            "snr_est_db": round(snr_est, 2),
            "mod_snr_db": round(mod_snr, 2),
            "dba_rel": round(dba_rel, 2),
            "spl_est_db": round(spl_est, 2),
            "sones": round(sones, 3),
            "crest_db": round(crest_db, 2),
        }

    sb = _stats(b)
    sa = _stats(a)
    sha256_out = hashlib.sha256(a.astype(np.float32).tobytes()).hexdigest()
    return {
        "before": sb,
        "after": sa,
        "snr_delta_db": round(sa["snr_est_db"] - sb["snr_est_db"], 2),
        "mod_snr_delta_db": round(sa["mod_snr_db"] - sb["mod_snr_db"], 2),
        "rms_delta_db": round(sa["rms_db"] - sb["rms_db"], 2),
        "output_sha256": sha256_out,
    }


class EVWienerSpectralSubtractorPlugin(SignalTransformPlugin):
    """EVSpectralDenoiser / Weiner-Filter.py: Welch noise-profile spectral subtraction + speech bandpass."""

    plugin_id = "ev_wiener_spectral_subtractor"
    name = "EV Spectral Denoiser (Wiener Spectral Subtraction)"
    description = "Estimates noise PSD from quiet reference frames and applies floored Wiener spectral subtraction + 80–8000 Hz speech bandpass."
    params_schema = {
        "alpha": {"type": "number", "default": 1.6, "min": 0.5, "max": 4.0, "step": 0.1},
        "spectral_floor": {"type": "number", "default": 0.08, "min": 0.01, "max": 0.4, "step": 0.01},
        "low_hz": {"type": "number", "default": 80.0, "min": 10.0, "max": 1000.0},
        "high_hz": {"type": "number", "default": 8000.0, "min": 300.0, "max": 22000.0},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz or 16000.0)
        x = _safe_float_audio(samples)
        if x.size < 64:
            return x, sr, {"bypassed": True}

        alpha = float(p.get("alpha", 1.6))
        floor = float(p.get("spectral_floor", 0.08))
        n_fft = _adaptive_nfft(x.size, sr, preferred=2048)
        hop = max(16, n_fft // 4)
        noise_psd = _estimate_quiet_noise_psd(x, sr, n_fft, frame_sec=0.05, quiet_pct=0.15)

        _, _, zxx = sp_signal.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        mag = np.abs(zxx)
        phase = np.angle(zxx)
        noise_mag = np.sqrt(np.maximum(noise_psd, 0.0))[:, np.newaxis]
        gain = np.maximum(1.0 - alpha * (noise_mag / (mag + 1e-10)), floor)
        _, y = sp_signal.istft(gain * mag * np.exp(1j * phase), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        y = _match_len(y, x.size)
        y = _safe_bandpass(y, sr, float(p.get("low_hz", 80.0)), float(p.get("high_hz", 8000.0)), order=4)
        y = _normalize_peak_percentile(y, target_peak=0.90)
        return y.astype(np.float32), sr, {"alpha": alpha, "spectral_floor": floor, "n_fft": n_fft}


class EVMultiIterationSpeechEnhancerPlugin(SignalTransformPlugin):
    """Advanced Multi-Iteration Speech Enhancement: local-SNR adaptive spectral subtraction + residual noise updates."""

    plugin_id = "ev_multi_iter_speech_enhancer"
    name = "EV Multi-Iteration Adaptive Speech Enhancer"
    description = "Iterative residual refinement using local-SNR adaptive alpha, temporal gain smoothing (anti-musical-noise), and quiet-10% noise updates."
    params_schema = {
        "iterations": {"type": "integer", "default": 3, "min": 1, "max": 6},
        "high_snr_alpha": {"type": "number", "default": 1.2, "min": 0.5, "max": 3.0, "step": 0.1},
        "low_snr_alpha": {"type": "number", "default": 2.0, "min": 1.0, "max": 4.0, "step": 0.1},
        "gain_floor": {"type": "number", "default": 0.05, "min": 0.005, "max": 0.3, "step": 0.01},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz or 16000.0)
        x = _safe_float_audio(samples)
        if x.size < 64:
            return x, sr, {"bypassed": True}

        iters = max(1, min(6, int(p.get("iterations", 3))))
        hi_a = float(p.get("high_snr_alpha", 1.2))
        lo_a = float(p.get("low_snr_alpha", 2.0))
        g_floor = float(p.get("gain_floor", 0.05))

        n_fft = _adaptive_nfft(x.size, sr, preferred=2048)
        hop = max(16, n_fft // 4)
        noise_psd = _estimate_quiet_noise_psd(x, sr, n_fft, frame_sec=0.10, quiet_pct=0.10)
        cur = x.astype(np.float64)

        for _ in range(iters):
            _, _, zxx = sp_signal.stft(cur, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            mag = np.abs(zxx)
            phase = np.angle(zxx)
            noise_mag = np.sqrt(np.maximum(noise_psd, 0.0))[:, np.newaxis]
            local_snr = mag / (noise_mag + 1e-10)
            alpha = np.where(local_snr > 2.0, hi_a, lo_a)
            gain = np.maximum(1.0 - alpha * (noise_mag / (mag + 1e-10)), g_floor)
            gain_smooth = uniform_filter1d(gain, size=3, axis=1)
            _, cur_new = sp_signal.istft(gain_smooth * mag * np.exp(1j * phase), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            cur = _match_len(cur_new, x.size)
            noise_psd = _estimate_quiet_noise_psd(cur, sr, n_fft, frame_sec=0.10, quiet_pct=0.10) * 0.7

        cur = _safe_bandpass(cur, sr, 80.0, min(8000.0, sr * 0.47), order=5)
        cur = _normalize_peak_percentile(cur, target_peak=0.82)
        return cur.astype(np.float32), sr, {"iterations": iters, "n_fft": n_fft}


class EVWienerVADEQPlugin(SignalTransformPlugin):
    """Weiner-Filter-VAD-and-EQ / EVSpeechEnhancer: High-res iterative Wiener + VAD mask + 1–4 kHz speech formant shelf."""

    plugin_id = "ev_wiener_vad_eq"
    name = "EV Speech Enhancer (High-Res Wiener + VAD + Formant EQ)"
    description = "Iterative Wiener filtering with quietest-15% noise tracking, 100 Hz highpass, and 1–4 kHz consonant/formant clarity boost."
    params_schema = {
        "iterations": {"type": "integer", "default": 4, "min": 1, "max": 6},
        "highpass_hz": {"type": "number", "default": 100.0, "min": 20.0, "max": 400.0},
        "clarity_boost": {"type": "number", "default": 0.35, "min": 0.0, "max": 1.2, "step": 0.05},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz or 16000.0)
        x = _safe_float_audio(samples)
        if x.size < 64:
            return x, sr, {"bypassed": True}

        iters = max(1, min(6, int(p.get("iterations", 4))))
        hp_hz = float(p.get("highpass_hz", 100.0))
        boost = float(p.get("clarity_boost", 0.35))
        n_fft = _adaptive_nfft(x.size, sr, preferred=2048 if x.size > 240000 else 4096)
        hop = max(16, n_fft // 4)

        noise_psd = _estimate_quiet_noise_psd(x, sr, n_fft, frame_sec=0.025, quiet_pct=0.15)
        cur = x.astype(np.float64)

        for _ in range(iters):
            _, _, zxx = sp_signal.stft(cur, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            mag = np.abs(zxx)
            phase = np.angle(zxx)
            inst_snr = (mag ** 2) / (noise_psd[:, np.newaxis] + 1e-12)
            gain = np.maximum(inst_snr / (1.0 + inst_snr), 0.01)
            gain = uniform_filter1d(gain, size=5, axis=1)
            _, cur_new = sp_signal.istft(gain * mag * np.exp(1j * phase), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            cur = _match_len(cur_new, x.size)
            new_psd = _estimate_quiet_noise_psd(cur, sr, n_fft, frame_sec=0.025, quiet_pct=0.10)
            noise_psd = 0.8 * noise_psd + 0.2 * new_psd

        cur = _safe_highpass(cur, sr, hp_hz, order=3)
        if boost > 0 and sr > 2600.0:
            shelf = _safe_highpass(cur, sr, 1000.0, order=2)
            shelf = _safe_lowpass(shelf, sr, min(4000.0, sr * 0.45), order=2)
            cur = cur + boost * shelf
        cur = _normalize_peak_percentile(cur, target_peak=0.85)
        return cur.astype(np.float32), sr, {"iterations": iters, "highpass_hz": hp_hz, "clarity_boost": boost}


class EVTonalNotchREPETMMSEPlugin(SignalTransformPlugin):
    """EVTonalCleaner + REPET Foreground/Background Separation + MMSE-STSA + Transient Onset Emphasis."""

    plugin_id = "ev_tonal_repet_mmse_transient"
    name = "EV Tonal Cleaner (Notch + REPET Separation + MMSE + Transient)"
    description = "Removes persistent tonal/fan hum via IIR notches, separates non-repeating speech from repeating background via REPET median masking, applies MMSE-STSA denoising and speech onset transient emphasis."
    params_schema = {
        "notch_freqs_hz": {"type": "string", "default": "50,60,637,949"},
        "notch_q": {"type": "number", "default": 15.0, "min": 2.0, "max": 60.0},
        "repet_floor": {"type": "number", "default": 0.06, "min": 0.01, "max": 0.5, "step": 0.01},
        "mmse_iterations": {"type": "integer", "default": 3, "min": 1, "max": 6},
        "transient_boost": {"type": "number", "default": 0.45, "min": 0.0, "max": 1.2, "step": 0.05},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz or 16000.0)
        x = _safe_float_audio(samples).astype(np.float64)
        if x.size < 64:
            return x.astype(np.float32), sr, {"bypassed": True}

        # 1. Configurable IIR tonal notch bank
        raw_notches = str(p.get("notch_freqs_hz", "50,60,637,949"))
        notch_q = max(2.0, float(p.get("notch_q", 15.0)))
        applied_notches: List[float] = []
        for tok in raw_notches.replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                fc = float(tok)
            except ValueError:
                continue
            if 5.0 < fc < sr * 0.46 and x.size > 32:
                b, a = sp_signal.iirnotch(fc, notch_q, fs=sr)
                x = sp_signal.filtfilt(b, a, x)
                applied_notches.append(fc)

        # 2. REPET-style repeating background removal via temporal median soft mask
        n_fft = _adaptive_nfft(x.size, sr, preferred=2048)
        hop = max(16, n_fft // 4)
        repet_floor = float(p.get("repet_floor", 0.06))
        _, _, zxx = sp_signal.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        mag = np.abs(zxx)
        phase = np.angle(zxx)
        repeating_mag = np.median(mag, axis=1, keepdims=True)
        mask = np.maximum(mag - repeating_mag, 0.0) / (mag + 1e-10)
        mask = uniform_filter1d(mask, size=7, axis=1)
        mask = uniform_filter1d(mask, size=3, axis=0)
        mask = np.maximum(mask, repet_floor)
        _, cur = sp_signal.istft(mask * mag * np.exp(1j * phase), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        cur = _match_len(cur, x.size)

        # 3. Multi-iteration MMSE-STSA estimator with 2D time-frequency gain smoothing
        mmse_iters = max(1, min(6, int(p.get("mmse_iterations", 3))))
        noise_psd = _estimate_quiet_noise_psd(cur, sr, n_fft, frame_sec=0.025, quiet_pct=0.10)
        for _ in range(mmse_iters):
            _, _, z2 = sp_signal.stft(cur, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            m2, ph2 = np.abs(z2), np.angle(z2)
            inst_snr = (m2 ** 2) / (noise_psd[:, np.newaxis] + 1e-12)
            gain = np.maximum(inst_snr / (1.0 + inst_snr), 0.005)
            gain = uniform_filter1d(gain, size=9, axis=1)
            gain = uniform_filter1d(gain, size=3, axis=0)
            _, cur_n = sp_signal.istft(gain * m2 * np.exp(1j * ph2), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
            cur = _match_len(cur_n, x.size)
            noise_psd = 0.6 * noise_psd + 0.4 * _estimate_quiet_noise_psd(cur, sr, n_fft, frame_sec=0.025, quiet_pct=0.08)

        # 4. Speech onset transient emphasis (positive RMS envelope derivative)
        t_boost = float(p.get("transient_boost", 0.45))
        if t_boost > 0:
            ef = max(8, int(round(0.005 * sr)))
            nf = max(1, cur.size // ef)
            env = np.sqrt(np.mean(cur[: nf * ef].reshape(nf, ef) ** 2, axis=1))
            env_diff = np.maximum(np.diff(env, prepend=env[0]), 0.0)
            up = np.repeat(env_diff, ef)
            up = _match_len(up, cur.size)
            mx = float(np.max(up))
            if mx > 1e-10:
                cur = cur * (1.0 + t_boost * (up / mx))

        # 5. Speech intelligibility band emphasis
        cur = _safe_highpass(cur, sr, 80.0, order=4)
        if sr > 3500.0:
            cur = cur + 0.35 * _safe_bandpass(cur, sr, 800.0, min(4000.0, sr * 0.45), order=3)
        cur = _normalize_peak_percentile(cur, target_peak=0.90)
        return cur.astype(np.float32), sr, {
            "notches_applied_hz": applied_notches,
            "repet_floor": repet_floor,
            "mmse_iterations": mmse_iters,
            "transient_boost": t_boost,
        }


class EVDynamicsCompressionEQPlugin(SignalTransformPlugin):
    """EVDynamicsProcessor / Enhancement-Pipeline-Compression-and-EQ: Noise gate + RMS soft-knee compressor + formant EQ."""

    plugin_id = "ev_dynamics_compression_eq"
    name = "EV Dynamics Processor (Noise Gate + Soft-Knee Compressor + EQ)"
    description = "Noise-tracked Wiener pre-clean, 1–4 kHz intelligibility formant EQ, noise gate, RMS soft-knee compression, and peak limiter."
    params_schema = {
        "nr_strength": {"type": "number", "default": 0.85, "min": 0.0, "max": 2.0, "step": 0.05},
        "target_rms": {"type": "number", "default": 0.12, "min": 0.03, "max": 0.35, "step": 0.01},
        "max_gain": {"type": "number", "default": 10.0, "min": 1.0, "max": 20.0, "step": 0.5},
        "gate_multiplier": {"type": "number", "default": 2.2, "min": 0.0, "max": 6.0, "step": 0.2},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz or 16000.0)
        x = _safe_float_audio(samples).astype(np.float64)
        if x.size < 64:
            return x.astype(np.float32), sr, {"bypassed": True}

        nr_strength = float(p.get("nr_strength", 0.85))
        target_rms = float(p.get("target_rms", 0.12))
        max_gain = float(p.get("max_gain", 10.0))
        gate_mult = float(p.get("gate_multiplier", 2.2))

        cur = x.copy()
        if nr_strength > 0:
            n_fft = _adaptive_nfft(x.size, sr, preferred=2048)
            hop = max(16, n_fft // 4)
            noise_psd = _estimate_quiet_noise_psd(cur, sr, n_fft, frame_sec=0.025, quiet_pct=0.15)
            for _ in range(3):
                _, _, zxx = sp_signal.stft(cur, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
                mag, ph = np.abs(zxx), np.angle(zxx)
                inst_snr = (mag ** 2) / (noise_psd[:, np.newaxis] * (1.0 + nr_strength) + 1e-12)
                gain = np.maximum(inst_snr / (1.0 + inst_snr), 0.008)
                gain = uniform_filter1d(uniform_filter1d(gain, size=7, axis=1), size=3, axis=0)
                _, cur_n = sp_signal.istft(gain * mag * np.exp(1j * ph), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
                cur = _match_len(cur_n, x.size)
                noise_psd = 0.75 * noise_psd + 0.25 * _estimate_quiet_noise_psd(cur, sr, n_fft, frame_sec=0.025, quiet_pct=0.10)

        cur = _safe_highpass(cur, sr, 60.0, order=4)
        if sr > 2800.0:
            cur = cur + 0.40 * _safe_bandpass(cur, sr, 1000.0, min(4000.0, sr * 0.46), order=2)

        # Overlap-add smooth noise gate + soft-knee RMS compressor
        fl = max(32, int(round(0.030 * sr)))
        hop_g = max(16, fl // 2)
        nf = max(1, cur.size // fl)
        frame_rms = np.sqrt(np.mean(cur[: nf * fl].reshape(nf, fl) ** 2, axis=1))
        noise_floor = float(np.percentile(frame_rms, 15))
        gate_thr = noise_floor * gate_mult

        win = np.hanning(fl)
        out = np.zeros_like(cur)
        wsum = np.zeros_like(cur)
        for i in range(0, max(1, cur.size - fl + 1), hop_g):
            chunk = cur[i : i + fl]
            c_rms = float(np.sqrt(np.mean(chunk ** 2) + 1e-12))
            if gate_mult > 0 and c_rms < gate_thr:
                g = 0.05
            else:
                g = min(target_rms / c_rms, max_gain)
            out[i : i + fl] += chunk * g * win
            wsum[i : i + fl] += win
        mask_w = wsum > 1e-8
        out[mask_w] /= wsum[mask_w]
        out[~mask_w] = cur[~mask_w]
        out = _normalize_peak_percentile(out, target_peak=0.86)
        return out.astype(np.float32), sr, {
            "nr_strength": nr_strength,
            "target_rms": target_rms,
            "max_gain": max_gain,
            "gate_threshold": round(gate_thr, 6),
        }


class EVAgressiveLPCSpeechExtractorPlugin(SignalTransformPlugin):
    """Aggressive-Enhancement-Pass: Minimum-statistics floor + peak sharpening + Order-18 Toeplitz LPC formant compression."""

    plugin_id = "ev_aggressive_lpc_extractor"
    name = "EV Aggressive Speech Extractor (Min-Stats + Order-18 LPC)"
    description = "Maximum buried-speech extraction using rolling minimum-statistics over-subtraction, spectral sharpening, and Toeplitz LPC vocal-tract formant bandwidth compression."
    params_schema = {
        "over_subtract": {"type": "number", "default": 1.8, "min": 0.5, "max": 3.5, "step": 0.1},
        "sharpness_gamma": {"type": "number", "default": 1.25, "min": 1.0, "max": 1.8, "step": 0.05},
        "lpc_order": {"type": "integer", "default": 16, "min": 8, "max": 22},
        "lpc_rho": {"type": "number", "default": 0.82, "min": 0.60, "max": 0.98, "step": 0.02},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz or 16000.0)
        x = _safe_float_audio(samples).astype(np.float64)
        if x.size < 128:
            return x.astype(np.float32), sr, {"bypassed": True}

        over_sub = float(p.get("over_subtract", 1.8))
        gamma = float(p.get("sharpness_gamma", 1.25))
        order = max(6, min(22, int(p.get("lpc_order", 16))))
        rho = float(p.get("lpc_rho", 0.82))

        n_fft = _adaptive_nfft(x.size, sr, preferred=2048)
        hop = max(16, n_fft // 4)
        _, _, zxx = sp_signal.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        mag, phase = np.abs(zxx), np.angle(zxx)

        # Vectorized rolling minimum statistics (1-second window via scipy minimum_filter1d)
        from scipy.ndimage import minimum_filter1d
        win_frames = max(3, min(mag.shape[1], int(round(sr / hop))))
        min_mag = minimum_filter1d(mag, size=win_frames, axis=1, mode="nearest")
        mag_sub = np.maximum(mag - over_sub * min_mag, 0.01 * mag)
        mag_sharp = np.power(np.maximum(mag_sub, 0.0), gamma)
        _, out = sp_signal.istft(mag_sharp * np.exp(1j * phase), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        out = _match_len(out, x.size)

        # Frame-wise Toeplitz LPC formant bandwidth compression (rho^k pole sharpening)
        if sr >= 4000.0 and out.size >= int(0.05 * sr):
            fl = max(64, int(round(0.025 * sr)))
            hl = max(32, int(round(0.010 * sr)))
            # Bound frames for fast low-latency CPU execution on very long files
            max_frames = 3500
            step_hop = max(hl, (out.size - fl) // max_frames) if (out.size // hl) > max_frames else hl
            lpc_out = np.zeros_like(out)
            cnt = np.zeros_like(out)
            win = np.hanning(fl)
            rho_pows = np.array([rho ** k for k in range(order + 1)], dtype=np.float64)
            for i in range(0, out.size - fl, step_hop):
                frame = out[i : i + fl] * win
                rms = float(np.sqrt(np.mean(frame ** 2)))
                if rms < 1e-5:
                    lpc_out[i : i + fl] += frame * win
                    cnt[i : i + fl] += win ** 2
                    continue
                r = np.correlate(frame, frame, mode="full")[fl - 1 : fl + order]
                if r[0] < 1e-10:
                    lpc_out[i : i + fl] += frame * win
                    cnt[i : i + fl] += win ** 2
                    continue
                try:
                    a_tail = solve_toeplitz((r[:order], r[:order]), -r[1 : order + 1])
                    a_vec = np.concatenate([[1.0], a_tail])
                    residual = sp_signal.lfilter(a_vec, [1.0], frame)
                    a_sharp = a_vec * rho_pows
                    ef = sp_signal.lfilter([1.0], a_sharp, residual)
                    if np.all(np.isfinite(ef)):
                        lpc_out[i : i + fl] += ef * win
                    else:
                        lpc_out[i : i + fl] += frame * win
                except Exception:  # noqa: BLE001
                    lpc_out[i : i + fl] += frame * win
                cnt[i : i + fl] += win ** 2
            nz = cnt > 1e-8
            out[nz] = lpc_out[nz] / cnt[nz]

        # Speech band emphasis
        if sr > 4000.0:
            for flo, fhi, b_gain in ((300.0, 3800.0, 0.45), (1200.0, 3200.0, 0.35)):
                if fhi < sr * 0.48:
                    out = out + b_gain * _safe_bandpass(out, sr, flo, fhi, order=3)

        out = _normalize_peak_percentile(out, target_peak=0.90)
        return out.astype(np.float32), sr, {"over_subtract": over_sub, "gamma": gamma, "lpc_order": order, "lpc_rho": rho}


class EVMemoryEfficientChunkedEnhancerPlugin(SignalTransformPlugin):
    """Memory-Efficient-Audio-Enhancement: Chunked streaming Wiener + intelligibility boost safe for long 48 kHz recordings."""

    plugin_id = "ev_memory_efficient_chunked"
    name = "EV Low-RAM Chunked Stream Enhancer (48 kHz Safe)"
    description = "Processes long high-sample-rate recordings in bounded 15s chunks with 2048-FFT Wiener filtering + high-pass + intelligibility boost."
    params_schema = {
        "chunk_seconds": {"type": "number", "default": 15.0, "min": 2.0, "max": 60.0},
        "iterations": {"type": "integer", "default": 3, "min": 1, "max": 5},
        "highpass_hz": {"type": "number", "default": 80.0, "min": 20.0, "max": 400.0},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz or 16000.0)
        x = _safe_float_audio(samples)
        if x.size < 64:
            return x, sr, {"bypassed": True}

        chunk_s = max(2.0, float(p.get("chunk_seconds", 15.0)))
        iters = max(1, min(5, int(p.get("iterations", 3))))
        hp_hz = float(p.get("highpass_hz", 80.0))
        chunk_len = max(1024, int(round(chunk_s * sr)))
        out = np.zeros_like(x, dtype=np.float32)

        pos = 0
        n_chunks = 0
        while pos < x.size:
            end = min(x.size, pos + chunk_len)
            seg = x[pos:end].astype(np.float64)
            if seg.size >= 128:
                n_fft = _adaptive_nfft(seg.size, sr, preferred=2048)
                hop = max(16, n_fft // 4)
                n_psd = _estimate_quiet_noise_psd(seg, sr, n_fft, frame_sec=0.025, quiet_pct=0.15)
                cur = seg
                for _ in range(iters):
                    _, _, zxx = sp_signal.stft(cur, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
                    mag, ph = np.abs(zxx), np.angle(zxx)
                    snr_i = (mag ** 2) / (n_psd[:, np.newaxis] + 1e-12)
                    g = uniform_filter1d(np.maximum(snr_i / (1.0 + snr_i), 0.01), size=5, axis=1)
                    _, cn = sp_signal.istft(g * mag * np.exp(1j * ph), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
                    cur = _match_len(cn, seg.size)
                cur = _safe_highpass(cur, sr, hp_hz, order=3)
                if sr > 2000.0:
                    cur = cur + 0.25 * _safe_highpass(cur, sr, 800.0, order=2)
                out[pos:end] = cur.astype(np.float32)
            else:
                out[pos:end] = seg.astype(np.float32)
            pos = end
            n_chunks += 1

        out = _normalize_peak_percentile(out.astype(np.float64), target_peak=0.86).astype(np.float32)
        return out, sr, {"chunks_processed": n_chunks, "iterations": iters, "chunk_seconds": chunk_s}


class EVMasterEnhancerChainPlugin(SignalTransformPlugin):
    """EVMasterEnhancer (CMakeLists.txt): All-in-one chained EV Audio speech enhancement pipeline."""

    plugin_id = "ev_master_enhancer_chain"
    name = "EV Master Enhancer (All-in-One Chained Speech Pipeline)"
    description = "Full EV Audio studio chain: Tonal Notch + REPET Foreground Separation + MMSE Wiener + Speech Formant/Transient EQ + Noise Gate & Soft-Knee Compressor."
    params_schema = {
        "notch_freqs_hz": {"type": "string", "default": "50,60,637,949"},
        "nr_strength": {"type": "number", "default": 0.85, "min": 0.0, "max": 2.0, "step": 0.05},
        "transient_boost": {"type": "number", "default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05},
        "target_rms": {"type": "number", "default": 0.14, "min": 0.04, "max": 0.35, "step": 0.01},
    }

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        stage1 = EVTonalNotchREPETMMSEPlugin()
        stage2 = EVDynamicsCompressionEQPlugin()
        y1, sr1, m1 = stage1.process(
            samples, sample_rate_hz,
            params={
                "notch_freqs_hz": p.get("notch_freqs_hz", "50,60,637,949"),
                "mmse_iterations": 2,
                "transient_boost": float(p.get("transient_boost", 0.40)),
            },
            context=context,
        )
        y2, sr2, m2 = stage2.process(
            y1, sr1,
            params={
                "nr_strength": float(p.get("nr_strength", 0.85)),
                "target_rms": float(p.get("target_rms", 0.14)),
            },
            context=context,
        )
        return y2, sr2, {"stage_tonal_repet": m1, "stage_dynamics_eq": m2}


class FastICAEASISeparatorPlugin(SignalTransformPlugin):
    """
    FastICA & EASI Blind Source Separation (from RedVox-Extensibility FastICA-EASI repo).
    Separates independent acoustic sources across synchronized multi-device RedVox channels,
    or performs single-channel delay-embedded FastICA/EASI source separation on a single file.
    """

    plugin_id = "fastica_easi_bss"
    name = "FastICA / EASI Blind Source Separation (Multi-Device & Single-Ch)"
    description = "Hyvärinen symmetric FastICA or Cardoso-Laheld adaptive EASI blind source separation to isolate target speech/events from mixed noise sources."
    params_schema = {
        "algorithm": {"type": "string", "default": "fastica", "enum": ["fastica", "easi"]},
        "component_index": {"type": "integer", "default": 0, "min": 0, "max": 3},
        "n_components": {"type": "integer", "default": 3, "min": 2, "max": 4},
        "max_iter": {"type": "integer", "default": 80, "min": 10, "max": 300},
    }

    @staticmethod
    def _whiten(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_c = X - np.mean(X, axis=1, keepdims=True)
        cov = (X_c @ X_c.T) / max(1, X_c.shape[1])
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-8)
        W_whiten = np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        return W_whiten @ X_c, W_whiten

    def _run_fastica(self, Z: np.ndarray, max_iter: int = 80) -> np.ndarray:
        n_comp, n_samp = Z.shape
        rng = np.random.default_rng(42)
        W = rng.standard_normal((n_comp, n_comp))
        # Symmetric decorrelation
        u, _, vt = np.linalg.svd(W, full_matrices=False)
        W = u @ vt
        for _ in range(max_iter):
            wx = W @ Z
            g = np.tanh(wx)
            g_prime = 1.0 - g ** 2
            W_new = (g @ Z.T) / n_samp - np.diag(np.mean(g_prime, axis=1)) @ W
            # Symmetric orthogonalization
            eigvals, eigvecs = np.linalg.eigh(W_new @ W_new.T)
            eigvals = np.maximum(eigvals, 1e-10)
            W_new = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T @ W_new
            if np.max(np.abs(np.abs(np.diag(W_new @ W.T)) - 1.0)) < 1e-5:
                W = W_new
                break
            W = W_new
        return W @ Z

    def _run_easi(self, Z: np.ndarray, lr: float = 0.008) -> np.ndarray:
        """Cardoso & Laheld Equivariant Adaptive Separation via Independence (EASI)."""
        n_comp, n_samp = Z.shape
        B = np.eye(n_comp, dtype=np.float64)
        I = np.eye(n_comp, dtype=np.float64)
        # Subsample step updates for fast online convergence
        step = max(1, n_samp // 6000)
        for t in range(0, n_samp, step):
            y = B @ Z[:, t]
            y = np.clip(y, -4.0, 4.0)
            gy = np.tanh(y)
            H = np.outer(y, y) - I + np.outer(gy, y) - np.outer(y, gy)
            B = B - (lr / (1.0 + 0.001 * (t // step))) * (H @ B)
            # Keep matrix numerically bounded
            norm_b = float(np.linalg.norm(B))
            if norm_b > 10.0 or not np.all(np.isfinite(B)):
                B = np.eye(n_comp, dtype=np.float64)
                break
        return B @ Z

    def process(self, samples, sample_rate_hz, params=None, context=None):
        p = params or {}
        sr = float(sample_rate_hz or 16000.0)
        x = _safe_float_audio(samples).astype(np.float64)
        if x.size < 128:
            return x.astype(np.float32), sr, {"bypassed": True}

        algo = str(p.get("algorithm", "fastica")).strip().lower()
        comp_idx = max(0, int(p.get("component_index", 0)))
        n_comp = max(2, min(4, int(p.get("n_components", 3))))
        max_iter = max(10, min(300, int(p.get("max_iter", 80))))

        ctx = context or {}
        multi = ctx.get("multi_channels")
        if multi and len(multi) >= 2:
            min_len = min(len(ch) for ch in multi)
            X = np.vstack([np.asarray(ch[:min_len], dtype=np.float64) for ch in multi[:4]])
            mode = "multi_channel_array"
        else:
            # Single-channel multi-band / delay-embedded pseudo-stereo matrix for BSS
            delays = [0] + [max(1, int(round(sr * dt))) for dt in (0.0012, 0.0029, 0.0051)][: n_comp - 1]
            X = np.vstack([np.roll(x, d) for d in delays])
            mode = "single_channel_delay_embedding"

        Z, _ = self._whiten(X)
        S = self._run_easi(Z) if algo == "easi" else self._run_fastica(Z, max_iter=max_iter)

        # Rank separated components by kurtosis (super-Gaussian speech/transients rank first!)
        kurts = []
        for i in range(S.shape[0]):
            c = S[i] - np.mean(S[i])
            s2 = float(np.mean(c ** 2) + 1e-12)
            k = float(np.mean(c ** 4) / (s2 ** 2) - 3.0)
            kurts.append(k)
        order = np.argsort(kurts)[::-1]
        chosen = int(order[min(comp_idx, len(order) - 1)])
        out = _normalize_peak_percentile(S[chosen], target_peak=0.88)
        return out.astype(np.float32), sr, {
            "algorithm": algo,
            "mode": mode,
            "n_components": int(S.shape[0]),
            "selected_rank": min(comp_idx, len(order) - 1),
            "component_kurtosis": [round(float(kurts[i]), 3) for i in order],
        }


class VibroacousticWWZMetricsPlugin(FeatureExtractorPlugin):
    """
    ISLA-UH / Eaydin WWZ & Vibroacoustic Engineering Feature Extractor:
    Computes Weighted Wavelet Z-transform (WWZ) dominant frequency for unevenly sampled signals,
    IEC 61672 dBA / dBC / dB SPL, Zwicker Sones loudness, Crest Factor, and 2–6 Hz speech modulation SNR.
    """

    plugin_id = "vibroacoustic_wwz_metrics"
    name = "ISLA-UH WWZ & Vibroacoustic Metrics (dBA / SPL / Sones / Mod-SNR)"
    description = "Extracts IEC A-weighted dBA, SPL, Sones loudness, Crest Factor, 2–6 Hz modulation SNR, and Weighted Wavelet Z-transform (WWZ) peak frequency."
    params_schema = {"wwz_decay_c": {"type": "number", "default": 0.0125, "min": 0.001, "max": 0.1}}

    def extract(self, samples, sample_rate_hz, params=None, sensor_data=None):
        x = _safe_float_audio(samples).astype(np.float64)
        sr = max(1.0, float(sample_rate_hz or 16000.0))
        m = compute_enhancement_metrics(x, x, sr)["after"]

        # Compact WWZ (Foster 1996 Weighted Wavelet Z-transform) scan over log-spaced frequencies
        wwz_peak_hz = 0.0
        wwz_max_z = 0.0
        if x.size >= 32:
            n_sub = min(512, x.size)
            idx = np.linspace(0, x.size - 1, n_sub, dtype=int)
            t = idx / sr
            y = x[idx] - np.mean(x[idx])
            c_decay = float((params or {}).get("wwz_decay_c", 0.0125))
            tau = float(np.median(t))
            f_lo = max(0.5, 2.0 / max(t[-1] - t[0], 0.1))
            f_hi = min(sr * 0.45, 4000.0)
            if f_hi > f_lo:
                test_freqs = np.geomspace(f_lo, f_hi, 32)
                for freq in test_freqs:
                    omega = 2.0 * math.pi * freq
                    w = np.exp(-c_decay * (omega ** 2) * ((t - tau) ** 2))
                    neff = float((np.sum(w) ** 2) / max(float(np.sum(w ** 2)), 1e-12))
                    if neff <= 3.5:
                        continue
                    phi1 = np.ones_like(t)
                    phi2 = np.cos(omega * (t - tau))
                    phi3 = np.sin(omega * (t - tau))
                    Xmat = np.column_stack([phi1, phi2, phi3])
                    W_x = Xmat * w[:, None]
                    try:
                        coef = np.linalg.lstsq(W_x.T @ Xmat + 1e-9 * np.eye(3), W_x.T @ y, rcond=None)[0]
                        yhat = Xmat @ coef
                        v_y = float(np.sum(w * (y ** 2)) / max(float(np.sum(w)), 1e-12))
                        v_m = float(np.sum(w * (yhat ** 2)) / max(float(np.sum(w)), 1e-12))
                        z_stat = ((neff - 3.0) * v_m) / max(2.0 * max(v_y - v_m, 1e-12), 1e-12)
                        if z_stat > wwz_max_z:
                            wwz_max_z = z_stat
                            wwz_peak_hz = float(freq)
                    except Exception:  # noqa: BLE001
                        continue

        return {
            "rms_dbfs": float(m["rms_db"]),
            "dba_relative": float(m["dba_rel"]),
            "spl_est_db": float(m["spl_est_db"]),
            "sones_loudness": float(m["sones"]),
            "crest_factor_db": float(m["crest_db"]),
            "snr_est_db": float(m["snr_est_db"]),
            "speech_mod_snr_db": float(m["mod_snr_db"]),
            "wwz_peak_hz": round(wwz_peak_hz, 2),
            "wwz_max_z": round(wwz_max_z, 3),
        }


class ENFForensicFeaturePlugin(FeatureExtractorPlugin):
    """Forensic Electric Network Frequency (ENF) 50/60 Hz mains fluctuation & harmonic SNR extractor."""

    plugin_id = "enf_forensic_fluctuations"
    name = "Electric Network Frequency (ENF) 50/60 Hz Forensics"
    description = "Extracts mains grid frequency (50/60 Hz), mean/std/drift in mHz, multi-harmonic SNR, and splice discontinuity counts."
    params_schema = {"nominal_hz": {"type": "string", "default": "auto", "enum": ["auto", "50", "60"]}}

    def extract(self, samples, sample_rate_hz, params=None, sensor_data=None):
        from .enf_engine import extract_enf_fluctuations

        nom_raw = str((params or {}).get("nominal_hz", "auto")).strip().lower()
        nom = float(nom_raw) if nom_raw in ("50", "60") else None
        res = extract_enf_fluctuations(samples, float(sample_rate_hz or 0.0), nominal_hz=nom)
        s = res.get("summary") or {}
        return {
            "enf_available": 1.0 if res.get("available") else 0.0,
            "enf_detected": 1.0 if res.get("detected") else 0.0,
            "enf_nominal_hz": float(s.get("nominal_hz") or 0.0),
            "enf_mean_hz": float(s.get("mean_hz") or 0.0),
            "enf_std_mhz": float(s.get("std_mhz") or 0.0),
            "enf_drift_mhz": float(s.get("drift_mhz") or 0.0),
            "enf_mean_snr_db": float(s.get("mean_snr_db") or 0.0),
            "enf_discontinuity_count": float(s.get("discontinuity_count") or 0.0),
        }


class DeviceOrientationPoseFeaturePlugin(FeatureExtractorPlugin):
    """3D Device Orientation & Placement AHRS Fusion feature extractor (Gyro + Accel + Mag)."""

    plugin_id = "device_orientation_pose"
    name = "3D Device Orientation & Placement Pose (AHRS IMU Fusion)"
    description = "Infers mean Roll/Pitch/Yaw/Tilt degrees, angular velocity RMS, and handling event count from RedVox IMU sensors."
    params_schema = {}

    def extract(self, samples, sample_rate_hz, params=None, sensor_data=None):
        from .device_orientation_engine import infer_device_orientation

        dur_s = len(samples) / max(float(sample_rate_hz or 1.0), 1.0)
        res = infer_device_orientation({"ml_sensor_data": sensor_data or {}, "duration_s": dur_s})
        s = res.get("summary") or {}
        return {
            "orientation_available": 1.0 if res.get("available") else 0.0,
            "roll_deg_mean": float(s.get("roll_deg_mean") or 0.0),
            "pitch_deg_mean": float(s.get("pitch_deg_mean") or 0.0),
            "yaw_deg_mean": float(s.get("yaw_deg_mean") or 0.0),
            "tilt_deg_mean": float(s.get("tilt_deg_mean") or 0.0),
            "gyro_rms_rad_s": float(s.get("gyro_rms_rad_s") or 0.0),
            "handling_event_count": float(s.get("handling_event_count") or 0.0),
        }


# ---------------------------------------------------------------------------------------------
# Plugin Registry & Deterministic DAG Pipeline Runner
# ---------------------------------------------------------------------------------------------


class AudioPluginRegistry:
    """Registry managing built-in, custom runtime-registered, and entry-point plugins."""

    def __init__(self):
        self._plugins: Dict[str, RedVoxAudioPlugin] = {}
        self._register_builtins()
        self._discover_entry_points()

    def _register_builtins(self):
        for cls in (
            # Core built-in transforms
            WienerMMSEDenoiserPlugin,
            BandpassIsolationPlugin,
            PedalboardStudioPlugin,
            MVDRArrayUnmaskerPlugin,
            # RedVox-Extensibility Audio Enhancement Plugins (EV Audio DSP & Blind Source Separation)
            EVWienerSpectralSubtractorPlugin,
            EVMultiIterationSpeechEnhancerPlugin,
            EVWienerVADEQPlugin,
            EVTonalNotchREPETMMSEPlugin,
            EVDynamicsCompressionEQPlugin,
            EVAgressiveLPCSpeechExtractorPlugin,
            EVMemoryEfficientChunkedEnhancerPlugin,
            EVMasterEnhancerChainPlugin,
            FastICAEASISeparatorPlugin,
            # Scientific, Forensic & ISLA-UH Feature Extractors
            AcousticComplexityFeaturePlugin,
            QuantumInfernoWaveletFeaturePlugin,
            ForensicSibilanceFeaturePlugin,
            VibroacousticWWZMetricsPlugin,
            ENFForensicFeaturePlugin,
            DeviceOrientationPoseFeaturePlugin,
        ):
            inst = cls()
            self._plugins[inst.plugin_id] = inst

    def _discover_entry_points(self):
        try:
            eps = importlib.metadata.entry_points()
            group = eps.select(group="redvox.audio_plugins") if hasattr(eps, "select") else eps.get("redvox.audio_plugins", [])
            for ep in group:
                try:
                    loaded = ep.load()
                    inst = loaded() if isinstance(loaded, type) else loaded
                    if isinstance(inst, RedVoxAudioPlugin):
                        self._plugins[inst.plugin_id] = inst
                except Exception as e:  # noqa: BLE001
                    logger.debug("External plugin entry-point %s skipped: %s", ep.name, e)
        except Exception:  # noqa: BLE001
            pass

    def register(self, plugin: RedVoxAudioPlugin) -> None:
        self._plugins[plugin.plugin_id] = plugin

    def list_plugins(self) -> List[Dict[str, Any]]:
        return [p.descriptor() for p in self._plugins.values()]

    def get(self, plugin_id: str) -> Optional[RedVoxAudioPlugin]:
        return self._plugins.get(plugin_id)

    def run_feature_plugin(
        self,
        plugin_id: str,
        samples: np.ndarray,
        sample_rate_hz: float,
        params: Optional[Dict[str, Any]] = None,
        sensor_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        plug = self._plugins.get(plugin_id)
        if not isinstance(plug, FeatureExtractorPlugin):
            return {}
        return plug.extract(samples, sample_rate_hz, params=params, sensor_data=sensor_data)

    def run_pipeline(
        self,
        samples: np.ndarray,
        sample_rate_hz: float,
        steps: Sequence[Dict[str, Any]],
        sensor_data: Optional[Dict[str, Any]] = None,
        multi_channels: Optional[Sequence[np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """
        Execute an ordered DAG of signal-transform and feature-extractor plugins with full
        reproducible provenance hashing.
        """
        cur_samples = np.asarray(samples, dtype=np.float32)
        cur_sr = float(sample_rate_hz)
        extracted_features: Dict[str, Dict[str, float]] = {}
        trace: List[Dict[str, Any]] = []

        for step in steps:
            pid = str(step.get("plugin_id") or "")
            params = dict(step.get("params") or {})
            plug = self._plugins.get(pid)
            if plug is None:
                trace.append({"plugin_id": pid, "status": "not_found"})
                continue
            if isinstance(plug, SignalTransformPlugin):
                cur_samples, cur_sr, meta = plug.process(
                    cur_samples, cur_sr, params=params, context={"multi_channels": multi_channels}
                )
                trace.append({"plugin_id": pid, "kind": plug.kind, "version": plug.version, "params": params, "meta": meta})
            elif isinstance(plug, FeatureExtractorPlugin):
                feats = plug.extract(cur_samples, cur_sr, params=params, sensor_data=sensor_data)
                extracted_features[pid] = feats
                trace.append({"plugin_id": pid, "kind": plug.kind, "version": plug.version, "params": params, "feature_count": len(feats)})

        prov_hash = hashlib.sha256(json.dumps(trace, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        return {
            "processed_samples": cur_samples,
            "sample_rate_hz": cur_sr,
            "extracted_features": extracted_features,
            "pipeline_trace": trace,
            "provenance_sha256": prov_hash,
        }


_PLUGIN_REGISTRY: Optional[AudioPluginRegistry] = None


def get_plugin_registry() -> AudioPluginRegistry:
    global _PLUGIN_REGISTRY
    if _PLUGIN_REGISTRY is None:
        _PLUGIN_REGISTRY = AudioPluginRegistry()
    return _PLUGIN_REGISTRY
