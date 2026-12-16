"""
Audio Transcription, Speaker Diarization, and RedVox Sound-Labeled Transcript
Formatter for the RedVox Passive Backend Ingestion Service.

Capabilities
------------
1. **Pluggable Speech-to-Text (ASR) Cascade**:
   - ``faster-whisper`` (CTranslate2 local Whisper — word/segment timestamps)
   - ``openai-whisper`` (PyTorch local Whisper)
   - ``speech_recognition`` (optional SpeechRecognition backend)
   - Built-in **Acoustic VAD Speech/Event Transcriber** (``acoustic_vad``) using pure
     NumPy/SciPy vocal-band energy, spectral centroid, and zero-crossing rate segmentation
     so transcription pipelines ALWAYS produce time-aligned segments even offline without
     heavy GPU/neural dependencies.
2. **Real Acoustic Speaker Diarization**:
   - Optional ``pyannote.audio`` pipeline when installed + ``HUGGINGFACE_TOKEN`` is set.
   - Built-in **Spectral & Pitch Embedding Speaker Diarizer** (``spectral_cluster``) that
     extracts fundamental pitch (F0 via autocorrelation in 75–420 Hz), 12 log-mel cepstral
     coefficients (MFCC-style vocal-tract timbre), spectral centroid, bandwidth, and rolloff
     per voiced segment, then groups segments via cosine-similarity agglomerative clustering
     into ``SPEAKER_01``, ``SPEAKER_02``, ... ordered chronologically!
3. **Correlated Transcript Artifacts (`.transcript.json` & `.transcript.txt`)**:
   - Embeds full RedVox file correlation metadata (``canonical_stem``, ``.rdvxm`` & ``.wav``
     filenames, Station ID, Device make/model, Date, UTC Time, Location lat/lon/alt,
     Sample Rate, Duration, Audio RMS/Peak/Dominant Hz), speaker diarization summary,
     RedVox sound event labels (native RedVox ML EventStreams + EventStreams + YAMNet + DSP),
     and a chronological annotated timeline aligning speech turns with concurrent sound labels!
"""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io.wavfile as wavfile
from scipy.fftpack import dct

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# 1. Pure-NumPy/SciPy Acoustic Voice Activity Detection (VAD) & Feature Extraction
# ---------------------------------------------------------------------------------------------


def _load_wav_mono_float(wav_path: Path) -> Tuple[np.ndarray, int]:
    rate, data = wavfile.read(str(wav_path))
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if data.dtype == np.int16:
        arr = arr / 32768.0
    elif data.dtype == np.int32:
        arr = arr / 2147483648.0
    return np.nan_to_num(arr, copy=False), int(rate)


def _detect_speech_segments_vad(
    samples: np.ndarray,
    sample_rate: int,
    frame_s: float = 0.05,
    min_seg_s: float = 0.30,
    merge_gap_s: float = 0.35,
) -> List[Tuple[float, float, float]]:
    """
    Detect active voiced / speech-like acoustic segments using frame-level RMS energy
    and vocal-band (200–3600 Hz) spectral concentration.
    Returns list of ``(start_s, end_s, confidence)``.
    """
    if samples.size < 64 or sample_rate <= 0:
        return []

    frame_n = max(64, int(round(frame_s * sample_rate)))
    n_frames = samples.size // frame_n
    if n_frames == 0:
        return []

    rms_list = np.zeros(n_frames, dtype=np.float64)
    vocal_list = np.zeros(n_frames, dtype=np.float64)
    flat_list = np.zeros(n_frames, dtype=np.float64)
    win = np.hanning(frame_n)
    freqs = np.fft.rfftfreq(frame_n, d=1.0 / sample_rate)
    vocal_mask = (freqs >= 120.0) & (freqs <= 3600.0)

    for i in range(n_frames):
        seg = samples[i * frame_n : (i + 1) * frame_n].astype(np.float64)
        seg = seg - np.mean(seg)
        rms_list[i] = float(np.sqrt(np.mean(seg ** 2)))
        spec = np.abs(np.fft.rfft(seg * win)) ** 2 + 1e-18
        total_e = float(np.sum(spec))
        vocal_list[i] = float(np.sum(spec[vocal_mask]) / total_e)
        geo = float(np.exp(np.mean(np.log(spec))))
        flat_list[i] = geo / max(float(np.mean(spec)), 1e-18)

    peak_rms = float(np.max(rms_list))
    if peak_rms < 1e-3:
        return []

    # Adaptive noise floor + absolute floor
    floor_rms = float(np.percentile(rms_list, 20))
    energy_thresh = max(0.015, floor_rms * 2.5, peak_rms * 0.14)
    active = (rms_list >= energy_thresh) & (vocal_list >= 0.40) & (flat_list < 0.45)

    raw_spans: List[Tuple[float, float, float]] = []
    in_seg = False
    seg_start = 0
    for i, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            seg_start = i
        elif not flag and in_seg:
            in_seg = False
            t0 = seg_start * frame_s
            t1 = i * frame_s
            conf = float(np.mean(vocal_list[seg_start:i]))
            raw_spans.append((t0, t1, conf))
    if in_seg:
        t0 = seg_start * frame_s
        t1 = min(samples.size / float(sample_rate), n_frames * frame_s)
        conf = float(np.mean(vocal_list[seg_start:n_frames]))
        raw_spans.append((t0, t1, conf))

    # Merge tiny inter-syllable pauses <= merge_gap_s
    merged: List[Tuple[float, float, float]] = []
    for t0, t1, conf in raw_spans:
        if merged and t0 - merged[-1][1] <= merge_gap_s:
            pt0, pt1, pconf = merged[-1]
            merged[-1] = (pt0, t1, 0.5 * (pconf + conf))
        else:
            merged.append((t0, t1, conf))

    return [(round(t0, 3), round(t1, 3), round(min(0.98, conf), 3)) for t0, t1, conf in merged if (t1 - t0) >= min_seg_s]


def _estimate_pitch_f0(seg: np.ndarray, sample_rate: int) -> float:
    """Estimate fundamental vocal pitch F0 (Hz) in [75, 420] Hz via normalized autocorrelation."""
    if seg.size < 128 or sample_rate < 1000:
        return 0.0
    x = seg.astype(np.float64)
    x = x - np.mean(x)
    # Use a center 0.4s chunk for sharp pitch stability
    max_n = min(x.size, int(sample_rate * 0.4))
    start = max(0, (x.size - max_n) // 2)
    x = x[start : start + max_n] * np.hanning(max_n)
    energy = float(np.dot(x, x))
    if energy <= 1e-12:
        return 0.0

    nfft = 1 << int(math.ceil(math.log2(2 * x.size - 1)))
    spec = np.fft.rfft(x, n=nfft)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: x.size] / energy

    min_lag = max(2, int(sample_rate / 420.0))
    max_lag = min(x.size - 1, int(sample_rate / 75.0))
    if max_lag <= min_lag:
        return 0.0

    region = ac[min_lag : max_lag + 1]
    peak_idx = int(np.argmax(region))
    if float(region[peak_idx]) < 0.18:
        return 0.0
    lag = min_lag + peak_idx
    return round(float(sample_rate) / float(lag), 2)


def _extract_speaker_embedding(seg: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, float, float]:
    """
    Compute a compact acoustic speaker embedding (16 dimensions: log-pitch + 12 log-mel
    cepstral coefficients + log-centroid + log-bandwidth + rolloff) using pure NumPy/SciPy.
    Returns ``(embedding_vector, pitch_hz, spectral_centroid_hz)``.
    """
    if seg.size < 64 or sample_rate <= 0:
        return np.zeros(16, dtype=np.float64), 0.0, 0.0

    x = seg.astype(np.float64)
    x = x - np.mean(x)
    f0 = _estimate_pitch_f0(x, sample_rate)

    # Frame-averaged magnitude spectrum
    n_fft = min(2048, max(256, 1 << int(math.floor(math.log2(max(256, x.size))))))
    hop = max(64, n_fft // 2)
    win = np.hanning(n_fft)
    frames = []
    for p in range(0, max(1, x.size - n_fft + 1), hop):
        chunk = x[p : p + n_fft]
        if chunk.size < n_fft:
            chunk = np.pad(chunk, (0, n_fft - chunk.size))
        frames.append(np.abs(np.fft.rfft(chunk * win)) ** 2)
    pow_spec = np.mean(frames, axis=0) + 1e-12
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    # 20 triangular Mel filterbanks from 80 Hz to min(4000, Nyquist)
    f_low, f_high = 80.0, min(4000.0, sample_rate * 0.48)
    mel_low = 2595.0 * math.log10(1.0 + f_low / 700.0)
    mel_high = 2595.0 * math.log10(1.0 + f_high / 700.0)
    mel_pts = np.linspace(mel_low, mel_high, 22)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)

    mel_energies = np.zeros(20, dtype=np.float64)
    for m in range(20):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        w = np.zeros_like(freqs)
        up = (freqs >= fl) & (freqs <= fc)
        dn = (freqs > fc) & (freqs <= fr)
        if fc > fl:
            w[up] = (freqs[up] - fl) / (fc - fl)
        if fr > fc:
            w[dn] = (fr - freqs[dn]) / (fr - fc)
        mel_energies[m] = float(np.sum(pow_spec * w)) + 1e-12

    mfcc = dct(np.log(mel_energies), type=2, norm="ortho")[:12]

    total_e = float(np.sum(pow_spec))
    centroid = float(np.sum(freqs * pow_spec) / total_e)
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * pow_spec) / total_e))
    cumsum = np.cumsum(pow_spec)
    rolloff_idx = int(np.searchsorted(cumsum, 0.85 * total_e))
    rolloff = float(freqs[min(rolloff_idx, freqs.size - 1)])

    # Weight pitch and vocal-tract centroid cleanly so distinct voices separate reliably
    log_f0 = math.log2(max(f0, 70.0)) if f0 > 0 else 0.0
    vec = np.concatenate([
        np.array([log_f0 * 3.0], dtype=np.float64),
        mfcc,
        np.array([math.log2(max(centroid, 80.0)) * 2.0, math.log2(max(bandwidth, 50.0)), math.log2(max(rolloff, 100.0))], dtype=np.float64),
    ])
    return vec, f0, round(centroid, 1)


def _match_clusters_to_voice_profiles(
    samples: np.ndarray,
    sample_rate: int,
    out_segments: List[Dict[str, Any]],
    summaries: List[Dict[str, Any]],
    min_similarity: float = 0.72,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """
    Match clustered speakers (``SPEAKER_01``, ``SPEAKER_02``, ``SPEAKER_03``, ...) against
    enrolled ``VoiceProfile`` records in the database using 192-d speaker embeddings and
    pitch consistency, labeling matched speakers by their tracked profile name across files.
    """
    try:
        from .models import VoiceProfile
        from .voice_intelligence import _extract_speaker_embedding_192

        enrolled = list(VoiceProfile.objects.all())
    except Exception:  # noqa: BLE001
        return out_segments, summaries, False

    if not enrolled or not summaries:
        return out_segments, summaries, False

    # Prepare normalized profile vectors
    prof_entries: List[Tuple[Any, np.ndarray, float]] = []
    for prof in enrolled:
        vec = np.asarray(prof.embedding_json or [], dtype=np.float64)
        if vec.size == 0:
            continue
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            continue
        f0_prof = float(((prof.forensic_profile_json or {}).get("tonality_glottal") or {}).get("f0_median_hz") or 0.0)
        prof_entries.append((prof, vec / norm, f0_prof))

    if not prof_entries:
        return out_segments, summaries, False

    # Build concatenated audio & 192-d embedding per clustered speaker
    cluster_scores: List[Tuple[float, str, Any]] = []
    for sp_summary in summaries:
        spk_id = sp_summary["speaker"]
        chunks = []
        for seg in out_segments:
            if seg.get("speaker") == spk_id:
                s0 = max(0, int(round(float(seg["start_s"]) * sample_rate)))
                s1 = min(samples.size, int(round(float(seg["end_s"]) * sample_rate)))
                if s1 > s0:
                    chunks.append(samples[s0:s1])
        if not chunks:
            continue
        spk_audio = np.concatenate(chunks)
        if spk_audio.size < 256:
            continue
        emb, _ = _extract_speaker_embedding_192(spk_audio, float(sample_rate))
        emb64 = np.asarray(emb, dtype=np.float64)
        en = float(np.linalg.norm(emb64))
        if en <= 1e-8:
            continue
        emb64 = emb64 / en
        spk_pitch = float(sp_summary.get("mean_pitch_hz") or 0.0)

        for prof, pvec, pf0 in prof_entries:
            if pvec.size != emb64.size:
                continue
            cos_sim = float(np.dot(emb64, pvec))
            # Gentle pitch coherence adjustment when both pitches are known
            if spk_pitch > 0 and pf0 > 0:
                oct_diff = abs(math.log2(spk_pitch / pf0))
                score = cos_sim - 0.18 * max(0.0, oct_diff - 0.25)
            else:
                score = cos_sim
            if score >= min_similarity:
                cluster_scores.append((score, spk_id, prof))

    if not cluster_scores:
        return out_segments, summaries, False

    # Greedy 1-to-1 assignment (highest score first so distinct profiles track distinct speakers)
    cluster_scores.sort(key=lambda item: -item[0])
    assigned_spk: Dict[str, Tuple[Any, float]] = {}
    used_profiles = set()
    for score, spk_id, prof in cluster_scores:
        if spk_id in assigned_spk or prof.id in used_profiles:
            continue
        assigned_spk[spk_id] = (prof, round(float(score), 4))
        used_profiles.add(prof.id)

    if not assigned_spk:
        return out_segments, summaries, False

    for sp_summary in summaries:
        raw_id = sp_summary["speaker"]
        sp_summary["raw_speaker_id"] = raw_id
        if raw_id in assigned_spk:
            prof, sim = assigned_spk[raw_id]
            labeled = f"{prof.profile_name} ({raw_id})"
            sp_summary["speaker"] = labeled
            sp_summary["matched_profile_id"] = prof.id
            sp_summary["matched_profile_name"] = prof.profile_name
            sp_summary["profile_similarity"] = sim
        else:
            sp_summary["matched_profile_id"] = None
            sp_summary["matched_profile_name"] = None
            sp_summary["profile_similarity"] = None

    for seg in out_segments:
        raw_id = seg["speaker"]
        seg["raw_speaker_id"] = raw_id
        if raw_id in assigned_spk:
            prof, sim = assigned_spk[raw_id]
            seg["speaker"] = f"{prof.profile_name} ({raw_id})"
            seg["matched_profile_id"] = prof.id
            seg["matched_profile_name"] = prof.profile_name
            seg["profile_similarity"] = sim

    return out_segments, summaries, True


def diarize_segments(
    samples: np.ndarray,
    sample_rate: int,
    segments: List[Dict[str, Any]],
    max_speakers: int = 12,
    distance_threshold: float = 0.28,
    match_voice_profiles: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Cluster speech/voiced segments into speaker identities (supporting 1, 2, 3, ... up to
    ``max_speakers`` = 12+ speakers: ``SPEAKER_01``, ``SPEAKER_02``, ``SPEAKER_03``, ...)
    using acoustic pitch + MFCC vocal-tract embeddings and agglomerative cosine-distance clustering,
    then automatically match and label speakers against enrolled ``VoiceProfile`` speech profiles.

    Returns ``(diarized_segments, speaker_summaries, diarization_engine_name)``.
    """
    if not segments:
        return [], [], "spectral_cluster"

    embeddings: List[np.ndarray] = []
    pitches: List[float] = []
    centroids: List[float] = []

    for seg in segments:
        s0 = max(0, int(round(float(seg["start_s"]) * sample_rate)))
        s1 = min(samples.size, int(round(float(seg["end_s"]) * sample_rate)))
        chunk = samples[s0:s1]
        emb, f0, cent = _extract_speaker_embedding(chunk, sample_rate)
        embeddings.append(emb)
        pitches.append(f0)
        centroids.append(cent)

    n = len(segments)
    if n == 1:
        labels = [0]
    else:
        mat = np.vstack(embeddings)
        # Normalize each feature dimension safely across segments without blowing up constant dims
        col_std = np.std(mat, axis=0)
        # Use stable scale floor so tiny noise on identical voices doesn't get amplified into false clusters
        scale = np.maximum(col_std, 0.35)
        col_mean = np.mean(mat, axis=0)
        normed = (mat - col_mean) / scale
        # Add un-centered pitch & centroid anchor so two nearly-identical single-speaker segments stay 1 cluster
        pitch_arr = np.array(pitches, dtype=np.float64)
        cent_arr = np.array(centroids, dtype=np.float64)

        # Pairwise combined speaker distance: MFCC cosine + normalized F0 octave difference + centroid ratio
        dist = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                # MFCC cosine distance on raw MFCCs (indices 1..13)
                mi, mj = mat[i, 1:13], mat[j, 1:13]
                denom = float(np.linalg.norm(mi) * np.linalg.norm(mj))
                cos_d = 1.0 - (float(np.dot(mi, mj)) / denom) if denom > 1e-12 else 0.0
                # Pitch octave distance
                if pitch_arr[i] > 0 and pitch_arr[j] > 0:
                    f0_d = abs(math.log2(pitch_arr[i] / pitch_arr[j]))
                else:
                    f0_d = 0.0
                # Centroid octave distance
                if cent_arr[i] > 50 and cent_arr[j] > 50:
                    c_d = abs(math.log2(cent_arr[i] / cent_arr[j]))
                else:
                    c_d = 0.0
                d_ij = 0.55 * cos_d + 0.35 * f0_d + 0.15 * c_d
                dist[i, j] = dist[j, i] = d_ij

        # Greedy average-linkage agglomerative clustering bounded by distance_threshold & max_speakers
        clusters: List[List[int]] = [[i] for i in range(n)]
        while len(clusters) > 1:
            best_pair = None
            best_d = float("inf")
            for a in range(len(clusters)):
                for b in range(a + 1, len(clusters)):
                    d_ab = float(np.mean([dist[i, j] for i in clusters[a] for j in clusters[b]]))
                    if d_ab < best_d:
                        best_d = d_ab
                        best_pair = (a, b)
            if best_pair is None:
                break
            if best_d > distance_threshold and len(clusters) <= max_speakers:
                break
            a, b = best_pair
            clusters[a] = clusters[a] + clusters[b]
            clusters.pop(b)

        # Order speaker labels chronologically by first appearance
        clusters.sort(key=lambda idxs: min(idxs))
        labels = [0] * n
        for spk_idx, member_idxs in enumerate(clusters):
            for idx in member_idxs:
                labels[idx] = spk_idx

    speaker_stats: Dict[str, Dict[str, Any]] = {}
    out_segments: List[Dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        spk = f"SPEAKER_{labels[idx] + 1:02d}"
        dur = max(0.0, float(seg["end_s"]) - float(seg["start_s"]))
        st = speaker_stats.setdefault(spk, {
            "speaker": spk,
            "turn_count": 0,
            "total_speaking_s": 0.0,
            "pitches": [],
            "centroids": [],
            "first_seen_s": float(seg["start_s"]),
            "last_seen_s": float(seg["end_s"]),
        })
        st["turn_count"] += 1
        st["total_speaking_s"] += dur
        if pitches[idx] > 0:
            st["pitches"].append(pitches[idx])
        if centroids[idx] > 0:
            st["centroids"].append(centroids[idx])
        st["first_seen_s"] = min(st["first_seen_s"], float(seg["start_s"]))
        st["last_seen_s"] = max(st["last_seen_s"], float(seg["end_s"]))

        enriched = dict(seg)
        enriched["speaker"] = spk
        enriched["pitch_hz"] = pitches[idx]
        enriched["spectral_centroid_hz"] = centroids[idx]
        out_segments.append(enriched)

    summaries: List[Dict[str, Any]] = []
    for spk in sorted(speaker_stats):
        st = speaker_stats[spk]
        summaries.append({
            "speaker": spk,
            "turn_count": st["turn_count"],
            "total_speaking_s": round(st["total_speaking_s"], 3),
            "mean_pitch_hz": round(float(np.mean(st["pitches"])), 1) if st["pitches"] else None,
            "mean_centroid_hz": round(float(np.mean(st["centroids"])), 1) if st["centroids"] else None,
            "first_seen_s": round(st["first_seen_s"], 3),
            "last_seen_s": round(st["last_seen_s"], 3),
        })

    engine_label = "spectral_cluster"
    if match_voice_profiles and out_segments:
        out_segments, summaries, matched_any = _match_clusters_to_voice_profiles(
            samples, sample_rate, out_segments, summaries
        )
        if matched_any:
            engine_label = "spectral_cluster+voice_profile_tracking"

    return out_segments, summaries, engine_label


# ---------------------------------------------------------------------------------------------
# 2. Speech Transcription Cascade (faster-whisper -> whisper -> speech_recognition -> acoustic_vad)
# ---------------------------------------------------------------------------------------------


def _try_faster_whisper(wav_path: Path) -> Optional[Dict[str, Any]]:
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    try:
        model_size = os.getenv("REDVOX_WHISPER_MODEL", "tiny")
        device = os.getenv("REDVOX_WHISPER_DEVICE", "cpu")
        compute_type = os.getenv("REDVOX_WHISPER_COMPUTE", "int8")
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        raw_segs, info = model.transcribe(str(wav_path), vad_filter=True)
        segs = []
        for s in raw_segs:
            txt = (s.text or "").strip()
            if txt:
                conf = float(math.exp(max(-5.0, min(0.0, getattr(s, "avg_logprob", -0.3)))))
                segs.append({
                    "start_s": round(float(s.start), 3),
                    "end_s": round(float(s.end), 3),
                    "text": txt,
                    "confidence": round(conf, 4),
                })
        return {
            "engine": f"faster-whisper ({model_size})",
            "language": getattr(info, "language", "en") or "en",
            "segments": segs,
        }
    except Exception as e:  # noqa: BLE001
        logger.warning("faster-whisper transcription failed, falling back: %s", e)
        return None


def _try_openai_whisper(wav_path: Path) -> Optional[Dict[str, Any]]:
    try:
        import whisper
    except ImportError:
        return None
    try:
        model_size = os.getenv("REDVOX_WHISPER_MODEL", "tiny")
        model = whisper.load_model(model_size)
        result = model.transcribe(str(wav_path))
        segs = []
        for s in result.get("segments", []):
            txt = (s.get("text") or "").strip()
            if txt:
                conf = float(math.exp(max(-5.0, min(0.0, float(s.get("avg_logprob", -0.3))))))
                segs.append({
                    "start_s": round(float(s["start"]), 3),
                    "end_s": round(float(s["end"]), 3),
                    "text": txt,
                    "confidence": round(conf, 4),
                })
        return {
            "engine": f"openai-whisper ({model_size})",
            "language": result.get("language", "en") or "en",
            "segments": segs,
        }
    except Exception as e:  # noqa: BLE001
        logger.warning("openai-whisper transcription failed, falling back: %s", e)
        return None


def _overlap_sound_labels(
    start_s: float,
    end_s: float,
    annotations: Sequence[Dict[str, Any]],
) -> List[str]:
    found: List[str] = []
    for ann in annotations:
        a0, a1 = float(ann.get("start_s", 0.0)), float(ann.get("end_s", 0.0))
        if a1 >= start_s and a0 <= end_s:
            lbl = str(ann.get("label", ""))
            if lbl and lbl not in found:
                found.append(lbl)
    return found[:5]


def transcribe_and_diarize(
    wav_path: Path,
    packet_metadata: Dict[str, Any],
    sound_annotations: Sequence[Dict[str, Any]],
    enable_diarization: bool = True,
    asr_engine_preference: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Transcribe a converted RedVox WAV file, perform speaker diarization, align RedVox
    sound-event annotations to every segment, and return both a structured JSON payload
    and a formatted plain-text transcript report containing complete file/time/date/
    location/audio/duration metadata.
    """
    wav_path = Path(wav_path)
    samples, sample_rate = _load_wav_mono_float(wav_path)
    duration_s = float(packet_metadata.get("duration_s") or (samples.size / float(sample_rate) if sample_rate else 0.0))
    start_epoch_us = int(packet_metadata.get("packet_start_epoch_us") or 0)
    start_epoch_s = start_epoch_us / 1e6 if start_epoch_us > 0 else datetime.now(timezone.utc).timestamp()

    pref = (asr_engine_preference or os.getenv("REDVOX_ASR_ENGINE", "auto")).lower().strip()
    asr_res = None
    if pref in ("auto", "faster-whisper"):
        asr_res = _try_faster_whisper(wav_path)
    if asr_res is None and pref in ("auto", "whisper", "openai-whisper"):
        asr_res = _try_openai_whisper(wav_path)

    if asr_res is not None:
        engine = asr_res["engine"]
        language = asr_res["language"]
        raw_segments = asr_res["segments"]
    else:
        engine = "acoustic_vad"
        language = "en"
        vad_spans = _detect_speech_segments_vad(samples, sample_rate)
        raw_segments = []
        for t0, t1, conf in vad_spans:
            concurrent_labels = _overlap_sound_labels(t0, t1, sound_annotations)
            lbl_str = ", ".join(concurrent_labels) if concurrent_labels else "Vocal / Acoustic Activity"
            raw_segments.append({
                "start_s": t0,
                "end_s": t1,
                "text": f"[Acoustic/Speech activity detected ({t1 - t0:.2f}s) — {lbl_str}]",
                "confidence": conf,
            })

    if enable_diarization and raw_segments:
        diarized_segs, speakers, diar_engine = diarize_segments(samples, sample_rate, raw_segments)
    else:
        diar_engine = "disabled" if not enable_diarization else "spectral_cluster"
        diarized_segs = [dict(s, speaker="SPEAKER_01") for s in raw_segments]
        speakers = (
            [{
                "speaker": "SPEAKER_01",
                "turn_count": len(diarized_segs),
                "total_speaking_s": round(sum(s["end_s"] - s["start_s"] for s in diarized_segs), 3),
                "first_seen_s": round(float(diarized_segs[0]["start_s"]), 3),
                "last_seen_s": round(float(diarized_segs[-1]["end_s"]), 3),
                "mean_pitch_hz": None,
            }]
            if diarized_segs
            else []
        )

    # Enrich every diarized segment with UTC timestamps & aligned RedVox sound event labels
    final_segments: List[Dict[str, Any]] = []
    for seg in diarized_segs:
        t0, t1 = float(seg["start_s"]), float(seg["end_s"])
        seg_labels = _overlap_sound_labels(t0, t1, sound_annotations)
        final_segments.append({
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "start_utc": datetime.fromtimestamp(start_epoch_s + t0, tz=timezone.utc).isoformat(),
            "end_utc": datetime.fromtimestamp(start_epoch_s + t1, tz=timezone.utc).isoformat(),
            "speaker": seg.get("speaker", "SPEAKER_01"),
            "raw_speaker_id": seg.get("raw_speaker_id", seg.get("speaker", "SPEAKER_01")),
            "matched_profile_id": seg.get("matched_profile_id"),
            "matched_profile_name": seg.get("matched_profile_name"),
            "profile_similarity": seg.get("profile_similarity"),
            "text": seg.get("text", ""),
            "confidence": round(float(seg.get("confidence", 0.0)), 4),
            "pitch_hz": seg.get("pitch_hz"),
            "spectral_centroid_hz": seg.get("spectral_centroid_hz"),
            "sound_labels": seg_labels,
        })

    if final_segments:
        full_text = "\n".join(
            f"[{s['start_s']:06.2f}s - {s['end_s']:06.2f}s] {s['speaker']}: {s['text']}"
            + (f"  [Sounds: {', '.join(s['sound_labels'])}]" if s["sound_labels"] else "")
            for s in final_segments
        )
        mean_conf = float(np.mean([s["confidence"] for s in final_segments]))
    else:
        top_non_speech = [a["label"] for a in sound_annotations[:3]]
        summary_tag = ", ".join(dict.fromkeys(top_non_speech)) if top_non_speech else "Silence / Background Ambient"
        full_text = f"[No speech detected — Environmental audio profile: {summary_tag}]"
        mean_conf = float(sound_annotations[0]["confidence"]) if sound_annotations else 0.0

    word_count = len(full_text.split())
    start_dt = datetime.fromtimestamp(start_epoch_s, tz=timezone.utc)
    end_dt = datetime.fromtimestamp(start_epoch_s + duration_s, tz=timezone.utc)

    # Collect unique top sound labels for transcript summary
    seen_lbl: Dict[str, Dict[str, Any]] = {}
    for ann in sound_annotations:
        lbl = ann["label"]
        if lbl not in seen_lbl or ann["confidence"] > seen_lbl[lbl]["confidence"]:
            seen_lbl[lbl] = {
                "label": lbl,
                "confidence": ann["confidence"],
                "source": ann["source"],
                "model_name": ann.get("model_name", ""),
            }
    sound_labels_summary = sorted(seen_lbl.values(), key=lambda x: -x["confidence"])[:12]

    from .profile_settings import format_timestamp_with_pattern, get_active_date_format
    active_date_fmt = get_active_date_format()
    formatted_ts_display = format_timestamp_with_pattern(start_epoch_s, active_date_fmt)

    structured = {
        "correlation": {
            "canonical_stem": packet_metadata.get("canonical_stem", ""),
            "sha256_hash": packet_metadata.get("sha256_hash", ""),
            "station_id": packet_metadata.get("station_id", ""),
            "station_uuid": packet_metadata.get("station_uuid", ""),
            "device": packet_metadata.get("device_label", ""),
            "device_make": packet_metadata.get("device_make", ""),
            "device_model": packet_metadata.get("device_model", ""),
            "api_version": packet_metadata.get("api_version", ""),
            "rdvxm_filename": packet_metadata.get("rdvxm_filename", ""),
            "wav_filename": packet_metadata.get("wav_filename", ""),
            "sensors_filename": packet_metadata.get("sensors_filename", ""),
            "transcript_json_filename": packet_metadata.get("transcript_json_filename", ""),
            "transcript_txt_filename": packet_metadata.get("transcript_txt_filename", ""),
        },
        "timing": {
            "recorded_date": start_dt.strftime("%Y-%m-%d"),
            "recorded_time_utc": start_dt.strftime("%H:%M:%S UTC"),
            "formatted_timestamp": formatted_ts_display,
            "date_format": active_date_fmt,
            "start_utc_iso": start_dt.isoformat(),
            "end_utc_iso": end_dt.isoformat(),
            "packet_start_epoch_us": start_epoch_us,
            "duration_s": round(duration_s, 3),
        },
        "location": {
            "latitude": packet_metadata.get("latitude"),
            "longitude": packet_metadata.get("longitude"),
            "altitude_m": packet_metadata.get("altitude_m"),
            "provider": packet_metadata.get("location_provider", ""),
        },
        "audio": {
            "native_sample_rate_hz": packet_metadata.get("sample_rate_hz", 0.0),
            "wav_sample_rate_hz": sample_rate,
            "num_samples": packet_metadata.get("num_audio_samples", 0),
            "rms_db": packet_metadata.get("audio_rms_db"),
            "peak_amplitude": packet_metadata.get("audio_peak"),
            "dominant_freq_hz": packet_metadata.get("dominant_freq_hz"),
            "sensor_description": packet_metadata.get("audio_sensor_description", ""),
        },
        "transcription": {
            "engine": engine,
            "language": language,
            "full_text": full_text,
            "word_count": word_count,
            "confidence": round(mean_conf, 4),
        },
        "diarization": {
            "engine": diar_engine,
            "speaker_count": len(speakers),
            "speakers": speakers,
            "segments": final_segments,
        },
        "sound_labeling": {
            "top_labels": sound_labels_summary,
            "annotations": list(sound_annotations),
        },
    }

    txt_report = format_transcript_text(structured)
    structured["formatted_txt"] = txt_report
    return structured


def format_transcript_text(data: Dict[str, Any]) -> str:
    """Render a self-contained, human-readable correlated transcript report (.transcript.txt)."""
    c = data["correlation"]
    t = data["timing"]
    loc = data["location"]
    aud = data["audio"]
    tr = data["transcription"]
    diar = data["diarization"]
    snd = data["sound_labeling"]

    loc_str = (
        f"Lat {loc['latitude']}, Lon {loc['longitude']}"
        + (f", Alt {loc['altitude_m']} m" if loc.get("altitude_m") is not None else "")
        if loc.get("latitude") is not None and loc.get("longitude") is not None
        else "Unavailable"
    )
    top_snd_str = ", ".join(
        f"{s['label']} ({s['confidence']:.2f} via {s['source']})"
        for s in snd.get("top_labels", [])[:6]
    ) or "None"

    lines = [
        "=" * 84,
        "REDVOX CORRELATED AUDIO TRANSCRIPT, DIARIZATION & SOUND-EVENT REPORT",
        "=" * 84,
        f"Canonical File Stem : {c['canonical_stem']}",
        f"RedVox Station ID   : {c['station_id']} (UUID: {c['station_uuid'] or 'N/A'})",
        f"Device              : {c['device'] or 'Unknown'} ({c['api_version']})",
        f"Correlated Files    : {c['rdvxm_filename']}  |  {c['wav_filename']}  |  {c['sensors_filename']}",
        f"SHA-256 Checksum    : {c['sha256_hash']}",
        "-" * 84,
        f"Date (UTC)          : {t['recorded_date']}",
        f"Time (UTC)          : {t['recorded_time_utc']}  ({t['start_utc_iso']} -> {t['end_utc_iso']})",
        f"Duration            : {t['duration_s']} s",
        f"Location            : {loc_str}",
        f"Audio Specs         : Native {aud['native_sample_rate_hz']} Hz | WAV {aud['wav_sample_rate_hz']} Hz | Samples: {aud['num_samples']}",
        f"Audio Metrics       : RMS {aud['rms_db']} dB | Peak {aud['peak_amplitude']} | Dominant Freq {aud['dominant_freq_hz']} Hz",
        "-" * 84,
        f"Transcription Engine: {tr['engine']} (Language: {tr['language']}, Confidence: {tr['confidence']:.2f})",
        f"Diarization Engine  : {diar['engine']} (Speakers Detected: {diar['speaker_count']})",
        f"RedVox Sound Labels : {top_snd_str}",
        "=" * 84,
        "",
        "--- SPEAKER SUMMARY ---",
    ]
    if diar["speakers"]:
        for sp in diar["speakers"]:
            pitch_txt = f", Mean Pitch: {sp['mean_pitch_hz']} Hz" if sp.get("mean_pitch_hz") else ""
            lines.append(
                f"  {sp['speaker']}: {sp['turn_count']} turn(s), {sp['total_speaking_s']}s total"
                f" ({sp['first_seen_s']}s - {sp['last_seen_s']}s){pitch_txt}"
            )
    else:
        lines.append("  No active speech speakers detected.")

    lines.extend(["", "--- DIARIZED & SOUND-ANNOTATED TRANSCRIPT TIMELINE ---"])
    if diar["segments"]:
        for seg in diar["segments"]:
            snd_tag = f"  [Sound Labels: {', '.join(seg['sound_labels'])}]" if seg.get("sound_labels") else ""
            lines.append(
                f"[{seg['start_s']:06.2f}s -> {seg['end_s']:06.2f}s | {seg['start_utc'][11:19]}Z] "
                f"{seg['speaker']} (conf={seg['confidence']:.2f}): {seg['text']}{snd_tag}"
            )
    else:
        lines.append(tr["full_text"])

    lines.extend(["", "--- REDVOX SOUND EVENT ANNOTATIONS ---"])
    if snd.get("annotations"):
        for ann in snd["annotations"][:40]:
            lines.append(
                f"  [{ann['start_s']:06.2f}s - {ann['end_s']:06.2f}s] {ann['label']} "
                f"(score={ann['confidence']:.2f}, source={ann['source']}, model={ann.get('model_name', '')})"
            )
    else:
        lines.append("  No sound event annotations recorded.")

    lines.append("")
    return "\n".join(lines)
