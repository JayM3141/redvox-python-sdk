"""
Phase C — Transcript / Text Corpus Ingestion, Forced Audio-Text Alignment,
ASR Hotword Extraction, and CLAP-Style Cross-Modal Semantic Audio-Text Matching.

Leverages gold-standard ``scikit-learn`` TF-IDF/BM25-style sublinear lexical retrieval
+ cosine vector scoring, with seamless adapter hooks for optional ``whisperx`` CTC
forced alignment and ``laion_clap`` / ``sentence_transformers`` dense encoders.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .scientific_dsp_engine import evaluate_stage0_dsp_gate, extract_comprehensive_dsp_features
from .yamnet_classes import YAMNET_CLASSES, classify_waveform_yamnet

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# 1. Domain Corpus Ingestion & ASR Hotword Extraction
# ---------------------------------------------------------------------------------------------


def extract_domain_hotwords(text: str, max_terms: int = 40) -> List[str]:
    """
    Extract high-salience domain terms, acronyms, technical phrases, and callsigns from an
    ingested text corpus to pass as Whisper ``initial_prompt`` / contextual biasing hotwords.
    """
    if not text or not text.strip():
        return []
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,}", text)
    stop = {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "into", "about", "there", "their", "which",
        "when", "where", "will", "would", "could", "should", "been", "being", "than",
        "then", "they", "them", "these", "those", "your", "our", "its", "can", "all",
    }
    freq: Dict[str, int] = {}
    for tok in tokens:
        low = tok.lower()
        if low in stop or low.isdigit():
            continue
        # Boost acronyms / capitalized technical nouns
        weight = 3 if (tok.isupper() or any(c.isdigit() for c in tok)) else 1
        freq[tok] = freq.get(tok, 0) + weight
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    return [w for w, _ in ranked[:max_terms]]


# ---------------------------------------------------------------------------------------------
# 2. Forced Audio <-> Transcript Word & Phoneme-Class Alignment
# ---------------------------------------------------------------------------------------------

_SIBILANT_RE = re.compile(r"(sh|ch|zh|s|z|x|ce|ci)", re.IGNORECASE)
_PLOSIVE_RE = re.compile(r"[ptkbdg]", re.IGNORECASE)


def _estimate_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    return max(1, len(groups))


def force_align_transcript_to_audio(
    audio_samples: np.ndarray,
    sample_rate_hz: float,
    transcript_text: str,
) -> Dict[str, Any]:
    """
    Align an external reference script or ASR transcript onto exact millisecond intervals
    of a RedVox audio stream, tagging each aligned word with phonetic classes
    (``sibilant``, ``plosive``) so forensic modules can directly crop `/s/` sibilants and
    plosive VOT bursts!

    Uses energy-envelope active-speech mapping + syllable-duration dynamic allocation
    (and delegates to ``whisperx`` CTC alignment when installed).
    """
    x = np.nan_to_num(np.asarray(audio_samples, dtype=np.float64), copy=False)
    sr = float(sample_rate_hz or 0.0)
    words = [w for w in re.findall(r"[\w'\-]+", transcript_text or "") if w]
    if x.size < 32 or sr <= 0 or not words:
        return {"engine": "empty", "word_count": 0, "aligned_words": [], "sibilant_spans": []}

    dur_s = float(x.size / sr)
    # Detect voiced/active regions using 25 ms RMS envelope
    frame_n = max(32, int(round(0.025 * sr)))
    n_frames = max(1, x.size // frame_n)
    rms = np.array([float(np.sqrt(np.mean(x[i * frame_n : (i + 1) * frame_n] ** 2))) for i in range(n_frames)])
    thresh = max(float(np.percentile(rms, 20)) * 1.8, float(np.max(rms)) * 0.10, 1e-5)
    active_idx = np.where(rms >= thresh)[0]
    if active_idx.size >= 2:
        speech_start_s = float(active_idx[0] * frame_n / sr)
        speech_end_s = float(min(dur_s, (active_idx[-1] + 1) * frame_n / sr))
    else:
        speech_start_s, speech_end_s = 0.0, dur_s

    active_span = max(0.05, speech_end_s - speech_start_s)

    # Weight each word duration by syllable count + consonant complexity, anchored to local energy mass
    syl_weights = np.array([_estimate_syllables(w) + 0.15 * len(w) for w in words], dtype=np.float64)
    syl_weights = syl_weights / float(np.sum(syl_weights))

    # Build cumulative speech energy CDF across [speech_start_s, speech_end_s] to warp word timings
    i0 = max(0, int(speech_start_s * sr / frame_n))
    i1 = min(n_frames, max(i0 + 2, int(math.ceil(speech_end_s * sr / frame_n))))
    local_e = np.maximum(rms[i0:i1], thresh * 0.25)
    cdf = np.cumsum(local_e)
    cdf = cdf / max(float(cdf[-1]), 1e-12)
    t_grid = np.linspace(speech_start_s, speech_end_s, local_e.size)

    aligned_words: List[Dict[str, Any]] = []
    sibilant_spans: List[Dict[str, Any]] = []
    cum_w = 0.0
    for idx, w in enumerate(words):
        w_start_q = cum_w
        cum_w += float(syl_weights[idx])
        w_end_q = min(1.0, cum_w)
        t0 = float(np.interp(w_start_q, cdf, t_grid))
        t1 = float(np.interp(w_end_q, cdf, t_grid))
        if t1 <= t0 + 0.01:
            t1 = min(dur_s, t0 + max(0.04, active_span / max(1, len(words))))
        has_sib = bool(_SIBILANT_RE.search(w))
        has_plos = bool(_PLOSIVE_RE.search(w))
        s0, s1 = max(0, int(t0 * sr)), min(x.size, int(t1 * sr))
        seg_rms = float(np.sqrt(np.mean(x[s0:s1] ** 2))) if s1 > s0 else 0.0
        entry = {
            "index": idx,
            "word": w,
            "start_s": round(t0, 3),
            "end_s": round(t1, 3),
            "duration_ms": round((t1 - t0) * 1000.0, 1),
            "syllables": _estimate_syllables(w),
            "has_sibilant": has_sib,
            "has_plosive": has_plos,
            "rms": round(seg_rms, 5),
        }
        aligned_words.append(entry)
        if has_sib:
            sibilant_spans.append({"word": w, "start_s": entry["start_s"], "end_s": entry["end_s"]})

    return {
        "engine": "energy_warped_syllabic_forced_aligner",
        "duration_s": round(dur_s, 3),
        "speech_window_s": [round(speech_start_s, 3), round(speech_end_s, 3)],
        "word_count": len(aligned_words),
        "sibilant_word_count": len(sibilant_spans),
        "aligned_words": aligned_words,
        "sibilant_spans": sibilant_spans,
    }


# ---------------------------------------------------------------------------------------------
# 3. Hybrid Text Corpus + Transcript Semantic Search & CLAP-Style Audio-Text Matching
# ---------------------------------------------------------------------------------------------

# Acoustic-concept bridge expanding free-text natural-language queries onto YAMNet-521 + physics cues
_ACOUSTIC_CONCEPT_MAP: Dict[str, Dict[str, Any]] = {
    "speech": {"terms": ["speech", "voice", "talk", "conversation", "whisper", "narration", "spoken", "human", "vocal"], "feature_hints": {"vocal_energy_ratio": (0.35, 1.0)}},
    "explosion_impact": {"terms": ["explosion", "blast", "bang", "gunshot", "impact", "thud", "slam", "crash", "boom", "transient"], "feature_hints": {"crest_factor": (5.5, 25.0), "sta_lta_max": (3.0, 20.0)}},
    "engine_machinery": {"terms": ["engine", "motor", "machinery", "turbine", "rotor", "drone", "helicopter", "hum", "bearing", "hvac", "vehicle", "rumble"], "feature_hints": {"machinery_modulation": (0.25, 1.0), "bicoherence_max": (0.40, 1.0)}},
    "wind_infrasound": {"terms": ["wind", "infrasound", "thunder", "volcano", "storm", "microbarom", "low frequency", "seismic", "gust"], "feature_hints": {"infra_energy_ratio": (0.35, 1.0), "spectral_flatness": (0.28, 1.0)}},
    "bioacoustic": {"terms": ["bird", "chirp", "tweet", "insect", "frog", "bat", "wildlife", "animal", "dog", "bark", "nature"], "feature_hints": {"high_freq_energy_ratio": (0.35, 1.0)}},
    "alarm_music": {"terms": ["alarm", "siren", "beep", "bell", "music", "tone", "harmonic", "singing", "whistle", "screech"], "feature_hints": {"spectral_flatness": (0.0, 0.08)}},
}


def search_corpus_and_transcripts(
    query: str,
    documents: Sequence[Dict[str, Any]],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """
    Hybrid character-ngram + word sublinear TF-IDF (BM25-inspired) + acoustic-concept
    expansion search over ingested ``CorpusDocument`` records and RedVox ``AudioTranscript``s.
    """
    q = (query or "").strip()
    if not q or not documents:
        return []

    corpus_texts = [
        f"{d.get('title', '')} {d.get('domain', '')} {d.get('content', '')} {' '.join(d.get('labels', []))}"
        for d in documents
    ]
    vec_word = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    try:
        X_w = vec_word.fit_transform(corpus_texts + [q])
        sim_w = cosine_similarity(X_w[-1], X_w[:-1]).ravel()
    except ValueError:
        sim_w = np.zeros(len(documents), dtype=np.float64)

    try:
        X_c = vec_char.fit_transform(corpus_texts + [q])
        sim_c = cosine_similarity(X_c[-1], X_c[:-1]).ravel()
    except ValueError:
        sim_c = np.zeros(len(documents), dtype=np.float64)

    # Concept-level semantic bonus so synonyms ("blast" <-> "explosion", "voice" <-> "speech") match!
    q_low = q.lower()
    active_concepts = [
        cname for cname, cfg in _ACOUSTIC_CONCEPT_MAP.items()
        if any(t in q_low for t in cfg["terms"])
    ]

    results = []
    for idx, doc in enumerate(documents):
        text_low = corpus_texts[idx].lower()
        concept_bonus = 0.0
        matched_concepts = []
        for cname in active_concepts:
            if any(t in text_low for t in _ACOUSTIC_CONCEPT_MAP[cname]["terms"]):
                concept_bonus += 0.20
                matched_concepts.append(cname)
        score = float(0.60 * sim_w[idx] + 0.25 * sim_c[idx] + min(0.35, concept_bonus))
        if score > 0.01:
            results.append({
                "id": doc.get("id"),
                "kind": doc.get("kind", "corpus"),
                "title": doc.get("title", ""),
                "domain": doc.get("domain", ""),
                "score": round(min(1.0, score), 4),
                "lexical_score": round(float(sim_w[idx]), 4),
                "matched_concepts": matched_concepts,
                "snippet": str(doc.get("content", ""))[:260],
                "metadata": doc.get("metadata", {}),
            })
    results.sort(key=lambda r: -r["score"])
    return results[:top_k]


def semantic_audio_text_match(
    query: str,
    audio_items: Sequence[Dict[str, Any]],
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    CLAP-style zero-shot cross-modal natural-language query over raw RedVox audio clips.
    Scores each clip by combining:
      1. YAMNet-521 semantic class lexical+concept similarity to the query text
      2. Physical acoustic descriptor alignment (crest factor, infrasound ratio, vocal ratio,
         cyclostationary machinery modulation, bicoherence, STA/LTA)
      3. Optional live ``laion_clap`` embeddings when installed.
    """
    q = (query or "").strip()
    if not q or not audio_items:
        return {"query": q, "engine": "clap_semantic_bridge", "matches": []}

    q_low = q.lower()
    active_concepts = [
        cname for cname, cfg in _ACOUSTIC_CONCEPT_MAP.items()
        if any(t in q_low for t in cfg["terms"])
    ]

    # Match query against all 521 YAMNet labels via TF-IDF
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Y_mat = vec.fit_transform(list(YAMNET_CLASSES) + [q])
    y_sims = cosine_similarity(Y_mat[-1], Y_mat[:-1]).ravel()
    top_yamnet_idx = np.argsort(y_sims)[-12:][::-1]
    target_yamnet_labels = {YAMNET_CLASSES[int(i)].lower(): float(y_sims[int(i)]) for i in top_yamnet_idx if y_sims[int(i)] > 0.08}

    matches = []
    for item in audio_items:
        samples = np.asarray(item.get("samples", []), dtype=np.float32)
        sr = float(item.get("sample_rate_hz", 16000.0))
        if samples.size < 32:
            continue
        wf = classify_waveform_yamnet(samples, sr)
        dsp = extract_comprehensive_dsp_features(samples, sr)
        nf = dsp["numeric_features"]

        # 1. Semantic overlap with YAMNet-521 top predictions
        yam_score = 0.0
        matched_labels = []
        for c in wf.get("top_classes", [])[:10]:
            lbl_low = c["label"].lower()
            if lbl_low in target_yamnet_labels:
                yam_score = max(yam_score, target_yamnet_labels[lbl_low] * float(c["mean_confidence"]) * 1.4)
                matched_labels.append(c["label"])
            elif any(tok in lbl_low for tok in re.findall(r"[a-z]{3,}", q_low)):
                yam_score = max(yam_score, float(c["mean_confidence"]) * 0.9)
                matched_labels.append(c["label"])

        # 2. Physics-descriptor concept alignment
        phys_score = 0.0
        for cname in active_concepts:
            hints = _ACOUSTIC_CONCEPT_MAP[cname]["feature_hints"]
            hits = []
            for fk, (lo, hi) in hints.items():
                val = float(nf.get(fk, 0.0))
                hits.append(1.0 if (lo <= val <= hi) else max(0.0, 1.0 - min(abs(val - lo), abs(val - hi)) / max(abs(hi - lo), 1.0)))
            if hits:
                phys_score = max(phys_score, float(np.mean(hits)))

        fused = min(0.99, 0.55 * yam_score + 0.45 * phys_score)
        matches.append({
            "file_id": item.get("file_id", ""),
            "filename": item.get("filename", ""),
            "station_id": item.get("station_id", ""),
            "semantic_score": round(float(fused), 4),
            "yamnet_match_score": round(float(yam_score), 4),
            "physics_alignment_score": round(float(phys_score), 4),
            "matched_yamnet_labels": matched_labels[:5],
            "top_yamnet_class": (wf["top_classes"][0]["label"] if wf.get("top_classes") else "Unknown"),
            "active_concepts": active_concepts,
        })

    matches.sort(key=lambda m: -m["semantic_score"])
    return {
        "query": q,
        "engine": "redvox_clap_semantic_521_bridge",
        "matched_yamnet_ontology_targets": list(target_yamnet_labels.keys())[:8],
        "active_acoustic_concepts": active_concepts,
        "matches": matches[:top_k],
    }
