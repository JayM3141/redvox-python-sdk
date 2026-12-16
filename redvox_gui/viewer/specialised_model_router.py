"""
Specialised ML Model Routing Index, HuggingFace Hub / Inference Router Integration,
Local Model Selection, and Memory-Augmented Contextual LinUCB Self-RL Router.

Key capabilities:
  - **Specialised Domain Model Index** (18 curated acoustic, infrasound/seismic, bioacoustic,
    speech ASR, speaker diarization, speaker verification, audio enhancement, multimodal CLAP,
    text/audio embedding, sensor fusion, and NLU models — NOT generic catch-all LLMs!) plus
    automatic synchronization of user-trained local ``MLModelArtifact`` ONNX models.
  - **HuggingFace Hub & Inference Router Connectivity** via lightweight ``requests`` (no heavy
    extra libraries required): token verification (``whoami-v2``), live Hub search filtered to
    specialised pipeline tags, 1-click import into the routing index, and remote inference dispatch
    with automatic offline/error fallback to local offline-capable models.
  - **Local Model Registration**: register local ``.onnx``, ``.safetensors``, ``.bin``, ``.pt``,
    or local HuggingFace snapshot directories for offline-first selection.
  - **Self-Reinforcement Learning (Contextual LinUCB + Hybrid Memory Prior)**:
    8-D normalized context vector, disjoint LinUCB matrices ``(A, b)`` persisted per model in
    ``SpecialisedModelEntry``, similarity-weighted episodic reward recall from
    ``hybrid_memory_engine.recall_routing_priors``, automatic multi-objective reward shaping,
    explicit human-in-the-loop reward feedback, and offline experience-replay consolidation.
"""

from __future__ import annotations

import io
import json
import logging
import math
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from django.utils import timezone as dj_tz

from .hybrid_memory_engine import recall_routing_priors, upsert_memory
from .models import MLModelArtifact, RoutingDecisionEvent, SpecialisedModelEntry, VectorMemoryRecord
from .profile_settings import decode_secret, encode_secret, get_or_create_profile

logger = logging.getLogger(__name__)

HF_API_BASE = "https://huggingface.co/api"
HF_DEFAULT_INFERENCE_BASE = "https://router.huggingface.co/hf-inference/models"
CONTEXT_DIM = 8

ROUTING_POLICIES: List[Dict[str, str]] = [
    {"id": "auto_rl", "name": "Auto Self-RL (LinUCB + Memory Prior)", "description": "Balances exploration, learned contextual RL reward, and episodic k-NN memory recall."},
    {"id": "offline_first", "name": "Offline-First (Local Only / Edge)", "description": "Restricts routing strictly to offline-capable local ONNX/sklearn/snapshot models."},
    {"id": "huggingface_cloud", "name": "HuggingFace Cloud-First (with Local Fallback)", "description": "Prefers specialised HuggingFace Inference models when token & network are ready, falling back locally on error."},
    {"id": "lowest_latency", "name": "Lowest Latency (Real-Time)", "description": "Prioritizes fastest edge models for continuous streaming & low-latency inference."},
    {"id": "highest_accuracy", "name": "Highest Accuracy (Forensic / Research)", "description": "Prioritizes maximum domain quality score & learned accuracy reward regardless of latency."},
    {"id": "cost_saver", "name": "Cost Saver (Free Local Priority)", "description": "Prefers zero-cost local INT8 models before invoking external paid/metered APIs."},
    {"id": "pinned", "name": "Pinned / Manual Model Selection", "description": "Always routes to the user's pinned model for that domain (or explicitly passed model_id)."},
]

DOMAIN_SPECIALTIES: List[Dict[str, str]] = [
    {"id": "acoustic_event", "label": "Acoustic Event Classification (AudioSet/521)", "hf_tag": "audio-classification"},
    {"id": "infrasound_seismic", "label": "Infrasound & Seismo-Acoustic (<=800 Hz)", "hf_tag": "audio-classification"},
    {"id": "bioacoustics", "label": "Bioacoustics & Wildlife Vocalization", "hf_tag": "audio-classification"},
    {"id": "speech_asr", "label": "Speech Recognition / Transcription (ASR)", "hf_tag": "automatic-speech-recognition"},
    {"id": "speaker_diarization", "label": "Multi-Speaker Diarization", "hf_tag": "audio-classification"},
    {"id": "speaker_verification", "label": "Speaker Verification & Voice Forensics", "hf_tag": "audio-classification"},
    {"id": "audio_enhancement", "label": "Audio Denoising & Source Separation", "hf_tag": "audio-to-audio"},
    {"id": "audio_embedding", "label": "Acoustic Embedding / Vectorisation", "hf_tag": "feature-extraction"},
    {"id": "multimodal_clap", "label": "Multimodal Audio-Text Retrieval (CLAP)", "hf_tag": "zero-shot-audio-classification"},
    {"id": "text_embedding", "label": "Text & Transcript Embedding", "hf_tag": "feature-extraction"},
    {"id": "sensor_fusion", "label": "Multi-Sensor Late-Fusion CNN", "hf_tag": "tabular-classification"},
    {"id": "activity_graph", "label": "Multi-Station Activity Graph CNN (GAT)", "hf_tag": "graph-ml"},
    {"id": "environmental", "label": "Environmental & Barometric Ensemble", "hf_tag": "tabular-classification"},
    {"id": "nlu_summary", "label": "Scientific NLU & Executive Summarization", "hf_tag": "summarization"},
]

CURATED_SPECIALISED_MODELS: List[Dict[str, Any]] = [
    # --- Local Offline-Capable RedVox ONNX INT8 / DSP Models ---
    {
        "model_id": "local:yamnet_audio_onnx_int8",
        "display_name": "RedVox YAMNet-521 (ONNX INT8)",
        "repo_id": "google/yamnet",
        "provider": "local_onnx",
        "domain_specialty": "acoustic_event",
        "modality": "audio",
        "pipeline_tag": "audio-classification",
        "embedding_dim": 1024,
        "sample_rate_hz": 16000,
        "latency_ms_est": 18.0,
        "ram_mb_est": 14.0,
        "quality_prior": 0.80,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": True,
        "license_name": "apache-2.0",
        "description": "Quantized INT8 AudioSet-521 environmental & acoustic event classifier executing natively inside ONNX Runtime CPU.",
        "tags": ["audioset", "yamnet", "onnx", "int8", "edge", "521-classes"],
    },
    {
        "model_id": "local:infrasound_cwt_cnn_onnx",
        "display_name": "RedVox Infrasound CWT/Stockwell CNN",
        "repo_id": "redvox/infrasound-cwt-cnn",
        "provider": "local_onnx",
        "domain_specialty": "infrasound_seismic",
        "modality": "audio",
        "pipeline_tag": "audio-classification",
        "embedding_dim": 128,
        "sample_rate_hz": 80,
        "latency_ms_est": 12.0,
        "ram_mb_est": 9.0,
        "quality_prior": 0.86,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": True,
        "license_name": "apache-2.0",
        "description": "Specialised sub-audible & seismo-acoustic classifier tuned for 80–800 Hz RedVox captures (explosions, wind, volcanic, microbaroms).",
        "tags": ["infrasound", "seismic", "cwt", "stockwell", "80hz", "geophysics"],
    },
    {
        "model_id": "local:late_fusion_multimodal_onnx",
        "display_name": "RedVox Gated Late-Fusion Multimodal CNN",
        "repo_id": "redvox/late-fusion-cnn",
        "provider": "local_onnx",
        "domain_specialty": "sensor_fusion",
        "modality": "multimodal",
        "pipeline_tag": "tabular-classification",
        "embedding_dim": 128,
        "sample_rate_hz": 16000,
        "latency_ms_est": 16.0,
        "ram_mb_est": 12.0,
        "quality_prior": 0.85,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": True,
        "license_name": "apache-2.0",
        "description": "Modality-dropout gated CNN fusing audio, barometer, accelerometer, gyroscope, magnetometer & light telemetry.",
        "tags": ["multimodal", "sensor-fusion", "imu", "barometer", "onnx"],
    },
    {
        "model_id": "local:activity_graph_gat_onnx",
        "display_name": "RedVox Multi-Station Activity Graph CNN (GAT)",
        "repo_id": "redvox/activity-graph-gat",
        "provider": "local_onnx",
        "domain_specialty": "activity_graph",
        "modality": "multimodal",
        "pipeline_tag": "graph-ml",
        "embedding_dim": 128,
        "sample_rate_hz": 16000,
        "latency_ms_est": 22.0,
        "ram_mb_est": 15.0,
        "quality_prior": 0.84,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": False,
        "license_name": "apache-2.0",
        "description": "Graph Attention Network over simultaneous multi-phone RedVox sensor arrays capturing spatial TDOA & cross-station coupling.",
        "tags": ["gat", "graph", "multi-device", "array", "spatial"],
    },
    {
        "model_id": "local:adaboost_lightgbm_env",
        "display_name": "RedVox AdaBoost + LightGBM Environmental Tier-2",
        "repo_id": "redvox/env-adaboost-lgbm",
        "provider": "local_sklearn",
        "domain_specialty": "environmental",
        "modality": "sensor",
        "pipeline_tag": "tabular-classification",
        "embedding_dim": 64,
        "sample_rate_hz": 10,
        "latency_ms_est": 6.0,
        "ram_mb_est": 6.0,
        "quality_prior": 0.82,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": True,
        "license_name": "apache-2.0",
        "description": "Ultra-fast tabular ensemble for barometric pressure, temperature, humidity & IMU anomaly regimes.",
        "tags": ["adaboost", "lightgbm", "environmental", "fast", "edge"],
    },
    {
        "model_id": "local:voice_forensics_nonaccent",
        "display_name": "RedVox Non-Accent Voice Forensics & Unmasking",
        "repo_id": "redvox/voice-forensics-nonaccent",
        "provider": "local_sklearn",
        "domain_specialty": "speaker_verification",
        "modality": "audio",
        "pipeline_tag": "audio-classification",
        "embedding_dim": 128,
        "sample_rate_hz": 16000,
        "latency_ms_est": 28.0,
        "ram_mb_est": 11.0,
        "quality_prior": 0.83,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": False,
        "license_name": "apache-2.0",
        "description": "Extracts formant dispersion, sibilance centroid, tonality, jitter/shimmer & MFCC embeddings resilient to accent masking.",
        "tags": ["speaker-verification", "forensics", "unmasking", "non-accent", "offline"],
    },
    {
        "model_id": "local:spectral_diarizer_multispeaker",
        "display_name": "RedVox Spectral Cluster Multi-Speaker Diarizer (>2)",
        "repo_id": "redvox/spectral-diarizer",
        "provider": "local_sklearn",
        "domain_specialty": "speaker_diarization",
        "modality": "audio",
        "pipeline_tag": "audio-classification",
        "embedding_dim": 128,
        "sample_rate_hz": 16000,
        "latency_ms_est": 35.0,
        "ram_mb_est": 14.0,
        "quality_prior": 0.78,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": False,
        "license_name": "apache-2.0",
        "description": "Offline >2-speaker diarizer paired with persistent VoiceProfile tracking across sessions.",
        "tags": ["diarization", "multi-speaker", "offline", "voice-profile"],
    },
    {
        "model_id": "local:ev_master_dsp_enhancer",
        "display_name": "RedVox EV Master DSP Chain (REPET + MMSE + Notch)",
        "repo_id": "redvox/ev-master-dsp",
        "provider": "local_sklearn",
        "domain_specialty": "audio_enhancement",
        "modality": "audio",
        "pipeline_tag": "audio-to-audio",
        "embedding_dim": 128,
        "sample_rate_hz": 16000,
        "latency_ms_est": 42.0,
        "ram_mb_est": 10.0,
        "quality_prior": 0.84,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": False,
        "license_name": "apache-2.0",
        "description": "Tonal fan/hum notch + REPET repeating background removal + MMSE Wiener + formant/transient speech clarity DSP.",
        "tags": ["denoising", "repet", "wiener", "mmse", "forensic-audio"],
    },
    {
        "model_id": "local:hybrid_hash_embedder_128d",
        "display_name": "RedVox Hybrid Acoustic-Text Embedder (128-D)",
        "repo_id": "redvox/hybrid-hash-128d",
        "provider": "local_sklearn",
        "domain_specialty": "text_embedding",
        "modality": "text",
        "pipeline_tag": "feature-extraction",
        "embedding_dim": 128,
        "sample_rate_hz": 16000,
        "latency_ms_est": 2.0,
        "ram_mb_est": 4.0,
        "quality_prior": 0.72,
        "cost_tier": "free",
        "supports_offline": True,
        "supports_streaming": True,
        "license_name": "apache-2.0",
        "description": "Zero-latency offline word/char n-gram + spectral vectoriser outputting canonical RVX-VEC/1.0 128-D vectors.",
        "tags": ["embedding", "offline", "rvx-vec", "128d", "chroma"],
    },
    # --- Specialised HuggingFace Hub Models (Remote Inference Router / Optional Local Cache) ---
    {
        "model_id": "hf:MIT/ast-finetuned-audioset-10-10-0.4593",
        "display_name": "MIT AST Audio Spectrogram Transformer (AudioSet)",
        "repo_id": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "provider": "huggingface_inference",
        "domain_specialty": "acoustic_event",
        "modality": "audio",
        "pipeline_tag": "audio-classification",
        "embedding_dim": 768,
        "sample_rate_hz": 16000,
        "latency_ms_est": 420.0,
        "ram_mb_est": 345.0,
        "quality_prior": 0.94,
        "cost_tier": "api_free_tier",
        "supports_offline": False,
        "supports_streaming": False,
        "license_name": "bsd-3-clause",
        "description": "Convolution-free Audio Spectrogram Transformer achieving 0.459 mAP on AudioSet-527 acoustic event classification.",
        "tags": ["ast", "transformer", "audioset", "huggingface", "sota-audio"],
    },
    {
        "model_id": "hf:laion/larger_clap_general",
        "display_name": "LAION CLAP General (Zero-Shot Audio-Text)",
        "repo_id": "laion/larger_clap_general",
        "provider": "huggingface_inference",
        "domain_specialty": "multimodal_clap",
        "modality": "multimodal",
        "pipeline_tag": "zero-shot-audio-classification",
        "embedding_dim": 512,
        "sample_rate_hz": 48000,
        "latency_ms_est": 480.0,
        "ram_mb_est": 610.0,
        "quality_prior": 0.92,
        "cost_tier": "api_free_tier",
        "supports_offline": False,
        "supports_streaming": False,
        "license_name": "cc0-1.0",
        "description": "Contrastive Language-Audio Pretraining (630k+ audio-text pairs) for open-vocabulary sound detection & retrieval.",
        "tags": ["clap", "zero-shot", "multimodal", "48khz", "audio-text"],
    },
    {
        "model_id": "hf:openai/whisper-small",
        "display_name": "OpenAI Whisper Small (Multilingual ASR)",
        "repo_id": "openai/whisper-small",
        "provider": "huggingface_inference",
        "domain_specialty": "speech_asr",
        "modality": "audio",
        "pipeline_tag": "automatic-speech-recognition",
        "embedding_dim": 768,
        "sample_rate_hz": 16000,
        "latency_ms_est": 850.0,
        "ram_mb_est": 490.0,
        "quality_prior": 0.91,
        "cost_tier": "api_free_tier",
        "supports_offline": False,
        "supports_streaming": False,
        "license_name": "mit",
        "description": "Robust 244M-parameter multilingual speech recognition trained on 680k hours of weakly supervised audio.",
        "tags": ["whisper", "asr", "transcription", "multilingual"],
    },
    {
        "model_id": "hf:facebook/wav2vec2-base-960h",
        "display_name": "Meta Wav2Vec 2.0 Base (960h English ASR)",
        "repo_id": "facebook/wav2vec2-base-960h",
        "provider": "huggingface_inference",
        "domain_specialty": "speech_asr",
        "modality": "audio",
        "pipeline_tag": "automatic-speech-recognition",
        "embedding_dim": 768,
        "sample_rate_hz": 16000,
        "latency_ms_est": 380.0,
        "ram_mb_est": 360.0,
        "quality_prior": 0.87,
        "cost_tier": "api_free_tier",
        "supports_offline": False,
        "supports_streaming": True,
        "license_name": "apache-2.0",
        "description": "Fast CTC self-supervised English ASR & speech representation encoder for low-latency transcription.",
        "tags": ["wav2vec2", "asr", "ctc", "fast-speech"],
    },
    {
        "model_id": "hf:microsoft/wavlm-base-plus-sv",
        "display_name": "Microsoft WavLM-Base+ Speaker Verification",
        "repo_id": "microsoft/wavlm-base-plus-sv",
        "provider": "huggingface_inference",
        "domain_specialty": "speaker_verification",
        "modality": "audio",
        "pipeline_tag": "audio-classification",
        "embedding_dim": 512,
        "sample_rate_hz": 16000,
        "latency_ms_est": 410.0,
        "ram_mb_est": 380.0,
        "quality_prior": 0.93,
        "cost_tier": "api_free_tier",
        "supports_offline": False,
        "supports_streaming": False,
        "license_name": "apache-2.0",
        "description": "Noise-robust WavLM encoder fine-tuned on VoxCeleb for speaker verification and x-vector voice matching.",
        "tags": ["wavlm", "speaker-verification", "voxceleb", "x-vector"],
    },
    {
        "model_id": "hf:pyannote/speaker-diarization-3.1",
        "display_name": "pyannote.audio Speaker Diarization 3.1",
        "repo_id": "pyannote/speaker-diarization-3.1",
        "provider": "huggingface_inference",
        "domain_specialty": "speaker_diarization",
        "modality": "audio",
        "pipeline_tag": "audio-classification",
        "embedding_dim": 256,
        "sample_rate_hz": 16000,
        "latency_ms_est": 1100.0,
        "ram_mb_est": 520.0,
        "quality_prior": 0.95,
        "cost_tier": "gated_hf",
        "supports_offline": False,
        "supports_streaming": False,
        "license_name": "mit",
        "description": "Gold-standard pure-PyTorch multi-speaker diarization pipeline (requires gated HuggingFace token acceptance).",
        "tags": ["pyannote", "diarization", "multi-speaker", "sota"],
    },
    {
        "model_id": "hf:speechbrain/sepformer-wham",
        "display_name": "SpeechBrain SepFormer (Speech Separation)",
        "repo_id": "speechbrain/sepformer-wham",
        "provider": "huggingface_inference",
        "domain_specialty": "audio_enhancement",
        "modality": "audio",
        "pipeline_tag": "audio-to-audio",
        "embedding_dim": 256,
        "sample_rate_hz": 8000,
        "latency_ms_est": 920.0,
        "ram_mb_est": 440.0,
        "quality_prior": 0.91,
        "cost_tier": "api_free_tier",
        "supports_offline": False,
        "supports_streaming": False,
        "license_name": "apache-2.0",
        "description": "Transformer-based dual-path speech separation & noisy cocktail-party denoising model.",
        "tags": ["speechbrain", "sepformer", "separation", "enhancement"],
    },
    {
        "model_id": "hf:google/bird-vocalization-classifier",
        "display_name": "Google Perch Bioacoustics / Bird Classifier",
        "repo_id": "google/bird-vocalization-classifier",
        "provider": "huggingface_inference",
        "domain_specialty": "bioacoustics",
        "modality": "audio",
        "pipeline_tag": "audio-classification",
        "embedding_dim": 1280,
        "sample_rate_hz": 32000,
        "latency_ms_est": 510.0,
        "ram_mb_est": 320.0,
        "quality_prior": 0.93,
        "cost_tier": "api_free_tier",
        "supports_offline": False,
        "supports_streaming": False,
        "license_name": "apache-2.0",
        "description": "Specialised ecological/bioacoustic classifier & 1280-D embedding model spanning 10,000+ avian & wildlife vocalizations.",
        "tags": ["bioacoustics", "perch", "wildlife", "birds", "32khz"],
    },
    {
        "model_id": "hf:BAAI/bge-small-en-v1.5",
        "display_name": "BAAI BGE-Small-en-v1.5 (384-D Text Embedder)",
        "repo_id": "BAAI/bge-small-en-v1.5",
        "provider": "huggingface_inference",
        "domain_specialty": "text_embedding",
        "modality": "text",
        "pipeline_tag": "feature-extraction",
        "embedding_dim": 384,
        "sample_rate_hz": 16000,
        "latency_ms_est": 190.0,
        "ram_mb_est": 135.0,
        "quality_prior": 0.91,
        "cost_tier": "api_free_tier",
        "supports_offline": False,
        "supports_streaming": True,
        "license_name": "mit",
        "description": "Compact high-precision 384-D retrieval embedder ideal for semantic transcript & hybrid memory vectorisation (auto-projected to RVX-VEC/1.0).",
        "tags": ["bge", "embedding", "384d", "retrieval", "rag"],
    },
]


# ---------------------------------------------------------------------------------------------
# 1. Specialised Model Index Seeding & Local Artifact Sync
# ---------------------------------------------------------------------------------------------


def _identity_a() -> List[List[float]]:
    return [[1.0 if i == j else 0.0 for j in range(CONTEXT_DIM)] for i in range(CONTEXT_DIM)]


def _zero_b() -> List[float]:
    return [0.0 for _ in range(CONTEXT_DIM)]


def ensure_specialised_index_seeded() -> int:
    """Seed the curated specialised model index and sync all user-trained ``MLModelArtifact`` rows."""
    created = 0
    for spec in CURATED_SPECIALISED_MODELS:
        _, is_new = SpecialisedModelEntry.objects.get_or_create(
            model_id=spec["model_id"],
            defaults={
                "display_name": spec["display_name"],
                "repo_id": spec.get("repo_id", ""),
                "provider": spec["provider"],
                "domain_specialty": spec["domain_specialty"],
                "modality": spec["modality"],
                "pipeline_tag": spec.get("pipeline_tag", ""),
                "embedding_dim": int(spec.get("embedding_dim", 128)),
                "sample_rate_hz": int(spec.get("sample_rate_hz", 16000)),
                "latency_ms_est": float(spec.get("latency_ms_est", 25.0)),
                "ram_mb_est": float(spec.get("ram_mb_est", 16.0)),
                "quality_prior": float(spec.get("quality_prior", 0.78)),
                "cost_tier": spec.get("cost_tier", "free"),
                "supports_offline": bool(spec.get("supports_offline", True)),
                "supports_streaming": bool(spec.get("supports_streaming", False)),
                "license_name": spec.get("license_name", "apache-2.0"),
                "description": spec.get("description", ""),
                "tags_json": list(spec.get("tags") or []),
                "enabled": True,
                "source_origin": "curated_index",
                "rl_linucb_a_json": _identity_a(),
                "rl_linucb_b_json": _zero_b(),
            },
        )
        if is_new:
            created += 1

    # Sync any fine-tuned custom local ONNX artifacts into the routing repository
    try:
        for art in MLModelArtifact.objects.filter(is_active=True)[:50]:
            mid = f"custom:{art.model_id}"
            SpecialisedModelEntry.objects.update_or_create(
                model_id=mid,
                defaults={
                    "display_name": f"{art.display_name} (Custom ONNX)",
                    "repo_id": art.model_id,
                    "provider": "local_onnx",
                    "domain_specialty": "acoustic_event",
                    "modality": "audio",
                    "pipeline_tag": "audio-classification",
                    "local_path": art.artifact_relpath or "",
                    "embedding_dim": 1024,
                    "latency_ms_est": 14.0,
                    "ram_mb_est": max(4.0, float(art.model_size_mb or 4.0) * 2.0),
                    "quality_prior": 0.85,
                    "cost_tier": "free",
                    "supports_offline": True,
                    "description": f"User fine-tuned {art.model_family} ({art.quantization}) model. Classes: {', '.join((art.class_labels_json or [])[:6])}",
                    "tags_json": ["custom-finetuned", "onnx", str(art.preset_template or "custom")],
                    "metrics_json": art.metrics_json if isinstance(art.metrics_json, dict) else {},
                    "source_origin": "custom_finetune",
                },
            )
    except Exception:  # noqa: BLE001
        pass
    return created


def list_specialised_models(
    domain: Optional[str] = None,
    provider: Optional[str] = None,
    offline_only: bool = False,
    query: str = "",
) -> List[Dict[str, Any]]:
    ensure_specialised_index_seeded()
    qs = SpecialisedModelEntry.objects.all()
    if domain and domain != "all":
        qs = qs.filter(domain_specialty=domain)
    if provider and provider != "all":
        qs = qs.filter(provider=provider)
    if offline_only:
        qs = qs.filter(supports_offline=True)
    items = [m.to_dict() for m in qs]
    q = (query or "").strip().lower()
    if q:
        items = [
            it for it in items
            if q in it["display_name"].lower()
            or q in it["model_id"].lower()
            or q in it["repo_id"].lower()
            or q in it["domain_specialty"].lower()
            or q in it["description"].lower()
            or any(q in str(t).lower() for t in it["tags"])
        ]
    return items


# ---------------------------------------------------------------------------------------------
# 2. HuggingFace Hub & Inference Router Connectivity
# ---------------------------------------------------------------------------------------------


def get_huggingface_config() -> Dict[str, Any]:
    prof = get_or_create_profile()
    if prof is None:
        return {"connected": False, "has_token": False, "username": "", "endpoint_url": HF_DEFAULT_INFERENCE_BASE, "token": ""}
    tok = decode_secret(getattr(prof, "huggingface_token_stored", ""))
    return {
        "connected": bool(tok),
        "has_token": bool(tok),
        "token_preview": (f"{tok[:8]}…{tok[-4:]}" if len(tok) > 14 else ("***" if tok else "")),
        "username": getattr(prof, "huggingface_username", "") or "",
        "endpoint_url": getattr(prof, "huggingface_endpoint_url", "") or HF_DEFAULT_INFERENCE_BASE,
        "token": tok,
        "ml_routing_policy": getattr(prof, "ml_routing_policy", "auto_rl") or "auto_rl",
    }


def save_and_verify_huggingface_token(
    token: Optional[str] = None,
    endpoint_url: Optional[str] = None,
    routing_policy: Optional[str] = None,
    verify: bool = True,
) -> Dict[str, Any]:
    prof = get_or_create_profile()
    if prof is None:
        return {"success": False, "error": "Profile storage unavailable."}

    if endpoint_url is not None and str(endpoint_url).strip():
        prof.huggingface_endpoint_url = str(endpoint_url).strip().rstrip("/")
    if routing_policy and str(routing_policy).strip() in {p["id"] for p in ROUTING_POLICIES}:
        prof.ml_routing_policy = str(routing_policy).strip()

    if token is not None:
        clean_tok = str(token).strip()
        if clean_tok == "":
            prof.huggingface_token_stored = ""
            prof.huggingface_username = ""
            prof.save()
            return {"success": True, "verified": False, "message": "HuggingFace API token cleared.", "config": _safe_hf_cfg()}
        prof.huggingface_token_stored = encode_secret(clean_tok)
    prof.save()

    active_tok = decode_secret(prof.huggingface_token_stored)
    verified = False
    whoami_info: Dict[str, Any] = {}
    note = "HuggingFace settings saved."

    if verify and active_tok:
        try:
            resp = requests.get(
                f"{HF_API_BASE}/whoami-v2",
                headers={"Authorization": f"Bearer {active_tok}", "User-Agent": "RedVoxMLRouter/1.0"},
                timeout=6.0,
            )
            if resp.status_code == 200:
                whoami_info = resp.json()
                uname = str(whoami_info.get("name") or whoami_info.get("fullname") or "hf-user")
                prof.huggingface_username = uname[:128]
                prof.save(update_fields=["huggingface_username", "updated_at"])
                verified = True
                note = f"Connected and verified HuggingFace token for '{uname}'."
            else:
                note = f"Token saved, but HuggingFace verification returned HTTP {resp.status_code}."
        except Exception as exc:  # noqa: BLE001
            note = f"Token saved (offline or verification unreachable: {str(exc)[:120]})."

    return {
        "success": True,
        "verified": verified,
        "message": note,
        "whoami": {"name": whoami_info.get("name"), "type": whoami_info.get("type"), "orgs": [o.get("name") for o in (whoami_info.get("orgs") or [])[:5]]} if whoami_info else {},
        "config": _safe_hf_cfg(),
    }


def _safe_hf_cfg() -> Dict[str, Any]:
    cfg = get_huggingface_config()
    cfg.pop("token", None)
    return cfg


def search_huggingface_hub(
    query: str = "",
    pipeline_tag: str = "audio-classification",
    limit: int = 12,
) -> Dict[str, Any]:
    """Query the live HuggingFace Hub REST API for specialised audio/speech/embedding models."""
    cfg = get_huggingface_config()
    headers = {"User-Agent": "RedVoxMLRouter/1.0"}
    if cfg["token"]:
        headers["Authorization"] = f"Bearer {cfg['token']}"
    params: Dict[str, Any] = {
        "sort": "downloads",
        "direction": "-1",
        "limit": max(1, min(30, int(limit))),
    }
    if query.strip():
        params["search"] = query.strip()
    if pipeline_tag and pipeline_tag != "all":
        params["pipeline_tag"] = pipeline_tag

    try:
        resp = requests.get(f"{HF_API_BASE}/models", params=params, headers=headers, timeout=8.0)
        resp.raise_for_status()
        raw_list = resp.json()
        existing_repos = set(SpecialisedModelEntry.objects.values_list("repo_id", flat=True))
        results = []
        for m in raw_list:
            rid = str(m.get("id") or m.get("modelId") or "")
            if not rid:
                continue
            results.append({
                "repo_id": rid,
                "pipeline_tag": m.get("pipeline_tag") or pipeline_tag,
                "downloads": int(m.get("downloads") or 0),
                "likes": int(m.get("likes") or 0),
                "library_name": m.get("library_name") or "",
                "gated": bool(m.get("gated", False)),
                "private": bool(m.get("private", False)),
                "tags": (m.get("tags") or [])[:8],
                "already_indexed": rid in existing_repos,
            })
        return {"success": True, "online": True, "count": len(results), "models": results}
    except Exception as exc:  # noqa: BLE001
        return {"success": False, "online": False, "error": f"HuggingFace Hub search unreachable: {str(exc)[:180]}", "models": []}


def import_huggingface_model(
    repo_id: str,
    domain_specialty: str = "acoustic_event",
    display_name: str = "",
    pipeline_tag: str = "",
    embedding_dim: int = 768,
) -> SpecialisedModelEntry:
    """Import a HuggingFace model repo into the Specialised Model Routing Index."""
    rid = str(repo_id or "").strip().strip("/")
    if not rid or "/" not in rid:
        raise ValueError("Provide a valid HuggingFace repository ID (e.g. 'MIT/ast-finetuned-audioset-10-10-0.4593').")
    ensure_specialised_index_seeded()
    cfg = get_huggingface_config()
    headers = {"User-Agent": "RedVoxMLRouter/1.0"}
    if cfg["token"]:
        headers["Authorization"] = f"Bearer {cfg['token']}"

    meta: Dict[str, Any] = {}
    try:
        resp = requests.get(f"{HF_API_BASE}/models/{rid}", headers=headers, timeout=6.0)
        if resp.status_code == 200:
            meta = resp.json()
    except Exception:  # noqa: BLE001
        pass

    tag = pipeline_tag or str(meta.get("pipeline_tag") or "audio-classification")
    modality = "text" if tag in ("feature-extraction", "summarization", "text-classification", "text-generation") else (
        "multimodal" if "zero-shot-audio" in tag else "audio"
    )
    mid = f"hf:{rid}"
    entry, _ = SpecialisedModelEntry.objects.update_or_create(
        model_id=mid,
        defaults={
            "display_name": display_name.strip() or f"{rid.split('/')[-1]} ({rid.split('/')[0]})",
            "repo_id": rid,
            "provider": "huggingface_inference",
            "domain_specialty": domain_specialty or "acoustic_event",
            "modality": modality,
            "pipeline_tag": tag,
            "embedding_dim": int(embedding_dim or 768),
            "sample_rate_hz": 16000,
            "latency_ms_est": 450.0,
            "ram_mb_est": 350.0,
            "quality_prior": 0.88,
            "cost_tier": "gated_hf" if meta.get("gated") else "api_free_tier",
            "supports_offline": False,
            "license_name": str((meta.get("cardData") or {}).get("license") or "see-hf-card")[:64],
            "description": f"Imported from HuggingFace Hub ({rid}). Pipeline: {tag}. Downloads: {meta.get('downloads', 'n/a')}.",
            "tags_json": list((meta.get("tags") or ["huggingface"])[:10]),
            "metrics_json": {"downloads": int(meta.get("downloads") or 0), "likes": int(meta.get("likes") or 0)},
            "enabled": True,
            "source_origin": "huggingface_hub",
            "rl_linucb_a_json": _identity_a(),
            "rl_linucb_b_json": _zero_b(),
        },
    )
    return entry


def register_local_model(
    local_path: str,
    display_name: str,
    domain_specialty: str = "acoustic_event",
    modality: str = "audio",
    embedding_dim: int = 128,
    sample_rate_hz: int = 16000,
    description: str = "",
) -> SpecialisedModelEntry:
    """Register a local `.onnx`, `.safetensors`, `.bin`, `.pt`, or HF snapshot directory."""
    lp = str(local_path or "").strip()
    if not lp:
        raise ValueError("Provide a local file or directory path for the model.")
    p = Path(lp)
    size_mb = 25.0
    exists_now = False
    if p.exists():
        exists_now = True
        if p.is_file():
            size_mb = round(max(0.5, p.stat().st_size / (1024 * 1024)), 2)
        elif p.is_dir():
            tot = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            size_mb = round(max(1.0, tot / (1024 * 1024)), 2)
    slug = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in (display_name or p.stem).lower()).strip("_")[:60] or uuid.uuid4().hex[:8]
    provider = "local_onnx" if p.suffix.lower() == ".onnx" else "huggingface_local_cache"
    entry, _ = SpecialisedModelEntry.objects.update_or_create(
        model_id=f"local_user:{slug}",
        defaults={
            "display_name": display_name.strip() or p.name,
            "repo_id": p.name,
            "provider": provider,
            "domain_specialty": domain_specialty or "acoustic_event",
            "modality": modality or "audio",
            "pipeline_tag": "audio-classification",
            "local_path": str(p),
            "embedding_dim": int(embedding_dim or 128),
            "sample_rate_hz": int(sample_rate_hz or 16000),
            "latency_ms_est": 24.0 if provider == "local_onnx" else 85.0,
            "ram_mb_est": size_mb * 1.5,
            "quality_prior": 0.84,
            "cost_tier": "free",
            "supports_offline": True,
            "description": description or f"User-registered local model ({'verified on disk' if exists_now else 'path recorded'}, {size_mb} MB).",
            "tags_json": ["local-model", "offline", p.suffix.lstrip(".") or "directory"],
            "enabled": True,
            "source_origin": "local_filesystem",
            "rl_linucb_a_json": _identity_a(),
            "rl_linucb_b_json": _zero_b(),
        },
    )
    return entry


def _invoke_huggingface_inference(
    entry: SpecialisedModelEntry,
    payload: Dict[str, Any],
    query_text: str,
    candidate_labels: Optional[List[str]] = None,
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Call HuggingFace Inference Router for a specialised model."""
    cfg = get_huggingface_config()
    if not cfg["token"]:
        raise RuntimeError("HuggingFace API token not configured.")
    base = (entry.endpoint_url or cfg["endpoint_url"] or HF_DEFAULT_INFERENCE_BASE).rstrip("/")
    url = base if entry.repo_id in base else f"{base}/{entry.repo_id}"
    headers = {"Authorization": f"Bearer {cfg['token']}", "User-Agent": "RedVoxMLRouter/1.0"}

    audio = payload.get("audio")
    sr = int(round(float(payload.get("sample_rate") or entry.sample_rate_hz or 16000)))
    if entry.modality == "audio" and audio is not None and len(audio) > 0:
        from scipy.io import wavfile
        sig = np.asarray(audio, dtype=np.float32).ravel()[: sr * 15]
        pk = float(np.max(np.abs(sig))) or 1.0
        pcm = np.clip((sig / pk) * 32767.0, -32768, 32767).astype("<i2")
        buf = io.BytesIO()
        wavfile.write(buf, max(8000, sr), pcm)
        headers["Content-Type"] = "audio/wav"
        resp = requests.post(url, data=buf.getvalue(), headers=headers, timeout=timeout_s)
    elif entry.pipeline_tag == "zero-shot-audio-classification" and audio is not None:
        import base64
        from scipy.io import wavfile
        sig = np.asarray(audio, dtype=np.float32).ravel()[: sr * 10]
        pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
        buf = io.BytesIO()
        wavfile.write(buf, max(8000, sr), pcm)
        headers["Content-Type"] = "application/json"
        resp = requests.post(
            url,
            json={
                "inputs": base64.b64encode(buf.getvalue()).decode("ascii"),
                "parameters": {"candidate_labels": candidate_labels or ["speech", "music", "vehicle", "wind", "machinery", "bird", "ambient noise"]},
            },
            headers=headers,
            timeout=timeout_s,
        )
    else:
        headers["Content-Type"] = "application/json"
        resp = requests.post(url, json={"inputs": query_text or "RedVox acoustic event observation"}, headers=headers, timeout=timeout_s)

    if resp.status_code != 200:
        raise RuntimeError(f"HF Inference HTTP {resp.status_code}: {resp.text[:180]}")
    data = resp.json()

    # Normalize HF response across classification, ASR, and feature-extraction
    if isinstance(data, list) and data and isinstance(data[0], dict) and "label" in data[0]:
        top = data[0]
        return {
            "top_label": str(top["label"]),
            "confidence": float(top.get("score") or 0.0),
            "all_scores": {str(d["label"]): round(float(d.get("score") or 0.0), 4) for d in data[:8]},
            "runtime": "huggingface_inference_router",
            "raw": data[:8],
        }
    if isinstance(data, dict) and "text" in data:
        return {
            "top_label": str(data["text"])[:180],
            "confidence": 0.90,
            "transcript": str(data["text"]),
            "runtime": "huggingface_inference_router",
        }
    if isinstance(data, list):
        flat = np.asarray(data, dtype=np.float32)
        if flat.ndim > 1:
            flat = np.mean(flat, axis=tuple(range(flat.ndim - 1)))
        return {
            "top_label": f"embedding_{flat.size}d",
            "confidence": 0.92,
            "embedding": [round(float(x), 6) for x in flat.ravel()[:1024]],
            "runtime": "huggingface_inference_router",
        }
    return {"top_label": "ok", "confidence": 0.75, "runtime": "huggingface_inference_router", "raw": data}


# ---------------------------------------------------------------------------------------------
# 3. Contextual LinUCB + Memory-Augmented Self-Reinforcement Learning Router
# ---------------------------------------------------------------------------------------------


def _load_ab(entry: SpecialisedModelEntry) -> Tuple[np.ndarray, np.ndarray]:
    try:
        a = np.asarray(entry.rl_linucb_a_json, dtype=np.float64)
        b = np.asarray(entry.rl_linucb_b_json, dtype=np.float64)
        if a.shape == (CONTEXT_DIM, CONTEXT_DIM) and b.shape == (CONTEXT_DIM,):
            return a, b
    except Exception:  # noqa: BLE001
        pass
    return np.eye(CONTEXT_DIM, dtype=np.float64), np.zeros(CONTEXT_DIM, dtype=np.float64)


def _linucb_score(entry: SpecialisedModelEntry, x: np.ndarray, alpha: float = 0.45) -> Tuple[float, float, float]:
    """Return `(ucb_total, exploitation_mean, exploration_bonus)`."""
    a, b = _load_ab(entry)
    try:
        a_inv = np.linalg.inv(a + 1e-4 * np.eye(CONTEXT_DIM))
    except np.linalg.LinAlgError:
        a_inv = np.eye(CONTEXT_DIM)
    theta = a_inv @ b
    exploit = float(theta @ x) if entry.rl_pulls > 0 else float(entry.quality_prior)
    # Smoothly blend with quality_prior while pulls are small (cold-start safety!)
    prior_w = 2.0 / (2.0 + float(entry.rl_pulls))
    mean_est = (1.0 - prior_w) * exploit + prior_w * float(entry.quality_prior)
    explore = float(alpha * math.sqrt(max(0.0, float(x @ a_inv @ x))))
    return mean_est + explore, mean_est, explore


def _linucb_update(entry: SpecialisedModelEntry, x: np.ndarray, reward: float, latency_ms: float = 0.0, success: bool = True, is_delta: bool = False) -> None:
    a, b = _load_ab(entry)
    r_clamped = float(max(-1.0, min(1.0, reward)))
    if not is_delta:
        a = a + np.outer(x, x)
        b = b + r_clamped * x
        entry.rl_pulls = int(entry.rl_pulls) + 1
        entry.rl_reward_sum = float(entry.rl_reward_sum) + r_clamped
        if success:
            entry.rl_success_count = int(entry.rl_success_count) + 1
        if latency_ms > 0:
            prev = float(entry.rl_avg_latency_ms or latency_ms)
            entry.rl_avg_latency_ms = 0.7 * prev + 0.3 * float(latency_ms)
        entry.last_used_at = dj_tz.now()
    else:
        # Delta update when user submits explicit reward feedback on an existing decision
        b = b + r_clamped * x
        entry.rl_reward_sum = float(entry.rl_reward_sum) + r_clamped
    entry.rl_linucb_a_json = [[round(float(v), 6) for v in row] for row in a]
    entry.rl_linucb_b_json = [round(float(v), 6) for v in b]
    entry.save()


def extract_routing_context(
    task_domain: str,
    payload: Dict[str, Any],
    online_allowed: bool,
    policy: str,
    query_text: str = "",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    sr = float(payload.get("sample_rate") or 16000.0)
    audio = payload.get("audio")
    dur_s = (len(audio) / sr) if (audio is not None and sr > 0 and len(audio) > 0) else 0.0
    has_sensors = 1.0 if any(payload.get(k) for k in ("accelerometer", "gyroscope", "pressure", "magnetometer")) else 0.0
    has_multi_station = 1.0 if isinstance(payload.get("stations"), list) and len(payload["stations"]) >= 2 else 0.0
    has_text = 1.0 if bool((query_text or "").strip()) else 0.0
    is_infrasound = 1.0 if (0 < sr <= 800.0 or task_domain == "infrasound_seismic") else 0.0
    acc_pref = 1.0 if policy in ("highest_accuracy", "huggingface_cloud") else (0.3 if policy == "lowest_latency" else 0.65)
    lat_pref = 1.0 if policy == "lowest_latency" else (0.3 if policy == "highest_accuracy" else 0.6)

    x = np.asarray([
        1.0,  # bias
        min(1.0, math.log10(max(sr, 10.0)) / 5.0),
        min(1.0, dur_s / 60.0),
        has_sensors,
        has_multi_station,
        1.0 if online_allowed else 0.0,
        is_infrasound if not has_text else 0.5,
        0.5 * (acc_pref + (1.0 - lat_pref)),
    ], dtype=np.float64)
    ctx = {
        "task_domain": task_domain,
        "sample_rate_hz": sr,
        "duration_s": round(dur_s, 3),
        "has_sensors": bool(has_sensors),
        "has_multi_station": bool(has_multi_station),
        "has_text": bool(has_text),
        "is_infrasound": bool(is_infrasound),
        "online_allowed": bool(online_allowed),
        "policy": policy,
    }
    return x, ctx


def _execute_local_model(entry: SpecialisedModelEntry, payload: Dict[str, Any], query_text: str) -> Dict[str, Any]:
    """Dispatch a local specialised model to RedVox's existing ONNX/sklearn ML framework."""
    from .hybrid_memory_engine import embed_text_local
    from .ml_framework import get_ml_framework

    if entry.domain_specialty == "text_embedding":
        vec = embed_text_local(query_text or "redvox", dim=128)
        return {
            "top_label": "embedding_128d",
            "confidence": 0.90,
            "runtime": "local_hybrid_embedder",
            "embedding": [round(float(v), 6) for v in vec],
        }

    fw = get_ml_framework()
    task_map = {
        "acoustic_event": "audio_classification",
        "bioacoustics": "audio_classification",
        "infrasound_seismic": "infrasound_classification",
        "sensor_fusion": "multi_sensor_fusion",
        "activity_graph": "activity_graph",
        "environmental": "environmental_classification",
    }
    mapped_task = task_map.get(entry.domain_specialty, "audio_classification")
    # Ensure a minimal synthetic probe exists if caller didn't pass audio or sensors
    local_payload = dict(payload)
    if "audio" not in local_payload and mapped_task in ("audio_classification", "infrasound_classification"):
        sr = 80.0 if mapped_task == "infrasound_classification" else 16000.0
        t = np.arange(int(sr * 1.0), dtype=np.float32) / sr
        local_payload["audio"] = (0.3 * np.sin(2 * np.pi * (12.0 if sr <= 80 else 440.0) * t)).astype(np.float32)
        local_payload["sample_rate"] = sr
    if "pressure" not in local_payload and mapped_task in ("environmental_classification", "multi_sensor_fusion"):
        local_payload["pressure"] = [101.25, 101.30, 101.22, 101.28]

    res = fw.router.route_request(mapped_task, local_payload, enable_escalation=False)
    return dict(res)


def route_with_specialised_rl(
    task_domain: str = "acoustic_event",
    payload: Optional[Dict[str, Any]] = None,
    query_text: str = "",
    policy: Optional[str] = None,
    explicit_model_id: Optional[str] = None,
    allow_cloud: bool = True,
    candidate_labels: Optional[List[str]] = None,
    store_rl_memory: bool = True,
) -> Dict[str, Any]:
    """
    Execute Memory-Augmented Contextual LinUCB Self-RL routing across the Specialised Model Index
    with HuggingFace Hub inference and automatic offline-first local fallback.
    """
    ensure_specialised_index_seeded()
    data = dict(payload or {})
    hf_cfg = get_huggingface_config()
    eff_policy = (policy or hf_cfg.get("ml_routing_policy") or "auto_rl").strip()
    domain = (task_domain or "acoustic_event").strip()
    if domain == "auto":
        sr = float(data.get("sample_rate") or 16000.0)
        if isinstance(data.get("stations"), list) and len(data["stations"]) >= 2:
            domain = "activity_graph"
        elif any(data.get(k) for k in ("accelerometer", "pressure", "gyroscope")) and "audio" not in data:
            domain = "environmental"
        elif 0 < sr <= 800.0:
            domain = "infrasound_seismic"
        elif (query_text or "").strip() and "audio" not in data:
            domain = "text_embedding"
        else:
            domain = "acoustic_event"

    online_allowed = bool(allow_cloud and hf_cfg["has_token"] and eff_policy != "offline_first")
    x, ctx = extract_routing_context(domain, data, online_allowed, eff_policy, query_text=query_text)

    # Filter candidate models from the Specialised Model Index
    candidates = list(SpecialisedModelEntry.objects.filter(enabled=True, domain_specialty=domain))
    if not candidates:
        candidates = list(SpecialisedModelEntry.objects.filter(enabled=True))
    if eff_policy == "offline_first" or not allow_cloud:
        off_cands = [c for c in candidates if c.supports_offline]
        if off_cands:
            candidates = off_cands

    # Recall episodic k-NN rewards from Hybrid Memory!
    memory_priors = recall_routing_priors(query_text=query_text, task_domain=domain, top_k=12)

    # Score every candidate with LinUCB + Memory Prior + Policy Objective
    scored: List[Tuple[float, SpecialisedModelEntry, Dict[str, Any]]] = []
    for c in candidates:
        ucb, mean_est, explore = _linucb_score(c, x, alpha=0.40 if eff_policy == "auto_rl" else 0.12)
        mem_info = memory_priors.get(c.model_id)
        mem_bonus = 0.25 * (float(mem_info["memory_reward_prior"]) - 0.5) if mem_info else 0.0

        policy_mod = 0.0
        if explicit_model_id and c.model_id == explicit_model_id:
            policy_mod += 100.0
        elif eff_policy == "pinned" and c.pinned:
            policy_mod += 50.0
        elif eff_policy == "huggingface_cloud" and c.provider == "huggingface_inference" and hf_cfg["has_token"]:
            policy_mod += 0.65
        elif eff_policy == "lowest_latency":
            policy_mod += 0.65 / (1.0 + float(c.rl_avg_latency_ms or c.latency_ms_est) / 40.0)
        elif eff_policy == "highest_accuracy":
            policy_mod += 0.55 * float(c.quality_prior)
        elif eff_policy == "cost_saver" and c.cost_tier == "free":
            policy_mod += 0.50

        # If HF model has no configured token, softly penalize so local offline model wins automatically
        token_penalty = -2.0 if (c.provider == "huggingface_inference" and not hf_cfg["has_token"]) else 0.0
        total = ucb + mem_bonus + policy_mod + token_penalty
        scored.append((total, c, {
            "model_id": c.model_id,
            "display_name": c.display_name,
            "provider": c.provider,
            "supports_offline": c.supports_offline,
            "total_score": round(float(total), 4),
            "linucb_mean": round(float(mean_est), 4),
            "linucb_explore": round(float(explore), 4),
            "memory_bonus": round(float(mem_bonus), 4),
            "policy_modifier": round(float(policy_mod), 4),
            "rl_pulls": int(c.rl_pulls),
        }))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen = scored[0][1]

    # Execute chosen model with automatic local fallback on offline/API error
    t0 = time.perf_counter()
    fallback_used = False
    fallback_model_id = ""
    fallback_reason = ""
    success = True
    exec_result: Dict[str, Any] = {}
    actual_entry = chosen

    try:
        if chosen.provider == "huggingface_inference":
            exec_result = _invoke_huggingface_inference(chosen, data, query_text, candidate_labels=candidate_labels)
        else:
            exec_result = _execute_local_model(chosen, data, query_text)
    except Exception as exc:  # noqa: BLE001
        fallback_reason = str(exc)[:220]
        local_fallbacks = [c for _, c, _ in scored if c.supports_offline and c.model_id != chosen.model_id]
        if not local_fallbacks:
            local_fallbacks = list(SpecialisedModelEntry.objects.filter(enabled=True, supports_offline=True)[:1])
        if local_fallbacks:
            actual_entry = local_fallbacks[0]
            fallback_used = True
            fallback_model_id = actual_entry.model_id
            # Record slight negative penalty on failed remote candidate
            _linucb_update(chosen, x, reward=-0.35, latency_ms=0.0, success=False)
            exec_result = _execute_local_model(actual_entry, data, query_text)
            exec_result["fallback_reason"] = fallback_reason
        else:
            success = False
            exec_result = {"top_label": "Error", "confidence": 0.0, "error": fallback_reason, "runtime": "none"}

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    conf = float(exec_result.get("confidence") or 0.0)
    top_label = str(exec_result.get("top_label") or "")

    # Multi-objective automatic reward in [-1, 1]
    speed_score = 1.0 / (1.0 + elapsed_ms / 250.0)
    auto_reward = max(-1.0, min(1.0, 0.55 * conf + 0.25 * speed_score + (0.20 if success else -0.60) - (0.12 if fallback_used else 0.0)))

    # Online LinUCB self-RL update
    _linucb_update(actual_entry, x, reward=auto_reward, latency_ms=elapsed_ms, success=success)

    dec_uid = f"rt_{uuid.uuid4().hex[:14]}"
    ev = RoutingDecisionEvent.objects.create(
        decision_uid=dec_uid,
        task_domain=domain,
        policy_used=eff_policy,
        context_json=ctx,
        context_vector_json=[round(float(v), 6) for v in x],
        chosen_model_id=chosen.model_id,
        chosen_provider=chosen.provider,
        fallback_used=fallback_used,
        fallback_model_id=fallback_model_id,
        candidate_scores_json=[info for _, _, info in scored[:6]],
        memory_prior_json=memory_priors,
        top_label=top_label[:190],
        confidence=conf,
        latency_ms=elapsed_ms,
        success=success,
        auto_reward=auto_reward,
        effective_reward=auto_reward,
        offline_mode=not online_allowed or fallback_used,
    )

    # Store RL experience tuple into local Hybrid Memory (queued for auto offline->online sync!)
    memory_uid = ""
    if store_rl_memory:
        try:
            mem = upsert_memory(
                content_text=f"RL routing domain={domain} policy={eff_policy} model={actual_entry.model_id} label={top_label} query={query_text}".strip(),
                namespace="rl_experiences",
                tier="episodic",
                metadata={
                    "decision_uid": dec_uid,
                    "domain": domain,
                    "policy": eff_policy,
                    "model_id": actual_entry.model_id,
                    "provider": actual_entry.provider,
                    "top_label": top_label[:120],
                    "confidence": round(conf, 4),
                    "latency_ms": round(elapsed_ms, 2),
                },
                vector=exec_result.get("embedding"),
                audio=data.get("audio") if exec_result.get("embedding") is None else None,
                sample_rate=float(data.get("sample_rate") or 16000.0),
                embedding_space=actual_entry.repo_id or "redvox-hybrid-128d",
                reward_score=auto_reward,
                importance_score=0.55 if not fallback_used else 0.70,
            )
            memory_uid = mem.memory_uid
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping RL experience memory save: %s", exc)

    return {
        "success": success,
        "decision_uid": dec_uid,
        "memory_uid": memory_uid,
        "task_domain": domain,
        "policy_used": eff_policy,
        "chosen_model": chosen.to_dict(),
        "executed_model_id": actual_entry.model_id,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "candidate_ranking": [info for _, _, info in scored[:6]],
        "memory_priors_used": memory_priors,
        "auto_reward": round(auto_reward, 4),
        "latency_ms": round(elapsed_ms, 2),
        "result": exec_result,
    }


def record_routing_feedback(
    decision_uid: str,
    human_reward: float,
    corrected_label: str = "",
    note: str = "",
) -> Dict[str, Any]:
    """Apply explicit human-in-the-loop RL reward feedback (`-1.0`..`+1.0`) to a past routing decision."""
    ev = RoutingDecisionEvent.objects.filter(decision_uid=decision_uid).first()
    if ev is None:
        raise ValueError(f"Routing decision '{decision_uid}' not found.")
    hr = max(-1.0, min(1.0, float(human_reward)))
    prev_eff = float(ev.effective_reward)
    new_eff = 0.25 * float(ev.auto_reward) + 0.75 * hr
    delta = new_eff - prev_eff

    ev.human_reward = hr
    ev.effective_reward = new_eff
    if corrected_label:
        ev.corrected_label = str(corrected_label).strip()[:190]
    if note:
        ev.feedback_note = str(note).strip()[:1000]
    ev.save()

    target_mid = ev.fallback_model_id if (ev.fallback_used and ev.fallback_model_id) else ev.chosen_model_id
    entry = SpecialisedModelEntry.objects.filter(model_id=target_mid).first()
    if entry is not None and isinstance(ev.context_vector_json, list) and len(ev.context_vector_json) == CONTEXT_DIM:
        _linucb_update(entry, np.asarray(ev.context_vector_json, dtype=np.float64), reward=delta, is_delta=True)

    # Propagate updated reward to corresponding Hybrid Memory record (marks dirty for cloud sync!)
    for mem in VectorMemoryRecord.objects.filter(namespace="rl_experiences", is_deleted=False)[:500]:
        if (mem.metadata_json or {}).get("decision_uid") == decision_uid:
            mem.reward_score = new_eff
            mem.importance_score = min(1.0, max(0.2, 0.5 + 0.5 * abs(hr)))
            mem.version = int(mem.version) + 1
            mem.sync_dirty = True
            mem.save(update_fields=["reward_score", "importance_score", "version", "sync_dirty", "updated_at"])
            break

    return {
        "success": True,
        "decision": ev.to_dict(),
        "updated_model": entry.to_dict() if entry else None,
        "reward_delta_applied": round(delta, 4),
    }


def run_rl_experience_replay(limit: int = 200, reset_first: bool = True) -> Dict[str, Any]:
    """Re-train / consolidate all model LinUCB matrices from stored routing experience history."""
    ensure_specialised_index_seeded()
    if reset_first:
        for m in SpecialisedModelEntry.objects.all():
            m.rl_pulls = 0
            m.rl_reward_sum = 0.0
            m.rl_success_count = 0
            m.rl_linucb_a_json = _identity_a()
            m.rl_linucb_b_json = _zero_b()
            m.save(update_fields=["rl_pulls", "rl_reward_sum", "rl_success_count", "rl_linucb_a_json", "rl_linucb_b_json"])

    events = list(RoutingDecisionEvent.objects.order_by("created_at")[: max(1, int(limit))])
    replayed = 0
    for ev in events:
        if not isinstance(ev.context_vector_json, list) or len(ev.context_vector_json) != CONTEXT_DIM:
            continue
        mid = ev.fallback_model_id if (ev.fallback_used and ev.fallback_model_id) else ev.chosen_model_id
        entry = SpecialisedModelEntry.objects.filter(model_id=mid).first()
        if entry is None:
            continue
        _linucb_update(entry, np.asarray(ev.context_vector_json, dtype=np.float64), reward=float(ev.effective_reward), latency_ms=float(ev.latency_ms), success=bool(ev.success))
        replayed += 1

    return {
        "success": True,
        "events_replayed": replayed,
        "models_updated": SpecialisedModelEntry.objects.filter(rl_pulls__gt=0).count(),
        "top_models": [m.to_dict() for m in SpecialisedModelEntry.objects.filter(rl_pulls__gt=0).order_by("-rl_reward_sum")[:8]],
    }
