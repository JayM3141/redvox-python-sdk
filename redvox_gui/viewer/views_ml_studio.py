"""
Django Views & REST APIs for the RedVox ML, Voice Intelligence, Custom Audio Plugins,
Open-Ended Fine-Tuning Studio, MLOps Drift Monitor, and Qiskit Quantum Sandbox.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from django.http import JsonResponse
from django.shortcuts import render
from django.utils import timezone as dj_tz
from django.views.decorators.csrf import csrf_exempt

from .analytics import MLEmbeddingDriftMonitor
from .audio_engine import audio_catalog, load_normalized_samples
from .corpus_alignment import (
    extract_domain_hotwords,
    force_align_transcript_to_audio,
    search_corpus_and_transcripts,
    semantic_audio_text_match,
)
from .finetune_engine import get_finetuning_catalog, train_and_deploy_custom_model
from .ml_framework import get_ml_framework
from .models import (
    ActiveLearningTask,
    AudioTranscript,
    CorpusDocument,
    MLDriftSnapshot,
    MLModelArtifact,
    VoiceProfile,
)
from .plugin_engine import get_plugin_registry
from .quantum_ml_engine import (
    fit_predict_quantum_kernel_svm,
    get_quantum_backend_status,
    optimize_sensor_array_placement_qaoa,
)
from .scientific_dsp_engine import (
    enhance_audio_signal,
    ensure_redpandas_quantum_inferno_compat,
    extract_comprehensive_dsp_features,
)
from .voice_intelligence import (
    analyze_voice_unmasking,
    compare_and_align_voice_samples,
    extract_non_accent_voice_profile,
)
from .yamnet_classes import extract_yamnet_embeddings_and_spectrogram

logger = logging.getLogger(__name__)


def _parse_json_body(request) -> Dict[str, Any]:
    if not request.body:
        return {}
    try:
        return json.loads(request.body.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _load_audio_from_file_id_or_body(body: Dict[str, Any]) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Resolve audio samples, sample rate, and metadata from a catalog ``file_id`` or inline samples."""
    file_id = str(body.get("file_id") or "").strip()
    if file_id:
        meta = audio_catalog.get_metadata_by_id(file_id)
        if meta is None:
            audio_catalog.scan_catalog(force=True)
            meta = audio_catalog.get_metadata_by_id(file_id)
        if meta is not None:
            samples = load_normalized_samples(meta)
            sr = float(meta.sample_rate_hz or 16000.0)
            sensor_data: Dict[str, Any] = {}
            lat, lon, alt = None, None, None
            try:
                from .holistic_processor import extract_holistic_packet_data
                hol = extract_holistic_packet_data(meta.file_path)
                sensor_data = hol.get("ml_sensor_data") or {}
                lat = hol.get("latitude")
                lon = hol.get("longitude")
                alt = hol.get("altitude_m")
            except Exception:
                pass
            return samples, float(sr), {
                "file_id": meta.file_id,
                "filename": meta.filename,
                "station_id": meta.station_id,
                "latitude": lat,
                "longitude": lon,
                "altitude_m": alt,
                "sensor_data": sensor_data,
            }

    if "audio" in body and body["audio"]:
        arr = np.asarray(body["audio"], dtype=np.float32)
        sr = float(body.get("sample_rate", 16000.0))
        return arr, sr, {"file_id": "inline", "filename": "inline_audio", "station_id": str(body.get("station_id", "inline")), "sensor_data": body.get("sensors") or {}}

    # Fallback: first catalog track if available
    items = audio_catalog.all_items()
    if items:
        meta = items[0]
        samples = load_normalized_samples(meta)
        sr = float(meta.sample_rate_hz or 16000.0)
        return samples, float(sr), {
            "file_id": meta.file_id,
            "filename": meta.filename,
            "station_id": meta.station_id,
            "latitude": getattr(meta, "latitude", None),
            "longitude": getattr(meta, "longitude", None),
            "altitude_m": getattr(meta, "altitude", None),
            "sensor_data": {},
        }
    return np.zeros(0, dtype=np.float32), 0.0, {}


def ml_studio_view(request):
    """Render the unified 6-tab RedVox ML, Voice Forensics, Fine-Tuning, Plugins & Quantum Studio."""
    import redvox
    audio_catalog.scan_catalog(force=False)
    return render(request, "viewer/ml_studio.html", {
        "redvox_version": redvox.VERSION,
        "tracks": [m.to_dict() for m in audio_catalog.all_items()[:250]],
    })


# ---------------------------------------------------------------------------------------------
# Phase A & B APIs: ONNX Status, Intelligent Router, Scientific DSP
# ---------------------------------------------------------------------------------------------


def api_ml_studio_status(request):
    fw = get_ml_framework()
    status = fw.get_system_status()
    status["redpandas_quantum_inferno_compat"] = ensure_redpandas_quantum_inferno_compat()
    status["quantum"] = get_quantum_backend_status()
    status["plugins_count"] = len(get_plugin_registry().list_plugins())
    try:
        status["custom_artifacts"] = [a.to_dict() for a in MLModelArtifact.objects.all()[:25]]
        status["voice_profiles_count"] = VoiceProfile.objects.count()
        status["corpus_documents_count"] = CorpusDocument.objects.count()
        status["pending_active_learning"] = ActiveLearningTask.objects.filter(status=ActiveLearningTask.STATUS_PENDING).count()
        status["recent_drift_snapshots"] = [d.to_dict() for d in MLDriftSnapshot.objects.all()[:10]]
    except Exception:
        status["custom_artifacts"] = []
        status["voice_profiles_count"] = 0
        status["corpus_documents_count"] = 0
        status["pending_active_learning"] = 0
        status["recent_drift_snapshots"] = []
    return JsonResponse(status)


@csrf_exempt
def api_ml_studio_route(request):
    """Execute the 5-dimension Intelligent Model Router on a catalog file, multi-station array, or inline sensors."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)
    fw = get_ml_framework()
    task = str(body.get("task") or "auto").strip()
    model_id = body.get("model_id") or None
    file_ids = body.get("file_ids") or []

    payload: Dict[str, Any] = {}
    meta_info: Dict[str, Any] = {}

    if isinstance(file_ids, list) and len(file_ids) >= 2:
        # Multi-Station Spatial Activity Graph payload!
        stations_payload = []
        for fid in file_ids[:8]:
            s, sr, info = _load_audio_from_file_id_or_body({"file_id": fid})
            if s.size > 0:
                stations_payload.append({
                    "station_id": info.get("station_id", fid),
                    "audio": s,
                    "sample_rate": sr,
                    "latitude": info.get("latitude"),
                    "longitude": info.get("longitude"),
                    "altitude_m": info.get("altitude_m"),
                    **(info.get("sensor_data") or {}),
                })
        payload["stations"] = stations_payload
        meta_info = {"file_ids": file_ids, "station_count": len(stations_payload)}
    else:
        s, sr, info = _load_audio_from_file_id_or_body(body)
        if s.size > 0:
            payload["audio"] = s
            payload["sample_rate"] = sr
        for sk in ("accelerometer", "gyroscope", "magnetometer", "pressure", "temperature", "humidity", "light", "location", "stations"):
            if sk in body:
                payload[sk] = body[sk]
            elif sk in (info.get("sensor_data") or {}):
                payload[sk] = info["sensor_data"][sk]
        meta_info = {k: v for k, v in info.items() if k != "sensor_data"}

    if task == "auto" and not model_id:
        res = fw.router.route_auto(
            payload,
            allow_stage0_skip=bool(body.get("allow_stage0_skip", True)),
            enable_escalation=bool(body.get("enable_escalation", True)),
        )
    else:
        res = fw.router.route_request(
            task if task != "auto" else "audio_classification",
            payload,
            model_id=model_id,
            enable_escalation=bool(body.get("enable_escalation", True)),
        )

    # Optionally enqueue uncertain window into Active Learning queue
    al_task_id = None
    if body.get("enqueue_active_learning", True) and res.get("needs_active_learning"):
        try:
            al = ActiveLearningTask.objects.create(
                file_id=str(meta_info.get("file_id", "")),
                station_id=str(meta_info.get("station_id", "")),
                model_id=str(res.get("model_id", "unknown")),
                predicted_label=str(res.get("top_label", "Unknown")),
                confidence=float(res.get("confidence", 0.0)),
                entropy=float(res.get("entropy", 0.0)),
                status=ActiveLearningTask.STATUS_PENDING,
            )
            al_task_id = al.id
        except Exception:
            pass

    # Optional binary RedvoxPacketM protobuf serialization roundtrip summary
    proto_summary = None
    if body.get("include_protobuf_summary") and "audio" in payload:
        emb = extract_yamnet_embeddings_and_spectrogram(payload["audio"], float(payload.get("sample_rate", 16000.0)))
        raw_pb = fw.protobuf_interface.serialize_prediction_request({
            "station_id": meta_info.get("station_id", "ml_client"),
            "audio": payload["audio"][:1600],
            "sample_rate": payload.get("sample_rate", 16000.0),
            "model_id": res.get("model_id", "yamnet"),
            "scores": res.get("all_scores") or {},
            "embedding": emb["pooled_mean"],
        })
        dec = fw.protobuf_interface.deserialize_prediction_response(raw_pb)
        proto_summary = {
            "serialized_bytes": len(raw_pb),
            "schema": "redvox.api1000.RedvoxPacketM",
            "embedding_fp16_bytes": len(emb["fp16_embedding_bytes"]),
            "decoded_ml_streams": len(dec.get("ml_streams", [])),
        }

    return JsonResponse({
        "result": res,
        "source": meta_info,
        "active_learning_task_id": al_task_id,
        "protobuf_summary": proto_summary,
        "lru_pool": fw.registry.get_pool_telemetry(),
    })


@csrf_exempt
def api_ml_studio_dsp_analyze(request):
    """Run advanced scientific DSP (quantum_inferno CWT, Stockwell, Bispectrum, SCF, ObsPy STA/LTA, YAMNet-1024)."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)
    s, sr, info = _load_audio_from_file_id_or_body(body)
    if s.size < 32:
        return JsonResponse({"error": "No audio available to analyze."}, status=400)

    dsp = extract_comprehensive_dsp_features(s, sr, sensor_data=info.get("sensor_data"))
    ym = extract_yamnet_embeddings_and_spectrogram(s, sr, prefer_onnx=True)
    enh_meta = None
    if body.get("run_enhancement"):
        _, enh_meta = enhance_audio_signal(s, sr, mode=str(body.get("enhancement_mode", "wiener_mmse")), highpass_hz=float(body.get("highpass_hz", 60.0)))

    return JsonResponse({
        "source": {k: v for k, v in info.items() if k != "sensor_data"},
        "dsp": dsp,
        "yamnet_embedding_info": {
            "embedding_source": ym["embedding_source"],
            "num_frames": ym["num_frames"],
            "embedding_dim": ym["embedding_dim"],
            "spectrogram_shape": list(ym["log_mel_spectrogram"].shape),
            "fp16_bytes_len": len(ym["fp16_embedding_bytes"]),
        },
        "enhancement": enh_meta,
    })


# ---------------------------------------------------------------------------------------------
# Phase C APIs: Voice Forensics, Unmasking, Enrollment, Soft-DTW Alignment & Corpus Search
# ---------------------------------------------------------------------------------------------


@csrf_exempt
def api_voice_profile_and_unmask(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)
    s, sr, info = _load_audio_from_file_id_or_body(body)
    if s.size < 256:
        return JsonResponse({"error": "Provide a valid RedVox audio file_id or >=256 audio samples."}, status=400)

    profile = extract_non_accent_voice_profile(s, sr)
    if "error" in profile:
        return JsonResponse(profile, status=400)

    unmasking = analyze_voice_unmasking(s, sr) if body.get("include_unmasking", True) else None

    enrolled = None
    enroll_name = str(body.get("enroll_name") or "").strip()
    if enroll_name:
        existing = VoiceProfile.objects.filter(profile_name=enroll_name).first()
        if existing is not None:
            # Incremental running-mean update of multi-sample speaker centroid
            n_old = max(1, existing.sample_count)
            old_e = np.asarray(existing.embedding_json, dtype=np.float64)
            new_e = np.asarray(profile["embedding_192"], dtype=np.float64)
            if old_e.size == new_e.size:
                merged = (old_e * n_old + new_e) / (n_old + 1.0)
                merged = merged / (np.linalg.norm(merged) + 1e-12)
                existing.embedding_json = [round(float(v), 6) for v in merged]
            existing.sample_count = n_old + 1
            existing.forensic_profile_json = {k: v for k, v in profile.items() if k not in ("embedding_192", "contours")}
            existing.accent_invariant_vector_json = profile["accent_invariant_vector"]
            srcs = list(existing.source_files_json or [])
            if info.get("filename"):
                srcs.append(info["filename"])
            existing.source_files_json = srcs[-50:]
            existing.save()
            enrolled = existing.to_dict()
        else:
            vp = VoiceProfile.objects.create(
                profile_name=enroll_name,
                speaker_code=str(body.get("speaker_code") or ""),
                sample_count=1,
                embedding_engine=profile["embedding_engine"],
                embedding_json=profile["embedding_192"],
                forensic_profile_json={k: v for k, v in profile.items() if k not in ("embedding_192", "contours")},
                accent_invariant_vector_json=profile["accent_invariant_vector"],
                source_files_json=[info.get("filename", "")],
                notes=str(body.get("notes") or ""),
            )
            enrolled = vp.to_dict()

    # Keep response compact (omit full 192-d float list unless explicitly requested)
    resp_profile = {k: v for k, v in profile.items() if k != "embedding_192"}
    resp_profile["embedding_dim"] = len(profile["embedding_192"])
    return JsonResponse({
        "source": {k: v for k, v in info.items() if k != "sensor_data"},
        "voice_profile": resp_profile,
        "unmasking": unmasking,
        "enrolled_profile": enrolled,
    })


@csrf_exempt
def api_voice_profiles_list(request):
    if request.method == "DELETE":
        body = _parse_json_body(request)
        pid = body.get("id") or request.GET.get("id")
        if pid:
            VoiceProfile.objects.filter(id=pid).delete()
        return JsonResponse({"deleted": True})
    return JsonResponse({"profiles": [p.to_dict() for p in VoiceProfile.objects.all()]})


@csrf_exempt
def api_voice_compare_align(request):
    """Compare & Soft-DTW align two RedVox audio samples OR probe against enrolled ``VoiceProfile``s."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)

    s_a, sr_a, info_a = _load_audio_from_file_id_or_body({
        "file_id": body.get("file_id_a") or body.get("file_id"),
        "audio": body.get("audio_a") or body.get("audio"),
        "sample_rate": body.get("sample_rate_a") or body.get("sample_rate", 16000.0),
    })
    if s_a.size < 256:
        return JsonResponse({"error": "Provide probe audio sample A (`file_id_a` or `audio_a`)."}, status=400)
    prof_a = extract_non_accent_voice_profile(s_a, sr_a)
    if "error" in prof_a:
        return JsonResponse(prof_a, status=400)

    # Mode 1: Direct sample A vs sample B comparison & DTW alignment
    if body.get("file_id_b") or body.get("audio_b"):
        s_b, sr_b, info_b = _load_audio_from_file_id_or_body({
            "file_id": body.get("file_id_b"),
            "audio": body.get("audio_b"),
            "sample_rate": body.get("sample_rate_b", 16000.0),
        })
        if s_b.size < 256:
            return JsonResponse({"error": "Sample B audio not found or too short."}, status=400)
        prof_b = extract_non_accent_voice_profile(s_b, sr_b)
        comp = compare_and_align_voice_samples(prof_a, prof_b)
        return JsonResponse({
            "mode": "sample_to_sample",
            "sample_a": info_a.get("filename"),
            "sample_b": info_b.get("filename"),
            "comparison": comp,
        })

    # Mode 2: Match probe against specific or all enrolled VoiceProfiles
    pid = body.get("profile_id")
    qs = VoiceProfile.objects.filter(id=pid) if pid else VoiceProfile.objects.all()
    ranked = []
    for vp in qs:
        ref_prof = dict(vp.forensic_profile_json or {})
        ref_prof["embedding_192"] = vp.embedding_json
        ref_prof["accent_invariant_vector"] = vp.accent_invariant_vector_json
        comp = compare_and_align_voice_samples(prof_a, ref_prof)
        ranked.append({
            "profile_id": vp.id,
            "profile_name": vp.profile_name,
            "speaker_code": vp.speaker_code or f"VP-{vp.id:03d}",
            **comp,
        })
    ranked.sort(key=lambda r: -r["log_likelihood_ratio"])
    return JsonResponse({
        "mode": "probe_against_profiles",
        "probe_file": info_a.get("filename"),
        "matches": ranked,
    })


@csrf_exempt
def api_corpus_documents(request):
    if request.method == "GET":
        docs = [d.to_dict() for d in CorpusDocument.objects.all()[:100]]
        all_hotwords = []
        for d in CorpusDocument.objects.all()[:20]:
            all_hotwords.extend(d.hotwords_json or [])
        return JsonResponse({"documents": docs, "combined_asr_hotwords": list(dict.fromkeys(all_hotwords))[:60]})

    if request.method == "DELETE":
        body = _parse_json_body(request)
        did = body.get("id") or request.GET.get("id")
        if did:
            CorpusDocument.objects.filter(id=did).delete()
        return JsonResponse({"deleted": True})

    if request.method == "POST":
        body = _parse_json_body(request)
        title = str(body.get("title") or "Untitled Corpus Document").strip()
        content = str(body.get("content") or "").strip()
        domain = str(body.get("domain") or "general").strip()
        if not content:
            return JsonResponse({"error": "Document `content` is required."}, status=400)
        hotwords = extract_domain_hotwords(content)
        doc = CorpusDocument.objects.create(
            title=title,
            domain=domain,
            content=content,
            hotwords_json=hotwords,
            metadata_json=dict(body.get("metadata") or {}),
        )
        return JsonResponse({"document": doc.to_dict()}, status=201)

    return JsonResponse({"error": "Method not allowed"}, status=405)


@csrf_exempt
def api_corpus_search(request):
    """Hybrid search across ingested CorpusDocuments, AudioTranscripts, and CLAP-style raw audio matching."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)
    query = str(body.get("query") or "").strip()
    if not query:
        return JsonResponse({"error": "Provide a search `query`."}, status=400)

    docs_pool: List[Dict[str, Any]] = []
    for d in CorpusDocument.objects.all()[:200]:
        docs_pool.append({
            "id": d.id,
            "kind": "corpus_document",
            "title": d.title,
            "domain": d.domain,
            "content": d.content,
            "labels": d.hotwords_json or [],
            "metadata": {"word_count": len(d.content.split())},
        })
    for tr in AudioTranscript.objects.all()[:200]:
        docs_pool.append({
            "id": tr.id,
            "kind": "redvox_transcript",
            "title": tr.canonical_stem,
            "domain": f"station_{tr.station_id}",
            "content": tr.full_text,
            "labels": [sl.get("label", "") for sl in (tr.sound_labels_json or []) if isinstance(sl, dict)],
            "metadata": {"station_id": tr.station_id, "duration_s": tr.duration_s},
        })

    text_hits = search_corpus_and_transcripts(query, docs_pool, top_k=int(body.get("top_k", 10)))

    audio_hits = None
    if body.get("search_audio", True):
        max_audio = min(20, int(body.get("max_audio_files", 12)))
        audio_items = []
        for meta in audio_catalog.all_items()[:max_audio]:
            try:
                s = load_normalized_samples(meta)
                sr = float(meta.sample_rate_hz or 16000.0)
                audio_items.append({
                    "file_id": meta.file_id,
                    "filename": meta.filename,
                    "station_id": meta.station_id,
                    "samples": s,
                    "sample_rate_hz": sr,
                })
            except Exception:
                continue
        audio_hits = semantic_audio_text_match(query, audio_items, top_k=int(body.get("top_k", 10)))

    return JsonResponse({
        "query": query,
        "text_matches": text_hits,
        "clap_audio_matches": audio_hits,
    })


@csrf_exempt
def api_corpus_force_align(request):
    """Force-align a reference script / transcript text onto millisecond spans of a RedVox audio file."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)
    s, sr, info = _load_audio_from_file_id_or_body(body)
    text = str(body.get("text") or "").strip()
    if not text and body.get("corpus_id"):
        doc = CorpusDocument.objects.filter(id=body["corpus_id"]).first()
        if doc:
            text = doc.content
    if not text or s.size < 32:
        return JsonResponse({"error": "Provide both audio (`file_id` or `audio`) and `text` (or `corpus_id`)."}, status=400)
    res = force_align_transcript_to_audio(s, sr, text)
    return JsonResponse({"source": {k: v for k, v in info.items() if k != "sensor_data"}, "alignment": res})


# ---------------------------------------------------------------------------------------------
# Phase D APIs: Open-Ended Fine-Tuning, Custom Audio Plugins, Active Learning & Drift
# ---------------------------------------------------------------------------------------------


def api_finetune_catalog(request):
    cat = get_finetuning_catalog()
    cat["plugins"] = [p for p in get_plugin_registry().list_plugins() if p["kind"] == "feature_extractor"]
    try:
        cat["trained_models"] = [a.to_dict() for a in MLModelArtifact.objects.all()[:30]]
    except Exception:
        cat["trained_models"] = []
    return JsonResponse(cat)


@csrf_exempt
def api_finetune_train(request):
    """
    Train & compile a fully personalized user-configured model (any preset or blank custom,
    any target classes, any feature blocks/plugins, any model family) to INT8 ONNX and
    hot-register into the live ModelRouter!
    """
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)

    model_name = str(body.get("model_name") or "Custom RedVox Classifier").strip()
    preset_template = str(body.get("preset_template") or "custom_blank").strip()
    model_family = str(body.get("model_family") or "yamnet_mlp_onnx").strip()
    feature_blocks = body.get("feature_blocks")
    custom_plugin_ids = body.get("custom_plugin_ids") or []
    validation_strategy = str(body.get("validation_strategy") or "chronological").strip()
    calibration_method = str(body.get("calibration_method") or "none").strip()
    augmentation = body.get("augmentation") or {}
    hyperparameters = body.get("hyperparameters") or {}
    deploy_as_shadow_for = body.get("deploy_as_shadow_for") or None
    quantize_int8 = bool(body.get("quantize_int8", True))

    labeled_samples: List[Dict[str, Any]] = []

    # 1. Explicit labeled samples passed in JSON (e.g., from API or Active Learning labels)
    for item in (body.get("labeled_samples") or []):
        if "file_id" in item and item["file_id"]:
            s, sr, info = _load_audio_from_file_id_or_body({"file_id": item["file_id"]})
            if s.size >= 32:
                labeled_samples.append({
                    "audio": s,
                    "sample_rate": sr,
                    "sensors": info.get("sensor_data"),
                    "station_id": info.get("station_id", "st_0"),
                    "timestamp_s": float(item.get("timestamp_s", len(labeled_samples))),
                    "label": str(item.get("label", "Target")),
                })
        else:
            labeled_samples.append(item)

    # 2. Optional quick-demo acoustic synthesis for interactive exploration when user selects custom classes without uploading 10+ clips
    if not labeled_samples and body.get("generate_demo_training_set", False):
        custom_classes = [str(c).strip() for c in (body.get("custom_classes") or ["Event_A", "Event_B", "Ambient"]) if str(c).strip()]
        if len(custom_classes) < 2:
            custom_classes = ["Event_A", "Event_B"]
        rng = np.random.default_rng(42)
        sr = 8000.0
        t = np.arange(int(sr * 1.0), dtype=np.float32) / sr
        for ci, cls_name in enumerate(custom_classes):
            base_hz = 160.0 + ci * 340.0
            for k in range(6):
                freq = base_hz + float(rng.uniform(-25.0, 25.0))
                mod = 1.0 + 0.35 * np.sin(2.0 * np.pi * (3.0 + ci * 2.5) * t)
                sig = (0.45 * mod * np.sin(2.0 * np.pi * freq * t) + rng.normal(0.0, 0.05 + ci * 0.02, size=t.size)).astype(np.float32)
                labeled_samples.append({
                    "audio": sig,
                    "sample_rate": sr,
                    "station_id": f"station_{k % 3}",
                    "timestamp_s": float(k * 60 + ci),
                    "label": cls_name,
                })

    try:
        res = train_and_deploy_custom_model(
            model_name=model_name,
            labeled_samples=labeled_samples,
            preset_template=preset_template,
            model_family=model_family,
            feature_blocks=feature_blocks,
            custom_plugin_ids=custom_plugin_ids,
            validation_strategy=validation_strategy,
            calibration_method=calibration_method,
            augmentation=augmentation,
            hyperparameters=hyperparameters,
            deploy_as_shadow_for=deploy_as_shadow_for,
            quantize_int8=quantize_int8,
        )
        return JsonResponse(res)
    except Exception as e:  # noqa: BLE001
        return JsonResponse({"error": str(e)}, status=400)


@csrf_exempt
def api_plugins(request):
    reg = get_plugin_registry()
    if request.method == "GET":
        return JsonResponse({"plugins": reg.list_plugins()})
    if request.method == "POST":
        body = _parse_json_body(request)
        steps = body.get("steps") or []
        if not steps:
            return JsonResponse({"error": "Provide an ordered list of plugin `steps`."}, status=400)
        s, sr, info = _load_audio_from_file_id_or_body(body)
        if s.size < 32:
            return JsonResponse({"error": "No audio available for plugin pipeline."}, status=400)
        out = reg.run_pipeline(s, sr, steps, sensor_data=info.get("sensor_data"))
        return JsonResponse({
            "source": {k: v for k, v in info.items() if k != "sensor_data"},
            "sample_rate_hz": out["sample_rate_hz"],
            "output_samples_count": int(out["processed_samples"].size),
            "extracted_features": out["extracted_features"],
            "pipeline_trace": out["pipeline_trace"],
            "provenance_sha256": out["provenance_sha256"],
        })
    return JsonResponse({"error": "Method not allowed"}, status=405)


@csrf_exempt
def api_active_learning(request):
    if request.method == "GET":
        status_f = request.GET.get("status")
        qs = ActiveLearningTask.objects.filter(status=status_f) if status_f else ActiveLearningTask.objects.all()
        return JsonResponse({"tasks": [t.to_dict() for t in qs[:100]]})
    if request.method == "POST":
        body = _parse_json_body(request)
        tid = body.get("task_id")
        task = ActiveLearningTask.objects.filter(id=tid).first()
        if task is None:
            return JsonResponse({"error": "ActiveLearningTask not found."}, status=404)
        action = str(body.get("action") or "verify")
        if action == "dismiss":
            task.status = ActiveLearningTask.STATUS_DISMISSED
        else:
            task.verified_label = str(body.get("verified_label") or task.predicted_label)
            task.status = ActiveLearningTask.STATUS_VERIFIED
        task.verified_at = dj_tz.now()
        task.save()
        return JsonResponse({"task": task.to_dict()})
    return JsonResponse({"error": "Method not allowed"}, status=405)


@csrf_exempt
def api_ml_drift(request):
    if request.method == "GET":
        return JsonResponse({"snapshots": [s.to_dict() for s in MLDriftSnapshot.objects.all()[:50]]})
    if request.method == "POST":
        body = _parse_json_body(request)
        model_id = str(body.get("model_id") or "yamnet_audio_onnx_int8")
        mon = MLEmbeddingDriftMonitor(
            psi_alert_threshold=float(body.get("psi_threshold", 0.25)),
            mmd_alert_threshold=float(body.get("mmd_threshold", 0.15)),
        )
        if body.get("ref_embeddings") and body.get("cur_embeddings"):
            res = mon.evaluate_drift(
                model_id,
                np.asarray(body["ref_embeddings"], dtype=np.float64),
                np.asarray(body["cur_embeddings"], dtype=np.float64),
                ref_confidences=np.asarray(body["ref_confidences"]) if body.get("ref_confidences") else None,
                cur_confidences=np.asarray(body["cur_confidences"]) if body.get("cur_confidences") else None,
                window_label=str(body.get("window_label", "manual_api")),
            )
            return JsonResponse(res)

        # Evaluate rolling drift directly over catalog packets
        items = audio_catalog.all_items()[:24]
        embs = []
        for meta in items:
            try:
                s = load_normalized_samples(meta)
                sr = float(meta.sample_rate_hz or 16000.0)
                embs.append(extract_yamnet_embeddings_and_spectrogram(s, sr)["pooled_mean"])
            except Exception:
                continue
        if len(embs) < 4:
            # Deterministic synthetic check if archive has <4 packets
            rng = np.random.default_rng(7)
            ref_e = rng.normal(0.0, 0.2, size=(12, 32))
            cur_e = rng.normal(0.02, 0.2, size=(12, 32))
            return JsonResponse(mon.evaluate_drift(model_id, ref_e, cur_e, window_label="baseline_probe"))
        mat = np.vstack(embs)
        mid = mat.shape[0] // 2
        return JsonResponse(mon.evaluate_drift(model_id, mat[:mid], mat[mid:], window_label="catalog_split"))
    return JsonResponse({"error": "Method not allowed"}, status=405)


# ---------------------------------------------------------------------------------------------
# Quantum Qiskit Sandbox APIs
# ---------------------------------------------------------------------------------------------


def api_quantum_status(request):
    return JsonResponse(get_quantum_backend_status())


@csrf_exempt
def api_quantum_kernel_benchmark(request):
    """Benchmark Qiskit ZZFeatureMap Fidelity Quantum Kernel SVM vs. Classical RBF-SVM."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)
    n_qubits = int(body.get("n_qubits", 4))
    reps = int(body.get("reps", 2))

    if body.get("X_train") and body.get("y_train") and body.get("X_val"):
        X_tr = np.asarray(body["X_train"], dtype=np.float64)
        y_tr = np.asarray(body["y_train"], dtype=np.int64)
        X_va = np.asarray(body["X_val"], dtype=np.float64)
        y_va = np.asarray(body["y_val"], dtype=np.int64) if body.get("y_val") else None
    else:
        # Generate compact RedVox-style non-linear acoustic rare-event benchmark (blast vs wind vs machinery)
        rng = np.random.default_rng(int(body.get("seed", 42)))
        n_per = 12
        X_list, y_list = [], []
        for cls_i in range(2):
            ang = rng.uniform(0, 2 * np.pi, size=n_per)
            r = (0.45 if cls_i == 0 else 1.25) + rng.normal(0.0, 0.12, size=n_per)
            f0 = r * np.cos(ang)
            f1 = r * np.sin(ang)
            f2 = np.sin(f0 * f1 * 2.0) + rng.normal(0.0, 0.1, size=n_per)
            f3 = (0.8 if cls_i == 0 else -0.6) + rng.normal(0.0, 0.25, size=n_per)
            f4 = rng.normal(cls_i * 0.6, 0.4, size=n_per)
            f5 = rng.normal(-cls_i * 0.5, 0.4, size=n_per)
            X_list.append(np.column_stack([f0, f1, f2, f3, f4, f5]))
            y_list.append(np.full(n_per, cls_i, dtype=np.int64))
        X_all = np.vstack(X_list)
        y_all = np.concatenate(y_list)
        perm = rng.permutation(X_all.shape[0])
        cut = int(X_all.shape[0] * 0.7)
        X_tr, y_tr = X_all[perm[:cut]], y_all[perm[:cut]]
        X_va, y_va = X_all[perm[cut:]], y_all[perm[cut:]]

    res = fit_predict_quantum_kernel_svm(X_tr, y_tr, X_va, y_val=y_va, n_qubits=n_qubits, reps=reps)
    return JsonResponse(res)


@csrf_exempt
def api_quantum_array_optimize(request):
    """Run Qiskit QAOA / QUBO combinatorial optimization for RedVox sensor array placement."""
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)
    sites = body.get("candidate_sites") or [
        {"name": "North Ridge", "lat": 21.310, "lon": -157.820, "alt": 120.0, "quality": 0.95},
        {"name": "East Valley", "lat": 21.298, "lon": -157.802, "alt": 35.0, "quality": 0.88},
        {"name": "South Coast", "lat": 21.281, "lon": -157.818, "alt": 8.0, "quality": 0.90},
        {"name": "West Crater", "lat": 21.297, "lon": -157.838, "alt": 195.0, "quality": 0.92},
        {"name": "Center Hub", "lat": 21.296, "lon": -157.817, "alt": 45.0, "quality": 0.80},
        {"name": "NE Tower", "lat": 21.307, "lon": -157.805, "alt": 85.0, "quality": 0.85},
    ]
    budget_k = int(body.get("budget_k", 3))
    p_layers = max(1, min(3, int(body.get("p_layers", 1))))
    try:
        res = optimize_sensor_array_placement_qaoa(sites, budget_k=budget_k, p_layers=p_layers)
        return JsonResponse(res)
    except Exception as e:  # noqa: BLE001
        return JsonResponse({"error": str(e)}, status=400)


# ---------------------------------------------------------------------------------------------
# FChT + Dual VAMP (QMUL Vamp + Koopman VAMP) Autonomous TFR API
# ---------------------------------------------------------------------------------------------


@csrf_exempt
def api_ml_tfr_vamp(request):
    """
    Execute Autonomous Fan-Chirp Transform (FChT), QMUL Vamp-parity Audio Extractors
    (`pYIN` F0/voicing, spectral-flux onsets, 12-bin chroma), and Koopman VAMP dynamical
    regime decomposition on a RedVox recording or inline audio signal.
    """
    from .tfr_vamp_engine import run_autonomous_tfr_analysis

    body = _parse_json_body(request) if request.method == "POST" else dict(request.GET.items())
    samples, sr, meta = _load_audio_from_file_id_or_body(body)
    if samples.size < 64 or sr <= 0:
        # Provide deterministic chirped + voiced test waveform when catalog is empty
        sr = 8000.0
        t = np.arange(int(sr * 2.0), dtype=np.float64) / sr
        f_inst = 240.0 + 180.0 * t
        phi = 2.0 * np.pi * np.cumsum(f_inst) / sr
        samples = (0.4 * np.sin(phi) + 0.2 * np.sin(2.0 * phi)).astype(np.float32)
        meta = {"file_id": "demo_chirp", "filename": "demo_doppler_chirp.rdvxm", "station_id": "demo", "demo_signal": True}

    res = run_autonomous_tfr_analysis(samples, sr)
    res["source"] = {k: v for k, v in meta.items() if k != "sensor_data"}
    return JsonResponse(res)


# ---------------------------------------------------------------------------------------------
# Cloud-Side GPU ML Training & Fine-Tuning APIs (Modal Serverless GPU + DigitalOcean)
# ---------------------------------------------------------------------------------------------


@csrf_exempt
def api_cloud_gpu_config(request):
    """Get or save Modal Serverless GPU & DigitalOcean GPU Droplet settings (tokens masked on GET)."""
    from .cloud_gpu_training_engine import get_cloud_gpu_config_public, save_cloud_gpu_config

    if request.method == "GET":
        return JsonResponse({"success": True, **get_cloud_gpu_config_public()})
    if request.method == "POST":
        body = _parse_json_body(request)
        updated = save_cloud_gpu_config(body)
        return JsonResponse({"success": True, **updated})
    return JsonResponse({"error": "Method not allowed"}, status=405)


@csrf_exempt
def api_cloud_gpu_launch(request):
    """Launch (or dry-run validate) a cloud GPU fine-tuning job on Modal or DigitalOcean."""
    from .cloud_gpu_training_engine import launch_cloud_gpu_training_job

    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    body = _parse_json_body(request)
    try:
        server_url = request.build_absolute_uri("/").rstrip("/")
    except Exception:  # noqa: BLE001
        server_url = "http://127.0.0.1:8000"
    res = launch_cloud_gpu_training_job(
        provider=str(body.get("provider") or "modal_serverless_gpu"),
        model_name=str(body.get("model_name") or "RedVox Cloud GPU Audio Model"),
        recipe=str(body.get("recipe") or "audio_classifier_onnx"),
        gpu=str(body.get("gpu") or ""),
        classes=body.get("classes") if isinstance(body.get("classes"), list) else None,
        epochs=int(body.get("epochs") or 30),
        callback_url=f"{server_url}/api/ml-studio/cloud_gpu/callback/",
        dry_run=bool(body.get("dry_run", False)),
        feature_blocks=body.get("feature_blocks") if isinstance(body.get("feature_blocks"), list) else None,
    )
    return JsonResponse(res, status=200 if res.get("success") else 400)


def api_cloud_gpu_blueprint(request):
    """Download ready-to-deploy Modal Serverless GPU `.py` + DigitalOcean self-destructing `cloud-init.yaml` ZIP."""
    from django.http import HttpResponse
    from .cloud_gpu_training_engine import build_cloud_gpu_blueprint_zip

    try:
        server_url = request.build_absolute_uri("/").rstrip("/")
    except Exception:  # noqa: BLE001
        server_url = "http://127.0.0.1:8000"
    gpu = str(request.GET.get("gpu") or "L4").strip()
    recipe = str(request.GET.get("recipe") or "audio_classifier_onnx").strip()
    zbytes = build_cloud_gpu_blueprint_zip(server_url=server_url, gpu=gpu, recipe=recipe)
    resp = HttpResponse(zbytes, content_type="application/zip")
    resp["Content-Disposition"] = 'attachment; filename="redvox-cloud-gpu-trainer-blueprint.zip"'
    resp["Content-Length"] = str(len(zbytes))
    return resp


@csrf_exempt
def api_cloud_gpu_callback(request):
    """Receive trained INT8 `.onnx` artifact posted back from Modal / DigitalOcean and hot-register into ModelRouter."""
    from .cloud_gpu_training_engine import ingest_cloud_gpu_onnx_callback

    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    raw_body = request.body or b""
    body = _parse_json_body(request)
    sig = request.META.get("HTTP_X_REDVOX_SIGNATURE", "")
    res = ingest_cloud_gpu_onnx_callback(body, signature_header=sig, raw_body=raw_body)
    return JsonResponse(res, status=200 if res.get("success") else 400)
