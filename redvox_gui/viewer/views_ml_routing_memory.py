"""
REST API Views for Specialised ML Model Routing Index, HuggingFace Hub / Token Integration,
Memory-Augmented Contextual LinUCB Self-RL Feedback/Replay, Hybrid Chroma/SQLite Vector
Memory, Elastic Expansion, and Interoperable Offline-to-Online Cloud Sync (`RVX-VEC/1.0`).
"""

from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import logging
from typing import Any, Dict

from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .hybrid_memory_engine import (
    INTEROP_SCHEMA_VERSION,
    build_sync_envelope,
    check_and_auto_sync_all,
    consolidate_and_expand_memory,
    export_interoperable_bundle,
    get_memory_stats,
    ingest_sync_envelope,
    probe_target_online,
    query_memories,
    soft_delete_memory,
    sync_with_target,
    upsert_memory,
    upsert_sync_target,
)
from .models import CloudMemorySyncTarget, MemorySyncLog, RoutingDecisionEvent, SpecialisedModelEntry, VectorMemoryRecord
from .profile_settings import decode_secret
from .specialised_model_router import (
    DOMAIN_SPECIALTIES,
    ROUTING_POLICIES,
    _safe_hf_cfg,
    ensure_specialised_index_seeded,
    import_huggingface_model,
    list_specialised_models,
    record_routing_feedback,
    register_local_model,
    route_with_specialised_rl,
    run_rl_experience_replay,
    save_and_verify_huggingface_token,
    search_huggingface_hub,
)
from .views_ml_studio import _load_audio_from_file_id_or_body, _parse_json_body

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# 1. Specialised Model Routing Index & HuggingFace Connectivity APIs
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_routing_index(request):
    """GET: list specialised models, domains, policies & HF status. POST: toggle/pin/update a model."""
    ensure_specialised_index_seeded()
    if request.method == "POST":
        body = _parse_json_body(request)
        mid = str(body.get("model_id") or "").strip()
        entry = SpecialisedModelEntry.objects.filter(model_id=mid).first()
        if entry is None:
            return JsonResponse({"success": False, "error": f"Model '{mid}' not found."}, status=404)
        if "enabled" in body:
            entry.enabled = bool(body["enabled"])
        if "pinned" in body:
            entry.pinned = bool(body["pinned"])
        if "quality_prior" in body:
            entry.quality_prior = max(0.0, min(1.0, float(body["quality_prior"])))
        if "domain_specialty" in body and body["domain_specialty"]:
            entry.domain_specialty = str(body["domain_specialty"]).strip()[:64]
        entry.save()
        return JsonResponse({"success": True, "model": entry.to_dict()})

    domain = request.GET.get("domain") or "all"
    provider = request.GET.get("provider") or "all"
    offline_only = str(request.GET.get("offline_only") or "0").lower() in ("1", "true", "yes")
    q = request.GET.get("q") or ""
    models = list_specialised_models(domain=domain, provider=provider, offline_only=offline_only, query=q)
    recent_decisions = [d.to_dict() for d in RoutingDecisionEvent.objects.all()[:20]]
    return JsonResponse({
        "success": True,
        "count": len(models),
        "models": models,
        "domains": DOMAIN_SPECIALTIES,
        "policies": ROUTING_POLICIES,
        "huggingface": _safe_hf_cfg(),
        "recent_decisions": recent_decisions,
    })


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_routing_huggingface_config(request):
    """GET: current HF token/policy status (never exposes raw token). POST: save & verify HF token."""
    if request.method == "GET":
        return JsonResponse({"success": True, "config": _safe_hf_cfg(), "policies": ROUTING_POLICIES})
    body = _parse_json_body(request)
    res = save_and_verify_huggingface_token(
        token=body.get("token") if "token" in body else None,
        endpoint_url=body.get("endpoint_url"),
        routing_policy=body.get("ml_routing_policy") or body.get("routing_policy"),
        verify=bool(body.get("verify", True)),
    )
    return JsonResponse(res, status=200 if res.get("success") else 400)


@require_GET
def api_routing_huggingface_search(request):
    """Live HuggingFace Hub search filtered by specialised audio/speech/embedding pipeline tags."""
    q = request.GET.get("q") or ""
    tag = request.GET.get("pipeline_tag") or "audio-classification"
    limit = int(request.GET.get("limit") or 12)
    return JsonResponse(search_huggingface_hub(query=q, pipeline_tag=tag, limit=limit))


@csrf_exempt
@require_POST
def api_routing_huggingface_import(request):
    """Import a HuggingFace model repo into the persistent Specialised Model Routing Index."""
    body = _parse_json_body(request)
    try:
        entry = import_huggingface_model(
            repo_id=str(body.get("repo_id") or ""),
            domain_specialty=str(body.get("domain_specialty") or "acoustic_event"),
            display_name=str(body.get("display_name") or ""),
            pipeline_tag=str(body.get("pipeline_tag") or ""),
            embedding_dim=int(body.get("embedding_dim") or 768),
        )
        return JsonResponse({"success": True, "model": entry.to_dict(), "message": f"Imported '{entry.repo_id}' into routing index."})
    except ValueError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)


@csrf_exempt
@require_POST
def api_routing_local_register(request):
    """Register a local `.onnx`, `.safetensors`, `.bin`, `.pt`, or HF snapshot directory for offline routing."""
    body = _parse_json_body(request)
    try:
        entry = register_local_model(
            local_path=str(body.get("local_path") or ""),
            display_name=str(body.get("display_name") or ""),
            domain_specialty=str(body.get("domain_specialty") or "acoustic_event"),
            modality=str(body.get("modality") or "audio"),
            embedding_dim=int(body.get("embedding_dim") or 128),
            sample_rate_hz=int(body.get("sample_rate_hz") or 16000),
            description=str(body.get("description") or ""),
        )
        return JsonResponse({"success": True, "model": entry.to_dict(), "message": f"Registered local model '{entry.display_name}'."})
    except ValueError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)


@csrf_exempt
@require_POST
def api_routing_execute(request):
    """Execute Memory-Augmented Contextual LinUCB Self-RL routing with HF cloud & offline fallback."""
    body = _parse_json_body(request)
    payload: Dict[str, Any] = {}
    if body.get("file_id") or body.get("audio"):
        samples, sr, info = _load_audio_from_file_id_or_body(body)
        if samples.size > 0:
            payload["audio"] = samples
            payload["sample_rate"] = sr
        for sk in ("accelerometer", "gyroscope", "magnetometer", "pressure", "temperature", "humidity", "light"):
            if sk in body:
                payload[sk] = body[sk]
            elif sk in (info.get("sensor_data") or {}):
                payload[sk] = info["sensor_data"][sk]
    else:
        for sk in ("sample_rate", "accelerometer", "gyroscope", "pressure", "stations"):
            if sk in body:
                payload[sk] = body[sk]

    res = route_with_specialised_rl(
        task_domain=str(body.get("task_domain") or body.get("domain") or "auto"),
        payload=payload,
        query_text=str(body.get("query_text") or body.get("text") or ""),
        policy=body.get("policy") or None,
        explicit_model_id=body.get("model_id") or None,
        allow_cloud=bool(body.get("allow_cloud", True)),
        candidate_labels=body.get("candidate_labels") if isinstance(body.get("candidate_labels"), list) else None,
        store_rl_memory=bool(body.get("store_rl_memory", True)),
    )
    return JsonResponse(res)


@csrf_exempt
@require_POST
def api_routing_feedback(request):
    """Submit explicit human-in-the-loop RL reward feedback (`-1.0`..`+1.0`) for a routing decision."""
    body = _parse_json_body(request)
    try:
        res = record_routing_feedback(
            decision_uid=str(body.get("decision_uid") or ""),
            human_reward=float(body.get("reward") if body.get("reward") is not None else body.get("human_reward", 0.0)),
            corrected_label=str(body.get("corrected_label") or ""),
            note=str(body.get("note") or ""),
        )
        return JsonResponse(res)
    except ValueError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=404)


@csrf_exempt
@require_POST
def api_routing_rl_replay(request):
    """Run offline experience-replay consolidation over stored routing decisions to refine LinUCB weights."""
    body = _parse_json_body(request)
    res = run_rl_experience_replay(
        limit=int(body.get("limit") or 200),
        reset_first=bool(body.get("reset_first", True)),
    )
    return JsonResponse(res)


# ---------------------------------------------------------------------------------------------
# 2. Hybrid Chroma/SQLite Vector Memory & Interoperable Cloud Sync APIs
# ---------------------------------------------------------------------------------------------


@require_GET
def api_memory_status(request):
    """Return hybrid vector store backend status, tier counts, dirty queue, targets & recent sync logs."""
    recent_memories = [m.to_summary(include_vector=False) for m in VectorMemoryRecord.objects.filter(is_deleted=False)[:25]]
    targets = [t.to_dict() for t in CloudMemorySyncTarget.objects.all()]
    logs = [lg.to_dict() for lg in MemorySyncLog.objects.all()[:20]]
    return JsonResponse({
        "success": True,
        "stats": get_memory_stats(),
        "recent_memories": recent_memories,
        "targets": targets,
        "sync_logs": logs,
    })


@csrf_exempt
@require_http_methods(["POST", "DELETE"])
def api_memory_upsert(request):
    """POST: vectorise & store/update a memory record locally. DELETE: soft-delete (tombstone) a record."""
    if request.method == "DELETE":
        uid = request.GET.get("memory_uid") or request.GET.get("id") or ""
        ok = soft_delete_memory(uid)
        return JsonResponse({"success": ok, "memory_uid": uid}, status=200 if ok else 404)

    body = _parse_json_body(request)
    rec = upsert_memory(
        content_text=str(body.get("content_text") or body.get("text") or ""),
        namespace=str(body.get("namespace") or "memories"),
        tier=str(body.get("tier") or "episodic"),
        metadata=body.get("metadata") if isinstance(body.get("metadata"), dict) else {},
        vector=body.get("vector") if isinstance(body.get("vector"), list) else None,
        embedding_space=str(body.get("embedding_space") or "redvox-hybrid-128d"),
        reward_score=float(body.get("reward_score") if body.get("reward_score") is not None else 0.5),
        importance_score=float(body.get("importance_score") if body.get("importance_score") is not None else 0.6),
        pinned=bool(body.get("pinned", False)),
        memory_uid=body.get("memory_uid") or None,
        origin_ecosystem=str(body.get("origin_ecosystem") or "redvox"),
        is_vectors_only=bool(body.get("is_vectors_only", False)),
    )
    return JsonResponse({"success": True, "memory": rec.to_summary(include_vector=False), "stats": get_memory_stats()})


@csrf_exempt
@require_POST
def api_memory_query(request):
    """Semantic k-NN cosine recall across local hybrid vector memory (supports cross-space projection)."""
    body = _parse_json_body(request)
    hits = query_memories(
        query_text=str(body.get("query_text") or body.get("query") or ""),
        query_vector=body.get("query_vector") if isinstance(body.get("query_vector"), list) else None,
        embedding_space=str(body.get("embedding_space") or "redvox-hybrid-128d"),
        namespace=body.get("namespace") or None,
        tiers=body.get("tiers") if isinstance(body.get("tiers"), list) else None,
        top_k=int(body.get("top_k") or 8),
        min_similarity=float(body.get("min_similarity") if body.get("min_similarity") is not None else -1.0),
        include_vectors_only=bool(body.get("include_vectors_only", True)),
        reward_weight=float(body.get("reward_weight") if body.get("reward_weight") is not None else 0.15),
    )
    return JsonResponse({"success": True, "count": len(hits), "results": hits})


@csrf_exempt
@require_POST
def api_memory_consolidate(request):
    """Run elastic memory deduplication, decay/promotion, and archive spillover offloading."""
    body = _parse_json_body(request)
    res = consolidate_and_expand_memory(
        max_local_memories=int(body.get("max_local_memories") or 2500),
        dedup_threshold=float(body.get("dedup_threshold") or 0.965),
        prune_offloaded_content=bool(body.get("prune_offloaded_content", False)),
    )
    return JsonResponse(res)


@csrf_exempt
@require_http_methods(["GET", "POST", "DELETE"])
def api_memory_sync_targets(request):
    """Manage pluggable cloud sync targets (RedVox peer, Pinecone, Qdrant, Chroma HTTP, Middleware)."""
    if request.method == "GET":
        return JsonResponse({"success": True, "targets": [t.to_dict() for t in CloudMemorySyncTarget.objects.all()]})
    if request.method == "DELETE":
        tid = request.GET.get("id")
        if tid:
            CloudMemorySyncTarget.objects.filter(id=int(tid)).delete()
        return JsonResponse({"success": True})
    body = _parse_json_body(request)
    try:
        tgt = upsert_sync_target(body)
        return JsonResponse({"success": True, "target": tgt.to_dict(), "message": f"Saved cloud sync target '{tgt.name}'."})
    except ValueError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)


@csrf_exempt
@require_POST
def api_memory_sync_run(request):
    """Trigger manual sync or automatic offline->online reconnect check for one or all cloud targets."""
    body = _parse_json_body(request)
    if body.get("probe_only") and body.get("target_id"):
        tgt = CloudMemorySyncTarget.objects.filter(id=int(body["target_id"])).first()
        if tgt is None:
            return JsonResponse({"success": False, "error": "Target not found."}, status=404)
        ok, msg = probe_target_online(tgt)
        return JsonResponse({"success": ok, "online": ok, "message": msg, "target": tgt.to_dict()})

    if body.get("target_id") or body.get("target_name"):
        if body.get("target_id"):
            tgt = CloudMemorySyncTarget.objects.filter(id=int(body["target_id"])).first()
        else:
            tgt = CloudMemorySyncTarget.objects.filter(name=str(body["target_name"])).first()
        if tgt is None:
            return JsonResponse({"success": False, "error": "Sync target not found."}, status=404)
        res = sync_with_target(tgt, trigger="manual", force_full=bool(body.get("force_full", False)))
        res["stats"] = get_memory_stats()
        return JsonResponse(res)

    results = check_and_auto_sync_all(trigger="manual_all")
    return JsonResponse({"success": True, "runs": results, "stats": get_memory_stats()})


@csrf_exempt
@require_POST
def api_memory_sync_receive(request):
    """
    Symmetric peer-to-peer ``RVX-VEC/1.0`` sync receiver endpoint so two RedVox instances
    (same ecosystem) OR an external middleware gateway can push/pull memories directly!
    Supports optional HMAC-SHA256 verification via ``X-RVX-Signature``.
    """
    raw_body = request.body or b"{}"
    sig_hdr = request.META.get("HTTP_X_RVX_SIGNATURE", "").strip()
    if sig_hdr:
        # Verify against any configured target HMAC secret if provided
        matched = False
        for tgt in CloudMemorySyncTarget.objects.exclude(hmac_secret_stored=""):
            sec = decode_secret(tgt.hmac_secret_stored)
            if sec and hmac.compare_digest(hmac.new(sec.encode("utf-8"), raw_body, hashlib.sha256).hexdigest(), sig_hdr):
                matched = True
                break
        if CloudMemorySyncTarget.objects.exclude(hmac_secret_stored="").exists() and not matched:
            return JsonResponse({"success": False, "error": "Invalid X-RVX-Signature HMAC."}, status=403)

    try:
        envelope = json.loads(raw_body.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"success": False, "error": f"Invalid JSON envelope: {exc}"}, status=400)

    ing = ingest_sync_envelope(envelope, conflict_policy="latest_version_wins", mark_dirty=False)
    resp_data: Dict[str, Any] = {
        "success": True,
        "schema": INTEROP_SCHEMA_VERSION,
        "ingested": ing,
    }
    if envelope.get("want_pull"):
        since_v = int(envelope.get("since_version") or 0)
        pull_mode = str(envelope.get("sync_mode") or "vectors_only")
        pull_enc = str(envelope.get("vector_encoding") or "float32")
        pull_dim = int(envelope.get("target_dim") or 128)
        pull_recs = list(VectorMemoryRecord.objects.filter(version__gt=since_v).order_by("version")[:500])
        resp_data["pull_envelope"] = build_sync_envelope(
            pull_recs, sync_mode=pull_mode, vector_encoding=pull_enc, target_dim=pull_dim
        )
    MemorySyncLog.objects.create(
        target_name=f"peer:{envelope.get('origin_ecosystem', 'external')}",
        provider="redvox_peer_direct",
        sync_mode=str(envelope.get("sync_mode") or "vectors_only"),
        direction="receive_pull" if envelope.get("want_pull") else "receive",
        trigger="peer_push",
        status="success",
        pulled_count=ing["imported"],
        skipped_count=ing["skipped"],
        conflicts_resolved=ing["conflicts_resolved"],
        bytes_transferred=len(raw_body),
    )
    return JsonResponse(resp_data)


@require_GET
def api_memory_export(request):
    """Export interoperable vector bundle (`rvx_json`, `jsonl_gz`, `parquet`, `pinecone`, `qdrant`, `chroma`)."""
    fmt = request.GET.get("format") or "rvx_json"
    sync_mode = request.GET.get("sync_mode") or "vectors_only"
    encoding = request.GET.get("vector_encoding") or "float32"
    ns = request.GET.get("namespace") or None
    dim = int(request.GET.get("target_dim") or 128)
    payload, ctype, fname = export_interoperable_bundle(fmt=fmt, sync_mode=sync_mode, vector_encoding=encoding, namespace=ns, target_dim=dim)
    resp = HttpResponse(payload, content_type=ctype)
    if request.GET.get("download") != "0":
        resp["Content-Disposition"] = f'attachment; filename="{fname}"'
    resp["Content-Length"] = str(len(payload))
    return resp


@csrf_exempt
@require_POST
def api_memory_import(request):
    """Import an air-gapped `.rvxvec.json`, `.jsonl.gz`, Pinecone, Qdrant, or Chroma JSON vector bundle."""
    conflict_policy = str(request.POST.get("conflict_policy") or request.GET.get("conflict_policy") or "latest_version_wins")
    if request.FILES.get("file"):
        up = request.FILES["file"]
        raw = up.read()
        if up.name.endswith(".gz"):
            lines = gzip.decompress(raw).decode("utf-8").splitlines()
            envelope = {"schema": INTEROP_SCHEMA_VERSION, "items": [json.loads(ln) for ln in lines if ln.strip()]}
        else:
            parsed = json.loads(raw.decode("utf-8"))
            if "ids" in parsed and "embeddings" in parsed:
                # Chroma native export format
                items = []
                docs = parsed.get("documents") or [""] * len(parsed["ids"])
                metas = parsed.get("metadatas") or [{}] * len(parsed["ids"])
                for uid, emb, doc, meta in zip(parsed["ids"], parsed["embeddings"], docs, metas):
                    items.append({"id": uid, "vector": emb, "content_text": doc, "metadata": meta or {}, "origin_ecosystem": "chroma"})
                envelope = {"schema": INTEROP_SCHEMA_VERSION, "origin_ecosystem": "chroma", "items": items}
            else:
                envelope = parsed
    else:
        envelope = _parse_json_body(request)

    res = ingest_sync_envelope(envelope, conflict_policy=conflict_policy, mark_dirty=False)
    MemorySyncLog.objects.create(
        target_name=f"import:{envelope.get('origin_ecosystem', 'bundle')}",
        provider="local_file_bundle",
        sync_mode=str(envelope.get("sync_mode") or "full_memory"),
        direction="import",
        trigger="manual_import",
        status="success",
        pulled_count=res["imported"],
        skipped_count=res["skipped"],
        conflicts_resolved=res["conflicts_resolved"],
    )
    return JsonResponse({"success": True, **res, "stats": get_memory_stats()})
