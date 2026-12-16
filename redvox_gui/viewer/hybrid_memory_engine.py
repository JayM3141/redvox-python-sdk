"""
Hybrid Multi-Tier Vector Memory, Elastic Memory Expansion, Self-RL Episodic Recall,
and Interoperable Offline-to-Online Cloud Sync Engine (`RVX-VEC/1.0`).

Architecture:
  1. **Dual-Backend Local Vector Store**:
     - Uses ``chromadb.PersistentClient`` automatically whenever ``chromadb`` is installed.
     - Falls back seamlessly to a fast, persistent SQLite + NumPy cosine/INT8 vector engine
       (``sqlite_numpy_chroma_compat``) so standalone 512 MB containers run natively with zero bloat.
     - Maintains a bounded in-RAM **Working Memory LRU** tier for sub-millisecond hot recall.
  2. **Standardized Interoperable Vector Projection (``RVX-VEC/1.0``)**:
     - Deterministic Johnson-Lindenstrauss projection seeded by ``sha256(embedding_space)``
       maps arbitrary native vector dimensions (e.g. 64, 128, 384, 512, 1024, 1536) into a
       shared L2-normalized canonical dimension (default 128-D) for cross-ecosystem storage & search.
     - Optional symmetric INT8 quantization (4× smaller bandwidth & cloud storage).
  3. **Elastic Memory Expansion & Consolidation**:
     - Near-duplicate vector merging (cosine >= threshold), importance decay + access/reward boosting,
       episodic -> semantic promotion, and automatic elastic spillover offloading of cold/low-utility
       memories to configured cloud targets while preserving compact local tombstones/pointers.
  4. **Offline-to-Online Auto-Sync Across Same or Separate Ecosystems (Direct or Middleware)**:
     - Supports ``full_memory`` (vectors + content + metadata + RL rewards) OR ``vectors_only``
       (strips all raw text/PII; shares strictly opaque hash + interoperable vector + version + reward).
     - Pluggable adapters: ``redvox_peer_direct`` (symmetric P2P, no middleware), ``pinecone_rest``,
       ``qdrant_rest``, ``chroma_http``, and ``generic_middleware_webhook`` (HMAC-SHA256 signed).
     - Air-gapped bundle export/import: ``rvx_json``, ``jsonl_gz``, ``parquet``, ``pinecone``,
       ``qdrant``, and ``chroma`` native formats.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import importlib.util
import io
import json
import logging
import math
import re
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from django.conf import settings as dj_settings
from django.utils import timezone as dj_tz

from .models import CloudMemorySyncTarget, MemorySyncLog, VectorMemoryRecord
from .profile_settings import decode_secret, encode_secret

logger = logging.getLogger(__name__)

INTEROP_SCHEMA_VERSION = "rvx-vec/1.0"
DEFAULT_INTEROP_DIM = 128
WORKING_MEMORY_MAX_ITEMS = 256

_PROJ_CACHE: Dict[Tuple[str, int, int], np.ndarray] = {}
_PROJ_LOCK = threading.Lock()
_CHROMA_CLIENT = None
_CHROMA_LOCK = threading.Lock()


class _WorkingMemoryLRU:
    """Bounded in-RAM Tier-0 working memory cache for ultra-fast recent recall."""

    def __init__(self, max_items: int = WORKING_MEMORY_MAX_ITEMS):
        self.max_items = max(16, int(max_items))
        self._store: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def put(self, uid: str, item: Dict[str, Any]) -> None:
        with self._lock:
            self._store[uid] = item
            self._store.move_to_end(uid)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def get(self, uid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            v = self._store.get(uid)
            if v is not None:
                self._store.move_to_end(uid)
                self.hits += 1
            else:
                self.misses += 1
            return v

    def remove(self, uid: str) -> None:
        with self._lock:
            self._store.pop(uid, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._store),
                "max_items": self.max_items,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }


_WORKING_LRU = _WorkingMemoryLRU()


# ---------------------------------------------------------------------------------------------
# 1. Optional Native ChromaDB PersistentClient Bridge
# ---------------------------------------------------------------------------------------------


def has_chromadb() -> bool:
    try:
        return importlib.util.find_spec("chromadb") is not None
    except Exception:  # noqa: BLE001
        return False


def _chroma_store_dir() -> Path:
    data_dir = Path(getattr(dj_settings, "DATA_DIR", dj_settings.BASE_DIR))
    p = data_dir / "chroma_store"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _get_chroma_client():
    global _CHROMA_CLIENT  # noqa: PLW0603
    if not has_chromadb():
        return None
    with _CHROMA_LOCK:
        if _CHROMA_CLIENT is not None:
            return _CHROMA_CLIENT
        try:
            import chromadb  # type: ignore
            _CHROMA_CLIENT = chromadb.PersistentClient(path=str(_chroma_store_dir()))
            return _CHROMA_CLIENT
        except Exception as exc:  # noqa: BLE001
            logger.debug("ChromaDB PersistentClient unavailable, using sqlite_numpy_chroma_compat: %s", exc)
            return None


def _chroma_collection_name(namespace: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", (namespace or "memories").strip()).strip("._-")
    if len(clean) < 3:
        clean = f"rvx_{clean or 'mem'}"
    return f"rvx_{clean[:52]}"


def _mirror_upsert_chroma(rec: VectorMemoryRecord) -> None:
    client = _get_chroma_client()
    if client is None or not rec.vector_json:
        return
    try:
        col = client.get_or_create_collection(
            name=_chroma_collection_name(rec.namespace),
            metadata={"hnsw:space": "cosine", "schema": INTEROP_SCHEMA_VERSION},
        )
        flat_meta = {
            "namespace": str(rec.namespace),
            "tier": str(rec.tier),
            "embedding_space": str(rec.embedding_space),
            "reward_score": float(rec.reward_score),
            "version": int(rec.version),
            "origin_ecosystem": str(rec.origin_ecosystem),
            "is_vectors_only": bool(rec.is_vectors_only),
            "content_sha256": str(rec.content_sha256),
        }
        col.upsert(
            ids=[rec.memory_uid],
            embeddings=[[float(x) for x in rec.vector_json]],
            documents=["" if rec.is_vectors_only else str(rec.content_text or "")[:8000]],
            metadatas=[flat_meta],
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Chroma mirror upsert skipped: %s", exc)


def _mirror_delete_chroma(namespace: str, memory_uid: str) -> None:
    client = _get_chroma_client()
    if client is None:
        return
    try:
        col = client.get_or_create_collection(name=_chroma_collection_name(namespace))
        col.delete(ids=[memory_uid])
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------------------------
# 2. Vector Math, Deterministic Interoperable Projection & INT8 Quantization
# ---------------------------------------------------------------------------------------------


def l2_normalize(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(vec, dtype=np.float32).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return np.zeros(DEFAULT_INTEROP_DIM, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.astype(np.float32)


def _get_projection_matrix(src_space: str, src_dim: int, target_dim: int) -> np.ndarray:
    """Deterministic Johnson-Lindenstrauss Gaussian/orthogonal projection seeded by space ID."""
    key = (src_space, src_dim, target_dim)
    with _PROJ_LOCK:
        cached = _PROJ_CACHE.get(key)
        if cached is not None:
            return cached
        seed_bytes = hashlib.sha256(f"rvx-jl:{src_space}:{src_dim}:{target_dim}".encode("utf-8")).digest()[:8]
        seed = int.from_bytes(seed_bytes, "little")
        rng = np.random.default_rng(seed)
        mat = rng.standard_normal((src_dim, target_dim), dtype=np.float32) / math.sqrt(float(target_dim))
        # Cache up to 64 projection matrices to stay memory-bounded
        if len(_PROJ_CACHE) >= 64:
            _PROJ_CACHE.pop(next(iter(_PROJ_CACHE)))
        _PROJ_CACHE[key] = mat
        return mat


def project_vector_interoperable(
    vector: Sequence[float] | np.ndarray,
    embedding_space: str = "redvox-hybrid-128d",
    target_dim: int = DEFAULT_INTEROP_DIM,
) -> np.ndarray:
    """Map an arbitrary-dimension embedding into a shared L2-normalized interoperable vector space."""
    arr = l2_normalize(vector)
    src_dim = int(arr.size)
    if src_dim == target_dim:
        return arr
    mat = _get_projection_matrix(embedding_space, src_dim, target_dim)
    proj = arr @ mat
    return l2_normalize(proj)


def quantize_int8(vector: Sequence[float] | np.ndarray) -> Tuple[str, float]:
    """Symmetric INT8 quantization (~4× smaller than float32) returning `(base64_str, scale)`."""
    arr = np.asarray(vector, dtype=np.float32).ravel()
    max_abs = float(np.max(np.abs(arr))) if arr.size else 1.0
    scale = max(max_abs / 127.0, 1e-8)
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode("ascii"), float(scale)


def dequantize_int8(b64_str: str, scale: float) -> np.ndarray:
    raw = base64.b64decode(b64_str.encode("ascii"))
    q = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    return l2_normalize(q * float(scale or 1.0))


def embed_text_local(text: str, dim: int = DEFAULT_INTEROP_DIM) -> np.ndarray:
    """
    Fast, zero-dependency, deterministic hybrid word + character 3-gram feature-hashing
    embedder producing L2-normalized float32 vectors (works completely offline in 512 MB RAM).
    """
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = re.sub(r"\s+", " ", (text or "").lower().strip())
    if not cleaned:
        return vec
    tokens = re.findall(r"[a-z0-9_]+", cleaned)
    features: List[Tuple[str, float]] = []
    for tok in tokens[:512]:
        features.append((f"w:{tok}", 1.5))
        if len(tok) >= 3:
            padded = f"<{tok}>"
            for i in range(len(padded) - 2):
                features.append((f"c:{padded[i:i+3]}", 0.55))
    for i in range(len(tokens) - 1):
        if i >= 256:
            break
        features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.1))
    for feat, weight in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight
    return l2_normalize(vec)


def embed_multimodal_payload(
    text: str = "",
    audio: Optional[Sequence[float] | np.ndarray] = None,
    sample_rate: float = 16000.0,
    metadata: Optional[Dict[str, Any]] = None,
    vector: Optional[Sequence[float]] = None,
    embedding_space: str = "redvox-hybrid-128d",
    target_dim: int = DEFAULT_INTEROP_DIM,
) -> Tuple[np.ndarray, np.ndarray, str, int]:
    """
    Produce `(interoperable_vec, native_vec, resolved_space, native_dim)` from an explicit
    vector, raw audio waveform, text, and/or structured metadata.
    """
    if vector is not None and len(vector) > 0:
        native = l2_normalize(vector)
        interop = project_vector_interoperable(native, embedding_space=embedding_space, target_dim=target_dim)
        return interop, native, embedding_space, int(native.size)

    parts: List[np.ndarray] = []
    weights: List[float] = []
    space = embedding_space

    text_combined = (text or "").strip()
    if metadata:
        meta_bits = [f"{k}:{v}" for k, v in metadata.items() if isinstance(v, (str, int, float, bool)) and str(v).strip()]
        if meta_bits:
            text_combined = f"{text_combined} {' '.join(meta_bits[:24])}".strip()

    if text_combined:
        parts.append(embed_text_local(text_combined, dim=target_dim))
        weights.append(0.65 if audio is not None and len(audio) > 0 else 1.0)

    if audio is not None and len(audio) > 16:
        sig = np.nan_to_num(np.asarray(audio, dtype=np.float32).ravel()[: min(len(audio), 64000)])
        n_fft = min(2048, max(64, 1 << int(math.floor(math.log2(sig.size)))))
        win = np.hanning(n_fft).astype(np.float32)
        spec = np.abs(np.fft.rfft(sig[:n_fft] * win)) + 1e-8
        log_spec = np.log10(spec)
        # Pool spectrum into `target_dim` log-spaced bins + envelope stats
        bins = np.interp(
            np.linspace(0, log_spec.size - 1, target_dim),
            np.arange(log_spec.size),
            log_spec,
        ).astype(np.float32)
        rms = float(np.sqrt(np.mean(sig ** 2)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(sig)))))
        bins[0] += math.log10(max(rms, 1e-6))
        bins[1] += zcr * 5.0
        bins[2] += math.log10(max(sample_rate, 10.0))
        parts.append(l2_normalize(bins))
        weights.append(0.75)
        space = "redvox-acoustic-128d" if not text_combined else "redvox-hybrid-128d"

    if not parts:
        z = np.zeros(target_dim, dtype=np.float32)
        return z, z, space, target_dim

    fused = np.zeros(target_dim, dtype=np.float32)
    for p, w in zip(parts, weights):
        fused += w * p
    fused = l2_normalize(fused)
    return fused, fused, space, int(fused.size)


# ---------------------------------------------------------------------------------------------
# 3. Core Local Memory CRUD, k-NN Recall & Elastic Consolidation
# ---------------------------------------------------------------------------------------------


def _content_hash(text: str, metadata: Dict[str, Any], vec: np.ndarray) -> str:
    h = hashlib.sha256()
    if text:
        h.update(text.encode("utf-8", errors="replace"))
    elif metadata:
        h.update(json.dumps(metadata, sort_keys=True, default=str).encode("utf-8"))
    else:
        h.update(np.round(vec, 4).tobytes())
    return h.hexdigest()


def upsert_memory(
    content_text: str = "",
    namespace: str = "memories",
    tier: str = "episodic",
    metadata: Optional[Dict[str, Any]] = None,
    vector: Optional[Sequence[float]] = None,
    audio: Optional[Sequence[float] | np.ndarray] = None,
    sample_rate: float = 16000.0,
    embedding_space: str = "redvox-hybrid-128d",
    reward_score: float = 0.5,
    importance_score: float = 0.5,
    pinned: bool = False,
    memory_uid: Optional[str] = None,
    origin_ecosystem: str = "redvox",
    is_vectors_only: bool = False,
    mark_dirty: bool = True,
    target_dim: int = DEFAULT_INTEROP_DIM,
) -> VectorMemoryRecord:
    """Insert or update a vectorised memory record in local hybrid storage (+ Chroma mirror)."""
    meta = dict(metadata or {})
    interop_vec, native_vec, space, native_dim = embed_multimodal_payload(
        text=content_text,
        audio=audio,
        sample_rate=sample_rate,
        metadata=meta,
        vector=vector,
        embedding_space=embedding_space,
        target_dim=target_dim,
    )
    q_b64, q_scale = quantize_int8(interop_vec)
    c_hash = _content_hash(content_text, meta, interop_vec)
    uid = (memory_uid or "").strip() or f"mem_{uuid.uuid4().hex[:16]}"
    now = dj_tz.now()

    existing = VectorMemoryRecord.objects.filter(memory_uid=uid).first()
    next_ver = (int(existing.version) + 1) if existing is not None else 1

    native_list = [round(float(x), 6) for x in native_vec[:512]] if native_dim != target_dim and native_dim <= 512 else []
    interop_list = [round(float(x), 6) for x in interop_vec]

    defaults = {
        "namespace": (namespace or "memories").strip()[:64],
        "tier": (tier or "episodic").strip()[:24],
        "content_text": "" if is_vectors_only else str(content_text or ""),
        "content_sha256": c_hash,
        "metadata_json": meta,
        "embedding_space": space[:128],
        "native_dim": native_dim,
        "interoperable_dim": int(interop_vec.size),
        "vector_json": interop_list,
        "native_vector_json": native_list,
        "quantized_int8_b64": q_b64,
        "quant_scale": q_scale,
        "metric": "cosine",
        "reward_score": float(max(-1.0, min(1.0, reward_score))),
        "importance_score": float(max(0.0, min(1.0, importance_score))),
        "pinned": bool(pinned),
        "version": next_ver,
        "origin_ecosystem": (origin_ecosystem or "redvox")[:64],
        "is_vectors_only": bool(is_vectors_only),
        "is_deleted": False,
        "sync_dirty": bool(mark_dirty),
        "last_accessed_at": now,
    }
    rec, _ = VectorMemoryRecord.objects.update_or_create(memory_uid=uid, defaults=defaults)
    _WORKING_LRU.put(uid, {"vector": interop_vec, "summary": rec.to_summary()})
    _mirror_upsert_chroma(rec)
    return rec


def soft_delete_memory(memory_uid: str) -> bool:
    rec = VectorMemoryRecord.objects.filter(memory_uid=memory_uid, is_deleted=False).first()
    if rec is None:
        return False
    rec.is_deleted = True
    rec.sync_dirty = True
    rec.version = int(rec.version) + 1
    rec.content_text = ""
    rec.save(update_fields=["is_deleted", "sync_dirty", "version", "content_text", "updated_at"])
    _WORKING_LRU.remove(memory_uid)
    _mirror_delete_chroma(rec.namespace, memory_uid)
    return True


def query_memories(
    query_text: str = "",
    query_vector: Optional[Sequence[float]] = None,
    embedding_space: str = "redvox-hybrid-128d",
    namespace: Optional[str] = None,
    tiers: Optional[Sequence[str]] = None,
    top_k: int = 8,
    min_similarity: float = -1.0,
    include_vectors_only: bool = True,
    reward_weight: float = 0.15,
    bump_access: bool = True,
) -> List[Dict[str, Any]]:
    """
    Semantic k-NN cosine recall across local hybrid memory tiers with optional reward-aware
    reranking (used by both user search and the Self-RL model router!).
    """
    q_vec, _, _, _ = embed_multimodal_payload(
        text=query_text,
        vector=query_vector,
        embedding_space=embedding_space,
        target_dim=DEFAULT_INTEROP_DIM,
    )
    if float(np.linalg.norm(q_vec)) <= 1e-12:
        return []

    qs = VectorMemoryRecord.objects.filter(is_deleted=False)
    if namespace:
        qs = qs.filter(namespace=namespace)
    if tiers:
        qs = qs.filter(tier__in=list(tiers))
    if not include_vectors_only:
        qs = qs.filter(is_vectors_only=False)

    # Bound single-query scan cleanly for 512 MB RAM environments
    candidates = list(qs.order_by("-pinned", "-importance_score", "-updated_at")[:5000])
    if not candidates:
        return []

    scored: List[Tuple[float, float, VectorMemoryRecord]] = []
    for rec in candidates:
        raw_v = rec.vector_json
        if not raw_v:
            continue
        if len(raw_v) == q_vec.size:
            rv = np.asarray(raw_v, dtype=np.float32)
        else:
            rv = project_vector_interoperable(raw_v, rec.embedding_space, target_dim=int(q_vec.size))
        sim = float(np.dot(q_vec, rv))
        if sim < min_similarity:
            continue
        # Combine cosine similarity + RL reward + mild pin bonus
        rw = float(reward_weight)
        combined = sim + rw * float(rec.reward_score) + (0.04 if rec.pinned else 0.0)
        scored.append((combined, sim, rec))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[: max(1, min(100, int(top_k)))]
    now = dj_tz.now()
    results: List[Dict[str, Any]] = []
    for combined, sim, rec in top:
        if bump_access:
            VectorMemoryRecord.objects.filter(pk=rec.pk).update(
                access_count=int(rec.access_count) + 1,
                last_accessed_at=now,
            )
            rec.access_count += 1
        item = rec.to_summary(include_vector=False)
        item["similarity"] = round(sim, 4)
        item["rank_score"] = round(combined, 4)
        results.append(item)
    return results


def recall_routing_priors(
    query_text: str,
    task_domain: str,
    top_k: int = 12,
) -> Dict[str, Dict[str, Any]]:
    """
    Recall similarity-weighted historical model rewards from past `rl_experiences` memories
    so the contextual bandit learns directly from episodic acoustic/sensor/text history.
    """
    hits = query_memories(
        query_text=f"domain:{task_domain} {query_text}".strip(),
        namespace="rl_experiences",
        top_k=top_k,
        min_similarity=0.10,
        reward_weight=0.0,
        bump_access=False,
    )
    accum: Dict[str, Dict[str, float]] = {}
    for h in hits:
        meta = h.get("metadata") or {}
        mid = str(meta.get("model_id") or "").strip()
        if not mid:
            continue
        sim = max(0.05, float(h.get("similarity", 0.0)))
        rew = float(h.get("reward_score", 0.5))
        entry = accum.setdefault(mid, {"w_sum": 0.0, "wr_sum": 0.0, "count": 0.0})
        entry["w_sum"] += sim
        entry["wr_sum"] += sim * rew
        entry["count"] += 1.0

    priors: Dict[str, Dict[str, Any]] = {}
    for mid, st in accum.items():
        if st["w_sum"] > 0:
            priors[mid] = {
                "memory_reward_prior": round(st["wr_sum"] / st["w_sum"], 4),
                "similar_episodes": int(st["count"]),
                "similarity_weight": round(st["w_sum"], 4),
            }
    return priors


def consolidate_and_expand_memory(
    max_local_memories: int = 2500,
    dedup_threshold: float = 0.965,
    decay_factor: float = 0.985,
    prune_offloaded_content: bool = False,
) -> Dict[str, Any]:
    """
    Run elastic memory consolidation:
      1. Merge near-duplicate non-pinned memories within each namespace (cosine >= dedup_threshold).
      2. Decay stale importance & boost high-reward / frequently accessed entries.
      3. Promote high-utility episodic/working records -> `semantic`.
      4. When active non-archive records exceed `max_local_memories`, transition cold/low-utility
         records -> `archive` (elastic spillover), queuing them for cloud sync!
    """
    active = list(
        VectorMemoryRecord.objects.filter(is_deleted=False)
        .exclude(tier="archive")
        .order_by("-pinned", "-reward_score", "-updated_at")[:6000]
    )
    merged_dups = 0
    promoted = 0
    offloaded = 0

    by_ns: Dict[str, List[Tuple[VectorMemoryRecord, np.ndarray]]] = {}
    for rec in active:
        v = np.asarray(rec.vector_json or [], dtype=np.float32)
        if v.size != DEFAULT_INTEROP_DIM:
            continue
        bucket = by_ns.setdefault(rec.namespace, [])
        dup_of: Optional[VectorMemoryRecord] = None
        if not rec.pinned:
            for kept_rec, kept_v in bucket[-150:]:
                if float(np.dot(v, kept_v)) >= dedup_threshold:
                    dup_of = kept_rec
                    break
        if dup_of is not None:
            dup_of.access_count = int(dup_of.access_count) + int(rec.access_count) + 1
            dup_of.reward_score = max(float(dup_of.reward_score), float(rec.reward_score))
            dup_of.importance_score = min(1.0, float(dup_of.importance_score) + 0.08)
            dup_of.version = int(dup_of.version) + 1
            dup_of.sync_dirty = True
            dup_of.save(update_fields=["access_count", "reward_score", "importance_score", "version", "sync_dirty", "updated_at"])
            soft_delete_memory(rec.memory_uid)
            merged_dups += 1
            continue

        # Importance decay + utility boost
        access_boost = 0.05 * math.log1p(max(0, int(rec.access_count)))
        new_imp = max(0.05, min(1.0, float(rec.importance_score) * decay_factor + 0.04 * float(rec.reward_score) + access_boost))
        changed = False
        if abs(new_imp - float(rec.importance_score)) > 0.005:
            rec.importance_score = new_imp
            changed = True
        if rec.tier in ("working", "episodic") and (rec.access_count >= 3 or rec.reward_score >= 0.78 or rec.pinned):
            rec.tier = "semantic"
            rec.sync_dirty = True
            rec.version = int(rec.version) + 1
            promoted += 1
            changed = True
        if changed:
            rec.save(update_fields=["importance_score", "tier", "sync_dirty", "version", "updated_at"])
        bucket.append((rec, v))

    # Elastic memory expansion spillover when above local watermark
    remaining = list(
        VectorMemoryRecord.objects.filter(is_deleted=False, pinned=False)
        .exclude(tier="archive")
        .order_by("importance_score", "reward_score", "access_count", "updated_at")
    )
    pinned_cnt = VectorMemoryRecord.objects.filter(is_deleted=False, pinned=True).exclude(tier="archive").count()
    excess = (len(remaining) + pinned_cnt) - max(1, int(max_local_memories))
    if excess > 0:
        for cold in remaining[:excess]:
            cold.tier = "archive"
            cold.sync_dirty = True
            cold.version = int(cold.version) + 1
            if prune_offloaded_content:
                cold.content_text = ""
                cold.is_vectors_only = True
            cold.save(update_fields=["tier", "sync_dirty", "version", "content_text", "is_vectors_only", "updated_at"])
            _WORKING_LRU.remove(cold.memory_uid)
            offloaded += 1

    return {
        "success": True,
        "merged_duplicates": merged_dups,
        "promoted_to_semantic": promoted,
        "offloaded_to_archive": offloaded,
        "stats": get_memory_stats(),
    }


def get_memory_stats() -> Dict[str, Any]:
    active_qs = VectorMemoryRecord.objects.filter(is_deleted=False)
    total = active_qs.count()
    dirty = VectorMemoryRecord.objects.filter(sync_dirty=True).count()
    deleted = VectorMemoryRecord.objects.filter(is_deleted=True).count()
    tiers = {
        t: active_qs.filter(tier=t).count()
        for t in ("working", "episodic", "semantic", "archive")
    }
    namespaces: Dict[str, int] = {}
    for ns in active_qs.values_list("namespace", flat=True).distinct():
        namespaces[str(ns)] = active_qs.filter(namespace=ns).count()
    vectors_only_cnt = active_qs.filter(is_vectors_only=True).count()
    # Rough local storage estimate (float32 JSON ~1.5 KB + text)
    est_kb = round(total * 1.6, 1)
    return {
        "backend": "chromadb" if _get_chroma_client() is not None else "sqlite_numpy_chroma_compat",
        "chromadb_installed": has_chromadb(),
        "schema_version": INTEROP_SCHEMA_VERSION,
        "interoperable_dim": DEFAULT_INTEROP_DIM,
        "total_active": total,
        "vectors_only_count": vectors_only_cnt,
        "tombstones_count": deleted,
        "sync_dirty_queue": dirty,
        "tiers": tiers,
        "namespaces": namespaces,
        "estimated_local_kb": est_kb,
        "working_lru": _WORKING_LRU.stats(),
    }


# ---------------------------------------------------------------------------------------------
# 4. Interoperable Envelope (`RVX-VEC/1.0`) & Cross-Ecosystem Format Converters
# ---------------------------------------------------------------------------------------------


def record_to_envelope_item(
    rec: VectorMemoryRecord,
    sync_mode: str = "vectors_only",
    vector_encoding: str = "float32",
    target_dim: int = DEFAULT_INTEROP_DIM,
) -> Dict[str, Any]:
    """
    Serialize a ``VectorMemoryRecord`` into the standardized ``RVX-VEC/1.0`` format.
    When ``sync_mode == 'vectors_only'``, ALL raw content_text and private metadata are stripped!
    """
    vec = np.asarray(rec.vector_json or [], dtype=np.float32)
    if vec.size > 0 and vec.size != int(target_dim):
        vec = project_vector_interoperable(vec, rec.embedding_space, target_dim=int(target_dim))

    item: Dict[str, Any] = {
        "id": rec.memory_uid,
        "namespace": rec.namespace,
        "tier": rec.tier,
        "content_sha256": rec.content_sha256,
        "embedding_space": rec.embedding_space,
        "native_dim": int(rec.native_dim),
        "vector_dim": int(vec.size),
        "metric": rec.metric,
        "reward_score": round(float(rec.reward_score), 4),
        "importance_score": round(float(rec.importance_score), 4),
        "version": int(rec.version),
        "origin_ecosystem": rec.origin_ecosystem,
        "sync_mode": sync_mode,
        "is_deleted": bool(rec.is_deleted),
        "updated_at_utc": rec.updated_at.isoformat() if rec.updated_at else datetime.now(timezone.utc).isoformat(),
    }

    if not rec.is_deleted:
        if vector_encoding == "int8_quantized":
            qb64, qsc = quantize_int8(vec)
            item["vector_encoding"] = "int8_quantized"
            item["vector_int8_b64"] = qb64
            item["quant_scale"] = qsc
        else:
            item["vector_encoding"] = "float32"
            item["vector"] = [round(float(x), 6) for x in vec]

    if sync_mode == "full_memory" and not rec.is_vectors_only and not rec.is_deleted:
        item["content_text"] = rec.content_text
        item["metadata"] = rec.metadata_json
    else:
        item["is_vectors_only"] = True
        # Safe non-PII routing/structural tags only
        safe_keys = ("model_id", "domain", "station_id", "modality", "top_label", "policy")
        safe_meta = {k: (rec.metadata_json or {}).get(k) for k in safe_keys if k in (rec.metadata_json or {})}
        item["metadata"] = safe_meta

    return item


def build_sync_envelope(
    records: Sequence[VectorMemoryRecord],
    sync_mode: str = "vectors_only",
    vector_encoding: str = "float32",
    target_dim: int = DEFAULT_INTEROP_DIM,
    origin_ecosystem: str = "redvox",
    since_version: int = 0,
    want_pull: bool = False,
) -> Dict[str, Any]:
    items = [record_to_envelope_item(r, sync_mode=sync_mode, vector_encoding=vector_encoding, target_dim=target_dim) for r in records]
    return {
        "schema": INTEROP_SCHEMA_VERSION,
        "origin_ecosystem": origin_ecosystem,
        "sync_mode": sync_mode,
        "vector_encoding": vector_encoding,
        "target_dim": int(target_dim),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "since_version": int(since_version),
        "want_pull": bool(want_pull),
        "count": len(items),
        "items": items,
    }


def ingest_sync_envelope(
    envelope: Dict[str, Any],
    conflict_policy: str = "latest_version_wins",
    mark_dirty: bool = False,
) -> Dict[str, int]:
    """Import an ``RVX-VEC/1.0`` envelope (or Pinecone/Qdrant/Chroma item list) with conflict resolution."""
    items = envelope.get("items") or envelope.get("vectors") or envelope.get("points") or []
    env_mode = str(envelope.get("sync_mode") or "full_memory")
    env_origin = str(envelope.get("origin_ecosystem") or "external")

    imported = 0
    skipped = 0
    conflicts = 0

    for raw in items:
        if not isinstance(raw, dict):
            skipped += 1
            continue
        uid = str(raw.get("id") or raw.get("memory_uid") or f"ext_{uuid.uuid4().hex[:14]}").strip()
        incoming_ver = int(raw.get("version") or 1)
        incoming_reward = float(raw.get("reward_score") or (raw.get("metadata") or {}).get("reward_score") or 0.5)
        is_del = bool(raw.get("is_deleted", False))

        # Decode vector (float32 or int8_quantized)
        vec_arr: Optional[np.ndarray] = None
        if raw.get("vector_encoding") == "int8_quantized" and raw.get("vector_int8_b64"):
            vec_arr = dequantize_int8(str(raw["vector_int8_b64"]), float(raw.get("quant_scale") or 1.0))
        elif isinstance(raw.get("vector") or raw.get("values"), list) and len(raw.get("vector") or raw.get("values")) > 0:
            vec_arr = np.asarray(raw.get("vector") or raw.get("values"), dtype=np.float32)

        existing = VectorMemoryRecord.objects.filter(memory_uid=uid).first()
        if existing is not None:
            conflicts += 1
            if conflict_policy == "local_wins":
                skipped += 1
                continue
            if conflict_policy == "latest_version_wins" and int(existing.version) > incoming_ver:
                skipped += 1
                continue
            if conflict_policy == "highest_reward_wins" and float(existing.reward_score) > incoming_reward:
                skipped += 1
                continue

        if is_del:
            if existing is not None:
                existing.is_deleted = True
                existing.sync_dirty = mark_dirty
                existing.version = max(int(existing.version), incoming_ver)
                existing.save(update_fields=["is_deleted", "sync_dirty", "version", "updated_at"])
                _WORKING_LRU.remove(uid)
                _mirror_delete_chroma(existing.namespace, uid)
                imported += 1
            else:
                skipped += 1
            continue

        item_mode = str(raw.get("sync_mode") or env_mode)
        vec_only = bool(raw.get("is_vectors_only") or item_mode == "vectors_only" or not raw.get("content_text"))
        meta = dict(raw.get("metadata") or raw.get("payload") or {})
        space = str(raw.get("embedding_space") or meta.get("embedding_space") or f"{env_origin}-ext")
        ns = str(raw.get("namespace") or meta.get("namespace") or "memories")
        tier = str(raw.get("tier") or meta.get("tier") or "semantic")

        rec = upsert_memory(
            content_text="" if vec_only else str(raw.get("content_text") or ""),
            namespace=ns,
            tier=tier,
            metadata=meta,
            vector=vec_arr.tolist() if vec_arr is not None else None,
            embedding_space=space,
            reward_score=incoming_reward,
            importance_score=float(raw.get("importance_score") or 0.5),
            memory_uid=uid,
            origin_ecosystem=str(raw.get("origin_ecosystem") or env_origin),
            is_vectors_only=vec_only,
            mark_dirty=mark_dirty,
        )
        VectorMemoryRecord.objects.filter(pk=rec.pk).update(
            version=max(int(rec.version), incoming_ver),
            last_synced_at=dj_tz.now(),
        )
        imported += 1

    return {"imported": imported, "skipped": skipped, "conflicts_resolved": conflicts}


def export_interoperable_bundle(
    fmt: str = "rvx_json",
    sync_mode: str = "vectors_only",
    vector_encoding: str = "float32",
    namespace: Optional[str] = None,
    target_dim: int = DEFAULT_INTEROP_DIM,
) -> Tuple[bytes, str, str]:
    """
    Export local memories/vectors in interoperable formats:
      ``rvx_json``, ``jsonl_gz``, ``parquet``, ``pinecone``, ``qdrant``, ``chroma``.
    """
    qs = VectorMemoryRecord.objects.filter(is_deleted=False)
    if namespace:
        qs = qs.filter(namespace=namespace)
    recs = list(qs[:5000])
    env = build_sync_envelope(recs, sync_mode=sync_mode, vector_encoding=vector_encoding, target_dim=target_dim)
    f_low = (fmt or "rvx_json").lower()

    if f_low == "jsonl_gz":
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
            for it in env["items"]:
                gz.write((json.dumps(it) + "\n").encode("utf-8"))
        return buf.getvalue(), "application/gzip", f"redvox_memory_{sync_mode}.rvxvec.jsonl.gz"

    if f_low == "parquet":
        import pandas as pd
        rows = []
        for it in env["items"]:
            rows.append({
                "id": it["id"],
                "namespace": it["namespace"],
                "tier": it["tier"],
                "content_sha256": it["content_sha256"],
                "embedding_space": it["embedding_space"],
                "vector_dim": it["vector_dim"],
                "metric": it["metric"],
                "vector_encoding": it.get("vector_encoding", "float32"),
                "vector_json": json.dumps(it.get("vector") or []),
                "vector_int8_b64": it.get("vector_int8_b64", ""),
                "quant_scale": float(it.get("quant_scale") or 1.0),
                "reward_score": it["reward_score"],
                "version": it["version"],
                "origin_ecosystem": it["origin_ecosystem"],
                "content_text": it.get("content_text", ""),
                "metadata_json": json.dumps(it.get("metadata") or {}),
            })
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["id", "namespace", "vector_json", "embedding_space"])
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        return buf.getvalue(), "application/octet-stream", f"redvox_memory_{sync_mode}.parquet"

    if f_low == "pinecone":
        pc_env = build_sync_envelope(recs, sync_mode=sync_mode, vector_encoding="float32", target_dim=target_dim)
        payload = {
            "namespace": namespace or "redvox-memory",
            "vectors": [
                {
                    "id": it["id"],
                    "values": it.get("vector") or [],
                    "metadata": {
                        "namespace": it["namespace"],
                        "tier": it["tier"],
                        "embedding_space": it["embedding_space"],
                        "reward_score": it["reward_score"],
                        "version": it["version"],
                        "content_sha256": it["content_sha256"],
                        **({"content_text": it.get("content_text", "")[:2000]} if sync_mode == "full_memory" else {}),
                    },
                }
                for it in pc_env["items"]
            ],
        }
        return json.dumps(payload, indent=2).encode("utf-8"), "application/json", f"redvox_pinecone_{sync_mode}.json"

    if f_low == "qdrant":
        qd_env = build_sync_envelope(recs, sync_mode=sync_mode, vector_encoding="float32", target_dim=target_dim)
        payload = {
            "points": [
                {
                    "id": it["id"],
                    "vector": it.get("vector") or [],
                    "payload": {
                        "namespace": it["namespace"],
                        "tier": it["tier"],
                        "embedding_space": it["embedding_space"],
                        "reward_score": it["reward_score"],
                        "version": it["version"],
                        "content_sha256": it["content_sha256"],
                        **({"content_text": it.get("content_text", "")} if sync_mode == "full_memory" else {}),
                        **(it.get("metadata") or {}),
                    },
                }
                for it in qd_env["items"]
            ]
        }
        return json.dumps(payload, indent=2).encode("utf-8"), "application/json", f"redvox_qdrant_{sync_mode}.json"

    if f_low == "chroma":
        ch_env = build_sync_envelope(recs, sync_mode=sync_mode, vector_encoding="float32", target_dim=target_dim)
        payload = {
            "collection": namespace or "rvx_memories",
            "ids": [it["id"] for it in ch_env["items"]],
            "embeddings": [it.get("vector") or [] for it in ch_env["items"]],
            "documents": [it.get("content_text", "") if sync_mode == "full_memory" else "" for it in ch_env["items"]],
            "metadatas": [
                {
                    "tier": it["tier"],
                    "embedding_space": it["embedding_space"],
                    "reward_score": it["reward_score"],
                    "version": it["version"],
                    "content_sha256": it["content_sha256"],
                }
                for it in ch_env["items"]
            ],
        }
        return json.dumps(payload, indent=2).encode("utf-8"), "application/json", f"redvox_chroma_{sync_mode}.json"

    return json.dumps(env, indent=2).encode("utf-8"), "application/json", f"redvox_memory_{sync_mode}.rvxvec.json"


# ---------------------------------------------------------------------------------------------
# 5. Pluggable Cloud Sync Engine (Offline -> Online Auto-Reconnect, Direct or Middleware)
# ---------------------------------------------------------------------------------------------


def _sign_hmac(secret: str, body_bytes: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()


def probe_target_online(target: CloudMemorySyncTarget, timeout_s: float = 4.0) -> Tuple[bool, str]:
    """Check whether a remote cloud sync target is currently reachable."""
    url = (target.endpoint_url or "").strip().rstrip("/")
    if not url:
        return False, "Missing endpoint URL"
    headers = {"User-Agent": "RedVoxMemorySync/1.0"}
    api_key = decode_secret(target.api_key_stored)
    if api_key:
        if target.provider == "pinecone_rest":
            headers["Api-Key"] = api_key
        elif target.provider == "qdrant_rest":
            headers["api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    try:
        probe_url = f"{url}/api/info/" if target.provider == "redvox_peer_direct" and not url.endswith("/receive") and "/api/" not in url else url
        resp = requests.head(probe_url, headers=headers, timeout=timeout_s, allow_redirects=True)
        if resp.status_code in (405, 400, 401, 403):
            resp = requests.get(probe_url, headers=headers, timeout=timeout_s)
        ok = resp.status_code < 500
        return ok, f"HTTP {resp.status_code}"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)[:200]


def sync_with_target(
    target: CloudMemorySyncTarget,
    trigger: str = "manual",
    force_full: bool = False,
    timeout_s: float = 12.0,
) -> Dict[str, Any]:
    """
    Execute push / pull / bidirectional interoperable sync with a configured cloud backend
    (RedVox Peer Direct, Pinecone REST, Qdrant REST, Chroma HTTP, or Middleware Webhook).
    """
    now = dj_tz.now()
    dirty_qs = VectorMemoryRecord.objects.all() if force_full else VectorMemoryRecord.objects.filter(sync_dirty=True)
    recs = list(dirty_qs.order_by("version", "updated_at")[:500])

    pushed = 0
    pulled = 0
    skipped = 0
    conflicts = 0
    offloaded = sum(1 for r in recs if r.tier == "archive" and not r.is_deleted)
    bytes_tx = 0
    error_msg = ""
    status = "success"

    url = (target.endpoint_url or "").strip().rstrip("/")
    api_key = decode_secret(target.api_key_stored)
    hmac_sec = decode_secret(target.hmac_secret_stored)
    headers: Dict[str, str] = {"Content-Type": "application/json", "User-Agent": "RedVoxMemorySync/1.0"}
    if api_key:
        if target.provider == "pinecone_rest":
            headers["Api-Key"] = api_key
        elif target.provider == "qdrant_rest":
            headers["api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"

    try:
        if target.sync_direction in ("push_only", "bidirectional") and (recs or target.sync_direction == "bidirectional"):
            if target.provider == "pinecone_rest":
                raw_bytes, _, _ = export_interoperable_bundle("pinecone", sync_mode=target.sync_mode, vector_encoding="float32", target_dim=target.target_dim)
                pc_url = url if url.endswith("/vectors/upsert") else f"{url}/vectors/upsert"
                resp = requests.post(pc_url, data=raw_bytes, headers=headers, timeout=timeout_s)
                resp.raise_for_status()
                bytes_tx += len(raw_bytes)
                pushed = len(recs)

            elif target.provider == "qdrant_rest":
                raw_bytes, _, _ = export_interoperable_bundle("qdrant", sync_mode=target.sync_mode, vector_encoding="float32", target_dim=target.target_dim)
                col = target.namespace_or_index or "redvox_memory"
                qd_url = url if "/points" in url else f"{url}/collections/{col}/points?wait=true"
                resp = requests.put(qd_url, data=raw_bytes, headers=headers, timeout=timeout_s)
                resp.raise_for_status()
                bytes_tx += len(raw_bytes)
                pushed = len(recs)

            elif target.provider == "chroma_http":
                raw_bytes, _, _ = export_interoperable_bundle("chroma", sync_mode=target.sync_mode, vector_encoding="float32", target_dim=target.target_dim)
                ch_url = url if url.endswith("/upsert") else f"{url}/api/v1/collections/{target.namespace_or_index or 'rvx_memories'}/upsert"
                resp = requests.post(ch_url, data=raw_bytes, headers=headers, timeout=timeout_s)
                resp.raise_for_status()
                bytes_tx += len(raw_bytes)
                pushed = len(recs)

            else:
                # redvox_peer_direct OR generic_middleware_webhook using canonical RVX-VEC/1.0 envelope!
                want_pull = target.sync_direction == "bidirectional"
                env = build_sync_envelope(
                    recs,
                    sync_mode=target.sync_mode,
                    vector_encoding=target.vector_encoding,
                    target_dim=target.target_dim,
                    since_version=target.last_synced_version,
                    want_pull=want_pull,
                )
                raw_bytes = json.dumps(env).encode("utf-8")
                if hmac_sec:
                    headers["X-RVX-Signature"] = _sign_hmac(hmac_sec, raw_bytes)
                headers["X-RVX-Schema"] = INTEROP_SCHEMA_VERSION
                post_url = url
                if target.provider == "redvox_peer_direct" and "/api/ml-studio/memory/sync/receive" not in url:
                    post_url = f"{url}/api/ml-studio/memory/sync/receive/"
                resp = requests.post(post_url, data=raw_bytes, headers=headers, timeout=timeout_s)
                resp.raise_for_status()
                bytes_tx += len(raw_bytes)
                pushed = len(recs)
                try:
                    rj = resp.json()
                    if want_pull and isinstance(rj.get("pull_envelope"), dict):
                        ing = ingest_sync_envelope(rj["pull_envelope"], conflict_policy=target.conflict_policy, mark_dirty=False)
                        pulled += ing["imported"]
                        skipped += ing["skipped"]
                        conflicts += ing["conflicts_resolved"]
                except Exception:  # noqa: BLE001
                    pass

            if recs:
                pks = [r.pk for r in recs]
                VectorMemoryRecord.objects.filter(pk__in=pks).update(
                    sync_dirty=False,
                    last_synced_at=now,
                    cloud_target_id=target.name,
                )
                max_v = max(int(r.version) for r in recs)
                target.last_synced_version = max(int(target.last_synced_version), max_v)

        elif target.sync_direction == "pull_only":
            get_url = url
            if target.provider == "redvox_peer_direct" and "/api/ml-studio/memory/export" not in url:
                get_url = f"{url}/api/ml-studio/memory/export/?format=rvx_json&sync_mode={target.sync_mode}"
            resp = requests.get(get_url, headers=headers, timeout=timeout_s)
            resp.raise_for_status()
            bytes_tx += len(resp.content)
            ing = ingest_sync_envelope(resp.json(), conflict_policy=target.conflict_policy, mark_dirty=False)
            pulled = ing["imported"]
            skipped = ing["skipped"]
            conflicts = ing["conflicts_resolved"]

        target.last_online_state = True
        target.last_checked_at = now
        target.last_synced_at = now
        target.last_error = ""
        target.save()

    except Exception as exc:  # noqa: BLE001
        status = "offline" if isinstance(exc, (requests.ConnectionError, requests.Timeout)) else "failed"
        error_msg = str(exc)[:400]
        target.last_online_state = False if status == "offline" else target.last_online_state
        target.last_checked_at = now
        target.last_error = error_msg
        target.save(update_fields=["last_online_state", "last_checked_at", "last_error", "updated_at"])

    log = MemorySyncLog.objects.create(
        target_name=target.name,
        provider=target.provider,
        sync_mode=target.sync_mode,
        direction=target.sync_direction,
        trigger=trigger,
        status=status,
        pushed_count=pushed,
        pulled_count=pulled,
        skipped_count=skipped,
        offloaded_count=offloaded,
        conflicts_resolved=conflicts,
        bytes_transferred=bytes_tx,
        error_message=error_msg,
    )
    return {"success": status == "success", "log": log.to_dict(), "target": target.to_dict()}


def check_and_auto_sync_all(trigger: str = "auto_reconnect") -> List[Dict[str, Any]]:
    """
    Automatic offline -> online transition detector & delta sync flush.
    Called cleanly by ``PassiveIngestDaemon`` or manually on demand.
    """
    results: List[Dict[str, Any]] = []
    targets = list(CloudMemorySyncTarget.objects.filter(enabled=True, auto_sync_on_reconnect=True))
    if not targets:
        return results
    has_dirty = VectorMemoryRecord.objects.filter(sync_dirty=True).exists()
    for tgt in targets:
        was_offline = not bool(tgt.last_online_state)
        if not was_offline and not has_dirty:
            continue
        is_up, msg = probe_target_online(tgt, timeout_s=3.0)
        tgt.last_checked_at = dj_tz.now()
        if not is_up:
            tgt.last_online_state = False
            tgt.last_error = f"Offline ({msg})"
            tgt.save(update_fields=["last_online_state", "last_checked_at", "last_error", "updated_at"])
            continue
        # Transitioned offline -> online OR has pending dirty vectors!
        res = sync_with_target(tgt, trigger="reconnect_online" if was_offline else trigger)
        results.append(res)
    return results


def upsert_sync_target(data: Dict[str, Any]) -> CloudMemorySyncTarget:
    name = str(data.get("name") or "").strip()
    endpoint = str(data.get("endpoint_url") or "").strip()
    if not name or not endpoint:
        raise ValueError("Both `name` and `endpoint_url` are required for a cloud sync target.")
    existing = CloudMemorySyncTarget.objects.filter(name=name).first()
    defaults: Dict[str, Any] = {
        "provider": str(data.get("provider") or "redvox_peer_direct").strip(),
        "ecosystem_mode": str(data.get("ecosystem_mode") or "same_ecosystem").strip(),
        "uses_middleware": bool(data.get("uses_middleware", False)),
        "endpoint_url": endpoint,
        "namespace_or_index": str(data.get("namespace_or_index") or "redvox-memory").strip(),
        "sync_mode": str(data.get("sync_mode") or "vectors_only").strip(),
        "sync_direction": str(data.get("sync_direction") or "bidirectional").strip(),
        "conflict_policy": str(data.get("conflict_policy") or "latest_version_wins").strip(),
        "vector_encoding": str(data.get("vector_encoding") or "float32").strip(),
        "target_dim": max(16, min(1536, int(data.get("target_dim") or DEFAULT_INTEROP_DIM))),
        "auto_sync_on_reconnect": bool(data.get("auto_sync_on_reconnect", True)),
        "elastic_spillover_enabled": bool(data.get("elastic_spillover_enabled", True)),
        "max_local_memories": max(50, int(data.get("max_local_memories") or 2500)),
        "enabled": bool(data.get("enabled", True)),
    }
    if data.get("api_key"):
        defaults["api_key_stored"] = encode_secret(str(data["api_key"]))
    elif existing is not None:
        defaults["api_key_stored"] = existing.api_key_stored
    if data.get("hmac_secret"):
        defaults["hmac_secret_stored"] = encode_secret(str(data["hmac_secret"]))
    elif existing is not None:
        defaults["hmac_secret_stored"] = existing.hmac_secret_stored
    tgt, _ = CloudMemorySyncTarget.objects.update_or_create(name=name, defaults=defaults)
    return tgt
