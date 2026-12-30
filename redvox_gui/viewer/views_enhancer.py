"""
Standalone Audio Enhancer & Plugin Control Panel Views & REST APIs (Separate from ML Studio).

Allows users to:
  - Load/upload one or multiple `.rdvxm`/`.rdvxz` files directly OR select from the catalog
  - Toggle individual RedVox-Extensibility / EV Audio / FastICA / EASI / Wiener / REPET /
    LPC enhancement plugins ON/OFF with tunable parameters
  - Play Original vs. Enhanced audio A/B directly in the browser (auto-resampled >= 8 kHz)
  - Convert & export enhanced `.rdvxm` -> `.wav` individually, as a ZIP with SHA-256 hashes,
    OR as a single merged continuous sequential `.wav` without timeline breaks
  - Optionally transcribe enhanced audio into the strictly isolated ``EnhancedAudioTranscript``
    table so the default holistic single-source-of-truth master log (``AudioTranscript``)
    never contains duplicate transcriptions of the same raw audio files.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .audio_engine import (
    MIN_BROWSER_AUDIO_SAMPLE_RATE,
    audio_catalog,
    extract_audio_samples,
    media_root,
    resample_audio,
)
from .holistic_processor import convert_samples_to_wav_bytes, extract_holistic_packet_data
from .ml_audio_enhancer import (
    AI_MISSION_PROFILES,
    ensure_enhancer_models_seeded,
    get_enhancer_rl_dashboard,
    run_ai_rl_audio_enhancement,
    submit_enhancer_rl_feedback,
)
from .models import EnhancedAudioTranscript
from .plugin_engine import compute_enhancement_metrics, get_plugin_registry
from .profile_settings import format_timestamp_with_pattern, get_active_date_format
from .transcription_engine import transcribe_and_diarize
from .yamnet_classes import classify_waveform_yamnet

logger = logging.getLogger(__name__)

ENHANCER_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "ev_master",
        "name": "EV Master Speech Chain (All-in-One)",
        "description": "Tonal Notch + REPET background removal + MMSE Wiener + Formant/Transient EQ + Soft-Knee Dynamics",
        "plugins": [{"plugin_id": "ev_master_enhancer_chain", "params": {}}],
    },
    {
        "id": "tonal_repet",
        "name": "Tonal Fan/Hum + REPET Foreground Isolation",
        "description": "Notches persistent tonal noise (50/60/637/949 Hz) and isolates non-repeating speech transients",
        "plugins": [{"plugin_id": "ev_tonal_repet_mmse_transient", "params": {}}],
    },
    {
        "id": "multi_iter_clean",
        "name": "Multi-Iteration Speech Cleanup + Dynamics",
        "description": "3-pass adaptive local-SNR spectral subtraction followed by soft-knee compressor & clarity EQ",
        "plugins": [
            {"plugin_id": "ev_multi_iter_speech_enhancer", "params": {"iterations": 3}},
            {"plugin_id": "ev_dynamics_compression_eq", "params": {"nr_strength": 0.4}},
        ],
    },
    {
        "id": "aggressive_lpc",
        "name": "Aggressive Buried-Speech LPC Extractor",
        "description": "Minimum-statistics over-subtraction + Order-16 Toeplitz LPC formant sharpening for distant speech",
        "plugins": [{"plugin_id": "ev_aggressive_lpc_extractor", "params": {}}],
    },
    {
        "id": "low_ram_48k",
        "name": "Low-RAM 48 kHz Chunked Stream Enhancer",
        "description": "Memory-efficient chunked Wiener + intelligibility boost for long high-rate recordings",
        "plugins": [{"plugin_id": "ev_memory_efficient_chunked", "params": {}}],
    },
    {
        "id": "fastica_bss",
        "name": "FastICA / EASI Blind Source Separation + Wiener",
        "description": "Separates super-Gaussian speech from mixed noise sources via ICA then cleans residual floor",
        "plugins": [
            {"plugin_id": "fastica_easi_bss", "params": {"algorithm": "fastica", "component_index": 0}},
            {"plugin_id": "ev_wiener_spectral_subtractor", "params": {"alpha": 1.3}},
        ],
    },
]


def _enhancer_root() -> Path:
    d = media_root() / "enhanced_audio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_session_dir(session_uid: str) -> Path:
    clean = "".join(ch for ch in str(session_uid or "") if ch.isalnum() or ch in ("-", "_"))[:64]
    if not clean:
        raise Http404("Invalid enhancer session ID.")
    root = _enhancer_root().resolve()
    target = (root / clean).resolve()
    if root not in target.parents:
        raise Http404("Invalid enhancer session path.")
    return target


def _compact_compare_curves(orig: np.ndarray, enh: np.ndarray, sr: float) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build lightweight Plotly-ready before/after waveform and FFT curves (low-RAM)."""
    n = min(orig.size, enh.size)
    if n <= 0 or sr <= 0:
        return {"t": [], "original": [], "enhanced": []}, {"freq_hz": [], "original_db": [], "enhanced_db": []}

    dur = n / sr
    step = max(1, n // 1200)
    t_arr = np.linspace(0.0, dur, len(orig[:n:step]), dtype=np.float32)
    waveform_cmp = {
        "t": [round(float(v), 4) for v in t_arr],
        "original": [round(float(v), 5) for v in orig[:n:step]],
        "enhanced": [round(float(v), 5) for v in enh[:n:step]],
    }

    fft_n = min(65536, n)
    freqs = np.fft.rfftfreq(fft_n, d=1.0 / sr)
    win = np.hanning(fft_n).astype(np.float32)
    o_db = 20.0 * np.log10(np.abs(np.fft.rfft(orig[:fft_n] * win)) / max(1, fft_n) + 1e-9)
    e_db = 20.0 * np.log10(np.abs(np.fft.rfft(enh[:fft_n] * win)) / max(1, fft_n) + 1e-9)
    f_step = max(1, freqs.size // 600)
    spectrum_cmp = {
        "freq_hz": [round(float(v), 2) for v in freqs[::f_step]],
        "original_db": [round(float(v), 2) for v in o_db[::f_step]],
        "enhanced_db": [round(float(v), 2) for v in e_db[::f_step]],
    }
    return waveform_cmp, spectrum_cmp


def _load_packet_audio_entry(path: Path, display_name: str) -> Dict[str, Any]:
    """Read a `.rdvxm`/`.rdvxz` file into normalized float32 audio + chronological metadata."""
    ext_data = extract_holistic_packet_data(path)
    samples = np.asarray(ext_data["audio_samples"], dtype=np.float32)
    sr = float(ext_data["sample_rate_hz"] or 0.0)
    if samples.size == 0 or sr <= 0:
        # Fallback to audio_engine extractor (handles compressed audio)
        dec_s, dec_sr = extract_audio_samples(path)
        samples = np.asarray(dec_s, dtype=np.float32)
        sr = float(dec_sr or 0.0)
    if samples.size == 0 or sr <= 0:
        raise ValueError(f"File '{display_name}' contains no decodable audio samples.")

    # Normalize float samples into [-1, 1] safely if integer counts
    pk = float(np.max(np.abs(samples)))
    if pk > 1.5:
        samples = (samples / pk).astype(np.float32)

    start_us = int(ext_data.get("packet_start_epoch_us") or 0)
    start_s = start_us / 1e6 if start_us > 0 else 0.0
    dur_s = float(samples.size / sr)
    return {
        "filename": display_name,
        "station_id": str(ext_data.get("station_id") or "Unknown"),
        "device_label": " ".join(
            x for x in (ext_data.get("device_make"), ext_data.get("device_model")) if x and str(x).lower() != "n/a"
        ) or "RedVox Sensor",
        "api_version": str(ext_data.get("api_version") or "API 1000"),
        "start_epoch_us": start_us,
        "start_epoch_s": start_s,
        "end_epoch_s": start_s + dur_s,
        "duration_s": dur_s,
        "sample_rate_hz": sr,
        "samples": samples,
        "latitude": ext_data.get("latitude"),
        "longitude": ext_data.get("longitude"),
        "altitude_m": ext_data.get("altitude_m"),
    }


def _stitch_sequential_entries(
    entries: Sequence[Dict[str, Any]],
    gap_mode: str = "skip",
) -> Tuple[np.ndarray, float, List[Dict[str, Any]]]:
    """
    Chronologically stitch sequential RedVox captures into a single continuous audio stream
    without breaks (``gap_mode='skip'``) or with real-time silence padding (``gap_mode='pad'``).
    """
    ordered = sorted(entries, key=lambda e: (e["start_epoch_s"], e["filename"]))
    max_sr = max(float(e["sample_rate_hz"]) for e in ordered)
    target_sr = float(max(MIN_BROWSER_AUDIO_SAMPLE_RATE, int(round(max_sr))))

    chunks: List[np.ndarray] = []
    boundaries: List[Dict[str, Any]] = []
    cursor_s = 0.0
    prev_end_epoch: Optional[float] = None

    for item in ordered:
        sig = item["samples"]
        sr_in = float(item["sample_rate_hz"])
        if abs(sr_in - target_sr) > 1.0:
            sig = resample_audio(sig, sr_in, target_sr).astype(np.float32)

        if gap_mode == "pad" and prev_end_epoch is not None and item["start_epoch_s"] > prev_end_epoch:
            gap_s = min(30.0, item["start_epoch_s"] - prev_end_epoch)
            if gap_s > 0.05:
                pad_len = int(round(gap_s * target_sr))
                chunks.append(np.zeros(pad_len, dtype=np.float32))
                cursor_s += pad_len / target_sr

        dur_seg = sig.size / target_sr
        boundaries.append({
            "filename": item["filename"],
            "station_id": item["station_id"],
            "start_s": round(cursor_s, 3),
            "end_s": round(cursor_s + dur_seg, 3),
            "start_epoch_s": item["start_epoch_s"],
        })
        chunks.append(sig.astype(np.float32))
        cursor_s += dur_seg
        prev_end_epoch = item["end_epoch_s"]

    merged = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return merged, target_sr, boundaries


# ---------------------------------------------------------------------------------------------
# Page View & REST APIs
# ---------------------------------------------------------------------------------------------


def audio_enhancer_view(request):
    """Render the Standalone Audio Enhancer & Plugin Control Panel (separate from ML Studio)."""
    import redvox

    audio_catalog.scan_catalog(force=False)
    return render(request, "viewer/audio_enhancer.html", {
        "sdk_version": redvox.VERSION,
        "tracks_json": json.dumps([m.to_dict() for m in audio_catalog.all_items()[:250]]),
    })


@require_GET
def api_enhancer_plugins(request):
    """List specialised ML/RL audio enhancement models, mission profiles, legacy DSP plugins & isolated transcripts."""
    reg = get_plugin_registry()
    all_plugs = reg.list_plugins()
    transforms = [p for p in all_plugs if p.get("kind") == "signal_transform"]
    extractors = [p for p in all_plugs if p.get("kind") == "feature_extractor"]
    rl_dash = get_enhancer_rl_dashboard()
    try:
        transcripts = [t.to_dict() for t in EnhancedAudioTranscript.objects.all()[:50]]
    except Exception:  # noqa: BLE001
        transcripts = []
    return JsonResponse({
        "success": True,
        "ml_models": rl_dash["models"],
        "mission_profiles": rl_dash["mission_profiles"],
        "rl_summary": rl_dash["rl_summary"],
        "recent_rl_decisions": rl_dash["recent_decisions"],
        "transform_plugins": transforms,
        "feature_plugins": extractors,
        "presets": ENHANCER_PRESETS,
        "enhanced_transcripts": transcripts,
    })


@require_GET
def api_enhancer_rl_status(request):
    """Return specialised audio enhancement ML models, Contextual LinUCB RL stats, and recent RL episodes."""
    return JsonResponse(get_enhancer_rl_dashboard())


@csrf_exempt
@require_POST
def api_enhancer_ai_enhance(request):
    """
    AI/ML-driven Specialised Audio Enhancement with Closed-Loop Contextual LinUCB
    Reinforcement Learning & Hybrid Vector Memory (replaces manual DSP slider workflows).
    """
    reg = get_plugin_registry()
    date_fmt = get_active_date_format()
    from .views_workspace import _parse_int_list, _split_csv, parse_request_params, resolve_unified_targets

    params = parse_request_params(request)
    goal_prompt = str(params.get("goal_prompt") or params.get("prompt") or "").strip()
    mission_profile = str(params.get("mission_profile") or "auto_ai_rl").strip()
    explicit_model_id = str(params.get("model_id") or "").strip() or None
    rl_opt_raw = params.get("rl_auto_optimize", True)
    rl_auto_optimize = rl_opt_raw if isinstance(rl_opt_raw, bool) else str(rl_opt_raw).lower() in ("1", "true", "yes", "on")
    allow_hf_raw = params.get("allow_hf_cloud", True)
    allow_hf_cloud = allow_hf_raw if isinstance(allow_hf_raw, bool) else str(allow_hf_raw).lower() in ("1", "true", "yes", "on")
    aggr_override = None
    if params.get("aggressiveness") not in (None, "", "auto"):
        try:
            aggr_override = float(params["aggressiveness"])
        except (TypeError, ValueError):
            aggr_override = None

    file_ids = _split_csv(params.get("file_ids") or params.get("file_id"))
    packet_ids = _parse_int_list(params.get("packet_ids") or params.get("packet_id"))
    extracted_ids = _parse_int_list(params.get("extracted_ids") or params.get("extracted_id"))
    filename = str(params.get("filename") or "").strip()
    stations = _split_csv(params.get("stations") or params.get("station_id"))
    date_str = str(params.get("date") or "").strip()
    try:
        latest_n = int(params.get("latest") or 0)
    except (TypeError, ValueError):
        latest_n = 0
    try:
        max_files = min(8, max(1, int(params.get("max_files") or 6)))
    except (TypeError, ValueError):
        max_files = 6
    merge_raw = params.get("merge_sequential", True)
    merge_sequential = merge_raw if isinstance(merge_raw, bool) else str(merge_raw).lower() in ("1", "true", "yes", "on")
    gap_mode = str(params.get("gap_mode") or "skip").lower()

    uploaded_files = request.FILES.getlist("files") or request.FILES.getlist("file")
    entries: List[Dict[str, Any]] = []
    temp_paths: List[Path] = []
    resolved_file_ids: List[str] = []

    try:
        for up in uploaded_files:
            ext = Path(up.name).suffix.lower()
            if ext not in (".rdvxm", ".rdvxz"):
                continue
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                for chunk in up.chunks():
                    tmp.write(chunk)
                tp = Path(tmp.name)
            temp_paths.append(tp)
            entries.append(_load_packet_audio_entry(tp, Path(up.name).name))

        has_selector = bool(file_ids or packet_ids or extracted_ids or filename or stations or date_str or latest_n > 0)
        if not has_selector and not entries:
            latest_n = 1
            has_selector = True

        if has_selector and len(entries) < max_files:
            resolved, _ = resolve_unified_targets(
                file_ids=file_ids,
                packet_ids=packet_ids,
                extracted_ids=extracted_ids,
                filename=filename,
                stations=stations,
                date=date_str,
                latest=latest_n,
                max_items=max_files - len(entries),
            )
            for item_r in resolved:
                p = item_r.get("path")
                if p is not None and p.exists() and p.suffix.lower() in (".rdvxm", ".rdvxz"):
                    loaded = _load_packet_audio_entry(p, item_r["filename"])
                    loaded["file_id"] = item_r.get("file_id") or ""
                    loaded["packet_id"] = item_r.get("packet_id")
                    entries.append(loaded)
                    if loaded["file_id"]:
                        resolved_file_ids.append(loaded["file_id"])

        if not entries:
            return JsonResponse({"success": False, "error": "Select or upload at least one .rdvxm/.rdvxz recording first."}, status=400)

        entries.sort(key=lambda e: (e["start_epoch_s"], e["filename"]))
        session_uid = f"aiml_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        s_dir = _enhancer_root() / session_uid
        s_dir.mkdir(parents=True, exist_ok=True)
        m_root = media_root().resolve()

        individual_results: List[Dict[str, Any]] = []
        enhanced_entries: List[Dict[str, Any]] = []
        primary_ai_meta: Optional[Dict[str, Any]] = None

        for idx, item in enumerate(entries):
            orig_sig = item["samples"]
            sr = float(item["sample_rate_hz"])
            ai_res = run_ai_rl_audio_enhancement(
                orig_sig,
                sr,
                goal_prompt=goal_prompt,
                mission_profile=mission_profile,
                explicit_model_id=explicit_model_id,
                rl_auto_optimize=rl_auto_optimize,
                allow_hf_cloud=allow_hf_cloud,
                aggressiveness_override=aggr_override,
                station_id=item["station_id"],
                filename=item["filename"],
            )
            enh_sig = ai_res.pop("enhanced_samples")
            if primary_ai_meta is None:
                primary_ai_meta = ai_res

            orig_wav_bytes, _ = convert_samples_to_wav_bytes(orig_sig, sr)
            enh_wav_bytes, enh_wav_sr = convert_samples_to_wav_bytes(enh_sig, sr)
            stem = Path(item["filename"]).stem
            orig_name = f"{idx+1:02d}_{stem}_original.wav"
            enh_name = f"{idx+1:02d}_{stem}_ai_enhanced.wav"
            (s_dir / orig_name).write_bytes(orig_wav_bytes)
            (s_dir / enh_name).write_bytes(enh_wav_bytes)
            sha_hex = hashlib.sha256(enh_wav_bytes).hexdigest()
            metrics = compute_enhancement_metrics(orig_sig, enh_sig, sr)

            individual_results.append({
                "index": idx,
                "file_id": item.get("file_id") or "",
                "packet_id": item.get("packet_id"),
                "filename": item["filename"],
                "station_id": item["station_id"],
                "device_label": item["device_label"],
                "api_version": item["api_version"],
                "start_epoch_s": item["start_epoch_s"],
                "formatted_timestamp": format_timestamp_with_pattern(item["start_epoch_s"] or item["filename"], date_fmt),
                "duration_s": round(item["duration_s"], 3),
                "sample_rate_hz": round(sr, 1),
                "wav_sample_rate_hz": int(enh_wav_sr),
                "original_wav_url": f"/media/{(s_dir / orig_name).resolve().relative_to(m_root).as_posix()}",
                "enhanced_wav_url": f"/media/{(s_dir / enh_name).resolve().relative_to(m_root).as_posix()}",
                "enhanced_wav_name": enh_name,
                "sha256": sha_hex,
                "metrics": metrics,
                "selected_model": ai_res["selected_model"],
                "decision_uid": ai_res["decision_uid"],
                "perceptual_metrics": ai_res["perceptual_metrics"],
            })

            enh_copy = dict(item)
            enh_copy["samples"] = enh_sig
            enh_copy["sample_rate_hz"] = sr
            enhanced_entries.append(enh_copy)

        boundaries: List[Dict[str, Any]] = []
        is_merged = len(entries) > 1 and merge_sequential
        if is_merged:
            primary_orig, primary_sr, boundaries = _stitch_sequential_entries(entries, gap_mode=gap_mode)
            primary_enh, enh_sr_m, _ = _stitch_sequential_entries(enhanced_entries, gap_mode=gap_mode)
            orig_wav_b, _ = convert_samples_to_wav_bytes(primary_orig, primary_sr)
            enh_wav_b, out_wav_sr = convert_samples_to_wav_bytes(primary_enh, enh_sr_m)
            primary_orig_path = s_dir / "merged_original.wav"
            primary_enh_path = s_dir / "merged_enhanced.wav"
            primary_orig_path.write_bytes(orig_wav_b)
            primary_enh_path.write_bytes(enh_wav_b)
            primary_metrics = compute_enhancement_metrics(primary_orig, primary_enh, enh_sr_m)
            wf_cmp, spec_cmp = _compact_compare_curves(primary_orig, primary_enh, enh_sr_m)
            total_dur_s = float(primary_enh.size / max(enh_sr_m, 1.0))
        else:
            primary_orig = entries[0]["samples"]
            primary_enh = enhanced_entries[0]["samples"]
            enh_sr_m = float(enhanced_entries[0]["sample_rate_hz"])
            primary_orig_path = s_dir / individual_results[0]["original_wav_url"].rsplit("/", 1)[-1]
            primary_enh_path = s_dir / individual_results[0]["enhanced_wav_name"]
            out_wav_sr = individual_results[0]["wav_sample_rate_hz"]
            primary_metrics = individual_results[0]["metrics"]
            wf_cmp, spec_cmp = _compact_compare_curves(primary_orig, primary_enh, enh_sr_m)
            total_dur_s = individual_results[0]["duration_s"]
            boundaries = [{
                "filename": entries[0]["filename"],
                "station_id": entries[0]["station_id"],
                "start_s": 0.0,
                "end_s": round(total_dur_s, 3),
                "start_epoch_s": entries[0]["start_epoch_s"],
            }]

        vibro_feats = reg.run_feature_plugin("vibroacoustic_wwz_metrics", primary_enh, enh_sr_m)
        sel_m = (primary_ai_meta or {}).get("selected_model") or {}
        prov_sha = hashlib.sha256(
            json.dumps({
                "session_uid": session_uid,
                "model_id": sel_m.get("model_id"),
                "decision_uid": (primary_ai_meta or {}).get("decision_uid"),
                "files": [f["sha256"] for f in individual_results],
            }, sort_keys=True).encode("utf-8")
        ).hexdigest()

        manifest = {
            "session_uid": session_uid,
            "mode": "ai_ml_rl",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "is_merged": is_merged,
            "gap_mode": gap_mode,
            "file_count": len(entries),
            "source_filenames": [e["filename"] for e in entries],
            "station_ids": sorted({e["station_id"] for e in entries}),
            "plugins_applied": [{"plugin_id": sel_m.get("model_id", "ml_enh:auto"), "display_name": sel_m.get("display_name", "AI Specialised Model")}],
            "ai_rl": primary_ai_meta,
            "provenance_sha256": prov_sha,
            "duration_s": round(total_dur_s, 3),
            "sample_rate_hz": round(float(out_wav_sr), 1),
            "primary_original_relpath": primary_orig_path.resolve().relative_to(m_root).as_posix(),
            "primary_enhanced_relpath": primary_enh_path.resolve().relative_to(m_root).as_posix(),
            "boundaries": boundaries,
            "metrics": primary_metrics,
            "vibroacoustic_metrics": vibro_feats,
            "individual_files": individual_results,
        }
        (s_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return JsonResponse({
            "success": True,
            "mode": "ai_ml_rl",
            "session_uid": session_uid,
            "resolved_file_ids": resolved_file_ids,
            "is_merged": is_merged,
            "file_count": len(entries),
            "duration_s": round(total_dur_s, 3),
            "sample_rate_hz": round(float(out_wav_sr), 1),
            "original_wav_url": f"/media/{manifest['primary_original_relpath']}",
            "enhanced_wav_url": f"/media/{manifest['primary_enhanced_relpath']}",
            "export_wav_url": f"/api/enhancer/export/{session_uid}/wav/",
            "export_zip_url": f"/api/enhancer/export/{session_uid}/zip/",
            "plugins_applied": manifest["plugins_applied"],
            "ai_rl": primary_ai_meta,
            "provenance_sha256": prov_sha,
            "metrics": primary_metrics,
            "vibroacoustic_metrics": vibro_feats,
            "boundaries": boundaries,
            "individual_files": individual_results,
            "waveform_compare": wf_cmp,
            "spectrum_compare": spec_cmp,
            "rl_dashboard": get_enhancer_rl_dashboard(),
        })
    except ValueError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)
    except Exception as exc:  # noqa: BLE001
        logger.exception("AI/ML RL audio enhancement failed")
        return JsonResponse({"success": False, "error": f"AI/ML audio enhancement failed: {exc}"}, status=500)
    finally:
        for tp in temp_paths:
            try:
                tp.unlink()
            except OSError:
                pass


@csrf_exempt
@require_POST
def api_enhancer_rl_feedback(request):
    """Submit Human-in-the-Loop RLHF feedback (-1.0..+1.0 + critique) to adapt the audio enhancement RL policy."""
    try:
        body = json.loads(request.body.decode("utf-8")) if request.body else {}
    except Exception:  # noqa: BLE001
        body = dict(request.POST)
    decision_uid = str(body.get("decision_uid") or "").strip()
    if not decision_uid:
        return JsonResponse({"success": False, "error": "decision_uid is required."}, status=400)
    try:
        reward = float(body.get("reward") if body.get("reward") is not None else body.get("human_reward", 0.0))
        res = submit_enhancer_rl_feedback(
            decision_uid=decision_uid,
            human_reward=reward,
            critique=str(body.get("critique") or "").strip(),
            note=str(body.get("note") or "").strip(),
        )
        return JsonResponse({**res, "rl_dashboard": get_enhancer_rl_dashboard()})
    except ValueError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=404)


@csrf_exempt
@require_POST
def api_enhancer_process(request):
    """
    Process one or multiple `.rdvxm`/`.rdvxz` files (uploaded OR selected from catalog) through
    the user-toggled enhancement plugin chain. Produces playable Original & Enhanced WAVs,
    individual enhanced WAVs, optional continuous sequential merged enhanced WAV, forensic
    before/after metrics, and interactive Plotly comparison data.
    """
    reg = get_plugin_registry()
    date_fmt = get_active_date_format()

    # Parse plugins, options & server-side selectors from either multipart POST, JSON body, or query string
    from .views_workspace import _parse_int_list, _split_csv, parse_request_params, resolve_unified_targets

    params = parse_request_params(request)
    raw_plugins_val = params.get("plugins_json") if "plugins_json" in params else params.get("plugins")
    if isinstance(raw_plugins_val, str):
        try:
            raw_plugins = json.loads(raw_plugins_val or "[]")
        except Exception:  # noqa: BLE001
            raw_plugins = []
    elif isinstance(raw_plugins_val, list):
        raw_plugins = raw_plugins_val
    else:
        raw_plugins = []

    file_ids = _split_csv(params.get("file_ids") or params.get("file_id"))
    packet_ids = _parse_int_list(params.get("packet_ids") or params.get("packet_id"))
    extracted_ids = _parse_int_list(params.get("extracted_ids") or params.get("extracted_id"))
    filename = str(params.get("filename") or "").strip()
    stations = _split_csv(params.get("stations") or params.get("station_id"))
    date_str = str(params.get("date") or "").strip()
    try:
        latest_n = int(params.get("latest") or 0)
    except (TypeError, ValueError):
        latest_n = 0
    try:
        max_files = min(8, max(1, int(params.get("max_files") or 6)))
    except (TypeError, ValueError):
        max_files = 6
    merge_raw = params.get("merge_sequential", True)
    merge_sequential = merge_raw if isinstance(merge_raw, bool) else str(merge_raw).lower() in ("1", "true", "yes", "on")
    gap_mode = str(params.get("gap_mode") or "skip").lower()

    # Filter enabled plugin steps
    steps: List[Dict[str, Any]] = []
    for st in raw_plugins:
        if isinstance(st, str):
            steps.append({"plugin_id": st, "params": {}})
        elif isinstance(st, dict) and st.get("enabled", True) and st.get("plugin_id"):
            steps.append({"plugin_id": str(st["plugin_id"]), "params": dict(st.get("params") or {})})

    uploaded_files = request.FILES.getlist("files") or request.FILES.getlist("file")
    entries: List[Dict[str, Any]] = []
    temp_paths: List[Path] = []

    try:
        for up in uploaded_files:
            ext = Path(up.name).suffix.lower()
            if ext not in (".rdvxm", ".rdvxz"):
                continue
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                for chunk in up.chunks():
                    tmp.write(chunk)
                tp = Path(tmp.name)
            temp_paths.append(tp)
            entries.append(_load_packet_audio_entry(tp, Path(up.name).name))

        has_server_selector = bool(file_ids or packet_ids or extracted_ids or filename or stations or date_str or latest_n > 0)
        resolved_file_ids: List[str] = []
        if has_server_selector and len(entries) < max_files:
            resolved, _ = resolve_unified_targets(
                file_ids=file_ids,
                packet_ids=packet_ids,
                extracted_ids=extracted_ids,
                filename=filename,
                stations=stations,
                date=date_str,
                latest=latest_n,
                max_items=max_files - len(entries),
            )
            for item_r in resolved:
                p = item_r.get("path")
                if p is not None and p.exists() and p.suffix.lower() in (".rdvxm", ".rdvxz"):
                    loaded = _load_packet_audio_entry(p, item_r["filename"])
                    loaded["file_id"] = item_r.get("file_id") or ""
                    loaded["packet_id"] = item_r.get("packet_id")
                    entries.append(loaded)
                    if loaded["file_id"]:
                        resolved_file_ids.append(loaded["file_id"])

        if not entries:
            return JsonResponse(
                {"success": False, "error": "Upload one or more .rdvxm/.rdvxz files or select catalog files first."},
                status=400,
            )

        entries.sort(key=lambda e: (e["start_epoch_s"], e["filename"]))

        session_uid = f"enh_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        s_dir = _enhancer_root() / session_uid
        s_dir.mkdir(parents=True, exist_ok=True)
        m_root = media_root().resolve()

        individual_results: List[Dict[str, Any]] = []
        enhanced_entries: List[Dict[str, Any]] = []

        # Process each file individually with toggled plugins
        for idx, item in enumerate(entries):
            orig_sig = item["samples"]
            sr = float(item["sample_rate_hz"])
            if steps:
                pipe = reg.run_pipeline(orig_sig, sr, steps)
                enh_sig = np.asarray(pipe["processed_samples"], dtype=np.float32)
                enh_sr = float(pipe["sample_rate_hz"])
                trace = pipe["pipeline_trace"]
                prov_sha = pipe["provenance_sha256"]
            else:
                enh_sig = orig_sig.copy()
                enh_sr = sr
                trace = []
                prov_sha = "bypass_raw"

            orig_wav_bytes, orig_wav_sr = convert_samples_to_wav_bytes(orig_sig, sr)
            enh_wav_bytes, enh_wav_sr = convert_samples_to_wav_bytes(enh_sig, enh_sr)

            stem = Path(item["filename"]).stem
            orig_name = f"{idx+1:02d}_{stem}_original.wav"
            enh_name = f"{idx+1:02d}_{stem}_enhanced.wav"
            (s_dir / orig_name).write_bytes(orig_wav_bytes)
            (s_dir / enh_name).write_bytes(enh_wav_bytes)
            sha_hex = hashlib.sha256(enh_wav_bytes).hexdigest()

            metrics = compute_enhancement_metrics(orig_sig, enh_sig, enh_sr)
            individual_results.append({
                "index": idx,
                "file_id": item.get("file_id") or "",
                "packet_id": item.get("packet_id"),
                "filename": item["filename"],
                "station_id": item["station_id"],
                "device_label": item["device_label"],
                "api_version": item["api_version"],
                "start_epoch_s": item["start_epoch_s"],
                "formatted_timestamp": format_timestamp_with_pattern(item["start_epoch_s"] or item["filename"], date_fmt),
                "duration_s": round(item["duration_s"], 3),
                "sample_rate_hz": round(sr, 1),
                "wav_sample_rate_hz": int(enh_wav_sr),
                "original_wav_url": f"/media/{(s_dir / orig_name).resolve().relative_to(m_root).as_posix()}",
                "enhanced_wav_url": f"/media/{(s_dir / enh_name).resolve().relative_to(m_root).as_posix()}",
                "enhanced_wav_name": enh_name,
                "sha256": sha_hex,
                "metrics": metrics,
            })

            enh_copy = dict(item)
            enh_copy["samples"] = enh_sig
            enh_copy["sample_rate_hz"] = enh_sr
            enhanced_entries.append(enh_copy)

        # Build primary playback stream (merged sequential when >1 file & merge_sequential=True)
        boundaries: List[Dict[str, Any]] = []
        is_merged = len(entries) > 1 and merge_sequential
        if is_merged:
            primary_orig, primary_sr, boundaries = _stitch_sequential_entries(entries, gap_mode=gap_mode)
            primary_enh, enh_sr_m, _ = _stitch_sequential_entries(enhanced_entries, gap_mode=gap_mode)
            orig_wav_b, _ = convert_samples_to_wav_bytes(primary_orig, primary_sr)
            enh_wav_b, out_wav_sr = convert_samples_to_wav_bytes(primary_enh, enh_sr_m)
            primary_orig_path = s_dir / "merged_original.wav"
            primary_enh_path = s_dir / "merged_enhanced.wav"
            primary_orig_path.write_bytes(orig_wav_b)
            primary_enh_path.write_bytes(enh_wav_b)
            primary_metrics = compute_enhancement_metrics(primary_orig, primary_enh, enh_sr_m)
            wf_cmp, spec_cmp = _compact_compare_curves(primary_orig, primary_enh, enh_sr_m)
            total_dur_s = float(primary_enh.size / max(enh_sr_m, 1.0))
        else:
            primary_orig = entries[0]["samples"]
            primary_enh = enhanced_entries[0]["samples"]
            enh_sr_m = float(enhanced_entries[0]["sample_rate_hz"])
            primary_orig_path = s_dir / individual_results[0]["original_wav_url"].rsplit("/", 1)[-1]
            primary_enh_path = s_dir / individual_results[0]["enhanced_wav_name"]
            out_wav_sr = individual_results[0]["wav_sample_rate_hz"]
            primary_metrics = individual_results[0]["metrics"]
            wf_cmp, spec_cmp = _compact_compare_curves(primary_orig, primary_enh, enh_sr_m)
            total_dur_s = individual_results[0]["duration_s"]
            boundaries = [{
                "filename": entries[0]["filename"],
                "station_id": entries[0]["station_id"],
                "start_s": 0.0,
                "end_s": round(total_dur_s, 3),
                "start_epoch_s": entries[0]["start_epoch_s"],
            }]

        # Run WWZ + Vibroacoustic feature extractor for bonus forensic metrics
        vibro_feats = reg.run_feature_plugin("vibroacoustic_wwz_metrics", primary_enh, enh_sr_m)

        manifest = {
            "session_uid": session_uid,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "is_merged": is_merged,
            "gap_mode": gap_mode,
            "file_count": len(entries),
            "source_filenames": [e["filename"] for e in entries],
            "station_ids": sorted({e["station_id"] for e in entries}),
            "plugins_applied": steps,
            "pipeline_trace": trace,
            "provenance_sha256": prov_sha,
            "duration_s": round(total_dur_s, 3),
            "sample_rate_hz": round(float(out_wav_sr), 1),
            "primary_original_relpath": primary_orig_path.resolve().relative_to(m_root).as_posix(),
            "primary_enhanced_relpath": primary_enh_path.resolve().relative_to(m_root).as_posix(),
            "boundaries": boundaries,
            "metrics": primary_metrics,
            "vibroacoustic_metrics": vibro_feats,
            "individual_files": individual_results,
        }
        (s_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return JsonResponse({
            "success": True,
            "session_uid": session_uid,
            "resolved_file_ids": resolved_file_ids,
            "is_merged": is_merged,
            "file_count": len(entries),
            "duration_s": round(total_dur_s, 3),
            "sample_rate_hz": round(float(out_wav_sr), 1),
            "original_wav_url": f"/media/{manifest['primary_original_relpath']}",
            "enhanced_wav_url": f"/media/{manifest['primary_enhanced_relpath']}",
            "export_wav_url": f"/api/enhancer/export/{session_uid}/wav/",
            "export_zip_url": f"/api/enhancer/export/{session_uid}/zip/",
            "plugins_applied": steps,
            "pipeline_trace": trace,
            "provenance_sha256": prov_sha,
            "metrics": primary_metrics,
            "vibroacoustic_metrics": vibro_feats,
            "boundaries": boundaries,
            "individual_files": individual_results,
            "waveform_compare": wf_cmp,
            "spectrum_compare": spec_cmp,
        })
    except ValueError as exc:
        return JsonResponse({"success": False, "error": str(exc)}, status=400)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Audio Enhancer processing failed")
        return JsonResponse({"success": False, "error": f"Audio enhancement failed: {exc}"}, status=500)
    finally:
        for tp in temp_paths:
            try:
                tp.unlink()
            except OSError:
                pass


@require_GET
def api_enhancer_export(request, session_uid: str, kind: str):
    """Download enhanced WAV (single or merged), original WAV, or complete ZIP with SHA-256 hashes."""
    s_dir = _safe_session_dir(session_uid)
    manifest_path = s_dir / "manifest.json"
    if not manifest_path.exists():
        raise Http404("Enhancer session not found.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_root = media_root().resolve()

    if kind == "wav":
        wav_path = (m_root / manifest["primary_enhanced_relpath"]).resolve()
        if not wav_path.exists():
            raise Http404("Enhanced WAV missing.")
        data = wav_path.read_bytes()
        prefix = "merged_" if manifest.get("is_merged") else ""
        resp = HttpResponse(data, content_type="audio/wav")
        resp["Content-Disposition"] = f'attachment; filename="redvox_{prefix}enhanced_{session_uid}.wav"'
        resp["Content-Length"] = str(len(data))
        return resp

    if kind == "original_wav":
        wav_path = (m_root / manifest["primary_original_relpath"]).resolve()
        if not wav_path.exists():
            raise Http404("Original WAV missing.")
        data = wav_path.read_bytes()
        resp = HttpResponse(data, content_type="audio/wav")
        resp["Content-Disposition"] = f'attachment; filename="redvox_original_{session_uid}.wav"'
        resp["Content-Length"] = str(len(data))
        return resp

    if kind == "zip":
        buf = io.BytesIO()
        sha_lines: List[str] = []
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in manifest.get("individual_files", []):
                fname = item.get("enhanced_wav_name")
                if fname and (s_dir / fname).exists():
                    raw = (s_dir / fname).read_bytes()
                    zf.writestr(f"individual_enhanced_wav/{fname}", raw)
                    sha_lines.append(f"{hashlib.sha256(raw).hexdigest()}  individual_enhanced_wav/{fname}")
            if manifest.get("is_merged") and (s_dir / "merged_enhanced.wav").exists():
                raw_m = (s_dir / "merged_enhanced.wav").read_bytes()
                zf.writestr("merged_enhanced.wav", raw_m)
                sha_lines.append(f"{hashlib.sha256(raw_m).hexdigest()}  merged_enhanced.wav")
            zf.writestr("enhancement_manifest.json", json.dumps(manifest, indent=2))
            zf.writestr("SHA256SUMS.txt", "\n".join(sha_lines) + "\n")
        payload = buf.getvalue()
        resp = HttpResponse(payload, content_type="application/zip")
        resp["Content-Disposition"] = f'attachment; filename="redvox_enhanced_bundle_{session_uid}.zip"'
        resp["Content-Length"] = str(len(payload))
        return resp

    raise Http404(f"Unknown export kind: {kind}")


@csrf_exempt
@require_POST
def api_enhancer_transcribe(request):
    """
    Transcribe enhanced audio from a standalone enhancer session and persist it strictly in
    the separate ``EnhancedAudioTranscript`` table (NEVER duplicating entries in the default
    master single-source-of-truth ``AudioTranscript`` log!).
    """
    try:
        body = json.loads(request.body.decode("utf-8")) if request.body else {}
    except Exception:  # noqa: BLE001
        body = dict(request.POST)

    session_uid = str(body.get("session_uid") or "").strip()
    s_dir = _safe_session_dir(session_uid)
    manifest_path = s_dir / "manifest.json"
    if not manifest_path.exists():
        return JsonResponse({"success": False, "error": "Enhancer session not found. Run enhancement first."}, status=404)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_root = media_root().resolve()
    enh_wav_path = (m_root / manifest["primary_enhanced_relpath"]).resolve()
    if not enh_wav_path.exists():
        return JsonResponse({"success": False, "error": "Enhanced WAV file not found on disk."}, status=404)

    # Run YAMNet sound labeling on the enhanced WAV
    import scipy.io.wavfile as wavfile
    sr_w, pcm_w = wavfile.read(str(enh_wav_path))
    samples_f = pcm_w.astype(np.float32) / 32768.0 if pcm_w.dtype == np.int16 else pcm_w.astype(np.float32)
    ym = classify_waveform_yamnet(samples_f, float(sr_w))
    sound_anns = [
        {
            "source": "yamnet_enhanced",
            "label": b["label"],
            "confidence": b["confidence"],
            "start_s": b["start_s"],
            "end_s": b["end_s"],
        }
        for b in ym.get("bands", [])
    ]

    pkt_meta = {
        "canonical_stem": f"enhanced_{session_uid}",
        "station_id": ", ".join(manifest.get("station_ids") or ["Enhanced"]),
        "device_label": f"Enhanced Audio ({len(manifest.get('plugins_applied') or [])} plugin(s))",
        "rdvxm_filename": ", ".join(manifest.get("source_filenames") or []),
        "wav_filename": enh_wav_path.name,
        "duration_s": float(manifest.get("duration_s") or 0.0),
        "sample_rate_hz": float(sr_w),
    }

    tr = transcribe_and_diarize(
        wav_path=enh_wav_path,
        packet_metadata=pkt_meta,
        sound_annotations=sound_anns,
        enable_diarization=True,
    )
    txt_header = (
        "========================================================================\n"
        "REDVOX ENHANCED AUDIO TRANSCRIPT (ISOLATED FROM MASTER DEFAULT LOG)\n"
        f"Session UID     : {session_uid}\n"
        f"Source File(s)  : {', '.join(manifest.get('source_filenames') or [])}\n"
        f"Station ID(s)   : {', '.join(manifest.get('station_ids') or [])}\n"
        f"Merged Stream   : {'Yes' if manifest.get('is_merged') else 'No'}\n"
        f"Plugins Applied : {', '.join(p.get('plugin_id', '') for p in (manifest.get('plugins_applied') or [])) or 'None'}\n"
        f"Provenance Hash : {manifest.get('provenance_sha256', '')}\n"
        "========================================================================\n\n"
    )
    txt_body = txt_header + tr.pop("formatted_txt", "")
    txt_path = s_dir / f"{session_uid}.enhanced.transcript.txt"
    txt_path.write_text(txt_body, encoding="utf-8")
    txt_rel = txt_path.resolve().relative_to(m_root).as_posix()

    uid = f"etr_{session_uid}_{uuid.uuid4().hex[:6]}"
    row = EnhancedAudioTranscript.objects.create(
        transcript_uid=uid,
        source_filenames_json=manifest.get("source_filenames") or [],
        station_ids_json=manifest.get("station_ids") or [],
        is_merged=bool(manifest.get("is_merged")),
        plugins_applied_json=manifest.get("plugins_applied") or [],
        provenance_sha256=str(manifest.get("provenance_sha256") or ""),
        enhanced_wav_relpath=manifest["primary_enhanced_relpath"],
        transcript_txt_relpath=txt_rel,
        duration_s=float(manifest.get("duration_s") or 0.0),
        sample_rate_hz=float(sr_w),
        engine=str(tr["transcription"]["engine"]),
        diarization_engine=str(tr["diarization"]["engine"]),
        full_text=str(tr["transcription"]["full_text"]),
        word_count=int(tr["transcription"]["word_count"]),
        speaker_count=int(tr["diarization"]["speaker_count"]),
        speakers_json=tr["diarization"]["speakers"],
        segments_json=tr["diarization"]["segments"],
        sound_labels_json=tr["sound_labeling"]["top_labels"],
        metrics_json=manifest.get("metrics") or {},
    )

    return JsonResponse({
        "success": True,
        "isolated_from_master_log": True,
        "transcript": row.to_dict(),
        "transcript_txt": txt_body,
    })


@csrf_exempt
@require_http_methods(["GET", "DELETE"])
def api_enhancer_transcripts(request):
    """List or delete isolated ``EnhancedAudioTranscript`` entries."""
    if request.method == "DELETE":
        tid = request.GET.get("id")
        if tid:
            EnhancedAudioTranscript.objects.filter(id=int(tid)).delete()
        return JsonResponse({"success": True})
    rows = [t.to_dict() for t in EnhancedAudioTranscript.objects.all()[:100]]
    return JsonResponse({"success": True, "count": len(rows), "transcripts": rows})
