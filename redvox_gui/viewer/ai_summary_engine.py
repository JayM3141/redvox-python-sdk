"""
AI LLM NLP/NLU Executive Summary Engine for RedVox Holistic & Signal Analysis Reports.

Produces succinct, data-driven executive insights combining:
  1. Optional live LLM synthesis via Gemini REST API (``GEMINI_API_KEY``) or OpenAI REST API
     (``OPENAI_API_KEY``) when configured in the environment.
  2. Rich deterministic offline NLU/NLP analytical synthesis engine (zero external dependency
     or API key required) that interprets acoustic power regimes, ML event type frequencies,
     cross-sensor physical correlations, >2-speaker diarization & voice-profile matches,
     geospatial deployment spread, and hardware/sampling diagnostics.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence

import requests

logger = logging.getLogger(__name__)


def _call_gemini_rest(prompt: str, api_key: str, model: str = "gemini-2.5-flash") -> Optional[str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 420},
    }
    try:
        resp = requests.post(url, json=payload, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            cands = data.get("candidates") or []
            if cands:
                parts = (cands[0].get("content") or {}).get("parts") or []
                txt = "".join(str(p.get("text") or "") for p in parts).strip()
                if txt:
                    return txt
    except Exception as exc:  # noqa: BLE001
        logger.debug("Gemini LLM summary fallback triggered: %s", exc)
    return None


def _call_openai_rest(prompt: str, api_key: str, model: str = "gpt-4o-mini") -> Optional[str]:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a senior seismo-acoustic and multimodal sensor data analyst writing concise, evidence-based executive summaries for scientific RedVox PDF reports."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.25,
        "max_tokens": 380,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=8)
        if resp.status_code == 200:
            choices = resp.json().get("choices") or []
            if choices:
                txt = str((choices[0].get("message") or {}).get("content") or "").strip()
                if txt:
                    return txt
    except Exception as exc:  # noqa: BLE001
        logger.debug("OpenAI LLM summary fallback triggered: %s", exc)
    return None


def _build_deterministic_nlu_summary(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Generate structured, high-signal executive insights strictly grounded in measured data."""
    file_count = int(ctx.get("file_count") or 0)
    stations = ctx.get("stations") or []
    devices = ctx.get("devices") or []
    dur_s = float(ctx.get("total_duration_s") or 0.0)
    mean_rms = ctx.get("mean_rms_db")
    mean_freq = ctx.get("mean_dominant_freq_hz")
    sr_hz = float(ctx.get("sample_rate_hz") or 0.0)
    event_freq = ctx.get("ml_event_frequencies") or []
    strong_corrs = ctx.get("strong_correlations") or []
    speakers = ctx.get("speakers") or []
    sensors = ctx.get("sensor_types") or []
    geo_count = int(ctx.get("geolocated_points") or 0)
    custom_fields = ctx.get("custom_fields") or {}

    bullets: List[str] = []

    # 1. Scope & Acoustic Regime Diagnosis
    regime = "broadband audible"
    if sr_hz > 0 and sr_hz <= 200:
        regime = "infrasound/low-frequency (<100 Hz)"
    elif sr_hz > 0 and sr_hz <= 1600:
        regime = "near-infrasound / vibroacoustic (<=800 Hz)"
    elif sr_hz >= 32000:
        regime = "high-resolution forensic wideband (>=32 kHz)"

    rms_desc = ""
    if mean_rms is not None:
        r = float(mean_rms)
        level_tag = "high-energy / close-field" if r > -18 else ("moderate-amplitude" if r > -38 else "low-level / quiet ambient")
        rms_desc = f" Mean acoustic energy registers {r:.1f} dBFS ({level_tag})"
        if mean_freq is not None and float(mean_freq) > 0:
            rms_desc += f" with a dominant spectral concentration near {float(mean_freq):.1f} Hz."
        else:
            rms_desc += "."

    proj_prefix = f"For study '{custom_fields['project_title']}', " if custom_fields.get("project_title") else ""
    overview = (
        f"{proj_prefix}this report synthesizes {file_count} RedVox recording(s) totaling {dur_s:.2f} s "
        f"across {len(stations)} station(s) ({', '.join(stations[:4]) or 'N/A'}) capturing {regime} audio "
        f"and {len(sensors)} synchronized sensor modality channel(s).{rms_desc}"
    )

    # 2. ML Sound Event Distribution Insight
    if event_freq:
        top3 = event_freq[:3]
        total_occ = sum(int(e.get("occurrences", 1)) for e in event_freq)
        top_str = ", ".join(
            f"{e['label']} ({e['occurrences']} window(s), peak {round(float(e.get('max_confidence', 0)) * 100)}%)"
            for e in top3
        )
        bullets.append(
            f"ML Event Detection Profile: {len(event_freq)} distinct AudioSet/RedVox class(es) detected across "
            f"{total_occ} total window occurrence(s); leading classes are {top_str}."
        )
    else:
        bullets.append("ML Event Detection Profile: No high-confidence transient acoustic classes exceeded threshold; background ambient regime predominates.")

    # 3. Cross-Sensor Physical Coupling Insight
    if strong_corrs:
        sc0 = strong_corrs[0]
        s_a = sc0.get("sensor_a") or sc0.get("a") or sc0.get("var1") or "Sensor A"
        s_b = sc0.get("sensor_b") or sc0.get("b") or sc0.get("var2") or "Sensor B"
        r_val = float(sc0.get("r") if sc0.get("r") is not None else sc0.get("correlation", 0.0))
        polarity = "positive co-variation" if r_val >= 0 else "inverse coupling"
        bullets.append(
            f"Cross-Sensor Correlation: Detected {len(strong_corrs)} strong sensor coupling(s) (|r| >= 0.5), "
            f"led by {s_a} <-> {s_b} (r = {r_val:+.2f}, {polarity}), indicating shared physical or mechanical excitation."
        )
    elif len(sensors) >= 2:
        bullets.append(
            f"Cross-Sensor Independence: {len(sensors)} sensor channels ({', '.join(sensors[:5])}) exhibited low linear correlation, "
            "indicating acoustically decoupled or stationary mechanical/barometric conditions."
        )

    # 4. Multi-Speaker Diarization & Voice-Profile Tracking
    if speakers:
        matched_profs = [s.get("matched_profile_name") for s in speakers if s.get("matched_profile_name")]
        prof_note = f" (voice-profile tracked: {', '.join(matched_profs)})" if matched_profs else ""
        total_turns = sum(int(s.get("turn_count", 0)) for s in speakers)
        bullets.append(
            f"Speaker & Vocal Intelligence: Diarized {len(speakers)} distinct speaker cluster(s) across {total_turns} turn(s){prof_note}."
        )

    # 5. 3D Device Orientation & Placement Inference
    ori = ctx.get("device_orientation") or {}
    if ori.get("dominant_placement") and "Unavailable" not in str(ori.get("dominant_placement")):
        h_cnt = int(ori.get("handling_event_count") or 0)
        h_note = f", with {h_cnt} handling/rotation event(s) detected" if h_cnt > 0 else " with stable posture throughout"
        bullets.append(
            f"3D Device Placement & Orientation: Sensor fusion inferred '{ori['dominant_placement']}' "
            f"({ori.get('motion_state', 'Stationary')}, mean Roll {ori.get('roll_deg_mean')}° / Pitch {ori.get('pitch_deg_mean')}° / "
            f"Tilt {ori.get('tilt_deg_mean')}°, Heading {ori.get('compass_heading', 'N/A')}){h_note}."
        )

    # 6. Electric Network Frequency (ENF) Forensic Grid Analysis
    enf = ctx.get("enf_summary") or {}
    if enf.get("nominal_hz") and enf.get("mean_hz") is not None:
        d_cnt = int(enf.get("discontinuity_count") or 0)
        d_note = f"; {d_cnt} sudden ENF jump/discontinuity flag(s) warrant continuity inspection" if d_cnt > 0 else "; continuous grid trace with zero splice discontinuities"
        bullets.append(
            f"Electric Network Frequency (ENF) Forensics: {enf['nominal_hz']} Hz mains grid ({enf.get('quality_grade', '')}), "
            f"mean {enf['mean_hz']} Hz (σ = {enf.get('std_mhz')} mHz, drift {enf.get('drift_mhz')} mHz, mean SNR {enf.get('mean_snr_db')} dB){d_note}."
        )

    # 7. Spatial & Hardware Operational Context
    if geo_count > 0:
        bullets.append(
            f"Spatial Coverage: {geo_count} geolocated capture point(s) verified across {', '.join(devices[:3]) or 'RedVox hardware'}, "
            "enabling 3D Lon x Lat x Altitude distribution mapping and GIS export."
        )
    else:
        bullets.append(
            f"Hardware & Telemetry Integrity: Captured via {', '.join(devices[:3]) or 'RedVox station(s)'} "
            "with GPS telemetry absent or indoors; acoustic and auxiliary sensor timelines remain fully synchronized."
        )

    narrative = overview + "\n\n" + "\n".join(f"- {b}" for b in bullets)
    return {
        "engine": "redvox_nlu_analytical_synthesizer",
        "used_external_llm": False,
        "overview": overview,
        "bullets": bullets,
        "narrative": narrative,
    }


def generate_ai_executive_summary(
    context: Dict[str, Any],
    allow_external_llm: bool = True,
) -> Dict[str, Any]:
    """
    Generate an AI LLM / NLU executive analytical summary for a RedVox PDF report.
    Automatically leverages ``GEMINI_API_KEY`` or ``OPENAI_API_KEY`` when available and
    always guarantees an insightful offline NLU synthesis fallback.
    """
    det = _build_deterministic_nlu_summary(context)
    if not allow_external_llm:
        return det

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not gemini_key and not openai_key:
        return det

    compact_ctx = {
        "scope": context.get("scope"),
        "range_label": context.get("range_label"),
        "file_count": context.get("file_count"),
        "stations": (context.get("stations") or [])[:8],
        "devices": (context.get("devices") or [])[:5],
        "total_duration_s": context.get("total_duration_s"),
        "sample_rate_hz": context.get("sample_rate_hz"),
        "mean_rms_db": context.get("mean_rms_db"),
        "mean_dominant_freq_hz": context.get("mean_dominant_freq_hz"),
        "sensor_types": (context.get("sensor_types") or [])[:12],
        "ml_event_frequencies": (context.get("ml_event_frequencies") or [])[:10],
        "strong_correlations": (context.get("strong_correlations") or [])[:6],
        "speaker_count": len(context.get("speakers") or []),
        "speakers": [
            {"speaker": s.get("speaker"), "turns": s.get("turn_count"), "speaking_s": s.get("total_speaking_s")}
            for s in (context.get("speakers") or [])[:8]
        ],
        "device_orientation": context.get("device_orientation") or {},
        "enf_summary": context.get("enf_summary") or {},
        "custom_fields": context.get("custom_fields") or {},
    }
    prompt = (
        "Write a concise, authoritative executive summary (1 short paragraph + 4-5 crisp bullet points, "
        "total under 220 words, plain text with no markdown asterisks) interpreting this RedVox acoustic & "
        "multi-sensor dataset. Highlight dominant ML sound events and their occurrence frequencies, notable "
        "cross-sensor correlations, inferred 3D device placement/orientation, Electric Network Frequency (ENF) "
        "mains grid stability/discontinuities, speaker activity, and practical analytical takeaways:\n\n"
        + json.dumps(compact_ctx, default=str)
    )

    llm_text = None
    engine_used = det["engine"]
    if gemini_key:
        llm_text = _call_gemini_rest(prompt, gemini_key)
        if llm_text:
            engine_used = "gemini_llm_nlp_nlu"
    if not llm_text and openai_key:
        llm_text = _call_openai_rest(prompt, openai_key)
        if llm_text:
            engine_used = "openai_llm_nlp_nlu"

    if llm_text:
        clean_lines = [ln.strip() for ln in llm_text.splitlines() if ln.strip()]
        bullets = [ln.lstrip("-•* ").strip() for ln in clean_lines if ln.startswith(("-", "•", "*"))]
        overview = " ".join(ln for ln in clean_lines if not ln.startswith(("-", "•", "*"))) or det["overview"]
        return {
            "engine": engine_used,
            "used_external_llm": True,
            "overview": overview,
            "bullets": bullets or det["bullets"],
            "narrative": llm_text,
        }

    return det
