"""
Unified Persistent User Profile, Single-Login Session Hydration, Customizable Date/Time
Formatting, Dynamic Data-Driven Year Discovery, and Saved Custom Report Metadata Engine.

Provides:
  - Database-persisted ``UserAppProfile`` so email/password/token, multiple RedVox Station IDs,
    custom timestamp formats (e.g. ``DD-MM-YYYY-HHmmss``), Signal Analysis chart preferences,
    and custom report text fields survive across browser sessions and server restarts.
  - Automatic single-login propagation across EVERY page (``/cloud/``, ``/nextgen/``,
    ``/selective-studio/``, ``/passive-ingest/``, ``/analysis/``, ``/audio-enhancer/``, etc.)
    via ``UnifiedRedVoxProfileMiddleware`` and ``profile_context``.
  - Rich Unix timestamp & RedVox filename (e.g. ``1921929064_1791672447852734``) formatter
    and flexible user-friendly date/range parser supporting customizable formats.
  - Data-driven future-proof year discovery reflecting actual years present for the user's
    login and station IDs (dynamically supporting 2026, 2028, 2029, 2030, 2040+ without
    arbitrary hardcoded ceilings).
"""

from __future__ import annotations

import base64
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from django.core import signing
from django.utils import timezone as dj_tz

from .settings_catalog import (
    ALL_PDF_SECTIONS,
    APPEARANCE_PRESETS,
    DEFAULT_APPEARANCE,
    DEFAULT_PDF_TEMPLATE_CONFIG,
    DEFAULT_REDVOX_PREFS,
    DEFAULT_SECURITY_PREFS,
    PDF_PRESET_LAYOUTS,
    SUPPORTED_LANGUAGES,
    SUPPORTED_TIMEZONES,
    get_language_direction,
    get_ui_translations,
    merge_appearance_config,
    merge_pdf_template_config,
)

logger = logging.getLogger(__name__)

DEFAULT_DATE_FORMAT = "DD-MM-YYYY-HHmmss"

DATE_FORMAT_PRESETS: List[Dict[str, str]] = [
    {"id": "DD-MM-YYYY-HHmmss", "label": "DD-MM-YYYY-HHmmss (e.g. 11-10-2026-012727)"},
    {"id": "DD-MM-YYYY HH:mm:ss", "label": "DD-MM-YYYY HH:mm:ss (e.g. 11-10-2026 01:27:27)"},
    {"id": "YYYY-MM-DD HH:mm:ss", "label": "YYYY-MM-DD HH:mm:ss (e.g. 2026-10-11 01:27:27)"},
    {"id": "YYYY-MM-DD_HHmmss", "label": "YYYY-MM-DD_HHmmss (e.g. 2026-10-11_012727)"},
    {"id": "MM/DD/YYYY HH:mm:ss", "label": "MM/DD/YYYY HH:mm:ss (e.g. 10/11/2026 01:27:27)"},
    {"id": "DD/MM/YYYY HH:mm:ss", "label": "DD/MM/YYYY HH:mm:ss (e.g. 11/10/2026 01:27:27)"},
    {"id": "YYYY-MM-DDTHH:mm:ssZ", "label": "ISO-8601 UTC (e.g. 2026-10-11T01:27:27Z)"},
    {"id": "DD-MM-YYYY-HHmmss.SSS", "label": "DD-MM-YYYY-HHmmss.SSS (with milliseconds)"},
]

DEFAULT_CHART_PREFERENCES: Dict[str, Any] = {
    "colorscale": "Viridis",
    "layout": "side_by_side",
    "sync_ranges": True,
    "chart_order": [
        "waveform",
        "device_orientation_3d",
        "enf_fluctuations",
        "fft",
        "spectrogram_2d",
        "spectrogram_3d",
        "heatmap",
        "spatial_3d",
        "sensors",
    ],
    "hidden_charts": [],
}

DEFAULT_CUSTOM_REPORT_FIELDS: Dict[str, Any] = {
    "project_title": "",
    "analyst_name": "",
    "organization": "",
    "site_location": "",
    "case_reference": "",
    "equipment_notes": "",
    "custom_notes": "",
    "extra_fields": [],  # List of {"label": "...", "value": "..."}
}


# ---------------------------------------------------------------------------------------------
# Secret Encoding (keeps persisted Cloud password obfuscated & signed at rest)
# ---------------------------------------------------------------------------------------------


def encode_secret(raw: str) -> str:
    val = (raw or "").strip()
    if not val:
        return ""
    b64 = base64.urlsafe_b64encode(val.encode("utf-8")).decode("ascii")
    try:
        return signing.Signer(salt="redvox-profile-secret").sign(b64)
    except Exception:  # noqa: BLE001
        return f"b64:{b64}"


def decode_secret(stored: str) -> str:
    val = (stored or "").strip()
    if not val:
        return ""
    try:
        if val.startswith("b64:"):
            raw_b64 = val[4:]
        else:
            raw_b64 = signing.Signer(salt="redvox-profile-secret").unsign(val)
        return base64.urlsafe_b64decode(raw_b64.encode("ascii")).decode("utf-8")
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------------------------
# Station ID & Custom Date/Time Formatting / Parsing
# ---------------------------------------------------------------------------------------------


def parse_station_ids(raw: Any) -> List[str]:
    """Parse space-, comma-, semicolon-, or newline-separated Station IDs preserving unique order."""
    if raw is None:
        return []
    tokens: List[str] = []
    if isinstance(raw, (list, tuple, set)):
        for item in raw:
            tokens.extend(re.split(r"[\s,;]+", str(item or "").strip()))
    else:
        tokens = re.split(r"[\s,;]+", str(raw or "").strip())
    seen = set()
    out: List[str] = []
    for tok in tokens:
        t = tok.strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def extract_epoch_seconds(value: Any) -> Optional[float]:
    """
    Extract UTC epoch seconds from:
      - int / float epoch in seconds, milliseconds (>1e11), or microseconds (>1e14)
      - ``datetime`` objects
      - ISO-8601 strings
      - RedVox packet filenames/stems such as ``1921929064_1791672447852734`` or
        ``1921929064_1791672447852734.rdvxm`` or ``redvox_1637681016_20260715_120000_1784116800000000``
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()

    if isinstance(value, (int, float)):
        num = float(value)
        if num != num or num <= 0:
            return None
        if num > 1e14:
            return num / 1e6
        if num > 1e11:
            return num / 1e3
        return num

    s = str(value).strip()
    if not s:
        return None

    # Direct numeric epoch string
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return extract_epoch_seconds(float(s))

    # RedVox filename/stem pattern: <station>_<epoch_us_or_ms>[.ext]
    m_rv = re.search(r"(?:^|_)(\d{13,19})(?:\.[A-Za-z0-9]+|$)", s)
    if m_rv:
        return extract_epoch_seconds(int(m_rv.group(1)))

    # 10-digit epoch embedded after underscore
    m_rv10 = re.search(r"(?:^|_)(\d{10})(?:\.[A-Za-z0-9]+|$)", s)
    if m_rv10:
        return extract_epoch_seconds(int(m_rv10.group(1)))

    # Standard ISO string
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    except Exception:  # noqa: BLE001
        pass

    return parse_user_datetime(s)


def _pattern_to_strftime(pattern: str) -> str:
    """Convert user-friendly token format (e.g. ``DD-MM-YYYY-HHmmss``) to strftime format."""
    pat = (pattern or DEFAULT_DATE_FORMAT).strip() or DEFAULT_DATE_FORMAT
    # If already using % directives, return as-is
    if "%" in pat:
        return pat
    # Order longest tokens first so YYYY replaces before YY, SSS before SS
    replacements = [
        ("YYYY", "%Y"),
        ("YY", "%y"),
        ("MM", "%m"),
        ("DD", "%d"),
        ("HH", "%H"),
        ("mm", "%M"),
        ("ss", "%S"),
    ]
    out = pat
    for tok, directive in replacements:
        out = out.replace(tok, directive)
    return out


def format_timestamp_with_pattern(
    value: Any,
    date_format: Optional[str] = None,
    include_station_prefix: bool = False,
) -> str:
    """
    Format a Unix timestamp, datetime, ISO string, or RedVox filename such as
    ``1921929064_1791672447852734`` using the user's preferred format (default
    ``DD-MM-YYYY-HHmmss``).
    """
    fmt = (date_format or "").strip()
    if not fmt:
        fmt = get_active_date_format()

    epoch_s = extract_epoch_seconds(value)
    if epoch_s is None:
        return str(value) if value not in (None, "") else "—"

    try:
        dt = datetime.fromtimestamp(epoch_s, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return str(value)

    ms = int(round((epoch_s - int(epoch_s)) * 1000.0)) % 1000
    py_fmt = _pattern_to_strftime(fmt.replace("SSS", "__MS__"))
    formatted = dt.strftime(py_fmt).replace("__MS__", f"{ms:03d}")

    if include_station_prefix and isinstance(value, str):
        m_st = re.match(r"^([A-Za-z0-9\-]+)_\d{10,19}", value.strip())
        if m_st:
            return f"{m_st.group(1)} ({formatted})"
    return formatted


def parse_user_datetime(text: Any, date_format: Optional[str] = None) -> Optional[float]:
    """
    Parse user-friendly date/time input in the user's configured format (e.g.
    ``DD-MM-YYYY-HHmmss``, ``DD-MM-YYYY HH:mm:ss``, ``DD/MM/YYYY HH:mm``),
    ISO-8601, ``YYYY-MM-DD``, or numeric Unix epoch (s / ms / us) into UTC epoch seconds.
    """
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return extract_epoch_seconds(text)
    s = str(text).strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return extract_epoch_seconds(float(s))

    # Try ISO first
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    except Exception:  # noqa: BLE001
        pass

    candidate_formats: List[str] = []
    if date_format:
        candidate_formats.append(_pattern_to_strftime(date_format.replace(".SSS", "")))
    candidate_formats.extend([
        "%d-%m-%Y-%H%M%S",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%Y-%m-%d_%H%M%S",
        "%Y-%m-%d-%H%M%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%m/%d/%Y",
    ])
    seen = set()
    for cf in candidate_formats:
        if cf in seen:
            continue
        seen.add(cf)
        try:
            dt = datetime.strptime(s, cf).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------------------------
# Database Profile Persistence & Unified Single-Login Helpers
# ---------------------------------------------------------------------------------------------


def get_or_create_profile(profile_key: str = "default"):
    """Fetch or create the persistent ``UserAppProfile`` row (safe before migrations)."""
    from .models import UserAppProfile

    try:
        profile, _ = UserAppProfile.objects.get_or_create(
            profile_key=profile_key,
            defaults={
                "cloud_host": "redvox.io",
                "cloud_port": 8080,
                "cloud_protocol": "https",
                "date_format": DEFAULT_DATE_FORMAT,
                "chart_preferences_json": dict(DEFAULT_CHART_PREFERENCES),
                "custom_report_fields_json": dict(DEFAULT_CUSTOM_REPORT_FIELDS),
                "auto_transcribe_on_startup": True,
            },
        )
        return profile
    except Exception as exc:  # noqa: BLE001
        logger.debug("UserAppProfile unavailable (migrations pending?): %s", exc)
        return None


def get_active_date_format() -> str:
    prof = get_or_create_profile()
    if prof is not None and prof.date_format:
        return prof.date_format
    return DEFAULT_DATE_FORMAT


def get_saved_custom_report_fields() -> Dict[str, Any]:
    prof = get_or_create_profile()
    base = dict(DEFAULT_CUSTOM_REPORT_FIELDS)
    if prof is not None and isinstance(prof.custom_report_fields_json, dict):
        base.update(prof.custom_report_fields_json)
    if not isinstance(base.get("extra_fields"), list):
        base["extra_fields"] = []
    return base


def get_saved_chart_preferences() -> Dict[str, Any]:
    prof = get_or_create_profile()
    base = dict(DEFAULT_CHART_PREFERENCES)
    if prof is not None and isinstance(prof.chart_preferences_json, dict):
        base.update(prof.chart_preferences_json)
    return base


def get_saved_appearance() -> Dict[str, Any]:
    prof = get_or_create_profile()
    return merge_appearance_config(getattr(prof, "appearance_json", None) if prof is not None else None)


def get_saved_pdf_template_config(preset_override: Optional[str] = None) -> Dict[str, Any]:
    prof = get_or_create_profile()
    return merge_pdf_template_config(
        getattr(prof, "pdf_template_config_json", None) if prof is not None else None,
        preset_override=preset_override,
    )


def serialize_profile(profile, include_token_preview: bool = True) -> Dict[str, Any]:
    """Return a JSON-safe representation of ``UserAppProfile`` (never leaks raw password or TOTP secret!)."""
    if profile is None:
        return {
            "is_connected": False,
            "cloud_username": "",
            "has_saved_password": False,
            "has_auth_token": False,
            "token_preview": "",
            "cloud_host": "redvox.io",
            "cloud_port": 8080,
            "cloud_protocol": "https",
            "station_ids": [],
            "station_ids_str": "",
            "station_labels": {},
            "discovered_years": [],
            "discovered_sessions": [],
            "date_format": DEFAULT_DATE_FORMAT,
            "date_format_presets": DATE_FORMAT_PRESETS,
            "chart_preferences": dict(DEFAULT_CHART_PREFERENCES),
            "custom_report_fields": dict(DEFAULT_CUSTOM_REPORT_FIELDS),
            "display_name": "",
            "account_email": "",
            "organization_name": "",
            "role_title": "",
            "bio": "",
            "avatar_color": "#e84855",
            "appearance": dict(DEFAULT_APPEARANCE),
            "language_code": "en-GB",
            "language_dir": "ltr",
            "timezone_name": "UTC",
            "unit_system": "metric",
            "coord_format": "decimal",
            "redvox_prefs": dict(DEFAULT_REDVOX_PREFS),
            "pdf_template": dict(DEFAULT_PDF_TEMPLATE_CONFIG),
            "two_factor_enabled": False,
            "two_factor_verified_at": None,
            "two_factor_recovery_remaining": 0,
            "security_prefs": dict(DEFAULT_SECURITY_PREFS),
            "auto_transcribe_on_startup": True,
            "last_cloud_sync_at": None,
            "has_huggingface_token": False,
            "huggingface_username": "",
            "huggingface_endpoint_url": "https://router.huggingface.co/hf-inference/models",
            "ml_routing_policy": "auto_rl",
        }

    station_ids = parse_station_ids(profile.station_ids_json)
    chart_prefs = dict(DEFAULT_CHART_PREFERENCES)
    if isinstance(profile.chart_preferences_json, dict):
        chart_prefs.update(profile.chart_preferences_json)
    report_fields = dict(DEFAULT_CUSTOM_REPORT_FIELDS)
    if isinstance(profile.custom_report_fields_json, dict):
        report_fields.update(profile.custom_report_fields_json)
    appearance = merge_appearance_config(getattr(profile, "appearance_json", None))
    pdf_tpl = merge_pdf_template_config(getattr(profile, "pdf_template_config_json", None))
    rv_prefs = dict(DEFAULT_REDVOX_PREFS)
    if isinstance(getattr(profile, "redvox_prefs_json", None), dict):
        rv_prefs.update(profile.redvox_prefs_json)
    sec_prefs = dict(DEFAULT_SECURITY_PREFS)
    if isinstance(getattr(profile, "security_prefs_json", None), dict):
        sec_prefs.update(profile.security_prefs_json)
    lang_code = getattr(profile, "language_code", "en-GB") or "en-GB"
    token = (profile.cloud_auth_token or "").strip()
    rec_codes = getattr(profile, "two_factor_recovery_codes_json", None)
    rec_remaining = len(rec_codes) if isinstance(rec_codes, list) else 0
    tf_verified = getattr(profile, "two_factor_verified_at", None)

    return {
        "is_connected": bool(profile.is_connected and (token or profile.cloud_username)),
        "cloud_username": profile.cloud_username or "",
        "has_saved_password": bool(profile.cloud_password_stored),
        "has_auth_token": bool(token),
        "token_preview": (f"{token[:36]}…" if len(token) > 36 else token) if include_token_preview else "",
        "cloud_host": profile.cloud_host or "redvox.io",
        "cloud_port": int(profile.cloud_port or 8080),
        "cloud_protocol": profile.cloud_protocol or "https",
        "station_ids": station_ids,
        "station_ids_str": ", ".join(station_ids),
        "station_labels": profile.station_labels_json if isinstance(profile.station_labels_json, dict) else {},
        "discovered_years": sorted({int(y) for y in (profile.discovered_years_json or []) if str(y).isdigit()}),
        "discovered_sessions": profile.discovered_sessions_json if isinstance(profile.discovered_sessions_json, list) else [],
        "date_format": profile.date_format or DEFAULT_DATE_FORMAT,
        "date_format_presets": DATE_FORMAT_PRESETS,
        "chart_preferences": chart_prefs,
        "custom_report_fields": report_fields,
        "display_name": getattr(profile, "display_name", "") or "",
        "account_email": getattr(profile, "account_email", "") or profile.cloud_username or "",
        "organization_name": getattr(profile, "organization_name", "") or report_fields.get("organization", ""),
        "role_title": getattr(profile, "role_title", "") or "",
        "bio": getattr(profile, "bio", "") or "",
        "avatar_color": getattr(profile, "avatar_color", "#e84855") or "#e84855",
        "appearance": appearance,
        "language_code": lang_code,
        "language_dir": get_language_direction(lang_code),
        "timezone_name": getattr(profile, "timezone_name", "UTC") or "UTC",
        "unit_system": getattr(profile, "unit_system", "metric") or "metric",
        "coord_format": getattr(profile, "coord_format", "decimal") or "decimal",
        "redvox_prefs": rv_prefs,
        "pdf_template": pdf_tpl,
        "two_factor_enabled": bool(getattr(profile, "two_factor_enabled", False)),
        "two_factor_verified_at": tf_verified.isoformat() if tf_verified else None,
        "two_factor_recovery_remaining": rec_remaining,
        "security_prefs": sec_prefs,
        "auto_transcribe_on_startup": bool(profile.auto_transcribe_on_startup),
        "last_cloud_sync_at": profile.last_cloud_sync_at.isoformat() if profile.last_cloud_sync_at else None,
        "has_huggingface_token": bool(getattr(profile, "huggingface_token_stored", "")),
        "huggingface_username": getattr(profile, "huggingface_username", "") or "",
        "huggingface_endpoint_url": getattr(profile, "huggingface_endpoint_url", "") or "https://router.huggingface.co/hf-inference/models",
        "ml_routing_policy": getattr(profile, "ml_routing_policy", "auto_rl") or "auto_rl",
    }


def sync_profile_to_session(request, profile=None) -> None:
    """Hydrate Django ``request.session`` from ``UserAppProfile`` so login works across ALL pages."""
    if request is None or not hasattr(request, "session"):
        return
    prof = profile if profile is not None else get_or_create_profile()
    if prof is None:
        return

    # Always propagate display preferences
    request.session["rv_date_format"] = prof.date_format or DEFAULT_DATE_FORMAT
    station_ids = parse_station_ids(prof.station_ids_json)
    if station_ids:
        request.session["rv_station_ids"] = station_ids

    # If user explicitly logged out, keep session disconnected; otherwise hydrate saved auth
    if prof.is_connected:
        if prof.cloud_auth_token and not request.session.get("rv_auth_token"):
            request.session["rv_auth_token"] = prof.cloud_auth_token
        if prof.cloud_username and not request.session.get("rv_username"):
            request.session["rv_username"] = prof.cloud_username
        if prof.cloud_host and not request.session.get("rv_host"):
            request.session["rv_host"] = prof.cloud_host
        if prof.cloud_port and not request.session.get("rv_port"):
            request.session["rv_port"] = int(prof.cloud_port)
        if prof.cloud_protocol and not request.session.get("rv_protocol"):
            request.session["rv_protocol"] = prof.cloud_protocol


def sync_profile_stations_to_passive_monitor(profile=None) -> int:
    """
    Ensure every Station ID configured in ``UserAppProfile`` is registered in
    ``MonitoredStation`` with the user's saved credentials so passive auto-transcription
    persists across sessions and picks up new/unprocessed `.rdvxm` files automatically.
    """
    from .models import MonitoredStation

    prof = profile if profile is not None else get_or_create_profile()
    if prof is None:
        return 0

    station_ids = parse_station_ids(prof.station_ids_json)
    if not station_ids:
        return 0

    labels = prof.station_labels_json if isinstance(prof.station_labels_json, dict) else {}
    synced = 0
    for sid in station_ids:
        try:
            st, created = MonitoredStation.objects.get_or_create(
                station_id=sid,
                defaults={
                    "label": labels.get(sid) or f"Profile Station {sid}",
                    "is_active": True,
                    "cloud_host": prof.cloud_host or "redvox.io",
                    "cloud_port": int(prof.cloud_port or 8080),
                    "cloud_protocol": prof.cloud_protocol or "https",
                    "cloud_username": prof.cloud_username or "",
                    "cloud_auth_token": prof.cloud_auth_token or "",
                    "auto_convert_wav": True,
                    "auto_transcribe": bool(prof.auto_transcribe_on_startup),
                    "auto_diarize": True,
                    "auto_sound_label": True,
                },
            )
            if not created:
                changed = False
                if prof.cloud_auth_token and st.cloud_auth_token != prof.cloud_auth_token:
                    st.cloud_auth_token = prof.cloud_auth_token
                    changed = True
                if prof.cloud_username and st.cloud_username != prof.cloud_username:
                    st.cloud_username = prof.cloud_username
                    changed = True
                if prof.cloud_host and st.cloud_host != prof.cloud_host:
                    st.cloud_host = prof.cloud_host
                    changed = True
                if labels.get(sid) and st.label != labels[sid]:
                    st.label = labels[sid]
                    changed = True
                if changed:
                    st.save()
            synced += 1
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not sync station %s to MonitoredStation: %s", sid, exc)
    return synced


def save_cloud_auth_to_profile(
    request=None,
    *,
    username: Optional[str] = None,
    password: Optional[str] = None,
    auth_token: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    protocol: Optional[str] = None,
    station_ids: Optional[Sequence[str]] = None,
    discovered_years: Optional[Sequence[int]] = None,
    discovered_sessions: Optional[List[Dict[str, Any]]] = None,
    is_connected: bool = True,
):
    """Persist RedVox Cloud login + multi-station IDs to DB profile, session, and passive monitor."""
    prof = get_or_create_profile()
    if prof is not None:
        if username is not None and str(username).strip():
            prof.cloud_username = str(username).strip()
        if password is not None and str(password).strip():
            prof.cloud_password_stored = encode_secret(str(password).strip())
        if auth_token is not None and str(auth_token).strip():
            prof.cloud_auth_token = str(auth_token).strip()
        if host is not None and str(host).strip():
            prof.cloud_host = str(host).strip()
        if port is not None:
            prof.cloud_port = int(port)
        if protocol is not None and str(protocol).strip():
            prof.cloud_protocol = str(protocol).strip()
        if station_ids is not None:
            merged = parse_station_ids(list(prof.station_ids_json or []) + list(station_ids))
            prof.station_ids_json = merged
        if discovered_years is not None:
            merged_yrs = sorted(
                {int(y) for y in (prof.discovered_years_json or []) if str(y).isdigit()}
                | {int(y) for y in discovered_years if str(y).isdigit()}
            )
            prof.discovered_years_json = merged_yrs
        if discovered_sessions is not None:
            prof.discovered_sessions_json = discovered_sessions[:250]
            prof.last_cloud_sync_at = dj_tz.now()
        prof.is_connected = bool(is_connected)
        prof.save()
        sync_profile_stations_to_passive_monitor(prof)

    if request is not None and hasattr(request, "session"):
        if prof is not None and prof.is_connected:
            if prof.cloud_auth_token:
                request.session["rv_auth_token"] = prof.cloud_auth_token
            if prof.cloud_username:
                request.session["rv_username"] = prof.cloud_username
            request.session["rv_host"] = prof.cloud_host
            request.session["rv_port"] = int(prof.cloud_port)
            request.session["rv_protocol"] = prof.cloud_protocol
            request.session["rv_station_ids"] = parse_station_ids(prof.station_ids_json)
            request.session["rv_date_format"] = prof.date_format or DEFAULT_DATE_FORMAT
        else:
            for k in ("rv_auth_token", "rv_username"):
                request.session.pop(k, None)
    return prof


def disconnect_profile(request=None, clear_saved_credentials: bool = False):
    """Disconnect unified RedVox Cloud session across all pages (optionally keeping email/stations)."""
    prof = get_or_create_profile()
    if prof is not None:
        prof.is_connected = False
        prof.cloud_auth_token = ""
        if clear_saved_credentials:
            prof.cloud_username = ""
            prof.cloud_password_stored = ""
        prof.save()
    if request is not None and hasattr(request, "session"):
        for k in ("rv_auth_token", "rv_username"):
            request.session.pop(k, None)
    return prof


# ---------------------------------------------------------------------------------------------
# Dynamic Data-Driven Year Discovery (Future-Proof 2026, 2028, 2029, 2030, 2040+)
# ---------------------------------------------------------------------------------------------


def compute_data_driven_years(
    station_ids: Optional[Sequence[str]] = None,
    extra_years: Iterable[int] = (),
) -> Dict[str, Any]:
    """
    Compute years in which data is ACTUALLY available for the user's login and Station IDs
    (combining local audio catalog, persistent ``ProcessedPacket`` DB, and discovered RedVox
    Cloud sessions), while dynamically supporting ANY future year (2026, 2028, 2029, 2030,
    2040, ...) as data or time advances — never locking to an arbitrary static year range.
    """
    from .audio_engine import audio_catalog
    from .models import ProcessedPacket

    prof = get_or_create_profile()
    filter_stations = set(parse_station_ids(station_ids))
    if not filter_stations and prof is not None:
        filter_stations = set(parse_station_ids(prof.station_ids_json))

    years_by_source: Dict[str, List[int]] = {
        "local_catalog": [],
        "passive_db": [],
        "cloud_sessions": [],
    }
    all_local_years = set()
    station_matched_years = set()

    try:
        audio_catalog.ensure_scanned()
        for m in audio_catalog.all_items():
            y = int(m.year)
            all_local_years.add(y)
            if not filter_stations or m.station_id in filter_stations:
                station_matched_years.add(y)
        years_by_source["local_catalog"] = sorted(station_matched_years or all_local_years)
    except Exception:  # noqa: BLE001
        pass

    try:
        qs = ProcessedPacket.objects.all()
        if filter_stations:
            qs_f = qs.filter(station_id__in=list(filter_stations))
            db_yrs = sorted({int(y) for y in qs_f.values_list("year", flat=True).distinct() if y})
            if not db_yrs:
                db_yrs = sorted({int(y) for y in qs.values_list("year", flat=True).distinct() if y})
        else:
            db_yrs = sorted({int(y) for y in qs.values_list("year", flat=True).distinct() if y})
        years_by_source["passive_db"] = db_yrs
    except Exception:  # noqa: BLE001
        pass

    cloud_yrs: List[int] = []
    if prof is not None:
        cloud_yrs = sorted({int(y) for y in (prof.discovered_years_json or []) if str(y).isdigit()})
        if filter_stations and isinstance(prof.discovered_sessions_json, list):
            sess_yrs = set()
            for s in prof.discovered_sessions_json:
                if str(s.get("id", "")) in filter_stations:
                    for key in ("start_dt", "end_dt"):
                        v = str(s.get(key) or "")
                        if len(v) >= 4 and v[:4].isdigit():
                            sess_yrs.add(int(v[:4]))
            if sess_yrs:
                cloud_yrs = sorted(sess_yrs)
    years_by_source["cloud_sessions"] = cloud_yrs

    available_set = set(years_by_source["local_catalog"]) | set(years_by_source["passive_db"]) | set(cloud_yrs)
    for y in extra_years:
        try:
            available_set.add(int(y))
        except (TypeError, ValueError):
            pass

    now_year = datetime.now(timezone.utc).year
    data_years = sorted(available_set)
    # Dynamic selectable list: ONLY years that have actual data (when data exists),
    # plus automatically includes current/future years when data or current clock advances.
    # Never clips future years (e.g., 2028, 2029, 2030, 2040 all stay intact!).
    if data_years:
        selectable = list(data_years)
        if now_year not in selectable:
            selectable.append(now_year)
        selectable = sorted(set(selectable))
    else:
        selectable = [now_year]

    return {
        "data_years": data_years,
        "selectable_years": selectable,
        "current_utc_year": now_year,
        "max_year": max(selectable) if selectable else now_year,
        "min_year": min(selectable) if selectable else now_year,
        "filtered_station_ids": sorted(filter_stations),
        "sources": years_by_source,
        "allows_future_custom_year": True,
    }


# ---------------------------------------------------------------------------------------------
# Django Middleware & Template Context Processor
# ---------------------------------------------------------------------------------------------


class UnifiedRedVoxProfileMiddleware:
    """Automatically hydrate persistent unified RedVox Cloud login & settings on every request."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        try:
            sync_profile_to_session(request)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Profile hydration skipped: %s", exc)
        return self.get_response(request)


def profile_context(request) -> Dict[str, Any]:
    """Inject persistent profile, auth state, appearance theme, i18n, PDF presets & station IDs into all templates."""
    prof = get_or_create_profile()
    data = serialize_profile(prof)
    lang_code = data.get("language_code", "en-GB")
    return {
        "rv_profile": data,
        "rv_profile_json": json.dumps(data),
        "rv_connected": data["is_connected"],
        "rv_username": data["cloud_username"],
        "rv_host": data["cloud_host"],
        "rv_date_format": data["date_format"],
        "rv_date_presets": DATE_FORMAT_PRESETS,
        "rv_station_ids": data["station_ids"],
        "rv_station_ids_str": data["station_ids_str"],
        "rv_appearance": data["appearance"],
        "rv_lang_code": lang_code,
        "rv_lang_dir": data["language_dir"],
        "rv_i18n": get_ui_translations(lang_code),
        "rv_pdf_presets": list(PDF_PRESET_LAYOUTS.values()),
        "rv_pdf_template": data["pdf_template"],
        "rv_2fa_enabled": data["two_factor_enabled"],
    }
