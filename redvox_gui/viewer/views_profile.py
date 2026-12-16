"""
REST API Views for Unified User Profile Settings, Global Single-Login / Logout,
Dynamic Data-Driven Year Discovery, Custom Date Format Preview, and Cloud Auto-Discovery.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .cloud_audio_sync import build_redvox_config, query_cloud_sessions, resolve_cloud_credentials
from .profile_settings import (
    DATE_FORMAT_PRESETS,
    DEFAULT_CHART_PREFERENCES,
    DEFAULT_CUSTOM_REPORT_FIELDS,
    DEFAULT_DATE_FORMAT,
    compute_data_driven_years,
    decode_secret,
    disconnect_profile,
    format_timestamp_with_pattern,
    get_or_create_profile,
    parse_station_ids,
    parse_user_datetime,
    save_cloud_auth_to_profile,
    serialize_profile,
    sync_profile_stations_to_passive_monitor,
    sync_profile_to_session,
)
from .settings_catalog import (
    DEFAULT_REDVOX_PREFS,
    DEFAULT_SECURITY_PREFS,
    merge_appearance_config,
    merge_pdf_template_config,
)

logger = logging.getLogger(__name__)


def _parse_body(request) -> Dict[str, Any]:
    if request.method == "GET":
        return {k: request.GET.get(k) for k in request.GET}
    if request.content_type and "application/json" in request.content_type and request.body:
        try:
            parsed = json.loads(request.body.decode("utf-8"))
            if isinstance(parsed, dict):
                return parsed
        except Exception:  # noqa: BLE001
            pass
    return {k: request.POST.get(k) for k in request.POST}


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_profile_settings(request):
    """
    GET: Return current persistent UserAppProfile settings (unified login state, saved
         multi-station IDs, preferred date format, chart preferences, custom report fields).
    POST: Update any subset of profile settings and persist them across sessions.
    """
    prof = get_or_create_profile()
    if prof is None:
        return JsonResponse({"success": False, "error": "Profile storage unavailable."}, status=500)

    if request.method == "POST":
        body = _parse_body(request)

        if "date_format" in body and str(body.get("date_format") or "").strip():
            prof.date_format = str(body["date_format"]).strip()[:64]

        if "station_ids" in body:
            prof.station_ids_json = parse_station_ids(body.get("station_ids"))

        if "station_labels" in body and isinstance(body.get("station_labels"), dict):
            prof.station_labels_json = {
                str(k).strip(): str(v).strip()
                for k, v in body["station_labels"].items()
                if str(k).strip()
            }

        if "chart_preferences" in body and isinstance(body.get("chart_preferences"), dict):
            merged_cp = dict(DEFAULT_CHART_PREFERENCES)
            if isinstance(prof.chart_preferences_json, dict):
                merged_cp.update(prof.chart_preferences_json)
            merged_cp.update(body["chart_preferences"])
            prof.chart_preferences_json = merged_cp

        if "custom_report_fields" in body and isinstance(body.get("custom_report_fields"), dict):
            merged_rf = dict(DEFAULT_CUSTOM_REPORT_FIELDS)
            if isinstance(prof.custom_report_fields_json, dict):
                merged_rf.update(prof.custom_report_fields_json)
            merged_rf.update(body["custom_report_fields"])
            prof.custom_report_fields_json = merged_rf

        if "auto_transcribe_on_startup" in body:
            val = body["auto_transcribe_on_startup"]
            prof.auto_transcribe_on_startup = (
                val if isinstance(val, bool) else str(val).strip().lower() in ("1", "true", "yes", "on")
            )

        if "cloud_host" in body and str(body.get("cloud_host") or "").strip():
            prof.cloud_host = str(body["cloud_host"]).strip()
        if "cloud_port" in body and str(body.get("cloud_port") or "").strip():
            try:
                prof.cloud_port = int(body["cloud_port"])
            except (TypeError, ValueError):
                pass
        if "cloud_protocol" in body and str(body.get("cloud_protocol") or "").strip():
            prof.cloud_protocol = str(body["cloud_protocol"]).strip()
        if "cloud_username" in body and body.get("cloud_username") is not None:
            prof.cloud_username = str(body["cloud_username"]).strip()

        # Extended Settings Tab fields (Profile Identity, Appearance, Language/Locale, RedVox Prefs, PDF Template, Security)
        for str_field, max_len in (
            ("display_name", 128),
            ("account_email", 255),
            ("organization_name", 255),
            ("role_title", 128),
            ("bio", 2000),
            ("avatar_color", 24),
            ("language_code", 16),
            ("timezone_name", 64),
            ("unit_system", 16),
            ("coord_format", 16),
        ):
            if str_field in body and body.get(str_field) is not None:
                setattr(prof, str_field, str(body[str_field]).strip()[:max_len])

        if "appearance" in body and isinstance(body.get("appearance"), dict):
            cur_app = merge_appearance_config(prof.appearance_json)
            cur_app.update(body["appearance"])
            prof.appearance_json = merge_appearance_config(cur_app)

        if "redvox_prefs" in body and isinstance(body.get("redvox_prefs"), dict):
            cur_rv = dict(DEFAULT_REDVOX_PREFS)
            if isinstance(prof.redvox_prefs_json, dict):
                cur_rv.update(prof.redvox_prefs_json)
            cur_rv.update(body["redvox_prefs"])
            prof.redvox_prefs_json = cur_rv

        if "pdf_template" in body and isinstance(body.get("pdf_template"), dict):
            incoming_pdf = dict(body["pdf_template"])
            # Guard logo upload size (< 750 KB data URI)
            logo_uri = str(incoming_pdf.get("logo_data_uri") or "")
            if len(logo_uri) > 750_000:
                incoming_pdf["logo_data_uri"] = ""
            if incoming_pdf.get("apply_preset_defaults") and incoming_pdf.get("preset_layout"):
                merged_pdf = merge_pdf_template_config(prof.pdf_template_config_json, preset_override=str(incoming_pdf["preset_layout"]))
            else:
                merged_pdf = merge_pdf_template_config(prof.pdf_template_config_json)
                for k, v in incoming_pdf.items():
                    if k == "sections" and isinstance(v, dict):
                        merged_pdf["sections"].update({sk: bool(sv) for sk, sv in v.items()})
                    elif k == "section_order" and isinstance(v, list) and v:
                        merged_pdf["section_order"] = [str(x) for x in v]
                    elif k != "apply_preset_defaults" and v is not None:
                        merged_pdf[k] = v
            prof.pdf_template_config_json = merged_pdf

        if "security_prefs" in body and isinstance(body.get("security_prefs"), dict):
            cur_sec = dict(DEFAULT_SECURITY_PREFS)
            if isinstance(prof.security_prefs_json, dict):
                cur_sec.update(prof.security_prefs_json)
            for k in ("require_2fa_on_login", "session_timeout_minutes"):
                if k in body["security_prefs"]:
                    cur_sec[k] = body["security_prefs"][k]
            prof.security_prefs_json = cur_sec

        prof.save()
        sync_profile_to_session(request, prof)
        sync_profile_stations_to_passive_monitor(prof)

    years_info = compute_data_driven_years()
    return JsonResponse({
        "success": True,
        "profile": serialize_profile(prof),
        "years": years_info,
        "sample_formatted": format_timestamp_with_pattern("1921929064_1791672447852734", prof.date_format),
    })


@csrf_exempt
@require_POST
def api_profile_login(request):
    """
    Unified Global RedVox Cloud Login usable from ANY page.
    Persists email, password, auth token, host/port/protocol, and multiple Station IDs into
    ``UserAppProfile`` + ``request.session`` + ``MonitoredStation`` and immediately discovers
    ALL available sessions & years without requiring a date range first!
    """
    body = _parse_body(request)
    prof = get_or_create_profile()

    username = str(body.get("username") or (prof.cloud_username if prof else "") or "").strip()
    password = str(body.get("password") or "").strip()
    if not password and prof is not None and prof.cloud_password_stored and not body.get("auth_token"):
        password = decode_secret(prof.cloud_password_stored)
    auth_token = str(body.get("auth_token") or "").strip()
    host = str(body.get("host") or (prof.cloud_host if prof else "redvox.io") or "redvox.io").strip()
    port = int(body.get("port") or (prof.cloud_port if prof else 8080) or 8080)
    protocol = str(body.get("protocol") or (prof.cloud_protocol if prof else "https") or "https").strip()
    station_ids = parse_station_ids(body.get("station_ids"))
    if not station_ids and prof is not None:
        station_ids = parse_station_ids(prof.station_ids_json)

    if not auth_token and not (username and password):
        return JsonResponse(
            {"success": False, "error": "Provide RedVox email & password or an Auth Token to sign in."},
            status=400,
        )

    creds = {
        "username": username,
        "password": password,
        "auth_token": auth_token,
        "host": host,
        "port": port,
        "protocol": protocol,
        "secret_token": body.get("secret_token") or None,
    }
    try:
        cfg = build_redvox_config(creds, request=request)
    except Exception as exc:  # noqa: BLE001
        return JsonResponse({"success": False, "error": f"RedVox authentication failed: {exc}"}, status=401)

    if cfg is None or not getattr(cfg, "auth_token", None):
        return JsonResponse({"success": False, "error": "Authentication did not return a valid token."}, status=401)

    # Immediately discover ALL available sessions & years (NO date prerequisites!)
    discovered_years: List[int] = []
    discovered_sessions: List[Dict[str, Any]] = []
    discovered_stations: List[str] = list(station_ids)
    discovery_note = ""

    if str(body.get("discover_all", "true")).lower() not in ("0", "false", "no"):
        try:
            sess_info = query_cloud_sessions(
                cfg,
                station_ids=station_ids or None,
                owner=username or None,
            )
            discovered_years = [int(y) for y in (sess_info.get("available_years") or []) if str(y).isdigit()]
            discovered_sessions = list(sess_info.get("sessions") or [])
            for sid in (sess_info.get("stations") or []):
                if sid and sid not in discovered_stations:
                    discovered_stations.append(sid)
            discovery_note = f"Discovered {len(discovered_sessions)} remote session(s) across {len(discovered_stations)} station(s)."
        except Exception as exc:  # noqa: BLE001
            discovery_note = f"Connected (remote session scan deferred: {exc})"

    prof = save_cloud_auth_to_profile(
        request=request,
        username=username,
        password=password or None,
        auth_token=cfg.auth_token,
        host=host,
        port=port,
        protocol=protocol,
        station_ids=discovered_stations,
        discovered_years=discovered_years,
        discovered_sessions=discovered_sessions,
        is_connected=True,
    )

    years_info = compute_data_driven_years(station_ids=discovered_stations)
    return JsonResponse({
        "success": True,
        "message": f"Connected as {username or 'RedVox Token User'} on {host}. {discovery_note}".strip(),
        "profile": serialize_profile(prof),
        "years": years_info,
        "discovered_sessions": discovered_sessions,
    })


@csrf_exempt
@require_POST
def api_profile_logout(request):
    """Unified global logout across all pages."""
    body = _parse_body(request)
    clear_creds = str(body.get("clear_saved_credentials", "false")).lower() in ("1", "true", "yes")
    prof = disconnect_profile(request=request, clear_saved_credentials=clear_creds)
    return JsonResponse({
        "success": True,
        "message": "Disconnected from RedVox Cloud across all pages.",
        "profile": serialize_profile(prof),
    })


@require_GET
def api_profile_available_years(request):
    """Return dynamic data-driven years for the user's login & station IDs (future-proof 2026–2040+)."""
    sids = parse_station_ids(request.GET.get("station_ids") or request.GET.get("stations"))
    info = compute_data_driven_years(station_ids=sids or None)
    return JsonResponse({"success": True, **info})


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_profile_format_timestamp(request):
    """Preview/convert any Unix timestamp or RedVox filename (e.g. 1921929064_1791672447852734) using custom format."""
    body = _parse_body(request)
    val = body.get("value") or "1921929064_1791672447852734"
    fmt = str(body.get("date_format") or DEFAULT_DATE_FORMAT).strip()
    formatted = format_timestamp_with_pattern(val, fmt)
    parsed_epoch = parse_user_datetime(formatted, fmt)
    return JsonResponse({
        "success": True,
        "input": val,
        "date_format": fmt,
        "formatted": formatted,
        "parsed_epoch_s": parsed_epoch,
        "presets": DATE_FORMAT_PRESETS,
    })
