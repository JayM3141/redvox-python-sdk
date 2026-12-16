"""
Dedicated RedVox Application Settings, Local Account Auth & Password Reset,
RFC 6238 TOTP Two-Factor Authentication (2FA), Live PDF Template Preview,
Settings Backup/Restore, and Cache Management Views.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List

from django.conf import settings as dj_settings
from django.contrib.auth import authenticate, get_user_model, login, logout, update_session_auth_hash
from django.core import signing
from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.utils import timezone as dj_tz
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .audio_engine import media_root
from .profile_settings import (
    DATE_FORMAT_PRESETS,
    DEFAULT_CHART_PREFERENCES,
    DEFAULT_CUSTOM_REPORT_FIELDS,
    DEFAULT_DATE_FORMAT,
    decode_secret,
    encode_secret,
    get_or_create_profile,
    serialize_profile,
    sync_profile_to_session,
)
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
    append_security_audit,
    build_otpauth_uri,
    consume_recovery_code,
    generate_recovery_codes,
    generate_totp_secret,
    merge_pdf_template_config,
    verify_totp_code,
)

logger = logging.getLogger(__name__)
User = get_user_model()


def _parse_json_or_post(request) -> Dict[str, Any]:
    if request.content_type and "application/json" in request.content_type and request.body:
        try:
            d = json.loads(request.body.decode("utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:  # noqa: BLE001
            pass
    return {k: request.POST.get(k) for k in request.POST}


def _find_user_by_identifier(identifier: str):
    ident = (identifier or "").strip()
    if not ident:
        return None
    u = User.objects.filter(username__iexact=ident).first()
    if u is None and "@" in ident:
        u = User.objects.filter(email__iexact=ident).first()
    return u


def _storage_usage_stats() -> Dict[str, Any]:
    root = media_root()
    buckets = {
        "audio_cache": root / "audio_cache",
        "analysis_sessions": root / "analysis_sessions",
        "enhanced_audio": root / "enhanced_audio",
        "uploads": root / "uploads",
        "passive_ingest": root / "passive_ingest",
    }
    stats: Dict[str, Any] = {}
    total_bytes = 0
    for key, folder in buckets.items():
        b_size = 0
        f_cnt = 0
        if folder.exists():
            for fp in folder.rglob("*"):
                if fp.is_file():
                    try:
                        b_size += fp.stat().st_size
                        f_cnt += 1
                    except OSError:
                        pass
        total_bytes += b_size
        stats[key] = {"files": f_cnt, "size_mb": round(b_size / (1024 * 1024), 2)}
    return {"buckets": stats, "total_mb": round(total_bytes / (1024 * 1024), 2)}


# ---------------------------------------------------------------------------------------------
# 1. Settings Page & Working /accounts/login/ + /accounts/logout/
# ---------------------------------------------------------------------------------------------


def settings_page_view(request):
    """Render the full tabbed RedVox Application Settings & Customisation Center."""
    import django
    import redvox

    prof = get_or_create_profile()
    prof_data = serialize_profile(prof)
    local_user = {
        "is_authenticated": bool(request.user.is_authenticated),
        "username": request.user.username if request.user.is_authenticated else "",
        "email": request.user.email if request.user.is_authenticated else "",
        "first_name": request.user.first_name if request.user.is_authenticated else "",
        "last_name": request.user.last_name if request.user.is_authenticated else "",
        "is_staff": bool(request.user.is_staff) if request.user.is_authenticated else False,
        "date_joined": request.user.date_joined.isoformat() if (request.user.is_authenticated and request.user.date_joined) else None,
        "last_login": request.user.last_login.isoformat() if (request.user.is_authenticated and request.user.last_login) else None,
        "total_local_accounts": User.objects.count(),
    }
    system_info = {
        "sdk_version": getattr(redvox, "VERSION", "unknown"),
        "django_version": django.get_version(),
        "db_engine": dj_settings.DATABASES["default"]["ENGINE"].rsplit(".", 1)[-1],
        "debug": bool(dj_settings.DEBUG),
        "storage": _storage_usage_stats(),
    }
    from .views_analysis import SUPPORTED_COLORSCALES

    return render(request, "viewer/settings.html", {
        "sdk_version": getattr(redvox, "VERSION", ""),
        "initial_profile_json": json.dumps(prof_data),
        "initial_local_user_json": json.dumps(local_user),
        "appearance_presets_json": json.dumps(list(APPEARANCE_PRESETS.values())),
        "languages_json": json.dumps(SUPPORTED_LANGUAGES),
        "timezones_json": json.dumps(SUPPORTED_TIMEZONES),
        "date_presets_json": json.dumps(DATE_FORMAT_PRESETS),
        "pdf_presets_json": json.dumps(list(PDF_PRESET_LAYOUTS.values())),
        "pdf_sections_json": json.dumps(ALL_PDF_SECTIONS),
        "colorscales_json": json.dumps(list(SUPPORTED_COLORSCALES.keys())),
        "system_info_json": json.dumps(system_info),
    })


def account_login_view(request):
    """Working `/accounts/login/` view (supports username/email + 2FA TOTP/recovery verification)."""
    import redvox

    prof = get_or_create_profile()
    requires_2fa = bool(prof and prof.two_factor_enabled and (prof.security_prefs_json or {}).get("require_2fa_on_login", True))
    next_url = request.GET.get("next") or request.POST.get("next") or "/settings/"
    if not str(next_url).startswith("/"):
        next_url = "/settings/"

    ctx = {
        "sdk_version": getattr(redvox, "VERSION", ""),
        "next_url": next_url,
        "requires_2fa": requires_2fa,
        "username_prefill": "",
        "error": "",
        "message": "",
    }

    if request.method == "POST":
        ident = (request.POST.get("username") or "").strip()
        pwd = request.POST.get("password") or ""
        totp = (request.POST.get("totp_code") or "").strip()
        ctx["username_prefill"] = ident

        target = _find_user_by_identifier(ident)
        auth_user = authenticate(request, username=target.username if target else ident, password=pwd)
        if auth_user is None:
            ctx["error"] = "Invalid username/email or password. Need an account? Create one in Settings → Profile & Login."
            return render(request, "viewer/account_login.html", ctx)

        if requires_2fa and prof is not None:
            sec = decode_secret(prof.two_factor_secret_stored)
            ok_totp = verify_totp_code(sec, totp)
            if not ok_totp:
                ok_rec, remaining = consume_recovery_code(totp, prof.two_factor_recovery_codes_json or [])
                if ok_rec:
                    prof.two_factor_recovery_codes_json = remaining
                    prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "2FA Recovery Code Used", f"User {auth_user.username}")
                    prof.save()
                    ok_totp = True
            if not ok_totp:
                ctx["error"] = "Valid 6-digit 2FA Authenticator code or recovery code is required."
                return render(request, "viewer/account_login.html", ctx)

        login(request, auth_user)
        if prof is not None:
            prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "Account Sign-In", f"Signed in as {auth_user.username}")
            prof.save()
        return redirect(next_url)

    return render(request, "viewer/account_login.html", ctx)


def account_logout_view(request):
    """Working `/accounts/logout/` view."""
    if request.user.is_authenticated:
        uname = request.user.username
        logout(request)
        prof = get_or_create_profile()
        if prof is not None:
            prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "Account Sign-Out", f"Signed out {uname}")
            prof.save()
    return redirect("/settings/#account")


# ---------------------------------------------------------------------------------------------
# 2. Local Account, Password Change & Password Reset APIs
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_settings_account(request):
    """Manage local RedVox application account (register, login, update_profile, logout)."""
    prof = get_or_create_profile()
    if request.method == "POST":
        body = _parse_json_or_post(request)
        action = str(body.get("action") or "update_profile").strip().lower()

        if action == "register":
            username = str(body.get("username") or "").strip()
            email = str(body.get("email") or "").strip()
            password = str(body.get("password") or "")
            display_name = str(body.get("display_name") or "").strip()
            if not username and email:
                username = email.split("@")[0][:30]
            if not username or len(password) < 6:
                return JsonResponse({"success": False, "error": "Username/email and a password of at least 6 characters are required."}, status=400)
            if User.objects.filter(username__iexact=username).exists():
                return JsonResponse({"success": False, "error": f"Account '{username}' already exists. Please sign in instead."}, status=400)
            u = User.objects.create_user(username=username, email=email, password=password)
            if display_name:
                parts = display_name.split(None, 1)
                u.first_name = parts[0][:150]
                if len(parts) > 1:
                    u.last_name = parts[1][:150]
                u.save()
            login(request, u)
            if prof is not None:
                if display_name:
                    prof.display_name = display_name
                if email:
                    prof.account_email = email
                prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "Account Created", f"Registered {username}")
                prof.save()
            return JsonResponse({
                "success": True,
                "message": f"Account '{u.username}' created and signed in.",
                "local_user": {"is_authenticated": True, "username": u.username, "email": u.email, "is_staff": u.is_staff},
                "profile": serialize_profile(prof),
            })

        if action == "login":
            ident = str(body.get("username") or body.get("email") or "").strip()
            password = str(body.get("password") or "")
            totp_code = str(body.get("totp_code") or "").strip()
            target = _find_user_by_identifier(ident)
            u = authenticate(request, username=target.username if target else ident, password=password)
            if u is None:
                return JsonResponse({"success": False, "error": "Invalid username/email or password."}, status=401)
            if prof is not None and prof.two_factor_enabled and (prof.security_prefs_json or {}).get("require_2fa_on_login", True):
                sec = decode_secret(prof.two_factor_secret_stored)
                ok = verify_totp_code(sec, totp_code)
                if not ok:
                    ok_rec, rem = consume_recovery_code(totp_code, prof.two_factor_recovery_codes_json or [])
                    if ok_rec:
                        prof.two_factor_recovery_codes_json = rem
                        prof.save()
                        ok = True
                if not ok:
                    return JsonResponse({"success": False, "requires_2fa": True, "error": "Please enter your 6-digit 2FA Authenticator code or a backup recovery code."}, status=401)
            login(request, u)
            if prof is not None:
                prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "Account Sign-In", f"Signed in as {u.username}")
                prof.save()
            return JsonResponse({
                "success": True,
                "message": f"Signed in as {u.username}.",
                "local_user": {"is_authenticated": True, "username": u.username, "email": u.email, "is_staff": u.is_staff},
                "profile": serialize_profile(prof),
            })

        if action == "logout":
            logout(request)
            return JsonResponse({
                "success": True,
                "message": "Signed out of local account.",
                "local_user": {"is_authenticated": False, "username": "", "email": "", "is_staff": False},
            })

        # update_profile
        if prof is not None:
            for field_name in ("display_name", "account_email", "organization_name", "role_title", "bio", "avatar_color"):
                if field_name in body and body.get(field_name) is not None:
                    setattr(prof, field_name, str(body[field_name]).strip())
            prof.save()
        if request.user.is_authenticated:
            u = request.user
            if body.get("account_email"):
                u.email = str(body["account_email"]).strip()
            if body.get("display_name"):
                parts = str(body["display_name"]).strip().split(None, 1)
                u.first_name = parts[0][:150]
                u.last_name = parts[1][:150] if len(parts) > 1 else ""
            u.save()
        return JsonResponse({
            "success": True,
            "message": "User profile details saved.",
            "profile": serialize_profile(prof),
        })

    return JsonResponse({
        "success": True,
        "local_user": {
            "is_authenticated": bool(request.user.is_authenticated),
            "username": request.user.username if request.user.is_authenticated else "",
            "email": request.user.email if request.user.is_authenticated else "",
            "is_staff": bool(request.user.is_staff) if request.user.is_authenticated else False,
        },
        "profile": serialize_profile(prof),
    })


@csrf_exempt
@require_POST
def api_settings_password_change(request):
    """Change password for the currently signed-in local user (or specified account)."""
    body = _parse_json_or_post(request)
    current_pwd = str(body.get("current_password") or "")
    new_pwd = str(body.get("new_password") or "")
    confirm_pwd = str(body.get("confirm_password") or new_pwd)

    if len(new_pwd) < 6:
        return JsonResponse({"success": False, "error": "New password must be at least 6 characters long."}, status=400)
    if new_pwd != confirm_pwd:
        return JsonResponse({"success": False, "error": "New password and confirmation do not match."}, status=400)

    user = request.user if request.user.is_authenticated else _find_user_by_identifier(str(body.get("username") or body.get("email") or ""))
    if user is None or not user.is_authenticated and not current_pwd:
        return JsonResponse({"success": False, "error": "Please sign in first (or create a local account) to change your password."}, status=401)
    if not user.check_password(current_pwd):
        return JsonResponse({"success": False, "error": "Current password is incorrect."}, status=400)

    user.set_password(new_pwd)
    user.save()
    if request.user.is_authenticated and request.user.pk == user.pk:
        update_session_auth_hash(request, user)

    prof = get_or_create_profile()
    if prof is not None:
        prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "Password Changed", f"Updated password for {user.username}")
        prof.save()

    return JsonResponse({"success": True, "message": f"Password updated successfully for {user.username}."})


@csrf_exempt
@require_POST
def api_settings_password_reset(request):
    """
    Two-step signed password reset usable with or without an external SMTP server:
      - `step=request`: issues a 15-minute signed reset code for the matching username/email
      - `step=confirm`: verifies the signed reset code and sets the new password
    """
    body = _parse_json_or_post(request)
    step = str(body.get("step") or "request").strip().lower()
    signer = signing.TimestampSigner(salt="redvox-password-reset-v1")
    prof = get_or_create_profile()

    if step == "request":
        ident = str(body.get("email") or body.get("username") or "").strip()
        u = _find_user_by_identifier(ident)
        if u is None:
            return JsonResponse({"success": False, "error": f"No local account found matching '{ident}'. Create one first under User Profile."}, status=404)
        token = signer.sign(f"{u.pk}:{u.username}")
        if prof is not None:
            prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "Password Reset Requested", f"Reset token issued for {u.username}")
            prof.save()
        return JsonResponse({
            "success": True,
            "message": f"Signed 15-minute password reset token generated for {u.username}. Copy and paste it below to complete reset.",
            "reset_token": token,
            "username": u.username,
            "expires_seconds": 900,
        })

    if step == "confirm":
        token = str(body.get("reset_token") or "").strip()
        new_pwd = str(body.get("new_password") or "")
        if len(new_pwd) < 6:
            return JsonResponse({"success": False, "error": "New password must be at least 6 characters long."}, status=400)
        try:
            raw = signer.unsign(token, max_age=900)
            uid_str, uname = raw.split(":", 1)
            u = User.objects.get(pk=int(uid_str), username=uname)
        except Exception:  # noqa: BLE001
            return JsonResponse({"success": False, "error": "Invalid or expired password reset token. Please request a fresh token."}, status=400)
        u.set_password(new_pwd)
        u.save()
        login(request, u)
        if prof is not None:
            prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "Password Reset Completed", f"Password reset for {u.username}")
            prof.save()
        return JsonResponse({
            "success": True,
            "message": f"Password has been reset and you are now signed in as {u.username}.",
            "username": u.username,
        })

    return JsonResponse({"success": False, "error": "Invalid step (expected 'request' or 'confirm')."}, status=400)


# ---------------------------------------------------------------------------------------------
# 3. Two-Factor Authentication (RFC 6238 TOTP) API
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_settings_2fa(request):
    """Setup, verify, test, regenerate recovery codes, or disable RFC 6238 TOTP 2FA."""
    prof = get_or_create_profile()
    if prof is None:
        return JsonResponse({"success": False, "error": "Profile storage unavailable."}, status=500)

    if request.method == "GET":
        return JsonResponse({
            "success": True,
            "two_factor_enabled": bool(prof.two_factor_enabled),
            "verified_at": prof.two_factor_verified_at.isoformat() if prof.two_factor_verified_at else None,
            "recovery_codes_remaining": len(prof.two_factor_recovery_codes_json or []),
            "require_2fa_on_login": bool((prof.security_prefs_json or {}).get("require_2fa_on_login", False)),
            "audit_log": (prof.security_prefs_json or {}).get("audit_log") or [],
        })

    body = _parse_json_or_post(request)
    action = str(body.get("action") or "setup").strip().lower()
    account_label = prof.account_email or prof.cloud_username or (request.user.email if request.user.is_authenticated else "") or "user@redvox.io"

    if action == "setup":
        secret_b32 = generate_totp_secret()
        prof.two_factor_secret_stored = encode_secret(secret_b32)
        prof.save()
        uri = build_otpauth_uri(secret_b32, account_label, issuer="RedVox SDK GUI")
        return JsonResponse({
            "success": True,
            "secret_b32": secret_b32,
            "otpauth_uri": uri,
            "account_label": account_label,
            "issuer": "RedVox SDK GUI",
            "message": "Scan the QR code in Google Authenticator, Authy, Microsoft Authenticator, or 1Password, then enter the 6-digit code to activate 2FA.",
        })

    if action == "verify":
        code = str(body.get("code") or "").strip()
        secret_b32 = decode_secret(prof.two_factor_secret_stored)
        if not secret_b32:
            return JsonResponse({"success": False, "error": "Start 2FA setup first before verifying."}, status=400)
        if not verify_totp_code(secret_b32, code):
            return JsonResponse({"success": False, "error": "Invalid 6-digit verification code. Check your authenticator clock and try again."}, status=400)
        plain_codes, hashed_codes = generate_recovery_codes(10)
        prof.two_factor_enabled = True
        prof.two_factor_verified_at = dj_tz.now()
        prof.two_factor_recovery_codes_json = hashed_codes
        sec = dict(DEFAULT_SECURITY_PREFS)
        if isinstance(prof.security_prefs_json, dict):
            sec.update(prof.security_prefs_json)
        sec["require_2fa_on_login"] = True
        prof.security_prefs_json = append_security_audit(sec, "2FA Enabled (TOTP)", f"Authenticator verified for {account_label}")
        prof.save()
        return JsonResponse({
            "success": True,
            "two_factor_enabled": True,
            "recovery_codes": plain_codes,
            "message": "Two-Factor Authentication (2FA) is now ACTIVE! Save your 10 one-time backup recovery codes in a safe place.",
            "profile": serialize_profile(prof),
        })

    if action == "check_code":
        code = str(body.get("code") or "").strip()
        secret_b32 = decode_secret(prof.two_factor_secret_stored)
        valid = bool(secret_b32 and verify_totp_code(secret_b32, code))
        return JsonResponse({
            "success": valid,
            "valid": valid,
            "message": "Authenticator code verified successfully!" if valid else "Code did not match current TOTP window.",
        }, status=200 if valid else 400)

    if action == "regenerate_codes":
        if not prof.two_factor_enabled:
            return JsonResponse({"success": False, "error": "Enable 2FA first before regenerating recovery codes."}, status=400)
        plain_codes, hashed_codes = generate_recovery_codes(10)
        prof.two_factor_recovery_codes_json = hashed_codes
        prof.security_prefs_json = append_security_audit(prof.security_prefs_json, "2FA Recovery Codes Regenerated", "Issued 10 new backup codes")
        prof.save()
        return JsonResponse({
            "success": True,
            "recovery_codes": plain_codes,
            "message": "10 new single-use recovery codes generated (previous codes invalidated).",
            "profile": serialize_profile(prof),
        })

    if action == "disable":
        code = str(body.get("code") or "").strip()
        if prof.two_factor_enabled and code:
            secret_b32 = decode_secret(prof.two_factor_secret_stored)
            ok = verify_totp_code(secret_b32, code) or consume_recovery_code(code, prof.two_factor_recovery_codes_json or [])[0]
            if not ok:
                return JsonResponse({"success": False, "error": "Enter a valid 6-digit TOTP or recovery code to disable 2FA."}, status=400)
        prof.two_factor_enabled = False
        prof.two_factor_secret_stored = ""
        prof.two_factor_recovery_codes_json = []
        prof.two_factor_verified_at = None
        sec = dict(DEFAULT_SECURITY_PREFS)
        if isinstance(prof.security_prefs_json, dict):
            sec.update(prof.security_prefs_json)
        sec["require_2fa_on_login"] = False
        prof.security_prefs_json = append_security_audit(sec, "2FA Disabled", "TOTP secret & recovery codes cleared")
        prof.save()
        return JsonResponse({
            "success": True,
            "two_factor_enabled": False,
            "message": "Two-Factor Authentication has been disabled.",
            "profile": serialize_profile(prof),
        })

    return JsonResponse({"success": False, "error": f"Unknown 2FA action: {action}"}, status=400)


# ---------------------------------------------------------------------------------------------
# 4. Live PDF Template Customizer Preview (PNG Page-1 or Full Sample PDF)
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_settings_pdf_preview(request):
    """Render a live preview of the user's custom PDF report template & preset layout."""
    from .holistic_pdf_report import generate_template_preview_pdf, render_template_preview_page1_png

    fmt = str(request.GET.get("format") or "png").strip().lower()
    preset_override = (request.GET.get("preset_layout") or "").strip() or None
    prof = get_or_create_profile()
    saved_tpl = getattr(prof, "pdf_template_config_json", None) if prof else None
    saved_cf = dict(DEFAULT_CUSTOM_REPORT_FIELDS)
    if prof and isinstance(prof.custom_report_fields_json, dict):
        saved_cf.update(prof.custom_report_fields_json)

    if request.method == "POST":
        body = _parse_json_or_post(request)
        if isinstance(body.get("pdf_template"), dict):
            tpl_cfg = merge_pdf_template_config(body["pdf_template"], preset_override=preset_override)
        else:
            tpl_cfg = merge_pdf_template_config(saved_tpl, preset_override=preset_override)
        if isinstance(body.get("custom_report_fields"), dict):
            saved_cf.update(body["custom_report_fields"])
    else:
        tpl_cfg = merge_pdf_template_config(saved_tpl, preset_override=preset_override)

    if fmt == "pdf":
        pdf_bytes = generate_template_preview_pdf(template_config=tpl_cfg, custom_fields=saved_cf)
        resp = HttpResponse(pdf_bytes, content_type="application/pdf")
        resp["Content-Disposition"] = f'inline; filename="redvox_preview_{tpl_cfg.get("preset_layout", "custom")}.pdf"'
        resp["Content-Length"] = str(len(pdf_bytes))
        return resp

    png_bytes = render_template_preview_page1_png(template_config=tpl_cfg, custom_fields=saved_cf)
    resp = HttpResponse(png_bytes, content_type="image/png")
    resp["Cache-Control"] = "no-store"
    resp["Content-Length"] = str(len(png_bytes))
    return resp


# ---------------------------------------------------------------------------------------------
# 5. Settings Backup/Import/Reset & Cache Cleanup APIs
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_settings_backup(request):
    """Export settings backup JSON, restore settings JSON, or reset appearance/PDF to defaults."""
    prof = get_or_create_profile()
    if prof is None:
        return JsonResponse({"success": False, "error": "Profile storage unavailable."}, status=500)

    if request.method == "GET":
        data = serialize_profile(prof, include_token_preview=False)
        payload = json.dumps({"redvox_settings_backup_version": 2, "profile": data}, indent=2)
        if request.GET.get("download") == "1":
            resp = HttpResponse(payload, content_type="application/json")
            resp["Content-Disposition"] = 'attachment; filename="redvox_settings_backup.json"'
            return resp
        return JsonResponse({"success": True, "backup": json.loads(payload)})

    body = _parse_json_or_post(request)
    if body.get("reset_defaults"):
        prof.appearance_json = dict(DEFAULT_APPEARANCE)
        prof.pdf_template_config_json = dict(DEFAULT_PDF_TEMPLATE_CONFIG)
        prof.redvox_prefs_json = dict(DEFAULT_REDVOX_PREFS)
        prof.chart_preferences_json = dict(DEFAULT_CHART_PREFERENCES)
        prof.date_format = DEFAULT_DATE_FORMAT
        prof.language_code = "en-GB"
        prof.timezone_name = "UTC"
        prof.unit_system = "metric"
        prof.coord_format = "decimal"
        prof.save()
        sync_profile_to_session(request, prof)
        return JsonResponse({"success": True, "message": "Appearance, language, and PDF template settings reset to defaults.", "profile": serialize_profile(prof)})

    incoming = body.get("settings") or body.get("profile") or body
    if isinstance(incoming, dict):
        if isinstance(incoming.get("appearance"), dict):
            prof.appearance_json = incoming["appearance"]
        if isinstance(incoming.get("pdf_template"), dict):
            prof.pdf_template_config_json = incoming["pdf_template"]
        if isinstance(incoming.get("custom_report_fields"), dict):
            prof.custom_report_fields_json = incoming["custom_report_fields"]
        if isinstance(incoming.get("redvox_prefs"), dict):
            prof.redvox_prefs_json = incoming["redvox_prefs"]
        if isinstance(incoming.get("chart_preferences"), dict):
            prof.chart_preferences_json = incoming["chart_preferences"]
        for k in ("display_name", "account_email", "organization_name", "role_title", "bio", "avatar_color", "date_format", "language_code", "timezone_name", "unit_system", "coord_format"):
            if incoming.get(k):
                setattr(prof, k, str(incoming[k]).strip())
        prof.save()
        sync_profile_to_session(request, prof)
    return JsonResponse({"success": True, "message": "Settings backup imported successfully.", "profile": serialize_profile(prof)})


@csrf_exempt
@require_POST
def api_settings_cache_clear(request):
    """Clear temporary cached WAVs or session artifacts without touching master recordings."""
    body = _parse_json_or_post(request)
    target = str(body.get("target") or "all").strip().lower()
    root = media_root()
    mapping = {
        "audio_cache": root / "audio_cache",
        "analysis_sessions": root / "analysis_sessions",
        "enhanced_audio": root / "enhanced_audio",
    }
    targets = list(mapping.keys()) if target == "all" else ([target] if target in mapping else [])
    removed = 0
    for tk in targets:
        folder = mapping[tk]
        if folder.exists():
            for child in list(folder.iterdir()):
                try:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink()
                    removed += 1
                except OSError:
                    pass
    return JsonResponse({
        "success": True,
        "removed_entries": removed,
        "storage": _storage_usage_stats(),
        "message": f"Cleared {removed} cached item(s).",
    })
