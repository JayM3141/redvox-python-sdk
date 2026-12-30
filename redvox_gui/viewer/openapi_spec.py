"""
Complete OpenAPI 3.0.3 Specification Generator & Swagger UI / ReDoc Views for RedVox SDK GUI.

Covers all 60+ RedVox Django REST endpoints across 11 domain groups so `/swagger/` and `/redoc/`
always display the full live interactive API specification with working "Try it out!" execution,
zero Basic Auth prompts, and zero broken Django Login redirects.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import yaml
from django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from django.views.decorators.clickjacking import xframe_options_sameorigin
from django.views.decorators.http import require_GET


def _param(
    name: str,
    location: str = "query",
    schema_type: str = "string",
    description: str = "",
    required: bool = False,
    default: Any = None,
    enum: Optional[List[Any]] = None,
    example: Any = None,
) -> Dict[str, Any]:
    sch: Dict[str, Any] = {"type": schema_type}
    if default is not None:
        sch["default"] = default
    if enum:
        sch["enum"] = enum
    p: Dict[str, Any] = {
        "name": name,
        "in": location,
        "required": required or (location == "path"),
        "description": description,
        "schema": sch,
    }
    if example is not None:
        p["example"] = example
    return p


def _json_body(
    properties: Dict[str, Any],
    required: Optional[List[str]] = None,
    example: Optional[Dict[str, Any]] = None,
    description: str = "JSON request payload",
) -> Dict[str, Any]:
    sch: Dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        sch["required"] = required
    content: Dict[str, Any] = {"schema": sch}
    if example is not None:
        content["example"] = example
    return {
        "required": bool(required),
        "description": description,
        "content": {"application/json": content},
    }


def _multipart_body(
    properties: Dict[str, Any],
    required: Optional[List[str]] = None,
    description: str = "Multipart form upload",
) -> Dict[str, Any]:
    sch: Dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        sch["required"] = required
    return {
        "required": bool(required),
        "description": description,
        "content": {"multipart/form-data": {"schema": sch}},
    }


def _op(
    tag: str,
    summary: str,
    description: str = "",
    parameters: Optional[List[Dict[str, Any]]] = None,
    request_body: Optional[Dict[str, Any]] = None,
    response_content_type: str = "application/json",
    response_desc: str = "Successful response",
    operation_id: Optional[str] = None,
) -> Dict[str, Any]:
    op: Dict[str, Any] = {
        "tags": [tag],
        "summary": summary,
        "description": description or summary,
        "responses": {
            "200": {
                "description": response_desc,
                "content": {
                    response_content_type: {
                        "schema": (
                            {"type": "string", "format": "binary"}
                            if response_content_type != "application/json"
                            else {"type": "object"}
                        )
                    }
                },
            },
            "400": {"description": "Invalid parameters or missing input"},
        },
    }
    if operation_id:
        op["operationId"] = operation_id
    if parameters:
        op["parameters"] = parameters
    if request_body:
        op["requestBody"] = request_body
    return op


def build_openapi_spec(request=None) -> Dict[str, Any]:
    """Build the complete OpenAPI 3.0.3 schema for all live RedVox SDK GUI REST endpoints."""
    import redvox

    server_url = "/"
    if request is not None:
        try:
            scheme = "https" if (request.is_secure() or request.META.get("HTTP_X_FORWARDED_PROTO") == "https") else "http"
            host = request.get_host()
            if host:
                server_url = f"{scheme}://{host}"
        except Exception:  # noqa: BLE001
            server_url = "/"

    tags = [
        {"name": "System & Diagnostics", "description": "Platform health, SDK capabilities, device info, and shareable dashboard tokens."},
        {"name": "Profile, Settings, Auth & 2FA", "description": "Persistent user profile, appearance themes, languages, PDF template customizer, local & RedVox auth, password reset, and RFC 6238 2FA TOTP."},
        {"name": "Interactive Signal Analysis (2D/3D, 3D Pose & ENF)", "description": "Interactive 2D/3D Plotly signal analysis, 3D smartphone AHRS orientation model, 50/60 Hz ENF forensics, PNG/ZIP/Collage and AI Executive PDF exports."},
        {"name": "Standalone Audio Enhancer (DSP Plugins)", "description": "Toggleable RedVox-Extensibility audio enhancement chain, sequential WAV merge, and isolated enhanced-audio transcripts."},
        {"name": "Audio Catalog, Streaming & Multi-Device Sync", "description": "Continuous chronological playback, HTTP 206 streaming, bulk WAV/ZIP extraction, and multi-device overlapping sensor array mixing."},
        {"name": "RedVox Cloud Sync", "description": "Date-optional RedVox Cloud catalog discovery and remote packet synchronization (2015–2040+)."},
        {"name": "Passive Always-On Auto-Ingest", "description": "Background station polling, holistic sensor ingestion, aligned .rdvxm/.wav/.transcript retention, and incremental deduplication."},
        {"name": "Selective Studio & RedPandas", "description": "Browse-before-download selective extraction, date-range presets, unified merged transcripts, and RedPandas CSV/XLSX/Parquet/JSON exports."},
        {"name": "Holistic PDF Reports & Scientific Exports", "description": "Customizable multi-layout AI Executive PDF reports, correlation heatmaps, HDF5, NetCDF, 3D plots, and cloud exports."},
        {"name": "GIS Spatial & KML/KMZ/GMZ", "description": "3D spatial sensor distribution, N-point star/polygon spatial filters, and KML/KMZ/GMZ import & export."},
        {"name": "ML Studio, YAMNet-521, Voice Forensics & Quantum", "description": "ONNX Runtime INT8 model routing, 521-class YAMNet overlays, voice unmasking/diarization, personalized fine-tuning, drift MLOps, and Qiskit quantum optimization."},
        {"name": "Specialised Model Routing, HuggingFace & Self-RL", "description": "Curated domain-specialised model index, HuggingFace Hub/Inference Router token connectivity & search, local model registration, and memory-augmented Contextual LinUCB self-RL routing."},
        {"name": "Hybrid Vector Memory (Chroma) & Cloud Sync", "description": "Multi-tier local Chroma/SQLite vector store, elastic memory consolidation & spillover, RVX-VEC/1.0 interoperable projection & INT8 quantization, and automatic offline-to-online cloud sync (full_memory or vectors_only)."},
        {"name": "Mobile Device USB & Wireless Sync", "description": "All-in-one Android (bundled ADB USB/Wi-Fi + zero-install Browser WebUSB ADB), Apple iOS (pymobiledevice3 / libimobiledevice + iPhone Files / Apple Shortcuts), watch folders, per-device isolated extraction, and pre-configured host USB bridge download."},
    ]

    paths: Dict[str, Dict[str, Any]] = {
        # ------------------------------------------------------------------
        # 1. System & Diagnostics
        # ------------------------------------------------------------------
        "/api/info/": {
            "get": _op(
                "System & Diagnostics",
                "Get RedVox SDK & platform health info",
                "Returns RedVox SDK version, Django environment health, installed ML/DSP runtimes, and active features. Also used as the container healthcheck endpoint.",
                operation_id="getApiInfo",
            )
        },
        "/api/device_info/": {
            "get": _op(
                "System & Diagnostics",
                "Get host device & runtime capabilities",
                "Returns server CPU/platform diagnostics and runtime module availability.",
                operation_id="getDeviceInfo",
            )
        },
        "/api/dashboard/share/": {
            "post": _op(
                "System & Diagnostics",
                "Create a temporary shareable dashboard link",
                "Generates a time-limited UUID share token for read-only dashboard access.",
                request_body=_json_body(
                    {"expires_hours": {"type": "integer", "default": 24}, "label": {"type": "string"}},
                    example={"expires_hours": 24, "label": "Field Campaign Review"},
                ),
                operation_id="createDashboardShare",
            )
        },

        # ------------------------------------------------------------------
        # 2. Profile, Settings, Auth & 2FA
        # ------------------------------------------------------------------
        "/api/profile/settings/": {
            "get": _op(
                "Profile, Settings, Auth & 2FA",
                "Get persistent profile & application settings",
                "Returns unified RedVox profile, saved multi-station IDs, custom date format, appearance theme, language, 2FA status, and customizable PDF template settings.",
                operation_id="getProfileSettings",
            ),
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Update persistent profile, theme, language & PDF template settings",
                "Updates any subset of profile settings (account info, appearance colors/theme, language/locale, RedVox defaults, station IDs, custom report fields, and PDF template layout/sections) and persists them across sessions.",
                request_body=_json_body(
                    {
                        "display_name": {"type": "string"},
                        "account_email": {"type": "string"},
                        "organization_name": {"type": "string"},
                        "date_format": {"type": "string", "example": "DD-MM-YYYY-HHmmss"},
                        "language_code": {"type": "string", "example": "en-GB"},
                        "timezone_name": {"type": "string", "example": "UTC"},
                        "station_ids": {"type": "array", "items": {"type": "string"}},
                        "appearance": {"type": "object"},
                        "pdf_template": {"type": "object"},
                        "custom_report_fields": {"type": "object"},
                        "redvox_prefs": {"type": "object"},
                        "auto_transcribe_on_startup": {"type": "boolean"},
                    },
                    example={
                        "date_format": "DD-MM-YYYY-HHmmss",
                        "language_code": "en-GB",
                        "station_ids": ["1637681016", "1637681017"],
                        "appearance": {"theme_preset": "classic", "accent_color": "#e84855"},
                        "pdf_template": {"preset_layout": "executive_classic", "page_size": "a4"},
                    },
                ),
                operation_id="updateProfileSettings",
            ),
        },
        "/api/profile/login/": {
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Unified RedVox Cloud sign-in across all pages",
                "Authenticates with RedVox Cloud using email/password or Bearer auth token, persists credentials across sessions, syncs saved Station IDs to Passive Auto-Ingest, and auto-discovers all available remote sessions & years.",
                request_body=_json_body(
                    {
                        "username": {"type": "string", "description": "RedVox email address"},
                        "password": {"type": "string", "format": "password"},
                        "auth_token": {"type": "string", "description": "Optional existing RedVox v2 auth token"},
                        "host": {"type": "string", "default": "redvox.io"},
                        "port": {"type": "integer", "default": 8080},
                        "protocol": {"type": "string", "default": "https"},
                        "station_ids": {"type": "string", "example": "1637681016, 1637681017"},
                    },
                    example={"username": "user@example.com", "password": "your-password", "host": "redvox.io", "station_ids": "1637681016"},
                ),
                operation_id="redvoxProfileLogin",
            )
        },
        "/api/profile/logout/": {
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Disconnect RedVox Cloud across all pages",
                request_body=_json_body({"clear_saved_credentials": {"type": "boolean", "default": False}}),
                operation_id="redvoxProfileLogout",
            )
        },
        "/api/profile/available_years/": {
            "get": _op(
                "Profile, Settings, Auth & 2FA",
                "Discover data-driven available years (2015–2040+)",
                "Returns only years that have actual data across local catalog, passive DB, and discovered RedVox Cloud sessions for the configured station IDs.",
                parameters=[_param("station_ids", "query", "string", "Optional comma-separated Station IDs")],
                operation_id="getAvailableYears",
            )
        },
        "/api/profile/format_timestamp/": {
            "get": _op(
                "Profile, Settings, Auth & 2FA",
                "Format Unix timestamp or RedVox filename",
                "Converts Unix epoch (s/ms/us) or RedVox packet filename (e.g. `1921929064_1791672447852734`) into any custom date/time format.",
                parameters=[
                    _param("value", "query", "string", "Unix epoch or RedVox filename", example="1921929064_1791672447852734"),
                    _param("date_format", "query", "string", "Custom date format pattern", default="DD-MM-YYYY-HHmmss", example="DD-MM-YYYY-HHmmss"),
                ],
                operation_id="formatTimestampGet",
            ),
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Format timestamp via JSON body",
                request_body=_json_body(
                    {"value": {"type": "string"}, "date_format": {"type": "string"}},
                    example={"value": "1921929064_1791672447852734", "date_format": "DD-MM-YYYY-HHmmss"},
                ),
                operation_id="formatTimestampPost",
            ),
        },
        "/api/settings/account/": {
            "get": _op(
                "Profile, Settings, Auth & 2FA",
                "Get local account & Django user status",
                "Returns signed-in local user identity, email, staff status, 2FA state, and security audit log.",
                operation_id="getLocalAccount",
            ),
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Register, sign in, or update local account details",
                "Supports `action=register`, `action=login`, `action=update_profile`, or `action=logout` for the local application account.",
                request_body=_json_body(
                    {
                        "action": {"type": "string", "enum": ["login", "register", "update_profile", "logout"]},
                        "username": {"type": "string"},
                        "email": {"type": "string"},
                        "password": {"type": "string"},
                        "display_name": {"type": "string"},
                        "totp_code": {"type": "string", "description": "6-digit TOTP or recovery code when 2FA is active"},
                    },
                    example={"action": "update_profile", "display_name": "Acoustic Lead", "email": "analyst@example.com"},
                ),
                operation_id="manageLocalAccount",
            ),
        },
        "/api/settings/password/change/": {
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Change local account password",
                request_body=_json_body(
                    {
                        "current_password": {"type": "string"},
                        "new_password": {"type": "string"},
                        "confirm_password": {"type": "string"},
                    },
                    required=["new_password"],
                ),
                operation_id="changeLocalPassword",
            )
        },
        "/api/settings/password/reset/": {
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Request or confirm password reset token",
                "Pass `step=request` with email/username to generate a signed time-limited reset code; pass `step=confirm` with `reset_token` and `new_password` to reset the password.",
                request_body=_json_body(
                    {
                        "step": {"type": "string", "enum": ["request", "confirm"]},
                        "email": {"type": "string"},
                        "reset_token": {"type": "string"},
                        "new_password": {"type": "string"},
                    },
                    example={"step": "request", "email": "analyst@example.com"},
                ),
                operation_id="resetLocalPassword",
            )
        },
        "/api/settings/2fa/": {
            "get": _op(
                "Profile, Settings, Auth & 2FA",
                "Get 2FA TOTP security status",
                operation_id="get2faStatus",
            ),
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Setup, verify, regenerate recovery codes, or disable 2FA (RFC 6238 TOTP)",
                "Supports `action=setup` (creates Base32 secret & `otpauth://` URI for authenticator apps), `action=verify` (verifies 6-digit TOTP code & activates 2FA + 10 recovery codes), `action=regenerate_codes`, and `action=disable`.",
                request_body=_json_body(
                    {
                        "action": {"type": "string", "enum": ["setup", "verify", "disable", "regenerate_codes", "check_code"]},
                        "code": {"type": "string", "example": "123456"},
                    },
                    required=["action"],
                    example={"action": "setup"},
                ),
                operation_id="manage2fa",
            ),
        },
        "/api/settings/pdf_preview/": {
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Render live PDF template preview (PNG or sample PDF)",
                "Generates a live sample preview using the currently configured PDF preset layout, colors, logo, watermark, typography, and toggled sections.",
                parameters=[_param("format", "query", "string", "Output format: `png` (Page 1 image) or `pdf` (full sample PDF)", default="png", enum=["png", "pdf"])],
                request_body=_json_body({"pdf_template": {"type": "object"}, "custom_report_fields": {"type": "object"}}),
                response_content_type="image/png",
                response_desc="Live preview PNG or PDF bytes",
                operation_id="previewPdfTemplate",
            ),
            "get": _op(
                "Profile, Settings, Auth & 2FA",
                "Download sample PDF using saved custom template",
                parameters=[
                    _param("format", "query", "string", "`png` or `pdf`", default="pdf", enum=["png", "pdf"]),
                    _param("preset_layout", "query", "string", "Optional preset override", enum=["executive_classic", "scientific_journal", "forensic_dossier", "minimalist_brief", "dark_telemetry"]),
                ],
                response_content_type="application/pdf",
                response_desc="Rendered sample PDF or PNG preview",
                operation_id="previewPdfTemplateGet",
            ),
        },
        "/api/settings/backup/": {
            "get": _op("Profile, Settings, Auth & 2FA", "Export full application settings JSON backup", operation_id="exportSettingsBackup"),
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Import settings backup JSON or reset to defaults",
                request_body=_json_body({"reset_defaults": {"type": "boolean"}, "settings": {"type": "object"}}),
                operation_id="importSettingsBackup",
            ),
        },
        "/api/settings/cache/clear/": {
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Inspect or clear temporary audio & analysis caches",
                request_body=_json_body({"target": {"type": "string", "enum": ["all", "audio_cache", "analysis_sessions", "enhanced_audio"]}}),
                operation_id="clearAppCache",
            )
        },
        "/api/auth/login/": {
            "post": _op(
                "Profile, Settings, Auth & 2FA",
                "Authenticate Django local user session",
                request_body=_json_body({"username": {"type": "string"}, "password": {"type": "string"}}, required=["username", "password"]),
                operation_id="djangoApiLogin",
            )
        },
        "/api/auth/logout/": {
            "post": _op("Profile, Settings, Auth & 2FA", "Sign out Django user session", operation_id="djangoApiLogout")
        },
        "/api/auth/check/": {
            "get": _op("Profile, Settings, Auth & 2FA", "Check current Django authentication status", operation_id="djangoAuthCheck")
        },

        # ------------------------------------------------------------------
        # 3. Interactive Signal Analysis (2D/3D, 3D Pose & ENF)
        # ------------------------------------------------------------------
        "/api/analysis/interactive/": {
            "post": _op(
                "Interactive Signal Analysis (2D/3D, 3D Pose & ENF)",
                "Analyze uploaded .rdvxm/.rdvxz files for interactive 2D/3D charts, 3D Phone Pose & ENF",
                "Uploads one or multiple `.rdvxm`/`.rdvxz` packets and returns interactive Plotly data (waveform, FFT, 2D/3D spectrogram, multi-sensor telemetry, correlation matrix, 3D geospatial points, 3D AHRS device orientation, 50/60 Hz ENF fluctuations, YAMNet-521 ML events, and browser-playable WAV URL).",
                request_body=_multipart_body(
                    {
                        "files": {"type": "string", "format": "binary", "description": "One or more .rdvxm / .rdvxz files"},
                        "enf_nominal_hz": {"type": "string", "description": "Optional ENF grid nominal (`50`, `60`, or blank for auto-detect)"},
                    },
                    required=["files"],
                ),
                operation_id="analyzeInteractive",
            )
        },
        "/api/analysis/orientation_png/": {
            "get": _op(
                "Interactive Signal Analysis (2D/3D, 3D Pose & ENF)",
                "Export 3D Device Orientation & Pose PNG",
                parameters=[
                    _param("session_id", "query", "string", "Session ID returned by `/api/analysis/interactive/`", required=True),
                    _param("time_s", "query", "number", "Optional timestamp (seconds) to render phone pose at"),
                    _param("file_index", "query", "integer", "Index of file in multi-file session", default=0),
                ],
                response_content_type="image/png",
                operation_id="exportOrientationPng",
            )
        },
        "/api/analysis/enf_png/": {
            "get": _op(
                "Interactive Signal Analysis (2D/3D, 3D Pose & ENF)",
                "Export Electric Network Frequency (ENF) Fluctuations PNG",
                parameters=[_param("session_id", "query", "string", "Session ID", required=True)],
                response_content_type="image/png",
                operation_id="exportEnfPng",
            )
        },
        "/api/analysis/heatmap_png/": {
            "get": _op(
                "Interactive Signal Analysis (2D/3D, 3D Pose & ENF)",
                "Export Cross-Sensor Correlation Heatmap PNG",
                parameters=[
                    _param("session_id", "query", "string", "Session ID", required=True),
                    _param("colorscale", "query", "string", "Matplotlib/Plotly color scheme", default="RdBu"),
                ],
                response_content_type="image/png",
                operation_id="exportAnalysisHeatmapPng",
            )
        },
        "/api/analysis/export_zip/": {
            "get": _op(
                "Interactive Signal Analysis (2D/3D, 3D Pose & ENF)",
                "Export all analysis charts as separate PNGs (ZIP)",
                parameters=[
                    _param("session_id", "query", "string", "Session ID", required=True),
                    _param("colorscale", "query", "string", "Color scheme", default="Viridis"),
                ],
                response_content_type="application/zip",
                operation_id="exportAnalysisZip",
            )
        },
        "/api/analysis/export_collage/": {
            "get": _op(
                "Interactive Signal Analysis (2D/3D, 3D Pose & ENF)",
                "Export single combined 8-panel professional PNG collage",
                parameters=[
                    _param("session_id", "query", "string", "Session ID", required=True),
                    _param("colorscale", "query", "string", "Color scheme", default="Viridis"),
                ],
                response_content_type="image/png",
                operation_id="exportAnalysisCollage",
            )
        },
        "/api/analysis/export_pdf/": {
            "get": _op(
                "Interactive Signal Analysis (2D/3D, 3D Pose & ENF)",
                "Export customized AI Executive PDF Report for Signal Analysis session",
                parameters=[
                    _param("session_id", "query", "string", "Session ID", required=True),
                    _param("colorscale", "query", "string", "Color scheme", default="Viridis"),
                    _param("preset_layout", "query", "string", "Optional PDF preset layout override", enum=["executive_classic", "scientific_journal", "forensic_dossier", "minimalist_brief", "dark_telemetry"]),
                ],
                response_content_type="application/pdf",
                operation_id="exportAnalysisPdf",
            )
        },

        # ------------------------------------------------------------------
        # 4. Standalone Audio Enhancer
        # ------------------------------------------------------------------
        "/api/enhancer/plugins/": {
            "get": _op(
                "Standalone Audio Enhancer (DSP Plugins)",
                "List all RedVox-Extensibility DSP plugins, presets & enhanced transcripts",
                operation_id="listEnhancerPlugins",
            )
        },
        "/api/enhancer/process/": {
            "post": _op(
                "Standalone Audio Enhancer (DSP Plugins)",
                "Process .rdvxm/.rdvxz audio through toggled DSP enhancement chain",
                request_body=_multipart_body(
                    {
                        "files": {"type": "string", "format": "binary"},
                        "plugins_json": {"type": "string", "description": "JSON list of plugin steps"},
                        "merge_sequential": {"type": "boolean", "default": True},
                    }
                ),
                operation_id="processEnhancerAudio",
            )
        },
        "/api/enhancer/export/{session_uid}/{kind}/": {
            "get": _op(
                "Standalone Audio Enhancer (DSP Plugins)",
                "Download enhanced WAV, original WAV, or ZIP bundle",
                parameters=[
                    _param("session_uid", "path", "string", "Enhancer session UID", required=True),
                    _param("kind", "path", "string", "Artifact type", required=True, enum=["wav", "original_wav", "zip"]),
                ],
                response_content_type="application/octet-stream",
                operation_id="exportEnhancerArtifact",
            )
        },
        "/api/enhancer/transcribe/": {
            "post": _op(
                "Standalone Audio Enhancer (DSP Plugins)",
                "Transcribe enhanced audio into isolated EnhancedAudioTranscript log",
                request_body=_json_body({"session_uid": {"type": "string"}}, required=["session_uid"]),
                operation_id="transcribeEnhancedAudio",
            )
        },
        "/api/enhancer/transcripts/": {
            "get": _op("Standalone Audio Enhancer (DSP Plugins)", "List isolated enhanced audio transcripts", operation_id="listEnhancedTranscripts"),
            "delete": _op(
                "Standalone Audio Enhancer (DSP Plugins)",
                "Delete an isolated enhanced audio transcript",
                parameters=[_param("id", "query", "integer", "Transcript ID", required=True)],
                operation_id="deleteEnhancedTranscript",
            ),
        },

        # ------------------------------------------------------------------
        # 5. Audio Catalog, Streaming & Multi-Device Sync
        # ------------------------------------------------------------------
        "/api/audio/catalog/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "List all indexed RedVox audio packets & selectable years",
                parameters=[
                    _param("station", "query", "string", "Filter by Station ID"),
                    _param("year", "query", "integer", "Filter by UTC year"),
                    _param("refresh", "query", "integer", "Set `1` to force catalog rescan"),
                ],
                operation_id="getAudioCatalog",
            )
        },
        "/api/audio/stream/{file_id}/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Stream browser-playable WAV audio (supports HTTP 206 Range)",
                parameters=[_param("file_id", "path", "string", "Catalog file ID", required=True)],
                response_content_type="audio/wav",
                operation_id="streamAudioWav",
            )
        },
        "/api/audio/download/{file_id}/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Download single packet as native WAV",
                parameters=[_param("file_id", "path", "string", "Catalog file ID", required=True)],
                response_content_type="audio/wav",
                operation_id="downloadAudioWav",
            )
        },
        "/api/audio/continuous/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Stream continuous chronologically stitched multi-file WAV",
                parameters=[
                    _param("station", "query", "string", "Station ID filter"),
                    _param("year", "query", "integer", "Year filter"),
                    _param("gap_mode", "query", "string", "`skip` or `pad`", default="skip", enum=["skip", "pad"]),
                ],
                response_content_type="audio/wav",
                operation_id="streamContinuousAudio",
            )
        },
        "/api/audio/metadata/{file_id}/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Get complete metadata & waveform peaks for a catalog file",
                parameters=[_param("file_id", "path", "string", "Catalog file ID", required=True)],
                operation_id="getAudioMetadata",
            )
        },
        "/api/audio/upload/": {
            "post": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Upload .rdvxm/.rdvxz files into the local audio catalog",
                request_body=_multipart_body({"files": {"type": "string", "format": "binary"}}, required=["files"]),
                operation_id="uploadAudioPackets",
            )
        },
        "/api/audio/bulk_extract/": {
            "post": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Bulk extract packets as ZIP of individual WAVs or concatenated WAV",
                request_body=_json_body({"file_ids": {"type": "array", "items": {"type": "string"}}, "mode": {"type": "string", "enum": ["zip", "concat"]}}),
                response_content_type="application/octet-stream",
                operation_id="bulkExtractAudio",
            )
        },
        "/api/audio/bulk_download/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Bulk download filtered audio packets as ZIP or merged WAV",
                parameters=[
                    _param("station", "query", "string", "Station ID"),
                    _param("year", "query", "integer", "Year"),
                    _param("mode", "query", "string", "`zip` or `concat`", default="zip", enum=["zip", "concat"]),
                ],
                response_content_type="application/octet-stream",
                operation_id="bulkDownloadAudio",
            )
        },
        "/api/audio/multidevice/overlaps/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Discover simultaneous overlapping multi-device time windows",
                parameters=[_param("year", "query", "integer", "Optional year filter")],
                operation_id="getMultideviceOverlaps",
            )
        },
        "/api/audio/multidevice/aligned/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Get side-by-side timestamp-aligned multi-device channels (with 3D Pose & Cross-Device ENF)",
                parameters=[
                    _param("stations", "query", "string", "Comma-separated Station IDs"),
                    _param("start_s", "query", "number", "Start epoch seconds"),
                    _param("end_s", "query", "number", "End epoch seconds"),
                ],
                operation_id="getMultideviceAligned",
            )
        },
        "/api/audio/multidevice/channel_stream/": {
            "get": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Stream time-aligned WAV for a single channel inside a multi-device array",
                parameters=[
                    _param("station", "query", "string", "Station ID", required=True),
                    _param("start_s", "query", "number", "Window start epoch seconds"),
                    _param("end_s", "query", "number", "Window end epoch seconds"),
                ],
                response_content_type="audio/wav",
                operation_id="streamMultideviceChannel",
            )
        },
        "/api/audio/multidevice/export_merged/": {
            "post": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Export merged multi-device overlapping audio WAV (mono mix, stereo, or multichannel)",
                request_body=_json_body(
                    {
                        "stations": {"type": "array", "items": {"type": "string"}},
                        "muted_stations": {"type": "array", "items": {"type": "string"}},
                        "overlap_only": {"type": "boolean", "default": True},
                        "mix_mode": {"type": "string", "enum": ["mono_mix", "stereo_pan", "multichannel"], "default": "mono_mix"},
                    },
                    example={"stations": ["20260001", "20260002"], "overlap_only": True, "mix_mode": "mono_mix"},
                ),
                response_content_type="audio/wav",
                operation_id="exportMultideviceMerged",
            )
        },
        "/api/audio/multidevice/demo_array/": {
            "post": _op(
                "Audio Catalog, Streaming & Multi-Device Sync",
                "Generate synthetic 4-corner room RedVox sensor array demo dataset",
                request_body=_json_body({"year": {"type": "integer", "default": 2026}}, example={"year": 2026}),
                operation_id="generateMultideviceDemoArray",
            )
        },

        # ------------------------------------------------------------------
        # 6. RedVox Cloud Sync
        # ------------------------------------------------------------------
        "/api/audio/cloud/catalog/": {
            "post": _op(
                "RedVox Cloud Sync",
                "Query remote RedVox Cloud server sessions (date-optional)",
                request_body=_json_body(
                    {"station_ids": {"type": "array", "items": {"type": "string"}}, "start_ts_s": {"type": "number"}, "end_ts_s": {"type": "number"}},
                ),
                operation_id="queryCloudCatalog",
            )
        },
        "/api/audio/cloud/sync/": {
            "post": _op(
                "RedVox Cloud Sync",
                "Download & index audio packets directly from RedVox Cloud API",
                request_body=_json_body(
                    {"station_ids": {"type": "array", "items": {"type": "string"}}, "year": {"type": "integer"}, "start_datetime": {"type": "string"}, "end_datetime": {"type": "string"}},
                ),
                operation_id="syncCloudAudio",
            )
        },

        # ------------------------------------------------------------------
        # 7. Passive Always-On Auto-Ingest
        # ------------------------------------------------------------------
        "/api/passive/status/": {
            "get": _op("Passive Always-On Auto-Ingest", "Get Passive Auto-Ingest daemon status & aggregate counts", operation_id="getPassiveStatus")
        },
        "/api/passive/control/": {
            "post": _op(
                "Passive Always-On Auto-Ingest",
                "Start, stop, or run an immediate passive ingestion poll cycle",
                request_body=_json_body({"action": {"type": "string", "enum": ["start", "stop", "run_once"]}}, required=["action"], example={"action": "run_once"}),
                operation_id="controlPassiveDaemon",
            )
        },
        "/api/passive/stations/": {
            "get": _op("Passive Always-On Auto-Ingest", "List monitored RedVox stations", operation_id="listMonitoredStations"),
            "post": _op(
                "Passive Always-On Auto-Ingest",
                "Register or update a monitored RedVox station",
                request_body=_json_body({"station_id": {"type": "string"}, "label": {"type": "string"}, "enabled": {"type": "boolean"}}, required=["station_id"]),
                operation_id="registerMonitoredStation",
            ),
        },
        "/api/passive/stations/{station_id}/": {
            "get": _op("Passive Always-On Auto-Ingest", "Get details for one monitored station", parameters=[_param("station_id", "path", "string", "Station ID", required=True)], operation_id="getMonitoredStation"),
            "delete": _op("Passive Always-On Auto-Ingest", "Remove a monitored station", parameters=[_param("station_id", "path", "string", "Station ID", required=True)], operation_id="deleteMonitoredStation"),
        },
        "/api/passive/ingest_local/": {
            "post": _op(
                "Passive Always-On Auto-Ingest",
                "Ingest local .rdvxm/.rdvxz or generate a 2-speaker demo passive packet",
                request_body=_json_body({"demo": {"type": "boolean", "default": True}, "station_id": {"type": "string", "default": "20269901"}, "year": {"type": "integer", "default": 2026}}, example={"demo": True, "station_id": "20269901", "year": 2026}),
                operation_id="ingestLocalPassivePacket",
            )
        },
        "/api/passive/packets/": {
            "get": _op(
                "Passive Always-On Auto-Ingest",
                "List processed packets in the persistent master database & transcript log",
                parameters=[
                    _param("station_id", "query", "string", "Filter by Station ID"),
                    _param("search", "query", "string", "Full-text search across transcripts & labels"),
                ],
                operation_id="listPassivePackets",
            )
        },
        "/api/passive/packets/{packet_id}/": {
            "get": _op("Passive Always-On Auto-Ingest", "Get full sensor, orientation, ENF & transcript detail for a packet", parameters=[_param("packet_id", "path", "integer", "Packet DB ID", required=True)], operation_id="getPassivePacketDetail")
        },
        "/api/passive/packets/{packet_id}/artifact/{kind}/": {
            "get": _op(
                "Passive Always-On Auto-Ingest",
                "Download correlated packet artifact (.rdvxm, .wav, .sensors.json, .transcript.txt, .transcript.json)",
                parameters=[
                    _param("packet_id", "path", "integer", "Packet DB ID", required=True),
                    _param("kind", "path", "string", "Artifact type", required=True, enum=["rdvxm", "wav", "sensors_json", "transcript_txt", "transcript_json"]),
                ],
                response_content_type="application/octet-stream",
                operation_id="downloadPassiveArtifact",
            )
        },
        "/api/passive/runs/": {
            "get": _op("Passive Always-On Auto-Ingest", "List passive ingestion run history", operation_id="listPassiveRuns")
        },

        # ------------------------------------------------------------------
        # 8. Selective Studio & RedPandas
        # ------------------------------------------------------------------
        "/api/selective/discover/": {
            "get": _op(
                "Selective Studio & RedPandas",
                "Browse available local files by date-range preset before extracting",
                parameters=[
                    _param("mode", "query", "string", "`local` or `remote`", default="local", enum=["local", "remote"]),
                    _param("preset", "query", "string", "Date-range preset", default="all", enum=["12h", "1d", "3d", "7d", "1m", "all"]),
                    _param("station_ids", "query", "string", "Optional comma-separated Station IDs"),
                ],
                operation_id="selectiveDiscoverGet",
            ),
            "post": _op(
                "Selective Studio & RedPandas",
                "Discover remote RedVox Cloud or local files without downloading",
                request_body=_json_body({"mode": {"type": "string", "enum": ["local", "remote"]}, "station_ids": {"type": "array", "items": {"type": "string"}}, "preset": {"type": "string"}}),
                operation_id="selectiveDiscoverPost",
            ),
        },
        "/api/selective/pull_remote/": {
            "post": _op(
                "Selective Studio & RedPandas",
                "Selectively download only chosen remote signed URLs",
                request_body=_json_body({"signed_urls": {"type": "array", "items": {"type": "string"}}}, required=["signed_urls"]),
                operation_id="selectivePullRemote",
            )
        },
        "/api/selective/merged_transcript/": {
            "get": _op(
                "Selective Studio & RedPandas",
                "Build unified single diarized transcript for merged audio in a date range",
                parameters=[
                    _param("preset", "query", "string", "Date-range preset", default="all", enum=["12h", "1d", "3d", "7d", "1m", "all"]),
                    _param("format", "query", "string", "`json` or `txt`", default="json", enum=["json", "txt"]),
                ],
                operation_id="getSelectiveMergedTranscript",
            )
        },
        "/api/selective/bundle/": {
            "get": _op(
                "Selective Studio & RedPandas",
                "Download complete selective ZIP64 archive (raw + WAV + sensors + merged + transcript + RedPandas + heatmap + PDF)",
                parameters=[_param("preset", "query", "string", "Date-range preset", default="12h")],
                response_content_type="application/zip",
                operation_id="downloadSelectiveBundle",
            )
        },
        "/api/redpandas/master/": {
            "get": _op(
                "Selective Studio & RedPandas",
                "Build RedPandas master summary table & merged sensor dataset (includes 3D Pose & ENF columns)",
                parameters=[
                    _param("preset", "query", "string", "Date-range preset", default="all"),
                    _param("station_ids", "query", "string", "Optional comma-separated Station IDs"),
                ],
                operation_id="getRedpandasMasterTable",
            )
        },
        "/api/redpandas/export/": {
            "get": _op(
                "Selective Studio & RedPandas",
                "Export RedPandas master or merged sensor table as CSV, Excel (.xlsx), Parquet, or JSON",
                parameters=[
                    _param("preset", "query", "string", "Date-range preset", default="all"),
                    _param("dataset", "query", "string", "`master` or `merged_sensors`", default="master", enum=["master", "merged_sensors"]),
                    _param("format", "query", "string", "Export file format", default="csv", enum=["csv", "xlsx", "parquet", "json"]),
                ],
                response_content_type="application/octet-stream",
                operation_id="exportRedpandas",
            )
        },

        # ------------------------------------------------------------------
        # 9. Holistic PDF Reports & Scientific Exports
        # ------------------------------------------------------------------
        "/api/report/holistic_pdf/": {
            "get": _op(
                "Holistic PDF Reports & Scientific Exports",
                "Generate customizable multi-page Holistic AI Executive PDF Report",
                parameters=[
                    _param("scope", "query", "string", "Report scope", default="overall", enum=["overall", "range", "file"]),
                    _param("preset", "query", "string", "Date-range preset when `scope=range`", default="all"),
                    _param("file_id", "query", "string", "File ID when `scope=file`"),
                    _param("preset_layout", "query", "string", "Optional PDF template layout override", enum=["executive_classic", "scientific_journal", "forensic_dossier", "minimalist_brief", "dark_telemetry"]),
                ],
                response_content_type="application/pdf",
                operation_id="generateHolisticPdfReport",
            )
        },
        "/api/report/export/pdf/": {
            "get": _op("Holistic PDF Reports & Scientific Exports", "Export quick overall PDF report", response_content_type="application/pdf", operation_id="exportQuickPdfReport")
        },
        "/api/analytics/correlation_heatmap/": {
            "get": _op(
                "Holistic PDF Reports & Scientific Exports",
                "Compute sensor or cross-station correlation matrix & PNG heatmap",
                parameters=[
                    _param("preset", "query", "string", "Date-range preset", default="all"),
                    _param("mode", "query", "string", "`sensor` or `cross_station`", default="sensor", enum=["sensor", "cross_station"]),
                    _param("method", "query", "string", "`pearson` or `spearman`", default="pearson", enum=["pearson", "spearman"]),
                    _param("format", "query", "string", "`json` or `png`", default="json", enum=["json", "png"]),
                ],
                operation_id="getCorrelationHeatmap",
            )
        },
        "/api/export/hdf5/": {
            "post": _op("Holistic PDF Reports & Scientific Exports", "Export RedVox data to HDF5", request_body=_json_body({"file_id": {"type": "string"}}), response_content_type="application/octet-stream", operation_id="exportHdf5")
        },
        "/api/export/netcdf/": {
            "post": _op("Holistic PDF Reports & Scientific Exports", "Export RedVox data to NetCDF", request_body=_json_body({"file_id": {"type": "string"}}), response_content_type="application/octet-stream", operation_id="exportNetcdf")
        },
        "/api/export/cloud/": {
            "post": _op("Holistic PDF Reports & Scientific Exports", "Export artifacts to AWS S3 / GCP / Azure cloud bucket", request_body=_json_body({"provider": {"type": "string", "enum": ["aws", "gcp", "azure"]}, "bucket": {"type": "string"}}), operation_id="exportCloud")
        },
        "/api/bulk_process/": {
            "post": _op("Holistic PDF Reports & Scientific Exports", "Bulk process a directory of RedVox files", request_body=_json_body({"directory": {"type": "string"}, "recursive": {"type": "boolean", "default": True}, "format": {"type": "string", "default": "json"}}), operation_id="bulkProcessDir")
        },
        "/api/generate_report/": {
            "post": _op("Holistic PDF Reports & Scientific Exports", "Generate dashboard summary report", request_body=_json_body({"scope": {"type": "string"}}), operation_id="generateDashboardReport")
        },
        "/api/generate_video/": {
            "post": _op("Holistic PDF Reports & Scientific Exports", "Generate scientific waveform/spectrogram MP4 video", request_body=_json_body({"file_id": {"type": "string"}}), operation_id="generateScientificVideo")
        },
        "/api/generate_3d/": {
            "post": _op("Holistic PDF Reports & Scientific Exports", "Generate 3D sensor visualization data", request_body=_json_body({"file_id": {"type": "string"}}), operation_id="generate3dViz")
        },

        # ------------------------------------------------------------------
        # 10. GIS Spatial & KML/KMZ/GMZ
        # ------------------------------------------------------------------
        "/api/gis/spatial_data/": {
            "get": _op(
                "GIS Spatial & KML/KMZ/GMZ",
                "Get 3D geospatial station/event points & tracks",
                parameters=[
                    _param("preset", "query", "string", "Date-range preset", default="all"),
                    _param("include_3d_png", "query", "integer", "Include base64 3D plot PNG (`0` or `1`)", default=0),
                ],
                operation_id="getGisSpatialData",
            )
        },
        "/api/gis/star_polygon/": {
            "post": _op(
                "GIS Spatial & KML/KMZ/GMZ",
                "Build an N-point star polygon & filter matching RedVox captures",
                request_body=_json_body(
                    {
                        "center_lat": {"type": "number", "example": 21.2969},
                        "center_lon": {"type": "number", "example": -157.8171},
                        "outer_radius_km": {"type": "number", "default": 5.0},
                        "inner_radius_km": {"type": "number", "default": 2.5},
                        "points": {"type": "integer", "default": 5},
                    },
                    example={"center_lat": 21.2969, "center_lon": -157.8171, "outer_radius_km": 5.0, "points": 5},
                ),
                operation_id="createGisStarPolygon",
            )
        },
        "/api/gis/kml_export/": {
            "get": _op(
                "GIS Spatial & KML/KMZ/GMZ",
                "Export geospatial tracks & events as KML, KMZ, or GMZ",
                parameters=[
                    _param("preset", "query", "string", "Date-range preset", default="all"),
                    _param("format", "query", "string", "Spatial format", default="kml", enum=["kml", "kmz", "gmz"]),
                ],
                response_content_type="application/octet-stream",
                operation_id="exportGisKml",
            )
        },
        "/api/gis/kml_import/": {
            "post": _op(
                "GIS Spatial & KML/KMZ/GMZ",
                "Import KML/KMZ/GMZ overlays & polygons",
                request_body=_multipart_body({"file": {"type": "string", "format": "binary"}}, required=["file"]),
                operation_id="importGisKml",
            )
        },
        "/api/gis/filter/": {
            "post": _op(
                "GIS Spatial & KML/KMZ/GMZ",
                "Filter geospatial points inside a GeoJSON polygon",
                request_body=_json_body({"polygon": {"type": "object"}}),
                operation_id="filterGisPolygon",
            )
        },

        # ------------------------------------------------------------------
        # 11. ML Studio, YAMNet-521, Voice Forensics & Quantum
        # ------------------------------------------------------------------
        "/api/ml/waveform_yamnet/": {
            "get": _op(
                "ML Studio, YAMNet-521, Voice Forensics & Quantum",
                "Run 521-class YAMNet classification overlay on single file or date-range audio",
                parameters=[
                    _param("file_id", "query", "string", "Optional single catalog file ID"),
                    _param("preset", "query", "string", "Date-range preset when `file_id` omitted", default="all"),
                ],
                operation_id="getWaveformYamnet",
            )
        },
        "/api/ml/analyze_audio/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Check ML audio analyzer runtime status", operation_id="getMlAudioStatus"),
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Classify audio waveform with YAMNet", request_body=_multipart_body({"file": {"type": "string", "format": "binary"}}), operation_id="postMlAudioAnalyze"),
        },
        "/api/ml-studio/status/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Get ONNX Runtime INT8 ML Studio status, models & capabilities", operation_id="getMlStudioStatus")
        },
        "/api/ml-studio/route/": {
            "post": _op(
                "ML Studio, YAMNet-521, Voice Forensics & Quantum",
                "Run 5D Intelligent Model Router (ONNX INT8, Late-Fusion CNN, Activity Graph CNN, AdaBoost/LightGBM)",
                request_body=_json_body(
                    {
                        "task": {"type": "string", "enum": ["environmental_classification", "multi_sensor_fusion", "activity_graph", "voice_verification"]},
                        "enable_escalation": {"type": "boolean", "default": False},
                        "pressure": {"type": "array", "items": {"type": "number"}},
                        "accelerometer": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    },
                    example={"task": "environmental_classification", "enable_escalation": False, "pressure": [101.2, 101.3, 101.1]},
                ),
                operation_id="routeMlInference",
            )
        },
        "/api/ml-studio/dsp_analyze/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Run advanced acoustic/DSP forensics on signal", request_body=_json_body({"sample_rate_hz": {"type": "number", "default": 16000}}), operation_id="mlStudioDspAnalyze")
        },
        "/api/ml-studio/voice/profile/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Enroll speaker voice profile & analyze unmasking/non-accent cues", request_body=_json_body({"profile_name": {"type": "string"}, "file_id": {"type": "string"}}), operation_id="enrollVoiceProfile")
        },
        "/api/ml-studio/voice/profiles/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "List enrolled voice profiles", operation_id="listVoiceProfiles")
        },
        "/api/ml-studio/voice/compare/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Compare & align voice samples across non-accent forensic features", request_body=_json_body({"profile_a": {"type": "string"}, "profile_b": {"type": "string"}}), operation_id="compareVoiceProfiles")
        },
        "/api/ml-studio/corpus/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "List ingested text/transcript corpus documents", operation_id="listCorpusDocuments"),
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Ingest a domain text/transcript corpus document", request_body=_json_body({"title": {"type": "string"}, "content": {"type": "string"}, "domain": {"type": "string"}}), operation_id="ingestCorpusDocument"),
        },
        "/api/ml-studio/corpus/search/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Semantic search across ingested transcript corpus", request_body=_json_body({"query": {"type": "string"}}), operation_id="searchCorpus")
        },
        "/api/ml-studio/corpus/align/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Force-align transcript text against acoustic windows", request_body=_json_body({"transcript": {"type": "string"}, "file_id": {"type": "string"}}), operation_id="alignCorpus")
        },
        "/api/ml-studio/finetune/catalog/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "List open-ended fine-tuning templates, feature presets & trained ONNX artifacts", operation_id="getFinetuneCatalog")
        },
        "/api/ml-studio/finetune/train/": {
            "post": _op(
                "ML Studio, YAMNet-521, Voice Forensics & Quantum",
                "Train & INT8-quantize a custom personalized ONNX model",
                request_body=_json_body(
                    {
                        "model_name": {"type": "string"},
                        "preset_template": {"type": "string", "default": "custom_blank"},
                        "custom_classes": {"type": "array", "items": {"type": "string"}},
                        "generate_demo_training_set": {"type": "boolean", "default": True},
                    },
                    example={"model_name": "Custom Drone Detector", "preset_template": "custom_blank", "custom_classes": ["Drone", "Ambient"], "generate_demo_training_set": True},
                ),
                operation_id="trainFinetunedOnnxModel",
            )
        },
        "/api/ml-studio/plugins/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "List all registered audio transform & feature plugins (including 3D Pose & ENF)", operation_id="listMlPlugins")
        },
        "/api/ml-studio/active_learning/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "List human-in-the-loop active learning review tasks", operation_id="listActiveLearning"),
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Submit verified label for an active learning task", request_body=_json_body({"task_id": {"type": "integer"}, "verified_label": {"type": "string"}}), operation_id="verifyActiveLearning"),
        },
        "/api/ml-studio/drift/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "List MLOps embedding drift (MMD/PSI/ECE) snapshots", operation_id="listMlDrift"),
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Compute new drift snapshot for a deployed model", request_body=_json_body({"model_id": {"type": "string"}}), operation_id="computeMlDrift"),
        },
        "/api/ml-studio/quantum/status/": {
            "get": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Get IBM Qiskit / quantum simulator availability status", operation_id="getQuantumStatus")
        },
        "/api/ml-studio/quantum/kernel_benchmark/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Run Qiskit quantum fidelity kernel SVM benchmark", request_body=_json_body({"n_qubits": {"type": "integer", "default": 4}}), operation_id="runQuantumKernelBenchmark")
        },
        "/api/ml-studio/quantum/array_optimize/": {
            "post": _op(
                "ML Studio, YAMNet-521, Voice Forensics & Quantum",
                "Optimize RedVox multi-sensor array placement using QAOA",
                request_body=_json_body({"budget_k": {"type": "integer", "default": 3}, "p_layers": {"type": "integer", "default": 1}}, example={"budget_k": 3, "p_layers": 1}),
                operation_id="runQuantumArrayOptimize",
            )
        },
        "/api/classify_sensors/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Classify multi-sensor packet anomalies", request_body=_json_body({"file_id": {"type": "string"}}), operation_id="classifySensors")
        },
        "/api/advanced_ml/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Run advanced multi-sensor ML classification", request_body=_json_body({"file_id": {"type": "string"}}), operation_id="runAdvancedMl")
        },
        "/api/advanced_analytics/": {
            "post": _op("ML Studio, YAMNet-521, Voice Forensics & Quantum", "Run spectral/statistical advanced analytics", request_body=_json_body({"file_id": {"type": "string"}}), operation_id="runAdvancedAnalytics")
        },

        # ------------------------------------------------------------------
        # 12. Specialised Model Routing, HuggingFace & Self-RL
        # ------------------------------------------------------------------
        "/api/ml-studio/routing/index/": {
            "get": _op(
                "Specialised Model Routing, HuggingFace & Self-RL",
                "List specialised domain model routing index, policies & RL stats",
                parameters=[
                    _param("domain", "query", "string", "Filter by domain specialty", default="all"),
                    _param("provider", "query", "string", "Filter by provider", default="all"),
                    _param("offline_only", "query", "boolean", "Restrict to offline-capable models"),
                    _param("q", "query", "string", "Search query"),
                ],
                operation_id="getSpecialisedRoutingIndex",
            ),
            "post": _op(
                "Specialised Model Routing, HuggingFace & Self-RL",
                "Enable, disable, pin, or tune a model in the specialised index",
                request_body=_json_body({"model_id": {"type": "string"}, "enabled": {"type": "boolean"}, "pinned": {"type": "boolean"}}, required=["model_id"]),
                operation_id="updateSpecialisedRoutingModel",
            ),
        },
        "/api/ml-studio/routing/huggingface/config/": {
            "get": _op("Specialised Model Routing, HuggingFace & Self-RL", "Get HuggingFace connectivity status & default routing policy", operation_id="getHfConfig"),
            "post": _op(
                "Specialised Model Routing, HuggingFace & Self-RL",
                "Save & verify HuggingFace API token, inference endpoint & RL routing policy",
                request_body=_json_body({"token": {"type": "string"}, "endpoint_url": {"type": "string"}, "ml_routing_policy": {"type": "string"}, "verify": {"type": "boolean", "default": True}}),
                operation_id="saveHfConfig",
            ),
        },
        "/api/ml-studio/routing/huggingface/search/": {
            "get": _op(
                "Specialised Model Routing, HuggingFace & Self-RL",
                "Search live HuggingFace Hub filtered to specialised audio/speech/embedding tags",
                parameters=[
                    _param("q", "query", "string", "Search keywords", example="whisper"),
                    _param("pipeline_tag", "query", "string", "HF pipeline tag", default="audio-classification"),
                    _param("limit", "query", "integer", "Max results", default=12),
                ],
                operation_id="searchHfHub",
            )
        },
        "/api/ml-studio/routing/huggingface/import/": {
            "post": _op(
                "Specialised Model Routing, HuggingFace & Self-RL",
                "Import a HuggingFace Hub repository into the specialised routing index",
                request_body=_json_body({"repo_id": {"type": "string"}, "domain_specialty": {"type": "string", "default": "acoustic_event"}}, required=["repo_id"]),
                operation_id="importHfModel",
            )
        },
        "/api/ml-studio/routing/local/register/": {
            "post": _op(
                "Specialised Model Routing, HuggingFace & Self-RL",
                "Register a local ONNX / safetensors / HF snapshot model for offline routing",
                request_body=_json_body({"local_path": {"type": "string"}, "display_name": {"type": "string"}, "domain_specialty": {"type": "string"}}, required=["local_path"]),
                operation_id="registerLocalModel",
            )
        },
        "/api/ml-studio/routing/execute/": {
            "post": _op(
                "Specialised Model Routing, HuggingFace & Self-RL",
                "Execute memory-augmented Contextual LinUCB self-RL routing (with offline fallback)",
                request_body=_json_body(
                    {
                        "task_domain": {"type": "string", "default": "auto"},
                        "policy": {"type": "string", "enum": ["auto_rl", "offline_first", "huggingface_cloud", "lowest_latency", "highest_accuracy", "cost_saver", "pinned"]},
                        "query_text": {"type": "string"},
                        "file_id": {"type": "string"},
                        "allow_cloud": {"type": "boolean", "default": True},
                    },
                    example={"task_domain": "acoustic_event", "policy": "auto_rl", "query_text": "low frequency engine hum"},
                ),
                operation_id="executeSpecialisedRlRoute",
            )
        },
        "/api/ml-studio/routing/feedback/": {
            "post": _op(
                "Specialised Model Routing, HuggingFace & Self-RL",
                "Submit human-in-the-loop RL reward feedback (-1.0 to +1.0)",
                request_body=_json_body({"decision_uid": {"type": "string"}, "reward": {"type": "number"}, "corrected_label": {"type": "string"}}, required=["decision_uid", "reward"]),
                operation_id="submitRlFeedback",
            )
        },
        "/api/ml-studio/routing/replay/": {
            "post": _op("Specialised Model Routing, HuggingFace & Self-RL", "Run RL experience-replay consolidation over routing history", request_body=_json_body({"limit": {"type": "integer", "default": 200}}), operation_id="runRlReplay")
        },

        # ------------------------------------------------------------------
        # 13. Hybrid Vector Memory (Chroma) & Cloud Sync
        # ------------------------------------------------------------------
        "/api/ml-studio/memory/status/": {
            "get": _op("Hybrid Vector Memory (Chroma) & Cloud Sync", "Get Chroma/SQLite hybrid memory status, tier counts, dirty queue & sync logs", operation_id="getHybridMemoryStatus")
        },
        "/api/ml-studio/memory/upsert/": {
            "post": _op(
                "Hybrid Vector Memory (Chroma) & Cloud Sync",
                "Vectorise and store/update a local hybrid memory record",
                request_body=_json_body({"content_text": {"type": "string"}, "namespace": {"type": "string", "default": "memories"}, "tier": {"type": "string", "default": "episodic"}, "reward_score": {"type": "number", "default": 0.5}, "vector": {"type": "array", "items": {"type": "number"}}, "embedding_space": {"type": "string"}}),
                operation_id="upsertHybridMemory",
            ),
            "delete": _op("Hybrid Vector Memory (Chroma) & Cloud Sync", "Soft-delete (tombstone) a memory record", parameters=[_param("memory_uid", "query", "string", "Memory UID", required=True)], operation_id="deleteHybridMemory"),
        },
        "/api/ml-studio/memory/query/": {
            "post": _op(
                "Hybrid Vector Memory (Chroma) & Cloud Sync",
                "Semantic k-NN cosine recall across hybrid memory tiers (cross-space interoperable)",
                request_body=_json_body({"query_text": {"type": "string"}, "namespace": {"type": "string"}, "top_k": {"type": "integer", "default": 8}}, example={"query_text": "infrasound pressure anomaly", "top_k": 5}),
                operation_id="queryHybridMemory",
            )
        },
        "/api/ml-studio/memory/consolidate/": {
            "post": _op("Hybrid Vector Memory (Chroma) & Cloud Sync", "Run elastic memory deduplication, promotion & archive spillover", request_body=_json_body({"max_local_memories": {"type": "integer", "default": 2500}, "prune_offloaded_content": {"type": "boolean", "default": False}}), operation_id="consolidateHybridMemory")
        },
        "/api/ml-studio/memory/sync/targets/": {
            "get": _op("Hybrid Vector Memory (Chroma) & Cloud Sync", "List configured cloud sync backends (same or separate ecosystem)", operation_id="listMemorySyncTargets"),
            "post": _op(
                "Hybrid Vector Memory (Chroma) & Cloud Sync",
                "Create or update a cloud vector sync backend (RedVox peer, Pinecone, Qdrant, Chroma HTTP, Middleware)",
                request_body=_json_body({"name": {"type": "string"}, "provider": {"type": "string", "enum": ["redvox_peer_direct", "pinecone_rest", "qdrant_rest", "chroma_http", "generic_middleware_webhook"]}, "ecosystem_mode": {"type": "string", "enum": ["same_ecosystem", "separate_ecosystem"]}, "endpoint_url": {"type": "string"}, "sync_mode": {"type": "string", "enum": ["vectors_only", "full_memory"]}, "sync_direction": {"type": "string", "enum": ["bidirectional", "push_only", "pull_only"]}, "vector_encoding": {"type": "string", "enum": ["float32", "int8_quantized"]}}, required=["name", "endpoint_url"]),
                operation_id="upsertMemorySyncTarget",
            ),
            "delete": _op("Hybrid Vector Memory (Chroma) & Cloud Sync", "Delete a cloud sync target", parameters=[_param("id", "query", "integer", "Target ID", required=True)], operation_id="deleteMemorySyncTarget"),
        },
        "/api/ml-studio/memory/sync/run/": {
            "post": _op("Hybrid Vector Memory (Chroma) & Cloud Sync", "Run manual or offline-to-online reconnect delta sync", request_body=_json_body({"target_id": {"type": "integer"}, "force_full": {"type": "boolean", "default": False}}), operation_id="runMemorySync")
        },
        "/api/ml-studio/memory/sync/receive/": {
            "post": _op("Hybrid Vector Memory (Chroma) & Cloud Sync", "Symmetric peer-to-peer RVX-VEC/1.0 sync receiver (HMAC-SHA256 optional)", request_body=_json_body({"schema": {"type": "string", "default": "rvx-vec/1.0"}, "sync_mode": {"type": "string"}, "items": {"type": "array", "items": {"type": "object"}}}), operation_id="receiveMemorySyncEnvelope")
        },
        "/api/ml-studio/memory/export/": {
            "get": _op(
                "Hybrid Vector Memory (Chroma) & Cloud Sync",
                "Export interoperable vector bundle (RVX-VEC JSON, JSONL.GZ, Parquet, Pinecone, Qdrant, Chroma)",
                parameters=[
                    _param("format", "query", "string", "Export format", default="rvx_json", enum=["rvx_json", "jsonl_gz", "parquet", "pinecone", "qdrant", "chroma"]),
                    _param("sync_mode", "query", "string", "`vectors_only` or `full_memory`", default="vectors_only", enum=["vectors_only", "full_memory"]),
                    _param("vector_encoding", "query", "string", "`float32` or `int8_quantized`", default="float32", enum=["float32", "int8_quantized"]),
                ],
                response_content_type="application/octet-stream",
                operation_id="exportHybridMemoryBundle",
            )
        },
        "/api/ml-studio/memory/import/": {
            "post": _op("Hybrid Vector Memory (Chroma) & Cloud Sync", "Import an air-gapped RVX-VEC, Pinecone, Qdrant, or Chroma vector bundle", request_body=_json_body({"items": {"type": "array", "items": {"type": "object"}}}), operation_id="importHybridMemoryBundle")
        },
        # ------------------------------------------------------------------
        # Mobile Device USB & Wireless Auto-Sync (Android ADB, WebUSB & iOS)
        # ------------------------------------------------------------------
        "/api/devices/status/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Get device sync capabilities, watcher state, config, devices & recent runs", operation_id="getDeviceSyncStatus")
        },
        "/api/devices/config/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Get mobile device sync configuration", operation_id="getDeviceSyncConfig"),
            "post": _op(
                "Mobile Device USB & Wireless Sync",
                "Update mobile device sync configuration, paths, and safety settings",
                request_body=_json_body({
                    "enabled": {"type": "boolean"},
                    "auto_pull_on_connect": {"type": "boolean"},
                    "auto_ingest_into_passive": {"type": "boolean"},
                    "delete_after_verified_pull": {"type": "boolean", "default": False},
                    "min_file_age_seconds": {"type": "integer", "default": 25},
                    "include_rdvxz": {"type": "boolean", "default": True},
                    "ios_enabled": {"type": "boolean", "default": True},
                    "custom_extract_root": {"type": "string"},
                    "android_remote_paths": {"type": "array", "items": {"type": "string"}},
                    "ios_bundle_ids": {"type": "array", "items": {"type": "string"}},
                    "watch_folders": {"type": "array", "items": {"type": "string"}},
                }),
                operation_id="updateDeviceSyncConfig",
            ),
        },
        "/api/devices/scan/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Scan server-attached Android (ADB) and iOS devices without pulling files", operation_id="scanConnectedDevices")
        },
        "/api/devices/sync/": {
            "post": _op(
                "Mobile Device USB & Wireless Sync",
                "Trigger extraction & passive ingest for one or all connected devices and watch folders",
                request_body=_json_body({"device_uid": {"type": "string"}, "delete_after_verified_pull": {"type": "boolean"}}),
                operation_id="syncConnectedDevices",
            )
        },
        "/api/devices/item/{device_id}/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Get a single registered mobile device", parameters=[_param("device_id", "path", "integer", "Device ID")], operation_id="getMobileDevice"),
            "patch": _op("Mobile Device USB & Wireless Sync", "Rename a device or update its auto-sync / delete override", parameters=[_param("device_id", "path", "integer", "Device ID")], request_body=_json_body({"friendly_name": {"type": "string"}, "auto_sync": {"type": "boolean"}, "delete_after_pull_override": {"type": "string", "enum": ["inherit", "true", "false"]}}), operation_id="updateMobileDevice"),
            "delete": _op("Mobile Device USB & Wireless Sync", "Remove a device from the registry (keeps files on disk)", parameters=[_param("device_id", "path", "integer", "Device ID")], operation_id="deleteMobileDevice"),
        },
        "/api/devices/item/{device_id}/archive/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Download a device's raw extracted packet folder as a ZIP archive", parameters=[_param("device_id", "path", "integer", "Device ID")], response_content_type="application/zip", operation_id="downloadDeviceArchiveZip")
        },
        "/api/devices/files/": {
            "get": _op("Mobile Device USB & Wireless Sync", "List extracted mobile device files with optional filters", parameters=[_param("device_uid", "query", "string"), _param("platform", "query", "string"), _param("status", "query", "string"), _param("q", "query", "string"), _param("limit", "query", "integer", default=100)], operation_id="listDeviceExtractedFiles")
        },
        "/api/devices/wifi/connect/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Connect an Android device via ADB over Wi-Fi (host:port)", request_body=_json_body({"target": {"type": "string", "example": "192.168.1.42:5555"}}, required=["target"]), operation_id="connectAdbWifi")
        },
        "/api/devices/wifi/disconnect/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Disconnect and forget an ADB over Wi-Fi target", request_body=_json_body({"target": {"type": "string"}}, required=["target"]), operation_id="disconnectAdbWifi")
        },
        "/api/devices/check_hashes/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Pre-transfer deduplication check for WebUSB ADB, browser folder picker & host bridge", request_body=_json_body({"device_uid": {"type": "string"}, "items": {"type": "array", "items": {"type": "object"}}}, required=["items"]), operation_id="checkExistingDeviceFiles")
        },
        "/api/devices/upload/": {
            "post": _op(
                "Mobile Device USB & Wireless Sync",
                "Upload .rdvxm/.rdvxz files from WebUSB ADB, browser folder, iPhone Safari Files app, Apple Shortcuts, or Host Bridge",
                request_body=_multipart_body({
                    "files": {"type": "string", "format": "binary"},
                    "platform": {"type": "string", "enum": ["auto", "android", "ios"]},
                    "serial": {"type": "string"},
                    "transport": {"type": "string"},
                    "manufacturer": {"type": "string"},
                    "model": {"type": "string"},
                    "friendly_name": {"type": "string"},
                }, required=["files"]),
                operation_id="uploadDevicePackets",
            )
        },
        "/api/devices/mark_deleted/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Record that WebUSB or Host Bridge deleted server-verified remote files", request_body=_json_body({"device_uid": {"type": "string"}, "remote_paths": {"type": "array", "items": {"type": "string"}}}, required=["device_uid", "remote_paths"]), operation_id="markDeviceFilesDeleted")
        },
        "/api/devices/agent/download/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Download pre-configured pure-Python Host USB Auto-Sync Bridge (ZIP or .py)", parameters=[_param("format", "query", "string", default="zip", enum=["zip", "py"])], response_content_type="application/zip", operation_id="downloadHostUsbBridge")
        },
        "/api/devices/autolaunch/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Get OS auto-launch watcher installation & running status", operation_id="getDeviceAutolaunchStatus"),
            "post": _op("Mobile Device USB & Wireless Sync", "Install or uninstall OS logon auto-launch watcher (RedVox Android devices only)", request_body=_json_body({"action": {"type": "string", "enum": ["install", "uninstall", "status"]}, "mode": {"type": "string", "enum": ["auto", "local", "docker"]}, "open_browser": {"type": "boolean", "default": True}}), operation_id="manageDeviceAutolaunch"),
        },
        "/api/devices/fs/browse/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Browse local/mapped server drives, folders and .rdvxm files (local/Docker only)", parameters=[_param("path", "query", "string", "Directory path (blank lists drives on Windows)")], operation_id="browseServerFilesystem")
        },
        "/api/devices/library/import/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Recursively move, copy, or scan-in-place local .rdvxm/.rdvxz folders or files with chronological per-device hierarchy & renamed-file deduplication", request_body=_json_body({"source_paths": {"type": "array", "items": {"type": "string"}}, "mode": {"type": "string", "enum": ["move", "copy", "scan_in_place"], "default": "move"}, "dry_run": {"type": "boolean", "default": False}, "recursive": {"type": "boolean", "default": True}, "delete_duplicate_sources": {"type": "boolean", "default": False}}, required=["source_paths"]), operation_id="importFilesystemPackets")
        },
        "/api/devices/library/sources/": {
            "get": _op("Mobile Device USB & Wireless Sync", "List registered scan-in-place external library folders", operation_id="listExternalLibrarySources"),
            "post": _op("Mobile Device USB & Wireless Sync", "Register or update an external scan-in-place library folder", request_body=_json_body({"root_path": {"type": "string"}, "label": {"type": "string"}, "recursive": {"type": "boolean", "default": True}}, required=["root_path"]), operation_id="upsertExternalLibrarySource"),
        },
        "/api/devices/library/sources/{source_id}/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Rescan a registered external library folder", parameters=[_param("source_id", "path", "integer", "Source ID")], operation_id="rescanExternalLibrarySource"),
            "delete": _op("Mobile Device USB & Wireless Sync", "Unregister an external library folder (keeps files on disk)", parameters=[_param("source_id", "path", "integer", "Source ID")], operation_id="deleteExternalLibrarySource"),
        },
        "/api/devices/registry/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Get unified device registry with fixed persistent colour codes & friendly names", operation_id="getUnifiedDeviceRegistry")
        },
        "/api/devices/registry/{device_id}/": {
            "patch": _op("Mobile Device USB & Wireless Sync", "Update a device's friendly display name and/or fixed calendar hex colour", parameters=[_param("device_id", "path", "integer", "Device ID")], request_body=_json_body({"friendly_name": {"type": "string"}, "color_hex": {"type": "string", "example": "#2563eb"}}), operation_id="updateDeviceAppearance")
        },
        "/api/calendar/data/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Get colour-coded device availability calendar (month/week/day) with 24h swimlanes & overlaps", parameters=[_param("view", "query", "string", default="month", enum=["month", "week", "day"]), _param("year", "query", "integer"), _param("month", "query", "integer"), _param("date", "query", "string"), _param("stations", "query", "string"), _param("device_name", "query", "string")], operation_id="getDeviceCalendarData")
        },
        "/api/calendar/compare/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Side-by-side comparison & analytics of overlapping devices with per-device timestamp offset (ms) & FFT auto-align", request_body=_json_body({"stations": {"type": "array", "items": {"type": "string"}}, "start_s": {"type": "number"}, "end_s": {"type": "number"}, "offsets_ms": {"type": "object"}, "auto_align": {"type": "boolean", "default": False}}, required=["stations", "start_s", "end_s"]), operation_id="compareOverlappingDevices")
        },
        "/api/workspace/state/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Get unified workspace ingest revision, counts, registered devices, available dates & recent clickable files", parameters=[_param("light", "query", "boolean", "Return revision and counts only", default=False), _param("refresh", "query", "boolean", "Force rescan of audio catalog", default=False), _param("limit", "query", "integer", "Max recent files to return", default=40)], operation_id="getWorkspaceState")
        },
        "/api/workspace/inspect_bundle/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Inspect a single file, multi-file group, or date range (metadata, sensors, waveform peaks, transcript, exports & tab deep links)", parameters=[_param("file_ids", "query", "string", "Comma-separated catalog file IDs"), _param("packet_ids", "query", "string", "Comma-separated ProcessedPacket IDs"), _param("extracted_ids", "query", "string", "Comma-separated ExtractedDeviceFile IDs"), _param("filename", "query", "string", "Exact filename or canonical stem"), _param("sample", "query", "string", "Bundled sample filename"), _param("stations", "query", "string", "Comma-separated station IDs"), _param("date", "query", "string", "UTC date (YYYY-MM-DD or YYYY-MM)"), _param("start", "query", "string", "Start epoch or ISO-8601 UTC"), _param("end", "query", "string", "End epoch or ISO-8601 UTC"), _param("latest", "query", "integer", "Return newest N files when no explicit selector is supplied")], operation_id="inspectWorkspaceBundle"),
            "post": _op("Mobile Device USB & Wireless Sync", "Inspect a single file, multi-file group, or date range via JSON body", request_body=_json_body({"file_ids": {"type": "array", "items": {"type": "string"}}, "packet_ids": {"type": "array", "items": {"type": "integer"}}, "extracted_ids": {"type": "array", "items": {"type": "integer"}}, "filename": {"type": "string"}, "stations": {"type": "array", "items": {"type": "string"}}, "date": {"type": "string"}, "latest": {"type": "integer"}}), operation_id="inspectWorkspaceBundlePost"),
        },
        "/api/analysis/spl_validate/": {
            "get": _op("Interactive 2D/3D Signal Analysis", "Forensic kPa <-> Pa <-> dB SPL (re 20 uPa) conversion, 50-digit Decimal mathematical proof, 8-point ISO 1683 / IEC 61672-1 validation suite, and legal admissibility certificate (JSON or court-ready PDF via format=pdf)", parameters=[_param("value", "query", "number", "Pressure or SPL numeric value to convert & validate (e.g. 0.001 kPa = 93.9794 dB SPL)"), _param("unit", "query", "string", "Input unit", default="kPa", enum=["kPa", "Pa", "uPa", "hPa", "dB_SPL"]), _param("context_mode", "query", "string", "Acoustic context", default="dynamic_acoustic_rms", enum=["dynamic_acoustic_rms", "static_reference"]), _param("calibration_offset_db", "query", "number", "Optional traceable IEC 60942 calibration offset (dB)", default=0.0), _param("expanded_uncertainty_db", "query", "number", "Optional expanded uncertainty +/-U (dB, k=2 GUM)"), _param("session_id", "query", "string", "Optional Signal Analysis session_id to attach measured barometer series"), _param("format", "query", "string", "Output format", default="json", enum=["json", "pdf"])], operation_id="validateKpaToDbSpl"),
            "post": _op("Interactive 2D/3D Signal Analysis", "Forensic kPa <-> dB SPL conversion, mathematical validation & legal admissibility certificate via JSON payload", request_body=_json_body({"value": {"type": "number", "example": 0.001}, "unit": {"type": "string", "default": "kPa"}, "context_mode": {"type": "string", "default": "dynamic_acoustic_rms"}, "calibration_offset_db": {"type": "number", "default": 0.0}, "expanded_uncertainty_db": {"type": "number"}, "calibrator_model": {"type": "string"}, "calibration_certificate_id": {"type": "string"}, "session_id": {"type": "string"}, "format": {"type": "string", "default": "json"}}), operation_id="validateKpaToDbSplPost"),
        },
        "/api/analysis/spl_png/": {
            "get": _op("Interactive 2D/3D Signal Analysis", "Export standalone high-DPI PNG of the Barometric Pressure (kPa) & Acoustic Sound Pressure Level (dB SPL re 20 uPa) chart", parameters=[_param("session_id", "query", "string", "Analysis session ID", required=True), _param("file_index", "query", "integer", "File index within session", default=0)], operation_id="exportPressureSplPng"),
        },
        "/api/analysis/statistical_runtimes/": {
            "get": _op("Interactive 2D/3D Signal Analysis", "Inspect available statistical execution runtimes (Python SciPy, Native R `Rscript`, Native Julia `julia`)", operation_id="getStatisticalRuntimes"),
        },
        "/api/analysis/statistical_suite/": {
            "get": _op("Interactive 2D/3D Signal Analysis", "Run Advanced Multi-Stream Statistical & Cross-Correlation Suite (Pearson/Spearman/Kendall + BH FDR + Time-Lagged CCF + Welch Coherence + Granger Causality + SVD PCA + Koopman VAMP + CUSUM Change-Points + Mahalanobis Anomalies + Native R/dplyr & Julia execution + `.R`/`.jl`/`.csv`/`.zip` reproducible exports)", parameters=[_param("session_id", "query", "string", "Optional Signal Analysis session ID"), _param("packet_ids", "query", "string", "Comma-separated ProcessedPacket IDs"), _param("file_ids", "query", "string", "Comma-separated catalog file IDs"), _param("latest", "query", "integer", "Analyze newest N files", default=2), _param("engine", "query", "string", "Statistical runtime engine", default="auto", enum=["auto", "python", "r", "julia"]), _param("export", "query", "string", "Export format", default="json", enum=["json", "zip", "r", "julia", "csv"])], operation_id="runAdvancedStatisticalSuite"),
            "post": _op("Interactive 2D/3D Signal Analysis", "Run Advanced Multi-Stream Statistical & Cross-Correlation Suite via JSON or multipart `.rdvxm` upload", request_body=_json_body({"session_id": {"type": "string"}, "packet_ids": {"type": "array", "items": {"type": "integer"}}, "file_ids": {"type": "array", "items": {"type": "string"}}, "engine": {"type": "string", "default": "auto"}, "export": {"type": "string", "default": "json"}}), operation_id="runAdvancedStatisticalSuitePost"),
        },
        "/api/analysis/enf_validate/": {
            "get": _op("Interactive 2D/3D Signal Analysis", "UK Metropolitan Police (Cooper 2008/2009) / Grigoras / ENFSI FSAAWG / CrimPR Part 19 ENF Forensic Validation Certificate (6-point accuracy & splice suite, MUSIC subspace cross-check, Hilbert phase continuity, optional National Grid reference matching; JSON or PDF via format=pdf)", parameters=[_param("nominal_hz", "query", "number", "Nominal mains grid frequency (50 UK/EU or 60 US)", default=50), _param("packet_ids", "query", "string", "Optional ProcessedPacket ID"), _param("file_ids", "query", "string", "Optional catalog file ID"), _param("format", "query", "string", "Output format", default="json", enum=["json", "pdf"])], operation_id="validateUkForensicEnf"),
            "post": _op("Interactive 2D/3D Signal Analysis", "Validate ENF & match against supplied UK/EU/US reference grid ENF array (NCC, RMSE, empirical FMR, ENFSI Likelihood Ratio)", request_body=_json_body({"nominal_hz": {"type": "number", "default": 50}, "reference_enf_hz": {"type": "array", "items": {"type": "number"}}, "format": {"type": "string", "default": "json"}}), operation_id="validateUkForensicEnfPost"),
        },
        "/api/analysis/forecast/": {
            "get": _op("Interactive 2D/3D Signal Analysis", "Open-Weights Multi-Horizon Time-Series Forecasting (Amazon Chronos-Bolt [Apache-2.0] + Distribution-Free Split-Conformal 80%/95% Prediction Intervals, Rolling-Origin Backtesting & UK/International Legal Admissibility Disclosure)", parameters=[_param("stream", "query", "string", "Optional sensor/audio stream name"), _param("horizon", "query", "integer", "Forecast horizon steps", default=20), _param("packet_ids", "query", "string", "Optional ProcessedPacket IDs"), _param("latest", "query", "integer", "Use newest N files", default=2)], operation_id="forecastRedvoxTimeSeries"),
            "post": _op("Interactive 2D/3D Signal Analysis", "Forecast custom numeric time-series or RedVox sensor stream with Chronos-Bolt / Split-Conformal intervals", request_body=_json_body({"values": {"type": "array", "items": {"type": "number"}}, "stream": {"type": "string"}, "horizon": {"type": "integer", "default": 20}}), operation_id="forecastRedvoxTimeSeriesPost"),
        },
        "/api/ml-studio/tfr_vamp/": {
            "get": _op("ML Studio (ONNX INT8, Fine-Tuning & Quantum)", "Autonomous Signal-Adaptive Fan-Chirp Transform (FChT), QMUL Vamp-parity Audio Extractors (pYIN F0, Onsets, 12-Bin Chroma) & Koopman VAMP Dynamical Regime Decomposition", parameters=[_param("file_id", "query", "string", "Optional catalog file ID")], operation_id="runAutonomousTfrVamp"),
            "post": _op("ML Studio (ONNX INT8, Fine-Tuning & Quantum)", "Run Autonomous FChT + Dual VAMP analysis on a catalog file or inline audio samples", request_body=_json_body({"file_id": {"type": "string"}, "sample_rate": {"type": "number", "default": 16000}}), operation_id="runAutonomousTfrVampPost"),
        },
        "/api/ml-studio/cloud_gpu/config/": {
            "get": _op("ML Studio (ONNX INT8, Fine-Tuning & Quantum)", "Get Modal Serverless GPU & DigitalOcean GPU Droplet configuration, GPU catalogs, recipes & recent training jobs (secrets masked)", operation_id="getCloudGpuConfig"),
            "post": _op("ML Studio (ONNX INT8, Fine-Tuning & Quantum)", "Save Modal Serverless GPU & DigitalOcean GPU Droplet credentials and defaults", request_body=_json_body({"default_provider": {"type": "string", "enum": ["modal_serverless_gpu", "digitalocean_gpu_droplet"]}, "modal_endpoint_url": {"type": "string"}, "modal_default_gpu": {"type": "string"}, "do_default_gpu_slug": {"type": "string"}, "do_max_ttl_minutes": {"type": "integer", "default": 90}}), operation_id="saveCloudGpuConfig"),
        },
        "/api/ml-studio/cloud_gpu/launch/": {
            "post": _op("ML Studio (ONNX INT8, Fine-Tuning & Quantum)", "Launch or dry-run validate a cloud GPU fine-tuning job on Modal Serverless GPU ($0 idle) or DigitalOcean GPU Droplet (auto-destroy TTL watchdog)", request_body=_json_body({"provider": {"type": "string", "enum": ["modal_serverless_gpu", "digitalocean_gpu_droplet"]}, "model_name": {"type": "string"}, "recipe": {"type": "string"}, "gpu": {"type": "string"}, "classes": {"type": "array", "items": {"type": "string"}}, "epochs": {"type": "integer", "default": 30}, "dry_run": {"type": "boolean", "default": False}}), operation_id="launchCloudGpuJob"),
        },
        "/api/ml-studio/cloud_gpu/blueprint/": {
            "get": _op("ML Studio (ONNX INT8, Fine-Tuning & Quantum)", "Download ready-to-deploy Modal Serverless GPU trainer (.py) & DigitalOcean auto-destroy cloud-init (.yaml) ZIP bundle", parameters=[_param("gpu", "query", "string", "Target Modal GPU", default="L4"), _param("recipe", "query", "string", "Training recipe", default="audio_classifier_onnx")], response_content_type="application/zip", operation_id="downloadCloudGpuBlueprint"),
        },
        "/api/ml-studio/cloud_gpu/callback/": {
            "post": _op("ML Studio (ONNX INT8, Fine-Tuning & Quantum)", "Receive signed INT8 ONNX model artifact from Modal or DigitalOcean and hot-register into live CPU ModelRouter", request_body=_json_body({"job_id": {"type": "string"}, "model_name": {"type": "string"}, "provider": {"type": "string"}, "onnx_b64": {"type": "string"}, "onnx_sha256": {"type": "string"}}, required=["onnx_b64"]), operation_id="ingestCloudGpuOnnxCallback"),
        },
        "/api/devices/one_click_extract/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Conflict-free one-click extraction across one or multiple connected RedVox Android/iOS devices with strict per-device folder isolation", request_body=_json_body({"device_uid": {"type": "string"}, "serial": {"type": "string"}, "delete_after_verified_pull": {"type": "boolean", "default": False}}), operation_id="oneClickExtractDevices"),
        },
        "/api/devices/forensic_audit/": {
            "get": _op("Mobile Device USB & Wireless Sync", "Run forensic device identity integrity audit comparing every extracted .rdvxm/.rdvxz protobuf header (Make, Model, Station ID) against folder isolation and DB records, plus physical USB diagnostics", parameters=[_param("verify_disk", "query", "boolean", "Parse every on-disk packet protobuf header", default=True)], operation_id="runForensicDeviceAudit"),
        },
        "/api/devices/adb/release/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Silently pause background ADB tracking and release USB interfaces for Browser WebUSB", request_body=_json_body({"pause_seconds": {"type": "integer", "default": 120}}), operation_id="releaseAdbUsbLock"),
        },
        "/api/devices/adb/resume/": {
            "post": _op("Mobile Device USB & Wireless Sync", "Resume background ADB tracking after Browser WebUSB session completes", operation_id="resumeAdbUsbLock"),
        },
        "/api/enhancer/ai_enhance/": {
            "post": _op("Audio Enhancer & Plugins", "Run AI/ML Specialised Audio Enhancement with Contextual LinUCB Reinforcement Learning, ONNX Neural ERB models, HF Cloud fallback, and Hybrid Vector Memory", request_body=_json_body({"file_ids": {"type": "array", "items": {"type": "string"}}, "packet_ids": {"type": "array", "items": {"type": "integer"}}, "goal_prompt": {"type": "string"}, "mission_profile": {"type": "string", "default": "auto_ai_rl"}, "model_id": {"type": "string"}, "rl_auto_optimize": {"type": "boolean", "default": True}}), operation_id="runAiRlAudioEnhancement"),
        },
        "/api/enhancer/rl_feedback/": {
            "post": _op("Audio Enhancer & Plugins", "Submit Human-in-the-Loop RLHF feedback (-1.0..+1.0 + critique) to update the audio enhancement RL policy & Hybrid Memory", request_body=_json_body({"decision_uid": {"type": "string"}, "reward": {"type": "number", "example": 1.0}, "critique": {"type": "string", "example": "excellent_clarity"}}, required=["decision_uid", "reward"]), operation_id="submitEnhancerRlFeedback"),
        },
        "/api/enhancer/rl_status/": {
            "get": _op("Audio Enhancer & Plugins", "Get Specialised Audio Enhancement ML models, Contextual LinUCB RL policy metrics, mission profiles, and recent RL episodes", operation_id="getEnhancerRlStatus"),
        },
    }

    return {
        "openapi": "3.0.3",
        "info": {
            "title": "RedVox SDK & Scientific Platform API",
            "version": str(getattr(redvox, "VERSION", "3.2.0")),
            "description": (
                "Complete interactive OpenAPI 3.0.3 specification for the RedVox Python SDK Web Platform — "
                "covering Interactive 2D/3D Signal Analysis, 3D Smartphone AHRS Orientation, Electric Network Frequency (ENF) Forensics, "
                "Standalone DSP Audio Enhancer, Continuous & Multi-Device Sync, Passive Auto-Ingest, Selective RedPandas Extraction, "
                "Customizable AI Executive PDF Reports, 3D GIS/KML, ONNX INT8 ML Studio, Voice Forensics, Qiskit Quantum Optimization, "
                "and User Profile / Settings / 2FA.\n\n"
                "**Ready to use out of the box:** Click **Try it out** on any operation immediately — no Basic Auth or Django Login gate required! "
                "Optional RedVox Cloud tokens can be supplied via **Authorize** (`X-RedVox-Auth-Token` or `Bearer`) or configured persistently in `/settings/`."
            ),
            "contact": {"name": "RedVox Python SDK", "url": "https://github.com/JayM3141/redvox-python-sdk"},
            "license": {"name": "Apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0"},
        },
        "servers": [
            {"url": server_url, "description": "Active RedVox Platform Server"},
        ],
        "tags": tags,
        "paths": paths,
        "components": {
            "securitySchemes": {
                "RedVoxTokenAuth": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-RedVox-Auth-Token",
                    "description": "Optional RedVox Cloud v2 authentication token (also auto-loaded from saved Profile Settings).",
                },
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "bearerFormat": "JWT",
                    "description": "Optional Bearer token for API clients.",
                },
            }
        },
        # Explicitly open by default so Swagger UI never prompts for Basic Auth!
        "security": [],
    }


@require_GET
@xframe_options_sameorigin
def openapi_schema_view(request, format: str = ".json"):
    """Serve live OpenAPI 3.0.3 spec as `/swagger.json` or `/swagger.yaml`."""
    spec = build_openapi_spec(request)
    fmt = (format or ".json").lower()
    if fmt == ".yaml":
        body = yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)
        resp = HttpResponse(body, content_type="application/yaml; charset=utf-8")
        resp["Access-Control-Allow-Origin"] = "*"
        return resp
    resp = JsonResponse(spec, json_dumps_params={"indent": 2})
    resp["Access-Control-Allow-Origin"] = "*"
    return resp


@require_GET
@xframe_options_sameorigin
def swagger_ui_view(request):
    """Render ready-to-use interactive Swagger UI 5.x with all 60+ RedVox operations (no Basic Auth / 404 login)."""
    spec = build_openapi_spec(request)
    op_count = sum(len(methods) for methods in spec["paths"].values())
    return render(request, "viewer/swagger_ui.html", {
        "openapi_version": spec["info"]["version"],
        "operation_count": op_count,
        "tag_count": len(spec["tags"]),
        "spec_url": "/swagger.json",
    })


@require_GET
@xframe_options_sameorigin
def redoc_ui_view(request):
    """Render interactive ReDoc documentation backed by `/swagger.json`."""
    return render(request, "viewer/redoc.html", {
        "spec_url": "/swagger.json",
    })
