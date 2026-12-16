"""
Catalog of Appearance Themes, 10-Language UI Translations, 5 Distinct PDF Report Preset
Layouts, Full Granular PDF Document Customisation Schema, RedVox Defaults, and a
Pure-Python RFC 6238 TOTP Two-Factor Authentication (2FA) Engine.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote


# ---------------------------------------------------------------------------------------------
# 1. Appearance & Colour Customisation Presets
# ---------------------------------------------------------------------------------------------

APPEARANCE_PRESETS: Dict[str, Dict[str, Any]] = {
    "classic": {
        "id": "classic",
        "name": "RedVox Classic",
        "description": "Deep navy navigation with signature crimson accents on crisp light canvas.",
        "dark_mode": False,
        "primary_color": "#1a2744",
        "accent_color": "#e84855",
        "surface_color": "#f0f2f8",
        "card_bg": "#ffffff",
        "text_color": "#111827",
        "muted_color": "#64748b",
        "border_color": "#e2e8f0",
    },
    "midnight": {
        "id": "midnight",
        "name": "Midnight Telemetry (Dark)",
        "description": "Full dark scientific console with glowing cyan & rose highlights.",
        "dark_mode": True,
        "primary_color": "#090f1d",
        "accent_color": "#38bdf8",
        "surface_color": "#0f172a",
        "card_bg": "#1e293b",
        "text_color": "#f1f5f9",
        "muted_color": "#94a3b8",
        "border_color": "#334155",
    },
    "slate": {
        "id": "slate",
        "name": "Scientific Slate",
        "description": "Neutral laboratory charcoal and cobalt blue for long analytical sessions.",
        "dark_mode": False,
        "primary_color": "#1e293b",
        "accent_color": "#2563eb",
        "surface_color": "#f8fafc",
        "card_bg": "#ffffff",
        "text_color": "#0f172a",
        "muted_color": "#64748b",
        "border_color": "#cbd5e1",
    },
    "oceanic": {
        "id": "oceanic",
        "name": "Oceanic Indigo",
        "description": "Deep marine indigo with vivid turquoise accents suited to acoustics & oceanography.",
        "dark_mode": False,
        "primary_color": "#0f2942",
        "accent_color": "#0d9488",
        "surface_color": "#ecfeff",
        "card_bg": "#ffffff",
        "text_color": "#0f172a",
        "muted_color": "#475569",
        "border_color": "#bae6fd",
    },
    "forest": {
        "id": "forest",
        "name": "Field Lab Forest",
        "description": "Low-glare evergreen palette ideal for outdoor geophysical field deployments.",
        "dark_mode": True,
        "primary_color": "#0b241c",
        "accent_color": "#22c55e",
        "surface_color": "#0f1f1a",
        "card_bg": "#162d26",
        "text_color": "#ecfdf5",
        "muted_color": "#86efac",
        "border_color": "#1f4538",
    },
    "high_contrast": {
        "id": "high_contrast",
        "name": "High-Contrast Accessibility",
        "description": "WCAG AAA high-contrast monochrome & amber focus rings for maximum legibility.",
        "dark_mode": True,
        "primary_color": "#000000",
        "accent_color": "#facc15",
        "surface_color": "#0a0a0a",
        "card_bg": "#171717",
        "text_color": "#ffffff",
        "muted_color": "#d4d4d8",
        "border_color": "#52525b",
    },
    "custom": {
        "id": "custom",
        "name": "Custom Palette",
        "description": "Define your own exact brand colors, dark/light canvas, density & typography.",
        "dark_mode": False,
        "primary_color": "#1a2744",
        "accent_color": "#e84855",
        "surface_color": "#f0f2f8",
        "card_bg": "#ffffff",
        "text_color": "#111827",
        "muted_color": "#64748b",
        "border_color": "#e2e8f0",
    },
}

DEFAULT_APPEARANCE: Dict[str, Any] = {
    "theme_preset": "classic",
    "dark_mode": False,
    "primary_color": "#1a2744",
    "accent_color": "#e84855",
    "surface_color": "#f0f2f8",
    "card_bg": "#ffffff",
    "text_color": "#111827",
    "muted_color": "#64748b",
    "border_color": "#e2e8f0",
    "density": "comfortable",  # comfortable | compact | spacious
    "font_scale": 1.0,
    "border_radius_px": 10,
    "table_align": "center",  # center | left | right
    "default_chart_colorscale": "Viridis",
}


# ---------------------------------------------------------------------------------------------
# 2. Multi-Language Support (10 Languages + RTL + Timezones)
# ---------------------------------------------------------------------------------------------

SUPPORTED_LANGUAGES: List[Dict[str, Any]] = [
    {"code": "en-GB", "name": "English (UK)", "native": "English (UK)", "dir": "ltr"},
    {"code": "en-US", "name": "English (US)", "native": "English (US)", "dir": "ltr"},
    {"code": "es", "name": "Spanish", "native": "Español", "dir": "ltr"},
    {"code": "fr", "name": "French", "native": "Français", "dir": "ltr"},
    {"code": "de", "name": "German", "native": "Deutsch", "dir": "ltr"},
    {"code": "ja", "name": "Japanese", "native": "日本語", "dir": "ltr"},
    {"code": "zh-CN", "name": "Chinese (Simplified)", "native": "中文 (简体)", "dir": "ltr"},
    {"code": "pt", "name": "Portuguese", "native": "Português", "dir": "ltr"},
    {"code": "it", "name": "Italian", "native": "Italiano", "dir": "ltr"},
    {"code": "ar", "name": "Arabic", "native": "العربية", "dir": "rtl"},
]

UI_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en-GB": {
        "nav_dashboard": "Dashboard",
        "nav_map": "Interactive Map",
        "nav_audio": "Audio & Multi-Device",
        "nav_enhancer": "Audio Enhancer",
        "nav_passive": "Passive Auto-Ingest",
        "nav_selective": "Selective & RedPandas",
        "nav_ml": "ML, Voice & Quantum",
        "nav_inspect": "File Inspector",
        "nav_data_window": "DataWindow",
        "nav_analysis": "Signal Analysis",
        "nav_converter": "File Converter",
        "nav_validator": "Validator",
        "nav_cloud": "Cloud Connect",
        "nav_cli": "CLI Runner",
        "nav_samples": "Sample Files",
        "nav_swagger": "Swagger API UI",
        "nav_settings": "Settings & Profile",
        "settings_title": "Application Settings, Profile, Security & PDF Customiser",
        "save_changes": "Save Settings",
    },
    "en-US": {
        "nav_dashboard": "Dashboard",
        "nav_map": "Interactive Map",
        "nav_audio": "Audio & Multi-Device",
        "nav_enhancer": "Audio Enhancer",
        "nav_passive": "Passive Auto-Ingest",
        "nav_selective": "Selective & RedPandas",
        "nav_ml": "ML, Voice & Quantum",
        "nav_inspect": "File Inspector",
        "nav_data_window": "DataWindow",
        "nav_analysis": "Signal Analysis",
        "nav_converter": "File Converter",
        "nav_validator": "Validator",
        "nav_cloud": "Cloud Connect",
        "nav_cli": "CLI Runner",
        "nav_samples": "Sample Files",
        "nav_swagger": "Swagger API UI",
        "nav_settings": "Settings & Profile",
        "settings_title": "Application Settings, Profile, Security & PDF Customizer",
        "save_changes": "Save Settings",
    },
    "es": {
        "nav_dashboard": "Panel Principal",
        "nav_map": "Mapa Interactivo",
        "nav_audio": "Audio y Multidispositivo",
        "nav_enhancer": "Mejorador de Audio",
        "nav_passive": "Ingesta Pasiva",
        "nav_selective": "Selectivo y RedPandas",
        "nav_ml": "IA, Voz y Cuántica",
        "nav_inspect": "Inspector de Archivos",
        "nav_data_window": "Ventana de Datos",
        "nav_analysis": "Análisis de Señal",
        "nav_converter": "Conversor",
        "nav_validator": "Validador",
        "nav_cloud": "Conexión Nube",
        "nav_cli": "Consola CLI",
        "nav_samples": "Muestras",
        "nav_swagger": "API Swagger",
        "nav_settings": "Configuración y Perfil",
        "settings_title": "Configuración, Perfil, Seguridad 2FA y Plantillas PDF",
        "save_changes": "Guardar Cambios",
    },
    "fr": {
        "nav_dashboard": "Tableau de Bord",
        "nav_map": "Carte Interactive",
        "nav_audio": "Audio & Multi-Capteurs",
        "nav_enhancer": "Amélioration Audio",
        "nav_passive": "Ingestion Passive",
        "nav_selective": "Sélectif & RedPandas",
        "nav_ml": "IA, Voix & Quantique",
        "nav_inspect": "Inspecteur",
        "nav_data_window": "Fenêtre de Données",
        "nav_analysis": "Analyse du Signal",
        "nav_converter": "Convertisseur",
        "nav_validator": "Validateur",
        "nav_cloud": "Connexion Cloud",
        "nav_cli": "Console CLI",
        "nav_samples": "Fichiers Exemples",
        "nav_swagger": "API Swagger",
        "nav_settings": "Paramètres & Profil",
        "settings_title": "Paramètres, Profil, Sécurité 2FA et Modèles PDF",
        "save_changes": "Enregistrer",
    },
    "de": {
        "nav_dashboard": "Übersicht",
        "nav_map": "Interaktive Karte",
        "nav_audio": "Audio & Multi-Gerät",
        "nav_enhancer": "Audio-Optimierer",
        "nav_passive": "Passiver Import",
        "nav_selective": "Selektiv & RedPandas",
        "nav_ml": "ML, Stimme & Quanten",
        "nav_inspect": "Datei-Inspektor",
        "nav_data_window": "Datenfenster",
        "nav_analysis": "Signalanalyse",
        "nav_converter": "Konverter",
        "nav_validator": "Validator",
        "nav_cloud": "Cloud-Verbindung",
        "nav_cli": "CLI-Konsole",
        "nav_samples": "Beispieldateien",
        "nav_swagger": "Swagger API",
        "nav_settings": "Einstellungen & Profil",
        "settings_title": "Einstellungen, Profil, 2FA-Sicherheit & PDF-Vorlagen",
        "save_changes": "Speichern",
    },
    "ja": {
        "nav_dashboard": "ダッシュボード",
        "nav_map": "インタラクティブ地図",
        "nav_audio": "音声・マルチデバイス",
        "nav_enhancer": "音声エンハンサー",
        "nav_passive": "自動パッシブ収集",
        "nav_selective": "選択抽出・RedPandas",
        "nav_ml": "ML・音声・量子",
        "nav_inspect": "ファイル検査",
        "nav_data_window": "データウィンドウ",
        "nav_analysis": "信号解析スタジオ",
        "nav_converter": "コンバーター",
        "nav_validator": "バリデーター",
        "nav_cloud": "クラウド接続",
        "nav_cli": "CLI実行",
        "nav_samples": "サンプル",
        "nav_swagger": "Swagger API",
        "nav_settings": "設定・プロフィール",
        "settings_title": "設定・プロフィール・2FAセキュリティ・PDFテンプレート",
        "save_changes": "設定を保存",
    },
    "zh-CN": {
        "nav_dashboard": "仪表盘",
        "nav_map": "交互地图",
        "nav_audio": "音频与多设备",
        "nav_enhancer": "音频增强器",
        "nav_passive": "自动被动采集",
        "nav_selective": "选择性提取与RedPandas",
        "nav_ml": "机器学习与量子",
        "nav_inspect": "文件检查器",
        "nav_data_window": "数据窗口",
        "nav_analysis": "信号分析工作室",
        "nav_converter": "格式转换",
        "nav_validator": "校验器",
        "nav_cloud": "云端连接",
        "nav_cli": "命令行",
        "nav_samples": "示例文件",
        "nav_swagger": "Swagger API",
        "nav_settings": "设置与个人资料",
        "settings_title": "系统设置、账户、双重认证与PDF报告模板",
        "save_changes": "保存设置",
    },
    "pt": {
        "nav_dashboard": "Painel",
        "nav_map": "Mapa Interativo",
        "nav_audio": "Áudio e Multi-Dispositivo",
        "nav_enhancer": "Aprimorador de Áudio",
        "nav_passive": "Ingestão Passiva",
        "nav_selective": "Seletivo e RedPandas",
        "nav_ml": "ML, Voz e Quântica",
        "nav_inspect": "Inspetor",
        "nav_data_window": "Janela de Dados",
        "nav_analysis": "Análise de Sinal",
        "nav_converter": "Conversor",
        "nav_validator": "Validador",
        "nav_cloud": "Conectar Nuvem",
        "nav_cli": "Console CLI",
        "nav_samples": "Amostras",
        "nav_swagger": "API Swagger",
        "nav_settings": "Configurações e Perfil",
        "settings_title": "Configurações, Perfil, Segurança 2FA e Relatórios PDF",
        "save_changes": "Salvar Configurações",
    },
    "it": {
        "nav_dashboard": "Cruscotto",
        "nav_map": "Mappa Interattiva",
        "nav_audio": "Audio e Multi-Dispositivo",
        "nav_enhancer": "Miglioratore Audio",
        "nav_passive": "Acquisizione Passiva",
        "nav_selective": "Selettivo e RedPandas",
        "nav_ml": "ML, Voce e Quantistica",
        "nav_inspect": "Ispettore File",
        "nav_data_window": "Finestra Dati",
        "nav_analysis": "Analisi del Segnale",
        "nav_converter": "Convertitore",
        "nav_validator": "Validatore",
        "nav_cloud": "Connessione Cloud",
        "nav_cli": "Console CLI",
        "nav_samples": "File di Esempio",
        "nav_swagger": "API Swagger",
        "nav_settings": "Impostazioni e Profilo",
        "settings_title": "Impostazioni, Profilo, Sicurezza 2FA e Modelli PDF",
        "save_changes": "Salva Impostazioni",
    },
    "ar": {
        "nav_dashboard": "لوحة التحكم",
        "nav_map": "الخريطة التفاعلية",
        "nav_audio": "الصوت والأجهزة المتعددة",
        "nav_enhancer": "محسّن الصوت",
        "nav_passive": "الجمع التلقائي",
        "nav_selective": "الاستخراج الانتقائي",
        "nav_ml": "الذكاء الاصطناعي والكم",
        "nav_inspect": "فاحص الملفات",
        "nav_data_window": "نافذة البيانات",
        "nav_analysis": "تحليل الإشارات",
        "nav_converter": "محوّل الملفات",
        "nav_validator": "المدقق",
        "nav_cloud": "الاتصال السحابي",
        "nav_cli": "سطر الأوامر",
        "nav_samples": "ملفات نموذجية",
        "nav_swagger": "واجهة Swagger",
        "nav_settings": "الإعدادات والملف الشخصي",
        "settings_title": "إعدادات التطبيق والملف الشخصي والمصادقة الثنائية وقوالب PDF",
        "save_changes": "حفظ الإعدادات",
    },
}

SUPPORTED_TIMEZONES: List[str] = [
    "UTC",
    "Europe/London",
    "Europe/Paris",
    "Europe/Berlin",
    "America/New_York",
    "America/Chicago",
    "America/Denver",
    "America/Los_Angeles",
    "Pacific/Honolulu",
    "Asia/Tokyo",
    "Asia/Singapore",
    "Asia/Dubai",
    "Australia/Sydney",
]


def get_ui_translations(language_code: str) -> Dict[str, str]:
    base = dict(UI_TRANSLATIONS["en-GB"])
    override = UI_TRANSLATIONS.get(language_code or "en-GB")
    if override:
        base.update(override)
    return base


def get_language_direction(language_code: str) -> str:
    for lang in SUPPORTED_LANGUAGES:
        if lang["code"] == language_code:
            return str(lang.get("dir", "ltr"))
    return "ltr"


# ---------------------------------------------------------------------------------------------
# 3. Five Distinct PDF Report Preset Layouts & Granular Document Customisation
# ---------------------------------------------------------------------------------------------

ALL_PDF_SECTIONS: List[Dict[str, str]] = [
    {"id": "metadata", "label": "Capture Profile & Custom Metadata Block", "group": "Cover & Summary"},
    {"id": "ai_summary", "label": "AI LLM NLP/NLU Executive Summary", "group": "Cover & Summary"},
    {"id": "kpi_cards", "label": "KPI Summary Metric Cards", "group": "Cover & Summary"},
    {"id": "master_table", "label": "RedPandas Master File / Device Table", "group": "Cover & Summary"},
    {"id": "waveform", "label": "Acoustic Waveform & YAMNet-521 Overlay", "group": "Acoustic & Spectral"},
    {"id": "fft_spectrum", "label": "FFT Frequency Spectrum", "group": "Acoustic & Spectral"},
    {"id": "spectrogram_2d", "label": "2D Time-Frequency Spectrogram", "group": "Acoustic & Spectral"},
    {"id": "ml_events", "label": "ML Event Detections (Type & Frequency Table)", "group": "Acoustic & Spectral"},
    {"id": "sensor_telemetry", "label": "Auxiliary Multi-Sensor Telemetry Plots", "group": "Sensors & Correlation"},
    {"id": "correlation_heatmap", "label": "Cross-Sensor Correlation Matrix Heatmap", "group": "Sensors & Correlation"},
    {"id": "spectrogram_3d", "label": "3D Spectrogram Surface", "group": "3D & Spatial"},
    {"id": "spatial_3d", "label": "3D Geospatial Sensor & Event Distribution", "group": "3D & Spatial"},
    {"id": "device_orientation_3d", "label": "3D Phone Orientation & Placement Model", "group": "Forensics & Pose"},
    {"id": "enf_fluctuations", "label": "Electric Network Frequency (ENF) 50/60 Hz Forensics", "group": "Forensics & Pose"},
    {"id": "transcript", "label": "Unified Diarized Audio Transcript & Speaker Profiles", "group": "Transcript & Sign-Off"},
    {"id": "chain_of_custody", "label": "Integrity / Chain-of-Custody & Analyst Signature Block", "group": "Transcript & Sign-Off"},
]

DEFAULT_PDF_SECTIONS_ENABLED: Dict[str, bool] = {s["id"]: True for s in ALL_PDF_SECTIONS}

PDF_PRESET_LAYOUTS: Dict[str, Dict[str, Any]] = {
    "executive_classic": {
        "id": "executive_classic",
        "name": "RedVox Executive Classic",
        "tagline": "Full-width Navy & Crimson banner, 2×3 KPI cards, AI insights callout, complete multi-page report.",
        "layout_style": "banner",
        "page_size": "letter",
        "orientation": "portrait",
        "background_mode": "light",
        "primary_color": "#0f172a",
        "accent_color": "#e11d48",
        "secondary_color": "#0284c7",
        "font_family": "sans-serif",
        "font_scale": 1.0,
        "chart_colorscale": "Magma",
        "header_brand_title": "REDVOX",
        "header_subtitle_label": "HOLISTIC ACOUSTIC & MULTI-SENSOR INTELLIGENCE REPORT",
        "classification_banner": "",
        "show_watermark": False,
        "watermark_text": "REDVOX REPORT",
        "ai_summary_tone": "executive",
        "sections": {s["id"]: (s["id"] != "chain_of_custody") for s in ALL_PDF_SECTIONS},
    },
    "scientific_journal": {
        "id": "scientific_journal",
        "name": "IEEE / Nature Academic Paper",
        "tagline": "Serif typography, double hairline rules, structured academic Abstract, figure captions (Fig. 1–N), crisp white print styling.",
        "layout_style": "academic",
        "page_size": "a4",
        "orientation": "portrait",
        "background_mode": "light",
        "primary_color": "#111827",
        "accent_color": "#1d4ed8",
        "secondary_color": "#334155",
        "font_family": "serif",
        "font_scale": 0.96,
        "chart_colorscale": "Viridis",
        "header_brand_title": "REDVOX SCIENTIFIC MONOGRAPH",
        "header_subtitle_label": "SEISMO-ACOUSTIC, INERTIAL & ELECTROMAGNETIC OBSERVATION REPORT",
        "classification_banner": "",
        "show_watermark": False,
        "watermark_text": "PREPRINT",
        "ai_summary_tone": "scientific",
        "sections": {s["id"]: (s["id"] not in ("kpi_cards", "chain_of_custody")) for s in ALL_PDF_SECTIONS},
    },
    "forensic_dossier": {
        "id": "forensic_dossier",
        "name": "Forensic Investigation Dossier",
        "tagline": "Classification stamps, Case/Evidence header block, Chain-of-Custody & Signature Sign-Off, prioritizes ENF splices, 3D Phone Pose & Speaker Forensics.",
        "layout_style": "dossier",
        "page_size": "a4",
        "orientation": "portrait",
        "background_mode": "light",
        "primary_color": "#18181b",
        "accent_color": "#b45309",
        "secondary_color": "#991b1b",
        "font_family": "monospace",
        "font_scale": 0.94,
        "chart_colorscale": "Inferno",
        "header_brand_title": "FORENSIC AUDIO & SENSOR DOSSIER",
        "header_subtitle_label": "CHAIN-OF-CUSTODY ACOUSTIC, ENF & INERTIAL EVIDENCE ANALYSIS",
        "classification_banner": "CONFIDENTIAL — FORENSIC WORK PRODUCT",
        "show_watermark": True,
        "watermark_text": "CONFIDENTIAL",
        "ai_summary_tone": "forensic",
        "sections": {s["id"]: True for s in ALL_PDF_SECTIONS},
    },
    "minimalist_brief": {
        "id": "minimalist_brief",
        "name": "Minimalist Executive Brief (2–3 Pages)",
        "tagline": "Scandinavian clean whitespace, slim left accent bar, bold hero KPIs, ultra-succinct summary + core visual highlights only.",
        "layout_style": "minimal",
        "page_size": "letter",
        "orientation": "portrait",
        "background_mode": "light",
        "primary_color": "#0f766e",
        "accent_color": "#14b8a6",
        "secondary_color": "#334155",
        "font_family": "sans-serif",
        "font_scale": 1.04,
        "chart_colorscale": "Cividis",
        "header_brand_title": "RedVox Brief",
        "header_subtitle_label": "Executive Signal & Sensor Summary",
        "classification_banner": "",
        "show_watermark": False,
        "watermark_text": "",
        "ai_summary_tone": "concise",
        "sections": {
            "metadata": True,
            "ai_summary": True,
            "kpi_cards": True,
            "master_table": True,
            "waveform": True,
            "fft_spectrum": False,
            "spectrogram_2d": True,
            "ml_events": True,
            "sensor_telemetry": False,
            "correlation_heatmap": True,
            "spectrogram_3d": False,
            "spatial_3d": False,
            "device_orientation_3d": True,
            "enf_fluctuations": True,
            "transcript": False,
            "chain_of_custody": False,
        },
    },
    "dark_telemetry": {
        "id": "dark_telemetry",
        "name": "Dark Mission-Control Telemetry",
        "tagline": "Full dark #0b1120 canvas matching the live Plotly studio with glowing cyan, amber & rose high-contrast scientific visuals.",
        "layout_style": "dark_hud",
        "page_size": "letter",
        "orientation": "portrait",
        "background_mode": "dark",
        "primary_color": "#0b1120",
        "accent_color": "#38bdf8",
        "secondary_color": "#f43f5e",
        "font_family": "sans-serif",
        "font_scale": 1.0,
        "chart_colorscale": "Turbo",
        "header_brand_title": "REDVOX TELEMETRY HUD",
        "header_subtitle_label": "MULTI-SENSOR MISSION CONTROL & SIGNAL INTELLIGENCE",
        "classification_banner": "",
        "show_watermark": False,
        "watermark_text": "TELEMETRY",
        "ai_summary_tone": "scientific",
        "sections": {s["id"]: (s["id"] != "chain_of_custody") for s in ALL_PDF_SECTIONS},
    },
}

DEFAULT_PDF_TEMPLATE_CONFIG: Dict[str, Any] = {
    "preset_layout": "executive_classic",
    "layout_style": "banner",
    "page_size": "letter",          # letter | a4
    "orientation": "portrait",      # portrait | landscape
    "background_mode": "light",     # light | dark
    "primary_color": "#0f172a",
    "accent_color": "#e11d48",
    "secondary_color": "#0284c7",
    "font_family": "sans-serif",    # sans-serif | serif | monospace
    "font_scale": 1.0,
    "chart_colorscale": "Magma",
    "chart_dpi": 150,
    "header_brand_title": "REDVOX",
    "header_subtitle_label": "HOLISTIC ACOUSTIC & MULTI-SENSOR INTELLIGENCE REPORT",
    "custom_header_text": "",
    "custom_footer_text": "RedVox Scientific Platform",
    "classification_banner": "",
    "show_watermark": False,
    "watermark_text": "CONFIDENTIAL",
    "show_page_numbers": True,
    "show_generated_timestamp": True,
    "logo_data_uri": "",
    "ai_summary_tone": "executive",
    "show_signature_block": False,
    "prepared_by": "",
    "reviewed_by": "",
    "sections": dict(PDF_PRESET_LAYOUTS["executive_classic"]["sections"]),
    "section_order": [s["id"] for s in ALL_PDF_SECTIONS],
}

DEFAULT_REDVOX_PREFS: Dict[str, Any] = {
    "default_api_type": "API_1000",
    "default_enf_nominal_hz": "",
    "passive_poll_seconds": 60,
    "default_audio_sample_rate": 16000,
    "default_export_format": "parquet",
    "default_wav_normalization": "peak",
    "ai_summary_enabled": True,
    "ai_summary_tone": "executive",
}

DEFAULT_SECURITY_PREFS: Dict[str, Any] = {
    "require_2fa_on_login": False,
    "session_timeout_minutes": 1440,
    "audit_log": [],
}


def merge_pdf_template_config(
    saved: Optional[Dict[str, Any]] = None,
    preset_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve effective PDF template config combining preset defaults + saved customizations."""
    cfg = dict(DEFAULT_PDF_TEMPLATE_CONFIG)
    cfg["sections"] = dict(DEFAULT_PDF_TEMPLATE_CONFIG["sections"])
    cfg["section_order"] = list(DEFAULT_PDF_TEMPLATE_CONFIG["section_order"])

    effective_preset = preset_override or ((saved or {}).get("preset_layout") if isinstance(saved, dict) else None)
    if effective_preset and effective_preset in PDF_PRESET_LAYOUTS:
        preset_data = PDF_PRESET_LAYOUTS[effective_preset]
        for k, v in preset_data.items():
            if k == "sections" and isinstance(v, dict):
                cfg["sections"].update(v)
            elif k not in ("id", "name", "tagline"):
                cfg[k] = v
        cfg["preset_layout"] = effective_preset

    # If no explicit preset_override was forced, apply user's fine-grained saved overrides on top
    if isinstance(saved, dict) and not preset_override:
        for k, v in saved.items():
            if k == "sections" and isinstance(v, dict):
                cfg["sections"].update({sk: bool(sv) for sk, sv in v.items()})
            elif k == "section_order" and isinstance(v, list) and v:
                cfg["section_order"] = [str(x) for x in v]
            elif v is not None:
                cfg[k] = v
    elif isinstance(saved, dict) and preset_override:
        # Preserve branding fields like logo, custom footer, signature when previewing another preset
        for keep_k in ("logo_data_uri", "custom_header_text", "custom_footer_text", "prepared_by", "reviewed_by"):
            if saved.get(keep_k):
                cfg[keep_k] = saved[keep_k]

    return cfg


def merge_appearance_config(saved: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = dict(DEFAULT_APPEARANCE)
    if isinstance(saved, dict):
        preset_id = str(saved.get("theme_preset") or "classic")
        if preset_id in APPEARANCE_PRESETS and preset_id != "custom":
            for k, v in APPEARANCE_PRESETS[preset_id].items():
                if k not in ("id", "name", "description"):
                    cfg[k] = v
        for k, v in saved.items():
            if v is not None:
                cfg[k] = v
    return cfg


# ---------------------------------------------------------------------------------------------
# 4. Pure-Python RFC 6238 TOTP Two-Factor Authentication (2FA) Engine
# ---------------------------------------------------------------------------------------------


def generate_totp_secret(num_bytes: int = 20) -> str:
    """Generate a cryptographically secure 160-bit Base32 TOTP secret (RFC 6238)."""
    raw = secrets.token_bytes(num_bytes)
    return base64.b32encode(raw).decode("ascii").rstrip("=")


def _decode_b32_secret(secret_b32: str) -> bytes:
    cleaned = "".join(ch for ch in (secret_b32 or "").upper() if ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")
    if not cleaned:
        raise ValueError("Invalid Base32 TOTP secret.")
    pad = (-len(cleaned)) % 8
    return base64.b32decode(cleaned + ("=" * pad), casefold=True)


def compute_totp_code(secret_b32: str, for_time: Optional[float] = None, interval: int = 30, digits: int = 6) -> str:
    """Compute a 6-digit RFC 6238 HMAC-SHA1 TOTP verification code."""
    key = _decode_b32_secret(secret_b32)
    ts = int(time.time() if for_time is None else for_time)
    counter = ts // interval
    msg = struct.pack(">Q", counter)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(code_int % (10 ** digits)).zfill(digits)


def verify_totp_code(
    secret_b32: str,
    code: str,
    window: int = 1,
    interval: int = 30,
    for_time: Optional[float] = None,
) -> bool:
    """Verify a 6-digit TOTP code allowing ±window time steps (default ±30s clock skew)."""
    cleaned = "".join(ch for ch in str(code or "") if ch.isdigit())
    if len(cleaned) != 6 or not secret_b32:
        return False
    now_t = time.time() if for_time is None else float(for_time)
    for step in range(-window, window + 1):
        expected = compute_totp_code(secret_b32, for_time=now_t + step * interval, interval=interval)
        if hmac.compare_digest(expected, cleaned):
            return True
    return False


def build_otpauth_uri(secret_b32: str, account_label: str, issuer: str = "RedVox SDK GUI") -> str:
    """Build standard `otpauth://totp/...` URI compatible with Google Authenticator, Authy & 1Password."""
    label = quote(f"{issuer}:{account_label or 'user@redvox.io'}")
    iss_q = quote(issuer)
    return f"otpauth://totp/{label}?secret={secret_b32}&issuer={iss_q}&algorithm=SHA1&digits=6&period=30"


def generate_recovery_codes(count: int = 10) -> Tuple[List[str], List[str]]:
    """Generate `count` single-use backup recovery codes and their SHA-256 hashes."""
    plain_codes: List[str] = []
    hashed_codes: List[str] = []
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    for _ in range(count):
        p1 = "".join(secrets.choice(alphabet) for _ in range(4))
        p2 = "".join(secrets.choice(alphabet) for _ in range(4))
        code = f"{p1}-{p2}"
        plain_codes.append(code)
        hashed_codes.append(hash_recovery_code(code))
    return plain_codes, hashed_codes


def hash_recovery_code(code: str) -> str:
    norm = "".join(ch for ch in str(code or "").upper() if ch.isalnum())
    return hashlib.sha256(f"rv-2fa:{norm}".encode("utf-8")).hexdigest()


def consume_recovery_code(code: str, stored_hashes: List[str]) -> Tuple[bool, List[str]]:
    """Check and consume a one-time recovery code, returning `(matched, remaining_hashes)`."""
    h = hash_recovery_code(code)
    for idx, item in enumerate(stored_hashes or []):
        if hmac.compare_digest(str(item), h):
            remaining = list(stored_hashes[:idx]) + list(stored_hashes[idx + 1 :])
            return True, remaining
    return False, list(stored_hashes or [])


def append_security_audit(security_prefs: Dict[str, Any], event: str, detail: str = "") -> Dict[str, Any]:
    out = dict(DEFAULT_SECURITY_PREFS)
    if isinstance(security_prefs, dict):
        out.update(security_prefs)
    log = list(out.get("audit_log") or [])
    log.insert(0, {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "event": event,
        "detail": detail,
    })
    out["audit_log"] = log[:25]
    return out
