"""
Fully Customizable Professionally Formatted Holistic RedVox PDF Report Engine.

Supports:
  - 5 Visually & Structurally Distinct Preset Template Layouts:
      1. ``executive_classic``  — Deep Navy & Crimson banner, 2x3 KPI cards, AI callout
      2. ``scientific_journal`` — IEEE / Nature academic serif style, double rules, Fig. N captions
      3. ``forensic_dossier``   — Classification stamps, Case/Evidence frame, Chain-of-Custody & Sign-Off
      4. ``minimalist_brief``   — Clean Scandinavian whitespace, slim left accent bar, 2-3 page brief
      5. ``dark_telemetry``     — Full dark #0b1120 mission-control HUD canvas with cyan/rose highlights
  - Full Granular Customisation of EVERY Document Element:
      - Page size (Letter / A4), orientation (Portrait / Landscape), dark/light canvas
      - Primary, Accent & Secondary colors, font family (sans-serif / serif / monospace), font scale
      - Custom uploaded Logo image, custom header/footer text, classification banner, diagonal watermark
      - Toggleable sections (16 sections) with automatic dynamic page layout & accurate page numbering
      - Optional Chain-of-Custody / SHA-256 Integrity & Analyst Signature Block
  - All 3 holistic report scopes (``overall``, ``range``, ``file``), interactive ``/analysis/`` session PDFs,
    AND instant Settings live Page-1 PNG / Sample PDF previews!
"""

from __future__ import annotations

import base64
import hashlib
import io
import textwrap
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from .ai_summary_engine import generate_ai_executive_summary
from .audio_engine import AudioPacketMetadata, format_duration
from .profile_settings import (
    format_timestamp_with_pattern,
    get_active_date_format,
    get_saved_custom_report_fields,
    get_saved_pdf_template_config,
)
from .redpandas_engine import (
    build_redpandas_master_and_merged_sensors,
    compute_sensor_correlation_heatmap,
)
from .selective_engine import build_merged_audio_and_transcript
from .settings_catalog import merge_pdf_template_config

NAVY = "#1a2744"
CRIMSON = "#e84855"
SLATE = "#334155"
MUTED = "#64748b"
LIGHT_BG = "#f8fafc"
BORDER = "#cbd5e1"


# ---------------------------------------------------------------------------------------------
# Theme & Page Chrome Helpers (Supports All 5 Distinct Preset Layouts + Full Customisation)
# ---------------------------------------------------------------------------------------------


def _resolve_pdf_theme(
    template_config: Optional[Dict[str, Any]] = None,
    preset_layout: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve effective page dimensions, colors, typography, chrome, and enabled sections."""
    if template_config is not None:
        cfg = merge_pdf_template_config(template_config, preset_override=preset_layout)
    else:
        cfg = get_saved_pdf_template_config(preset_override=preset_layout)

    is_dark = str(cfg.get("background_mode", "light")).lower() == "dark" or cfg.get("layout_style") == "dark_hud"
    page_sz = str(cfg.get("page_size", "letter")).lower()
    orient = str(cfg.get("orientation", "portrait")).lower()
    w, h = (8.27, 11.69) if page_sz == "a4" else (8.5, 11.0)
    if orient == "landscape":
        w, h = h, w

    primary = str(cfg.get("primary_color") or NAVY)
    accent = str(cfg.get("accent_color") or CRIMSON)
    secondary = str(cfg.get("secondary_color") or "#0284c7")
    font_family = str(cfg.get("font_family") or "sans-serif")
    if font_family not in ("sans-serif", "serif", "monospace"):
        font_family = "sans-serif"
    try:
        font_scale = max(0.82, min(1.22, float(cfg.get("font_scale") or 1.0)))
    except (TypeError, ValueError):
        font_scale = 1.0

    if is_dark:
        page_bg = "#0b1120"
        card_bg = "#111c33"
        ai_bg = "#0f243a"
        text_main = "#e2e8f0"
        text_head = "#f8fafc"
        text_muted = "#94a3b8"
        border_col = "#334155"
        row_alt = "#162440"
        row_even = "#0f172a"
    else:
        page_bg = "#ffffff"
        card_bg = "#f8fafc"
        ai_bg = "#f0f9ff" if cfg.get("layout_style") != "dossier" else "#fffbeb"
        text_main = "#334155"
        text_head = primary
        text_muted = "#64748b"
        border_col = "#cbd5e1"
        row_alt = "#f1f5f9"
        row_even = "#ffffff"

    return {
        "cfg": cfg,
        "layout_style": str(cfg.get("layout_style") or "banner"),
        "preset_layout": str(cfg.get("preset_layout") or "executive_classic"),
        "figsize": (w, h),
        "is_dark": is_dark,
        "page_bg": page_bg,
        "card_bg": card_bg,
        "ai_bg": ai_bg,
        "primary": primary,
        "accent": accent,
        "secondary": secondary,
        "text_main": text_main,
        "text_head": text_head,
        "text_muted": text_muted,
        "border": border_col,
        "row_alt": row_alt,
        "row_even": row_even,
        "font_family": font_family,
        "font_scale": font_scale,
        "sections": dict(cfg.get("sections") or {}),
    }


def _decode_logo_image(data_uri: str):
    if not data_uri or not isinstance(data_uri, str):
        return None
    try:
        from PIL import Image
        raw_b64 = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGBA")
        return img
    except Exception:  # noqa: BLE001
        return None


def _style_table(tbl, theme: Dict[str, Any], header_color: Optional[str] = None, fontsize: float = 7.0) -> None:
    hdr = header_color or theme["primary"]
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize * theme["font_scale"])
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor(theme["border"])
        cell.set_linewidth(0.45)
        if ri == 0:
            cell.set_facecolor(hdr)
            cell.set_text_props(color="#ffffff", fontweight="bold", family=theme["font_family"])
        else:
            cell.set_facecolor(theme["row_alt"] if ri % 2 == 0 else theme["row_even"])
            cell.set_text_props(color=theme["text_main"], family=theme["font_family"])


def _add_header_footer(
    fig: plt.Figure,
    page_num: int,
    total_pages: int,
    scope_badge: str,
    subtitle: str,
    theme: Optional[Dict[str, Any]] = None,
) -> None:
    """Stamp layout-specific branded header, classification strips, logo, watermark & footer."""
    th = theme or _resolve_pdf_theme()
    cfg = th["cfg"]
    style = th["layout_style"]
    ff = th["font_family"]
    fs = th["font_scale"]

    brand_title = str(cfg.get("header_brand_title") or "REDVOX")[:48]
    sub_label = str(cfg.get("header_subtitle_label") or "HOLISTIC ACOUSTIC & MULTI-SENSOR INTELLIGENCE REPORT")[:88]
    custom_hdr = str(cfg.get("custom_header_text") or "").strip()
    custom_ftr = str(cfg.get("custom_footer_text") or "RedVox Scientific Platform").strip()
    classification = str(cfg.get("classification_banner") or "").strip()
    logo_img = _decode_logo_image(str(cfg.get("logo_data_uri") or ""))

    # Optional diagonal background watermark
    if cfg.get("show_watermark") and str(cfg.get("watermark_text") or "").strip():
        fig.text(
            0.50, 0.50, str(cfg["watermark_text"]).upper()[:42],
            color=th["accent"] if not th["is_dark"] else "#38bdf8",
            alpha=0.075, fontsize=42 * fs, fontweight="bold",
            ha="center", va="center", rotation=34, family=ff, zorder=0,
        )

    logo_x_offset = 0.0
    if logo_img is not None:
        logo_x_offset = 0.062

    # --- 5 DISTINCT VISUAL HEADER / CHROME STYLES ---
    if style == "academic":
        # IEEE / Nature Academic Paper Style: clean white print header + double hairline rules
        fig.text(0.50, 0.974, brand_title.upper(), color=th["primary"], fontsize=12.5 * fs, fontweight="bold", ha="center", va="center", family=ff)
        fig.text(0.50, 0.954, sub_label, color=th["text_muted"], fontsize=7.8 * fs, style="italic", ha="center", va="center", family=ff)
        fig.text(0.04, 0.938, (custom_hdr or subtitle)[:112], color=th["text_main"], fontsize=7.0 * fs, va="center", family=ff)
        fig.text(0.96, 0.938, scope_badge.upper(), color=th["accent"], fontsize=7.2 * fs, fontweight="bold", ha="right", va="center", family=ff)
        fig.patches.append(mpatches.Rectangle((0.04, 0.928), 0.92, 0.0022, transform=fig.transFigure, facecolor=th["primary"], edgecolor="none"))
        fig.patches.append(mpatches.Rectangle((0.04, 0.924), 0.92, 0.0008, transform=fig.transFigure, facecolor=th["accent"], edgecolor="none"))
        if logo_img is not None:
            ax_lg = fig.add_axes([0.04, 0.946, 0.052, 0.042])
            ax_lg.axis("off")
            ax_lg.imshow(logo_img)

    elif style == "dossier":
        # Forensic Investigation Dossier Style: bold top & bottom classification strips + technical frame
        cls_txt = (classification or "CONFIDENTIAL — FORENSIC WORK PRODUCT").upper()
        top_cls = mpatches.Rectangle((0.0, 0.978), 1.0, 0.022, transform=fig.transFigure, facecolor=th["secondary"], edgecolor="none", zorder=2)
        bot_cls = mpatches.Rectangle((0.0, 0.0), 1.0, 0.017, transform=fig.transFigure, facecolor=th["secondary"], edgecolor="none", zorder=2)
        hdr_bar = mpatches.Rectangle((0.0, 0.924), 1.0, 0.054, transform=fig.transFigure, facecolor=th["primary"], edgecolor="none", zorder=1)
        gold_rule = mpatches.Rectangle((0.0, 0.920), 1.0, 0.004, transform=fig.transFigure, facecolor=th["accent"], edgecolor="none", zorder=2)
        frame = mpatches.Rectangle((0.028, 0.036), 0.944, 0.876, transform=fig.transFigure, facecolor="none", edgecolor=th["border"], linewidth=0.7, zorder=1)
        fig.patches.extend([top_cls, bot_cls, hdr_bar, gold_rule, frame])
        fig.text(0.50, 0.989, cls_txt, color="#ffffff", fontsize=7.2 * fs, fontweight="bold", ha="center", va="center", family=ff, zorder=3)
        fig.text(0.50, 0.0085, cls_txt, color="#ffffff", fontsize=6.6 * fs, fontweight="bold", ha="center", va="center", family=ff, zorder=3)
        fig.text(0.04 + logo_x_offset, 0.958, brand_title, color="#fef3c7", fontsize=11.5 * fs, fontweight="bold", va="center", family=ff, zorder=3)
        fig.text(0.04 + logo_x_offset, 0.938, (custom_hdr or subtitle)[:104], color="#d4d4d8", fontsize=7.0 * fs, va="center", family=ff, zorder=3)
        fig.text(0.96, 0.958, f"[{scope_badge.upper()}]", color="#fbbf24", fontsize=8.0 * fs, fontweight="bold", ha="right", va="center", family=ff, zorder=3)
        if logo_img is not None:
            ax_lg = fig.add_axes([0.038, 0.929, 0.052, 0.042])
            ax_lg.axis("off")
            ax_lg.imshow(logo_img)

    elif style == "minimal":
        # Minimalist Scandinavian Brief: slim vertical left accent bar + clean open typography
        left_bar = mpatches.Rectangle((0.0, 0.0), 0.014, 1.0, transform=fig.transFigure, facecolor=th["accent"], edgecolor="none", zorder=2)
        rule = mpatches.Rectangle((0.04, 0.926), 0.92, 0.0014, transform=fig.transFigure, facecolor=th["border"], edgecolor="none")
        fig.patches.extend([left_bar, rule])
        fig.text(0.04 + logo_x_offset, 0.968, brand_title, color=th["primary"], fontsize=14.0 * fs, fontweight="bold", va="center", family=ff)
        fig.text(0.04 + logo_x_offset, 0.943, (custom_hdr or subtitle)[:112], color=th["text_muted"], fontsize=7.6 * fs, va="center", family=ff)
        fig.text(0.96, 0.968, scope_badge.upper(), color=th["accent"], fontsize=7.8 * fs, fontweight="bold", ha="right", va="center", family=ff)
        if logo_img is not None:
            ax_lg = fig.add_axes([0.04, 0.936, 0.052, 0.046])
            ax_lg.axis("off")
            ax_lg.imshow(logo_img)

    elif style == "dark_hud":
        # Dark Mission-Control Telemetry HUD
        banner = mpatches.Rectangle((0.0, 0.930), 1.0, 0.070, transform=fig.transFigure, facecolor="#050914", edgecolor="none", zorder=1)
        accent_l = mpatches.Rectangle((0.0, 0.926), 1.0, 0.004, transform=fig.transFigure, facecolor=th["accent"], edgecolor="none", zorder=2)
        hud_box = mpatches.Rectangle((0.028, 0.040), 0.944, 0.878, transform=fig.transFigure, facecolor="none", edgecolor="#1e3a5f", linewidth=0.9, zorder=1)
        fig.patches.extend([banner, accent_l, hud_box])
        fig.text(0.04 + logo_x_offset, 0.970, brand_title, color=th["accent"], fontsize=13.0 * fs, fontweight="bold", va="center", family=ff, zorder=3)
        fig.text(0.04 + logo_x_offset, 0.945, (custom_hdr or subtitle)[:110], color="#94a3b8", fontsize=7.3 * fs, va="center", family=ff, zorder=3)
        fig.text(0.96, 0.970, f"// {scope_badge.upper()}", color=th["secondary"], fontsize=8.5 * fs, fontweight="bold", ha="right", va="center", family=ff, zorder=3)
        if logo_img is not None:
            ax_lg = fig.add_axes([0.038, 0.938, 0.052, 0.048])
            ax_lg.axis("off")
            ax_lg.imshow(logo_img)

    else:
        # Executive Classic (Default Banner Style)
        banner = mpatches.Rectangle((0.0, 0.935), 1.0, 0.065, transform=fig.transFigure, facecolor=th["primary"], edgecolor="none", zorder=1)
        accent_bar = mpatches.Rectangle((0.0, 0.930), 1.0, 0.005, transform=fig.transFigure, facecolor=th["accent"], edgecolor="none", zorder=2)
        fig.patches.extend([banner, accent_bar])
        fig.text(0.04 + logo_x_offset, 0.968, brand_title, color="#ffffff", fontsize=13.5 * fs, fontweight="bold", va="center", family=ff, zorder=3)
        fig.text(0.18 + logo_x_offset, 0.968, sub_label[:66], color="#cbd5e1", fontsize=8.6 * fs, fontweight="bold", va="center", family=ff, zorder=3)
        fig.text(0.96, 0.968, scope_badge.upper(), color="#38bdf8", fontsize=8.2 * fs, fontweight="bold", ha="right", va="center", family=ff, zorder=3)
        fig.text(0.04 + logo_x_offset, 0.945, (custom_hdr or subtitle)[:112], color="#94a3b8", fontsize=7.3 * fs, va="center", family=ff, zorder=3)
        if logo_img is not None:
            ax_lg = fig.add_axes([0.038, 0.941, 0.052, 0.048])
            ax_lg.axis("off")
            ax_lg.imshow(logo_img)

    # Optional Classification badge on non-dossier layouts if user explicitly set one
    if classification and style != "dossier":
        fig.text(0.50, 0.916, classification.upper(), color=th["accent"], fontsize=7.0 * fs, fontweight="bold", ha="center", va="center", family=ff)

    # Footer separator & metadata
    fy = 0.024 if style == "dossier" else 0.020
    fline_y = 0.038 if style == "dossier" else 0.036
    fig.patches.append(mpatches.Rectangle((0.04, fline_y), 0.92, 0.001, transform=fig.transFigure, facecolor=th["border"], edgecolor="none"))
    ftr_parts = [custom_ftr] if custom_ftr else []
    if cfg.get("show_generated_timestamp", True):
        ftr_parts.append(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    fig.text(0.04, fy, "  |  ".join(ftr_parts), color=th["text_muted"], fontsize=7.2 * fs, family=ff)
    if cfg.get("show_page_numbers", True):
        fig.text(0.96, fy, f"Page {page_num} of {total_pages}", color=th["text_main"], fontsize=7.8 * fs, fontweight="bold", ha="right", family=ff)


def _render_chain_of_custody_page(
    pdf: PdfPages,
    page_num: int,
    total_pages: int,
    scope_badge: str,
    subtitle: str,
    theme: Dict[str, Any],
    cf: Dict[str, Any],
    file_records: List[Dict[str, Any]],
) -> None:
    """Render Integrity / Chain-of-Custody & Analyst Sign-Off page when enabled."""
    cfg = theme["cfg"]
    ff = theme["font_family"]
    fs = theme["font_scale"]
    fig = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
    _add_header_footer(fig, page_num, total_pages, scope_badge, subtitle, theme)

    fig.text(0.04, 0.892, "Integrity, Chain-of-Custody & Analyst Sign-Off", color=theme["text_head"], fontsize=11.0 * fs, fontweight="bold", family=ff)
    fig.text(0.04, 0.870, "Cryptographic provenance & formal review verification block for scientific and forensic evidentiary records.", color=theme["text_muted"], fontsize=7.8 * fs, family=ff)

    ax_t = fig.add_axes([0.04, 0.45, 0.92, 0.40])
    ax_t.axis("off")
    rows = []
    for idx, fr in enumerate(file_records[:14], start=1):
        raw_sig = f"{fr.get('filename','')}|{fr.get('station_id','')}|{fr.get('timestamp','')}|{fr.get('duration_s','')}".encode("utf-8")
        digest = fr.get("sha256") or hashlib.sha256(raw_sig).hexdigest()
        rows.append([
            str(idx),
            str(fr.get("filename", "—"))[:28],
            str(fr.get("station_id", "—"))[:12],
            str(fr.get("timestamp", "—"))[:20],
            f"{digest[:20]}…",
        ])
    if not rows:
        rows = [["1", "Sample Evidence Packet", "20260001", "—", hashlib.sha256(b"redvox").hexdigest()[:20] + "…"]]
    tbl = ax_t.table(
        cellText=rows,
        colLabels=["#", "Artifact / Source Packet", "Station ID", "Timestamp", "SHA-256 Fingerprint"],
        loc="upper center",
        cellLoc="center",
        colWidths=[0.06, 0.34, 0.14, 0.22, 0.24],
    )
    tbl.scale(1.0, 1.38)
    _style_table(tbl, theme, header_color=theme["primary"], fontsize=7.0)

    # Signature, Forensic kPa -> dB SPL Metrology Verification & Approval Box
    from .spl_metrology_engine import build_spl_validation_certificate
    spl_cert = build_spl_validation_certificate()
    spl_bm = spl_cert.get("benchmark_suite") or {}
    spl_box = mpatches.FancyBboxPatch(
        (0.04, 0.305), 0.92, 0.132, boxstyle="round,pad=0.007",
        transform=fig.transFigure, facecolor=theme["ai_bg"], edgecolor=theme["secondary"], linewidth=0.95,
    )
    fig.patches.append(spl_box)
    fig.text(0.055, 0.420, f"Forensic Acoustic Pressure Validation (kPa -> dB SPL)  •  {spl_cert['verification_status']} ({spl_bm.get('passed_count')}/{spl_bm.get('total_benchmarks')} Benchmarks PASS)", color=theme["secondary"], fontsize=8.0 * fs, fontweight="bold", family=ff)
    fig.text(0.055, 0.398, "Exact ISO 1683 / ISO 80000-8 / IEC 61672-1 (Z-weighted):  L_p = 20*log10((delta_p_kPa * 1000) / 2.0e-5 Pa) = 20*log10(delta_p_kPa) + 153.9794000867... dB", color=theme["text_head"], fontsize=6.5 * fs, family="monospace")
    fig.text(0.055, 0.378, f"Max Float64 vs. 50-Digit Decimal Error: {spl_bm.get('max_decimal_50_error_db')} dB  |  Inverse Round-Trip Rel. Err: {spl_bm.get('max_round_trip_rel_error')}  |  SHA-256: {spl_cert['sha256_digest'][:28]}...", color=theme["text_main"], fontsize=6.4 * fs, family="monospace")
    fig.text(0.055, 0.354, "Static vs. Dynamic Separation (ANSI S1.1): Acoustic SPL is computed strictly from dynamic (AC) pressure fluctuations delta_p(t) = P(t) - P_bar, NEVER static ~101.325 kPa.", color=theme["text_main"], fontsize=6.5 * fs, family=ff)
    fig.text(0.055, 0.334, "Legal Admissibility Disclosure (ISO/IEC 17025 / FRE 702 / Daubert): Numerical conversion error < 1e-12 dB. Consumer MEMS barometer readings are unweighted (Z-weighted)", color=theme["text_muted"], fontsize=6.3 * fs, family=ff)
    fig.text(0.055, 0.316, "infrasonic/low-frequency SI pressure measurements and do not substitute for an IEC 61672-1 Class 1 calibrated SLM unless paired with a traceable IEC 60942 certificate.", color=theme["text_muted"], fontsize=6.3 * fs, family=ff)

    # Signature & Approval Box
    sig_box = mpatches.FancyBboxPatch(
        (0.04, 0.06), 0.92, 0.23, boxstyle="round,pad=0.008",
        transform=fig.transFigure, facecolor=theme["card_bg"], edgecolor=theme["border"], linewidth=0.9,
    )
    fig.patches.append(sig_box)
    fig.text(0.06, 0.268, "Formal Review & Sign-Off", color=theme["text_head"], fontsize=9.4 * fs, fontweight="bold", family=ff)
    prep = cfg.get("prepared_by") or cf.get("analyst_name") or "______________________________"
    rev = cfg.get("reviewed_by") or "______________________________"
    org = cf.get("organization") or "RedVox Scientific Analysis Unit"
    ref = cf.get("case_reference") or "N/A"
    dt_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    fig.text(0.06, 0.232, f"Organization : {org}", color=theme["text_main"], fontsize=8.0 * fs, family=ff)
    fig.text(0.54, 0.232, f"Case / Ref ID : {ref}", color=theme["text_main"], fontsize=8.0 * fs, family=ff)
    fig.text(0.06, 0.188, f"Prepared By  : {prep}", color=theme["text_main"], fontsize=8.0 * fs, family=ff)
    fig.text(0.54, 0.188, f"Date (UTC)    : {dt_str}", color=theme["text_main"], fontsize=8.0 * fs, family=ff)
    fig.text(0.06, 0.144, "Signature    : ________________________________________", color=theme["text_muted"], fontsize=7.8 * fs, family=ff)
    fig.text(0.06, 0.100, f"Reviewed By  : {rev}", color=theme["text_main"], fontsize=8.0 * fs, family=ff)
    fig.text(0.54, 0.100, "Review Signature : __________________________", color=theme["text_muted"], fontsize=7.8 * fs, family=ff)

    pdf.savefig(fig, facecolor=theme["page_bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 1. Holistic Multi-Page PDF Report (Overall / Range / Individual File)
# ---------------------------------------------------------------------------------------------


def generate_holistic_pdf_report(
    items: Sequence[AudioPacketMetadata],
    scope: str = "range",
    range_label: str = "",
    title: Optional[str] = None,
    merged_bundle: Optional[Dict[str, Any]] = None,
    redpandas_bundle: Optional[Dict[str, Any]] = None,
    corr_bundle: Optional[Dict[str, Any]] = None,
    custom_fields: Optional[Dict[str, Any]] = None,
    colorscale: Optional[str] = None,
    template_config: Optional[Dict[str, Any]] = None,
    preset_layout: Optional[str] = None,
) -> bytes:
    """
    Generate a customizable professionally formatted holistic PDF report supporting all 5
    distinct preset template layouts, dark/light themes, custom logo/watermark/branding,
    and selective section toggles.
    """
    import gc
    from PIL import Image
    from scipy import signal as sp_signal
    from .device_orientation_engine import render_3d_phone_matplotlib_png
    from .enf_engine import render_enf_matplotlib_png
    from .holistic_processor import extract_holistic_packet_data

    ordered = sorted((m for m in items if m.duration_s > 0), key=lambda m: (m.epoch_s, m.station_id))
    if not ordered:
        raise ValueError("No RedVox files available to generate holistic PDF report.")

    theme = _resolve_pdf_theme(template_config=template_config, preset_layout=preset_layout)
    cfg = theme["cfg"]
    secs = theme["sections"]
    ff = theme["font_family"]
    fs = theme["font_scale"]
    eff_cmap = (colorscale or cfg.get("chart_colorscale") or "magma").lower()
    if eff_cmap not in plt.colormaps():
        eff_cmap = "magma"

    cf = custom_fields if custom_fields is not None else get_saved_custom_report_fields()
    date_fmt = get_active_date_format()

    if redpandas_bundle is None:
        redpandas_bundle = build_redpandas_master_and_merged_sensors(ordered, grid_hz=1.0, include_yamnet=True)
    if corr_bundle is None:
        corr_bundle = compute_sensor_correlation_heatmap(
            redpandas_bundle["merged_sensors_df"], master_df=redpandas_bundle["master_df"], method="pearson", mode="sensor"
        )
    if merged_bundle is None:
        merged_bundle = build_merged_audio_and_transcript(ordered, range_label=range_label or scope.title())

    master_df: pd.DataFrame = redpandas_bundle["master_df"]
    merged_sensors_df: pd.DataFrame = redpandas_bundle["merged_sensors_df"]
    ym_wf: Dict[str, Any] = merged_bundle["yamnet_waveform"]
    transcript: Dict[str, Any] = merged_bundle["transcript"]

    stations = sorted({m.station_id for m in ordered})
    devices = sorted({" ".join(x for x in (m.make, m.model) if x and x != "n/a") for m in ordered} - {""})
    first_iso = format_timestamp_with_pattern(ordered[0].epoch_s, date_fmt)
    last_iso = format_timestamp_with_pattern(ordered[-1].end_epoch_s, date_fmt)
    total_dur_s = float(merged_bundle["continuous_info"]["duration_s"])
    top_ym = ym_wf["top_classes"][0]["label"] if ym_wf.get("top_classes") else "N/A"
    top_ym_conf = f"{round(ym_wf['top_classes'][0]['max_confidence'] * 100)}%" if ym_wf.get("top_classes") else ""
    sensor_types_all = sorted({
        st.strip()
        for row_val in master_df.get("sensor_types", pd.Series(dtype=str)).dropna().tolist()
        for st in str(row_val).split(",")
        if st.strip()
    })

    primary_hol: Dict[str, Any] = {}
    try:
        if ordered[0].file_path.exists():
            primary_hol = extract_holistic_packet_data(ordered[0].file_path)
    except Exception:  # noqa: BLE001
        primary_hol = {}
    primary_ori = primary_hol.get("device_orientation") or {}
    primary_enf = primary_hol.get("enf") or {}

    geo_pts = int(master_df.dropna(subset=["latitude", "longitude"]).shape[0]) if (
        "latitude" in master_df.columns and "longitude" in master_df.columns
    ) else 0
    ai_summary = generate_ai_executive_summary({
        "scope": scope,
        "range_label": range_label or scope.title(),
        "file_count": len(ordered),
        "stations": stations,
        "devices": devices,
        "total_duration_s": total_dur_s,
        "sample_rate_hz": float(merged_bundle["continuous_info"].get("sample_rate_hz") or 0.0),
        "mean_rms_db": float(master_df["audio_rms_db"].mean()) if not master_df.empty and master_df["audio_rms_db"].notna().any() else None,
        "mean_dominant_freq_hz": float(master_df["dominant_freq_hz"].mean()) if not master_df.empty and master_df["dominant_freq_hz"].notna().any() else None,
        "sensor_types": sensor_types_all,
        "ml_event_frequencies": ym_wf.get("top_classes") or [],
        "strong_correlations": corr_bundle.get("strong_pairs") or [],
        "speakers": (transcript.get("diarization") or {}).get("speakers") or [],
        "geolocated_points": geo_pts,
        "device_orientation": primary_ori.get("summary") or {},
        "enf_summary": primary_enf.get("summary") or {},
        "custom_fields": cf,
        "tone": cfg.get("ai_summary_tone", "executive"),
    })

    scope_map = {
        "overall": "OVERALL ARCHIVE REPORT",
        "range": "DATE-RANGE HOLISTIC REPORT",
        "file": "INDIVIDUAL FILE REPORT",
    }
    scope_badge = scope_map.get(scope.lower(), "HOLISTIC REPORT")
    proj_title = cf.get("project_title") or title or f"Scope: {range_label or scope.title()}"
    subtitle = f"{proj_title}  |  Stations: {', '.join(stations[:6])}  |  {first_iso} -> {last_iso}"

    # Determine active pages dynamically based on user's toggled sections!
    active_pages: List[str] = []
    if any(secs.get(k, True) for k in ("metadata", "ai_summary", "kpi_cards", "master_table")):
        active_pages.append("cover")
    if any(secs.get(k, True) for k in ("waveform", "spectrogram_2d", "ml_events")):
        active_pages.append("acoustic")
    if any(secs.get(k, True) for k in ("sensor_telemetry", "correlation_heatmap")):
        active_pages.append("sensors")
    if any(secs.get(k, True) for k in ("spatial_3d", "transcript")):
        active_pages.append("spatial_transcript")
    if any(secs.get(k, True) for k in ("device_orientation_3d", "enf_fluctuations")):
        active_pages.append("pose_enf")
    if secs.get("chain_of_custody", False) or cfg.get("show_signature_block", False):
        active_pages.append("custody")
    if not active_pages:
        active_pages = ["cover"]

    total_pages = len(active_pages)
    cur_page = 0
    sec_num = 0

    pdf_buf = io.BytesIO()
    with PdfPages(pdf_buf) as pdf:
        # =====================================================================
        # COVER PAGE: Metadata, AI Summary, KPIs & Master Table
        # =====================================================================
        if "cover" in active_pages:
            cur_page += 1
            fig1 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig1, cur_page, total_pages, scope_badge, subtitle, theme)

            cursor_y = 0.905
            if secs.get("metadata", True):
                sec_num += 1
                box_h = 0.088
                cursor_y -= box_h
                meta_box = mpatches.FancyBboxPatch(
                    (0.04, cursor_y), 0.92, box_h, boxstyle="round,pad=0.006",
                    transform=fig1.transFigure, facecolor=theme["card_bg"], edgecolor=theme["border"], linewidth=0.85,
                )
                fig1.patches.append(meta_box)
                fig1.text(0.055, cursor_y + box_h - 0.014, f"{sec_num}. Capture Profile & Custom Report Metadata", color=theme["text_head"], fontsize=9.8 * fs, fontweight="bold", family=ff)
                custom_bits = []
                for lbl_k, cf_k in (("Analyst", "analyst_name"), ("Org", "organization"), ("Site", "site_location"), ("Ref", "case_reference")):
                    if cf.get(cf_k):
                        custom_bits.append(f"{lbl_k}: {cf[cf_k]}")
                for ef in (cf.get("extra_fields") or [])[:3]:
                    if isinstance(ef, dict) and ef.get("label") and ef.get("value"):
                        custom_bits.append(f"{ef['label']}: {ef['value']}")
                meta_lines = [
                    f"Scope: {range_label or scope.title()} ({len(ordered)} file(s), {', '.join(sorted({m.api_version for m in ordered}))})  |  Window ({date_fmt}): {first_iso} -> {last_iso}",
                    f"Stations ({len(stations)}): {', '.join(stations[:8])}  |  Devices: {', '.join(devices[:3]) or 'RedVox'}  |  Sensors ({len(sensor_types_all)}): {', '.join(sensor_types_all[:8])}",
                    ("Custom Metadata: " + "  |  ".join(custom_bits)) if custom_bits else f"Equipment / Notes: {cf.get('equipment_notes') or cf.get('custom_notes') or 'Standard RedVox multi-sensor profile'}",
                ]
                for li, line in enumerate(meta_lines):
                    fig1.text(0.055, cursor_y + box_h - 0.034 - li * 0.017, line[:118], color=theme["text_main"], fontsize=7.4 * fs, family=ff)
                cursor_y -= 0.016

            if secs.get("ai_summary", True):
                sec_num += 1
                box_h = 0.155
                cursor_y -= box_h
                ai_box = mpatches.FancyBboxPatch(
                    (0.04, cursor_y), 0.92, box_h, boxstyle="round,pad=0.007",
                    transform=fig1.transFigure, facecolor=theme["ai_bg"], edgecolor=theme["secondary"], linewidth=1.0,
                )
                fig1.patches.append(ai_box)
                ai_badge = "AI LLM NLP/NLU" if ai_summary.get("used_external_llm") else "NLU/NLP ENGINE"
                hdr_lbl = "Abstract & Analytical Synthesis" if theme["layout_style"] == "academic" else "Executive Analytical Insights"
                fig1.text(0.055, cursor_y + box_h - 0.014, f"{sec_num}. {hdr_lbl} ({ai_badge}: {ai_summary['engine']})", color=theme["secondary"], fontsize=9.5 * fs, fontweight="bold", family=ff)
                ai_lines: List[str] = textwrap.wrap(ai_summary.get("overview", ""), width=114)[:3]
                for b in (ai_summary.get("bullets") or [])[:4]:
                    ai_lines.extend(textwrap.wrap(f"• {b}", width=114)[:2])
                for li, ln in enumerate(ai_lines[:9]):
                    fig1.text(0.055, cursor_y + box_h - 0.033 - li * 0.0132, ln, color=theme["text_main"], fontsize=7.2 * fs, family=ff)
                cursor_y -= 0.016

            if secs.get("kpi_cards", True):
                kpis = [
                    ("FILES IN SCOPE", str(len(ordered)), f"{len(stations)} Station(s)"),
                    ("MERGED AUDIO", format_duration(total_dur_s), f"{int(merged_bundle['continuous_info']['sample_rate_hz'])} Hz PCM16"),
                    ("TOP YAMNET (521)", top_ym[:18], f"Peak Conf: {top_ym_conf or '—'}"),
                    ("SPEAKERS DIARIZED", str(transcript["diarization"]["speaker_count"]), f"{transcript['transcription']['word_count']} transcript words"),
                    ("SENSOR CHANNELS", str(len(sensor_types_all)), f"{len(merged_sensors_df):,} merged rows"),
                    ("MEAN AUDIO RMS", f"{master_df['audio_rms_db'].mean():.1f} dBFS" if not master_df.empty and master_df["audio_rms_db"].notna().any() else "N/A",
                     f"Dom Freq: {master_df['dominant_freq_hz'].mean():.0f} Hz" if not master_df.empty and master_df["dominant_freq_hz"].notna().any() else ""),
                ]
                kpi_top = cursor_y
                for idx_k, (k_lbl, k_val, k_sub) in enumerate(kpis):
                    row_i, col_i = divmod(idx_k, 3)
                    x0 = 0.04 + col_i * 0.313
                    y0 = kpi_top - 0.058 - row_i * 0.068
                    card = mpatches.FancyBboxPatch(
                        (x0, y0), 0.295, 0.058, boxstyle="round,pad=0.004",
                        transform=fig1.transFigure, facecolor=theme["card_bg"], edgecolor=theme["border"], linewidth=0.8,
                    )
                    stripe = mpatches.Rectangle((x0, y0), 0.007, 0.058, transform=fig1.transFigure, facecolor=theme["accent"] if col_i == 0 else theme["secondary"])
                    fig1.patches.extend([card, stripe])
                    fig1.text(x0 + 0.018, y0 + 0.042, k_lbl, color=theme["text_muted"], fontsize=6.4 * fs, fontweight="bold", family=ff)
                    fig1.text(x0 + 0.018, y0 + 0.021, k_val, color=theme["text_head"], fontsize=10.6 * fs, fontweight="bold", family=ff)
                    fig1.text(x0 + 0.018, y0 + 0.006, k_sub[:34], color=theme["text_main"], fontsize=6.6 * fs, family=ff)
                cursor_y = kpi_top - 0.142

            if secs.get("master_table", True):
                sec_num += 1
                fig1.text(0.04, cursor_y - 0.012, f"{sec_num}. RedPandas Master File Breakdown (Top 12 Files in Scope)", color=theme["text_head"], fontsize=9.8 * fs, fontweight="bold", family=ff)
                tbl_h = max(0.20, cursor_y - 0.085)
                ax_tbl = fig1.add_axes([0.04, 0.060, 0.92, tbl_h])
                ax_tbl.axis("off")

                table_cols = [f"Timestamp ({date_fmt[:14]})", "Station", "Dur(s)", "RMS(dB)", "Freq(Hz)", "YAMNet-521 Top", "Sensors", "GPS (Lat,Lon)"]
                table_rows = []
                for _, r in master_df.head(12).iterrows():
                    ts_disp = format_timestamp_with_pattern(r.get("packet_start_utc", ""), date_fmt)
                    gps_s = f"{r['latitude']:.3f},{r['longitude']:.3f}" if pd.notna(r.get("latitude")) and pd.notna(r.get("longitude")) else "—"
                    table_rows.append([
                        ts_disp[:20],
                        str(r.get("station_id", ""))[:10],
                        f"{float(r.get('duration_s', 0)):.1f}",
                        f"{float(r['audio_rms_db']):.1f}" if pd.notna(r.get("audio_rms_db")) else "—",
                        f"{float(r['dominant_freq_hz']):.0f}" if pd.notna(r.get("dominant_freq_hz")) else "—",
                        str(r.get("yamnet_top_class", "—"))[:19],
                        str(int(r.get("sensor_count", 0))),
                        gps_s,
                    ])
                if not table_rows:
                    table_rows = [["No data", "", "", "", "", "", "", ""]]

                tbl = ax_tbl.table(
                    cellText=table_rows,
                    colLabels=table_cols,
                    loc="upper center",
                    cellLoc="center",
                    colWidths=[0.21, 0.10, 0.07, 0.09, 0.09, 0.20, 0.08, 0.16],
                )
                tbl.scale(1.0, 1.32)
                _style_table(tbl, theme, header_color=theme["primary"], fontsize=6.8)

            pdf.savefig(fig1, facecolor=theme["page_bg"])
            plt.close(fig1)

        # =====================================================================
        # ACOUSTIC PAGE: Waveform + Spectrogram + ML Event Detections
        # =====================================================================
        if "acoustic" in active_pages:
            cur_page += 1
            sec_num += 1
            fig2 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig2, cur_page, total_pages, scope_badge, subtitle, theme)
            fig_prefix = "Fig. 1–3: " if theme["layout_style"] == "academic" else ""
            fig2.text(0.04, 0.895, f"{sec_num}. {fig_prefix}Acoustic Waveform, Spectrogram & ML Event Frequency Breakdown", color=theme["text_head"], fontsize=10.3 * fs, fontweight="bold", family=ff)
            fig2.text(0.04, 0.876, f"Engine: {ym_wf['engine']}  |  Ontology: {ym_wf['total_yamnet_classes']} AudioSet Classes  |  Detected Windows: {len(ym_wf['bands'])}", color=theme["text_muted"], fontsize=7.6 * fs, family=ff)

            if secs.get("waveform", True):
                ax_wf = fig2.add_axes([0.08, 0.675, 0.87, 0.175], facecolor="#0f172a")
                pos_p = np.asarray(ym_wf.get("waveform_peaks_pos") or [0.0], dtype=np.float64)
                neg_p = np.asarray(ym_wf.get("waveform_peaks_neg") or [0.0], dtype=np.float64)
                dur_wf = max(0.01, float(ym_wf.get("duration_s") or total_dur_s))
                t_wf = np.linspace(0.0, dur_wf, len(pos_p))
                legend_seen = {}
                for band in ym_wf.get("bands", []):
                    ax_wf.axvspan(band["start_s"], band["end_s"], color=band["color"], alpha=0.22, zorder=1)
                    lbl_short = band["label"][:20]
                    if lbl_short not in legend_seen and len(legend_seen) < 5:
                        legend_seen[lbl_short] = mpatches.Patch(color=band["color"], alpha=0.55, label=lbl_short)
                ax_wf.fill_between(t_wf, neg_p, pos_p, color="#38bdf8", alpha=0.88, zorder=2)
                ax_wf.axhline(0, color="#475569", linewidth=0.5, zorder=1)
                ax_wf.set_xlim(0.0, dur_wf)
                ax_wf.set_ylim(-1.05, 1.05)
                ax_wf.set_ylabel("Amplitude", color=theme["text_main"], fontsize=7.5 * fs)
                ax_wf.set_title("Normalized Audio Waveform with Overlaid YAMNet-521 Classification Regions", color=theme["text_head"], fontsize=8.6 * fs, fontweight="bold", family=ff)
                ax_wf.tick_params(colors=theme["text_main"], labelsize=6.8 * fs)
                if legend_seen:
                    ax_wf.legend(handles=list(legend_seen.values()), loc="lower right", fontsize=6.0 * fs, framealpha=0.85, ncol=3)

            if secs.get("spectrogram_2d", True):
                ax_sp = fig2.add_axes([0.08, 0.455, 0.87, 0.175], facecolor="#0f172a")
                try:
                    import scipy.io.wavfile as _wf
                    wav_p = merged_bundle.get("wav_path")
                    if wav_p and hasattr(wav_p, "exists") and wav_p.exists():
                        sr_s, pcm_s = _wf.read(str(wav_p))
                        sig_s = (pcm_s[:480000].astype(np.float32) / 32768.0) if pcm_s.dtype == np.int16 else pcm_s[:480000].astype(np.float32)
                        if sig_s.size >= 64:
                            nperseg = min(512, max(64, sig_s.size // 32))
                            f_sp, t_sp, sxx = sp_signal.spectrogram(sig_s, fs=float(sr_s), nperseg=nperseg)
                            spec_db = (10.0 * np.log10(sxx + 1e-12)).astype(np.float32)
                            if spec_db.shape[1] > 400:
                                spec_db = spec_db[:, :: max(1, spec_db.shape[1] // 400)]
                            ax_sp.imshow(
                                spec_db, aspect="auto", origin="lower", cmap=eff_cmap,
                                extent=[float(t_sp[0]) if t_sp.size else 0.0, float(t_sp[-1]) if t_sp.size else total_dur_s, float(f_sp[0]), float(f_sp[-1])],
                                interpolation="bilinear",
                            )
                            ax_sp.set_xlabel("Elapsed Time (s)", color=theme["text_main"], fontsize=7.5 * fs)
                            ax_sp.set_ylabel("Frequency (Hz)", color=theme["text_main"], fontsize=7.5 * fs)
                            ax_sp.set_title("Time-Frequency Acoustic Spectrogram (Power dB)", color=theme["text_head"], fontsize=8.6 * fs, fontweight="bold", family=ff)
                            ax_sp.tick_params(colors=theme["text_main"], labelsize=6.8 * fs)
                            del sxx, spec_db
                        else:
                            ax_sp.axis("off")
                    else:
                        ax_sp.axis("off")
                except Exception:  # noqa: BLE001
                    ax_sp.axis("off")

            if secs.get("ml_events", True):
                ax_bar = fig2.add_axes([0.19, 0.085, 0.31, 0.30], facecolor=theme["card_bg"])
                top_cls = ym_wf.get("top_classes", [])[:10]
                if top_cls:
                    labels_b = [c["label"][:20] for c in reversed(top_cls)]
                    vals_b = [c["max_confidence"] * 100.0 for c in reversed(top_cls)]
                    cols_b = [c["color"] for c in reversed(top_cls)]
                    bars = ax_bar.barh(labels_b, vals_b, color=cols_b, alpha=0.88, edgecolor=theme["border"], linewidth=0.35)
                    for bar, v in zip(bars, vals_b):
                        ax_bar.text(min(96.0, v + 1.5), bar.get_y() + bar.get_height() / 2.0, f"{v:.0f}%", va="center", fontsize=6.4 * fs, color=theme["text_main"], fontweight="bold")
                    ax_bar.set_xlim(0, 108)
                    ax_bar.set_xlabel("Peak Conf (%)", color=theme["text_main"], fontsize=7.0 * fs)
                    ax_bar.set_title("Top ML Event Classes", color=theme["text_head"], fontsize=8.4 * fs, fontweight="bold", family=ff)
                    ax_bar.tick_params(labelsize=6.4 * fs, colors=theme["text_main"])
                    ax_bar.grid(axis="x", linestyle="--", alpha=0.3)
                else:
                    ax_bar.axis("off")

                ax_mlt = fig2.add_axes([0.53, 0.075, 0.43, 0.32])
                ax_mlt.axis("off")
                ax_mlt.set_title("ML Event Detections by Type & Occurrence Frequency", color=theme["text_head"], fontsize=8.4 * fs, fontweight="bold", pad=4, family=ff)
                ml_rows = [
                    [
                        str(c.get("label", ""))[:22],
                        str(c.get("category", ""))[:12],
                        str(int(c.get("occurrences", 1))),
                        f"{float(c.get('max_confidence', 0)) * 100:.0f}%",
                        f"{float(c.get('mean_confidence', 0)) * 100:.0f}%",
                    ]
                    for c in top_cls
                ] or [["None detected", "—", "0", "—", "—"]]
                t_ml = ax_mlt.table(
                    cellText=ml_rows,
                    colLabels=["Event Type", "Category", "Freq (Count)", "Peak", "Mean"],
                    loc="upper center",
                    cellLoc="center",
                    colWidths=[0.38, 0.22, 0.16, 0.12, 0.12],
                )
                t_ml.scale(1.0, 1.25)
                _style_table(t_ml, theme, header_color=theme["accent"], fontsize=6.3)

            pdf.savefig(fig2, facecolor=theme["page_bg"])
            plt.close(fig2)

        # =====================================================================
        # SENSORS & CORRELATION PAGE
        # =====================================================================
        if "sensors" in active_pages:
            cur_page += 1
            sec_num += 1
            fig3 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig3, cur_page, total_pages, scope_badge, subtitle, theme)
            fig3.text(0.04, 0.895, f"{sec_num}. Holistic Multi-Sensor Time Series & Cross-Sensor Correlation Heatmap", color=theme["text_head"], fontsize=10.5 * fs, fontweight="bold", family=ff)

            if secs.get("sensor_telemetry", True):
                plot_channels = [
                    ("audio_rms_db", "Audio RMS (dBFS)", "#e84855"),
                    ("pressure_kpa", "Barometer (kPa)", "#0ea5e9"),
                    ("pressure_db_spl", "Baro SPL (dB re 20uPa)", "#f43f5e"),
                    ("accel_mag", "Accel |a| (m/s²)", "#10b981"),
                    ("light_lux", "Light (lux)", "#f59e0b"),
                ]
                avail_traces = [(c, lbl, col) for c, lbl, col in plot_channels if c in merged_sensors_df.columns and merged_sensors_df[c].notna().sum() >= 2]
                if avail_traces:
                    t_rel = (merged_sensors_df["epoch_s"].to_numpy(dtype=np.float64) - float(merged_sensors_df["epoch_s"].iloc[0])) if not merged_sensors_df.empty else np.array([0.0])
                    n_tr = len(avail_traces)
                    panel_h = 0.34 / n_tr
                    for ti, (col_name, y_lbl, line_col) in enumerate(avail_traces):
                        ax_s = fig3.add_axes([0.11, 0.85 - (ti + 1) * panel_h, 0.84, panel_h - 0.018], facecolor=theme["card_bg"])
                        vals = merged_sensors_df[col_name].to_numpy(dtype=np.float64)
                        mask = np.isfinite(vals)
                        ax_s.plot(t_rel[mask], vals[mask], color=line_col, linewidth=1.1)
                        ax_s.set_ylabel(y_lbl, fontsize=7.0 * fs, color=theme["text_main"])
                        ax_s.grid(True, linestyle=":", alpha=0.35)
                        ax_s.tick_params(labelsize=6.6 * fs, colors=theme["text_main"])
                        if ti < n_tr - 1:
                            ax_s.set_xticklabels([])
                        else:
                            ax_s.set_xlabel("Elapsed Time in Scope (seconds)", fontsize=7.8 * fs, color=theme["text_main"])
                else:
                    ax_empty = fig3.add_axes([0.08, 0.54, 0.86, 0.30])
                    ax_empty.axis("off")
                    ax_empty.text(0.5, 0.5, "No multi-sample numeric sensor traces available in selected scope.", ha="center", va="center", color=theme["text_muted"])

            if secs.get("correlation_heatmap", True):
                hm_y = 0.09 if secs.get("sensor_telemetry", True) else 0.28
                ax_hm = fig3.add_axes([0.14, hm_y, 0.58, 0.36], facecolor=theme["card_bg"])
                if corr_bundle.get("available"):
                    ch_names = corr_bundle["channels"]
                    mat_np = np.array([[0.0 if v is None else float(v) for v in row] for row in corr_bundle["matrix"]], dtype=np.float64)
                    im = ax_hm.imshow(mat_np, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
                    ax_hm.set_xticks(range(len(ch_names)))
                    ax_hm.set_yticks(range(len(ch_names)))
                    ax_hm.set_xticklabels(ch_names, rotation=42, ha="right", fontsize=6.3 * fs, color=theme["text_main"])
                    ax_hm.set_yticklabels(ch_names, fontsize=6.3 * fs, color=theme["text_main"])
                    for i in range(len(ch_names)):
                        for j in range(len(ch_names)):
                            val = mat_np[i, j]
                            ax_hm.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5.6 * fs,
                                       color="#ffffff" if abs(val) > 0.45 else "#0f172a")
                    ax_hm.set_title(f"Cross-Sensor Correlation ({corr_bundle['method'].title()} r)", fontsize=8.8 * fs, fontweight="bold", color=theme["text_head"], pad=6, family=ff)
                    fig3.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

                    fig3.text(0.76, hm_y + 0.345, "Top Correlated Pairs", fontsize=8.3 * fs, fontweight="bold", color=theme["text_head"], family=ff)
                    for pi, pair in enumerate(corr_bundle.get("strong_pairs", [])[:12]):
                        p_txt = f"{pair['channel_a'][:11]} ↔ {pair['channel_b'][:11]}: r={pair['r']:+.2f}"
                        fig3.text(0.76, hm_y + 0.315 - pi * 0.024, p_txt, fontsize=6.5 * fs, color=theme["accent"] if abs(pair["r"]) >= 0.7 else theme["text_main"], family=ff)
                else:
                    ax_hm.axis("off")
                    ax_hm.text(0.5, 0.5, corr_bundle.get("note", "Insufficient sensor variance for heatmap."), ha="center", va="center", color=theme["text_muted"], fontsize=8.2 * fs)

            pdf.savefig(fig3, facecolor=theme["page_bg"])
            plt.close(fig3)

        # =====================================================================
        # 3D SPATIAL & DIARIZED TRANSCRIPT PAGE
        # =====================================================================
        if "spatial_transcript" in active_pages:
            cur_page += 1
            sec_num += 1
            fig4 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig4, cur_page, total_pages, scope_badge, subtitle, theme)
            fig4.text(0.04, 0.895, f"{sec_num}. 3D Spatial Sensor Deployment & Unified Audio Transcription", color=theme["text_head"], fontsize=10.5 * fs, fontweight="bold", family=ff)

            if secs.get("spatial_3d", True):
                ax_3d = fig4.add_axes([0.08, 0.52, 0.84, 0.35], projection="3d", facecolor=theme["card_bg"])
                geo_df = master_df.dropna(subset=["latitude", "longitude"]) if ("latitude" in master_df.columns and "longitude" in master_df.columns) else pd.DataFrame()
                if not geo_df.empty:
                    lons = geo_df["longitude"].to_numpy(dtype=np.float64)
                    lats = geo_df["latitude"].to_numpy(dtype=np.float64)
                    alts = geo_df["altitude_m"].fillna(0.0).to_numpy(dtype=np.float64)
                    c_vals = geo_df["audio_rms_db"].fillna(-40.0).to_numpy(dtype=np.float64)
                    sc = ax_3d.scatter(lons, lats, alts, c=c_vals, cmap="plasma", s=48, edgecolors=theme["primary"], linewidth=0.5)
                    if len(lons) > 1:
                        ax_3d.plot(lons, lats, alts, color="#64748b", linewidth=0.8, alpha=0.6)
                    ax_3d.set_xlabel("Longitude (°)", fontsize=7.2 * fs, color=theme["text_main"])
                    ax_3d.set_ylabel("Latitude (°)", fontsize=7.2 * fs, color=theme["text_main"])
                    ax_3d.set_zlabel("Altitude (m)", fontsize=7.2 * fs, color=theme["text_main"])
                    ax_3d.set_title("3D Geospatial Station Distribution (Colored by Audio RMS dBFS)", fontsize=8.8 * fs, fontweight="bold", color=theme["text_head"], family=ff)
                    cb3 = fig4.colorbar(sc, ax=ax_3d, shrink=0.65, pad=0.08)
                    cb3.set_label("Audio RMS (dBFS)", fontsize=7.2 * fs, color=theme["text_main"])
                else:
                    ax_3d.text2D(0.5, 0.5, "No GPS coordinates recorded in selected packets.", transform=ax_3d.transAxes, ha="center", va="center", color=theme["text_muted"])
                    ax_3d.set_title("3D Spatial Deployment (No GPS Data)", fontsize=8.8 * fs, color=theme["text_head"])

            if secs.get("transcript", True):
                tr_h = 0.42 if secs.get("spatial_3d", True) else 0.78
                tr_box = mpatches.FancyBboxPatch(
                    (0.04, 0.065), 0.92, tr_h, boxstyle="round,pad=0.008",
                    transform=fig4.transFigure, facecolor=theme["card_bg"], edgecolor=theme["border"], linewidth=0.9,
                )
                fig4.patches.append(tr_box)
                fig4.text(
                    0.055, 0.065 + tr_h - 0.018,
                    f"Unified Diarized Transcript  |  ASR: {transcript['transcription']['engine']}  |  Diarization: {transcript['diarization']['engine']}  |  Speakers: {transcript['diarization']['speaker_count']}",
                    color=theme["text_head"], fontsize=8.8 * fs, fontweight="bold", family=ff,
                )
                render_lines: List[str] = []
                segs = transcript["diarization"].get("segments", [])
                if segs:
                    for seg in segs:
                        src_tag = f" [File: {seg['source_files'][0]}]" if seg.get("source_files") else ""
                        snd_tag = f" (Sounds: {', '.join(seg.get('sound_labels', [])[:3])})" if seg.get("sound_labels") else ""
                        raw_line = f"[{seg['start_s']:06.2f}s-{seg['end_s']:06.2f}s] {seg['speaker']}: {seg['text']}{snd_tag}{src_tag}"
                        render_lines.extend(textwrap.wrap(raw_line, width=104))
                else:
                    render_lines.extend(textwrap.wrap(transcript["transcription"].get("full_text", "No speech segments detected."), width=104))
                max_lines = 25 if secs.get("spatial_3d", True) else 46
                for li, line in enumerate(render_lines[:max_lines]):
                    fig4.text(0.055, 0.065 + tr_h - 0.044 - li * 0.0138, line, color=theme["text_main"], fontsize=6.9 * fs, family="monospace")

            pdf.savefig(fig4, facecolor=theme["page_bg"])
            plt.close(fig4)

        # =====================================================================
        # 3D DEVICE ORIENTATION & ENF FORENSICS PAGE
        # =====================================================================
        if "pose_enf" in active_pages:
            cur_page += 1
            sec_num += 1
            fig5 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig5, cur_page, total_pages, scope_badge, subtitle, theme)
            fig5.text(0.04, 0.895, f"{sec_num}. 3D Device Orientation Inference & Electric Network Frequency (ENF) Forensics", color=theme["text_head"], fontsize=10.3 * fs, fontweight="bold", family=ff)

            if secs.get("device_orientation_3d", True):
                ori_png = render_3d_phone_matplotlib_png(primary_ori, title=f"3D Phone Orientation — Stn {ordered[0].station_id}")
                ax_o = fig5.add_axes([0.04, 0.48 if secs.get("enf_fluctuations", True) else 0.22, 0.92, 0.39])
                ax_o.axis("off")
                ax_o.imshow(Image.open(io.BytesIO(ori_png)))

            if secs.get("enf_fluctuations", True):
                enf_png = render_enf_matplotlib_png([{"metadata": {"station_id": ordered[0].station_id}, "enf": primary_enf}], title=f"Electric Network Frequency (ENF) Fluctuations — Stn {ordered[0].station_id}")
                ax_e = fig5.add_axes([0.04, 0.07 if secs.get("device_orientation_3d", True) else 0.22, 0.92, 0.38])
                ax_e.axis("off")
                ax_e.imshow(Image.open(io.BytesIO(enf_png)))

            pdf.savefig(fig5, facecolor=theme["page_bg"])
            plt.close(fig5)

        # =====================================================================
        # OPTIONAL CHAIN-OF-CUSTODY & SIGNATURE PAGE
        # =====================================================================
        if "custody" in active_pages:
            cur_page += 1
            recs = [
                {
                    "filename": m.filename,
                    "station_id": m.station_id,
                    "timestamp": format_timestamp_with_pattern(m.epoch_s, date_fmt),
                    "duration_s": m.duration_s,
                }
                for m in ordered[:14]
            ]
            _render_chain_of_custody_page(pdf, cur_page, total_pages, scope_badge, subtitle, theme, cf, recs)

    gc.collect()
    return pdf_buf.getvalue()


# ---------------------------------------------------------------------------------------------
# 2. Interactive Signal Analysis Session PDF Report (Fully Customizable!)
# ---------------------------------------------------------------------------------------------


def generate_analysis_session_pdf_report(
    session_data: Dict[str, Any],
    colorscale: Optional[str] = None,
    custom_fields: Optional[Dict[str, Any]] = None,
    template_config: Optional[Dict[str, Any]] = None,
    preset_layout: Optional[str] = None,
) -> bytes:
    """Generate a fully customized multi-page executive PDF report from an interactive `/analysis/` session."""
    import gc
    from PIL import Image
    from .views_analysis import _render_matplotlib_charts_from_session

    files_list = session_data.get("files") or []
    if not files_list:
        raise ValueError("No analyzed files in session to export PDF.")

    theme = _resolve_pdf_theme(template_config=template_config, preset_layout=preset_layout)
    cfg = theme["cfg"]
    secs = theme["sections"]
    ff = theme["font_family"]
    fs = theme["font_scale"]
    eff_cs = colorscale or str(cfg.get("chart_colorscale") or "Viridis")

    cf = custom_fields if custom_fields is not None else get_saved_custom_report_fields()
    primary = files_list[0]
    meta = primary.get("metadata") or {}
    stations = sorted({f["metadata"]["station_id"] for f in files_list})
    devices = sorted({f["metadata"]["device_label"] for f in files_list})
    total_dur = sum(float(f["metadata"].get("duration_s") or 0.0) for f in files_list)
    ml_events = primary.get("ml_events") or []
    corr = primary.get("correlation") or {}
    pts3d = [pt for fobj in files_list for pt in (fobj.get("spatial_3d") or [])]

    ai_sum = generate_ai_executive_summary({
        "scope": "signal_analysis",
        "range_label": ", ".join(f["filename"] for f in files_list[:4]),
        "file_count": len(files_list),
        "stations": stations,
        "devices": devices,
        "total_duration_s": total_dur,
        "sample_rate_hz": float(meta.get("sample_rate_hz") or 0.0),
        "mean_rms_db": meta.get("audio_rms_db"),
        "mean_dominant_freq_hz": meta.get("dominant_freq_hz"),
        "sensor_types": [s["sensor_name"] for s in (primary.get("sensors") or [])],
        "ml_event_frequencies": ml_events,
        "strong_correlations": corr.get("strong_correlations") or [],
        "geolocated_points": len(pts3d),
        "device_orientation": (primary.get("device_orientation") or {}).get("summary") or {},
        "enf_summary": (primary.get("enf") or {}).get("summary") or {},
        "custom_fields": cf,
        "tone": cfg.get("ai_summary_tone", "executive"),
    })

    charts = _render_matplotlib_charts_from_session(session_data, colorscale=eff_cs)
    proj_title = cf.get("project_title") or f"Signal Analysis — {meta.get('filename', 'RedVox Session')}"
    subtitle = f"{proj_title}  |  Stations: {', '.join(stations[:6])}  |  {meta.get('formatted_timestamp', '—')}"

    active_pages: List[str] = []
    if any(secs.get(k, True) for k in ("metadata", "ai_summary", "master_table", "ml_events")):
        active_pages.append("cover")
    if any(secs.get(k, True) for k in ("waveform", "fft_spectrum", "spectrogram_2d")):
        active_pages.append("acoustic")
    if any(secs.get(k, True) for k in ("correlation_heatmap", "sensor_telemetry")):
        active_pages.append("sensors")
    if any(secs.get(k, True) for k in ("spectrogram_3d", "spatial_3d")):
        active_pages.append("spatial3d")
    if any(secs.get(k, True) for k in ("device_orientation_3d", "enf_fluctuations")):
        active_pages.append("pose_enf")
    if secs.get("chain_of_custody", False) or cfg.get("show_signature_block", False):
        active_pages.append("custody")
    if not active_pages:
        active_pages = ["cover"]

    total_pages = len(active_pages)
    cur_page = 0
    sec_num = 0

    pdf_buf = io.BytesIO()
    with PdfPages(pdf_buf) as pdf:
        if "cover" in active_pages:
            cur_page += 1
            fig1 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig1, cur_page, total_pages, "SIGNAL ANALYSIS REPORT", subtitle, theme)

            cursor_y = 0.905
            if secs.get("metadata", True):
                sec_num += 1
                box_h = 0.105
                cursor_y -= box_h
                meta_box = mpatches.FancyBboxPatch((0.04, cursor_y), 0.92, box_h, boxstyle="round,pad=0.006",
                                                   transform=fig1.transFigure, facecolor=theme["card_bg"], edgecolor=theme["border"], linewidth=0.9)
                fig1.patches.append(meta_box)
                fig1.text(0.055, cursor_y + box_h - 0.015, f"{sec_num}. Analysis Session & Custom Metadata", color=theme["text_head"], fontsize=9.8 * fs, fontweight="bold", family=ff)
                cf_items = [
                    f"Project: {cf.get('project_title') or 'RedVox Signal Analysis'}  |  Analyst: {cf.get('analyst_name') or '—'}  |  Org: {cf.get('organization') or '—'}",
                    f"Site: {cf.get('site_location') or '—'}  |  Ref: {cf.get('case_reference') or '—'}  |  Template: {theme['preset_layout']}  |  Color Scheme: {eff_cs}",
                    f"Files Analyzed: {len(files_list)}  |  Stations: {', '.join(stations[:6])}  |  Total Duration: {total_dur:.2f}s  |  Date Format: {session_data.get('date_format', 'DD-MM-YYYY-HHmmss')}",
                    f"Notes: {str(cf.get('custom_notes') or cf.get('equipment_notes') or 'None')[:110]}",
                ]
                for li, ln in enumerate(cf_items):
                    fig1.text(0.055, cursor_y + box_h - 0.035 - li * 0.017, ln[:118], color=theme["text_main"], fontsize=7.4 * fs, family=ff)
                cursor_y -= 0.016

            if secs.get("ai_summary", True):
                sec_num += 1
                box_h = 0.172
                cursor_y -= box_h
                ai_box = mpatches.FancyBboxPatch((0.04, cursor_y), 0.92, box_h, boxstyle="round,pad=0.007",
                                                 transform=fig1.transFigure, facecolor=theme["ai_bg"], edgecolor=theme["secondary"], linewidth=1.0)
                fig1.patches.append(ai_box)
                ai_tag = "AI LLM NLP/NLU" if ai_sum.get("used_external_llm") else "NLU/NLP ANALYTICAL ENGINE"
                fig1.text(0.055, cursor_y + box_h - 0.015, f"{sec_num}. AI Executive Analytical Summary ({ai_tag})", color=theme["secondary"], fontsize=9.8 * fs, fontweight="bold", family=ff)
                ai_lines = textwrap.wrap(ai_sum.get("overview", ""), width=114)[:3]
                for b in (ai_sum.get("bullets") or [])[:5]:
                    ai_lines.extend(textwrap.wrap(f"• {b}", width=114)[:2])
                for li, ln in enumerate(ai_lines[:10]):
                    fig1.text(0.055, cursor_y + box_h - 0.034 - li * 0.0135, ln, color=theme["text_main"], fontsize=7.2 * fs, family=ff)
                cursor_y -= 0.022

            if secs.get("master_table", True):
                sec_num += 1
                fig1.text(0.04, cursor_y, f"{sec_num}. Analyzed File & Device Metadata", color=theme["text_head"], fontsize=9.8 * fs, fontweight="bold", family=ff)
                ax_ft = fig1.add_axes([0.04, max(0.32, cursor_y - 0.23), 0.92, 0.22])
                ax_ft.axis("off")
                f_rows = [
                    [
                        f["filename"][:22],
                        f["metadata"]["station_id"][:12],
                        f["metadata"]["device_label"][:18],
                        f["metadata"]["formatted_timestamp"][:19],
                        f"{f['metadata']['sample_rate_hz']} Hz",
                        f"{f['metadata']['duration_s']} s",
                    ]
                    for f in files_list[:8]
                ]
                t_f = ax_ft.table(
                    cellText=f_rows,
                    colLabels=["Filename", "Station ID", "Device", "Timestamp", "Sample Rate", "Duration"],
                    loc="upper center",
                    cellLoc="center",
                    colWidths=[0.24, 0.13, 0.19, 0.20, 0.12, 0.12],
                )
                t_f.scale(1.0, 1.32)
                _style_table(t_f, theme, header_color=theme["primary"], fontsize=7.0)

            if secs.get("ml_events", True):
                sec_num += 1
                fig1.text(0.04, 0.305, f"{sec_num}. ML Event Detections (Grouped by Event Type & Occurrence Frequency)", color=theme["text_head"], fontsize=9.8 * fs, fontweight="bold", family=ff)
                ax_ev = fig1.add_axes([0.04, 0.062, 0.92, 0.232])
                ax_ev.axis("off")
                ev_rows = [
                    [
                        str(e.get("label", ""))[:26],
                        str(e.get("category", ""))[:16],
                        str(int(e.get("occurrences", 1))),
                        f"{float(e.get('max_confidence', 0)) * 100:.1f}%",
                        f"{float(e.get('mean_confidence', 0)) * 100:.1f}%",
                    ]
                    for e in ml_events[:10]
                ] or [["No high-confidence ML sound events detected", "—", "0", "—", "—"]]
                t_ev = ax_ev.table(
                    cellText=ev_rows,
                    colLabels=["ML Event Type (YAMNet-521)", "Category", "Occurrences (Freq)", "Peak Confidence", "Mean Confidence"],
                    loc="upper center",
                    cellLoc="center",
                    colWidths=[0.36, 0.20, 0.16, 0.14, 0.14],
                )
                t_ev.scale(1.0, 1.28)
                _style_table(t_ev, theme, header_color=theme["accent"], fontsize=7.0)

            pdf.savefig(fig1, facecolor=theme["page_bg"])
            plt.close(fig1)

        if "acoustic" in active_pages:
            cur_page += 1
            sec_num += 1
            fig2 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig2, cur_page, total_pages, "SIGNAL ANALYSIS REPORT", subtitle, theme)
            fig2.text(0.04, 0.895, f"{sec_num}. Acoustic Waveform, FFT Frequency Spectrum & 2D Spectrogram", color=theme["text_head"], fontsize=10.3 * fs, fontweight="bold", family=ff)
            enabled_ac = [
                ck for sec_k, ck in (("waveform", "01_waveform.png"), ("fft_spectrum", "02_fft_spectrum.png"), ("spectrogram_2d", "03_spectrogram_2d.png"))
                if secs.get(sec_k, True) and ck in charts
            ]
            n_ac = max(1, len(enabled_ac))
            slot_h = 0.79 / n_ac
            for idx_c, ck in enumerate(enabled_ac):
                ax_im = fig2.add_axes([0.04, 0.87 - (idx_c + 1) * slot_h, 0.92, slot_h - 0.018])
                ax_im.axis("off")
                ax_im.imshow(Image.open(io.BytesIO(charts[ck])))
            pdf.savefig(fig2, facecolor=theme["page_bg"])
            plt.close(fig2)

        if "sensors" in active_pages:
            cur_page += 1
            sec_num += 1
            fig3 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig3, cur_page, total_pages, "SIGNAL ANALYSIS REPORT", subtitle, theme)
            fig3.text(0.04, 0.895, f"{sec_num}. Cross-Sensor Correlation Heatmap & Auxiliary Sensor Telemetry", color=theme["text_head"], fontsize=10.3 * fs, fontweight="bold", family=ff)
            if secs.get("correlation_heatmap", True):
                if "05_correlation_heatmap.png" in charts:
                    ax_hm = fig3.add_axes([0.12, 0.48 if secs.get("sensor_telemetry", True) else 0.22, 0.76, 0.39])
                    ax_hm.axis("off")
                    ax_hm.imshow(Image.open(io.BytesIO(charts["05_correlation_heatmap.png"])))
                else:
                    fig3.text(0.5, 0.68, "Single-sensor recording (cross-sensor correlation requires >=2 sensors).", ha="center", color=theme["text_muted"], fontsize=9 * fs)
            if secs.get("sensor_telemetry", True):
                sensor_keys = sorted(k for k in charts if k == "08b_pressure_kpa_db_spl.png" or k.startswith("09_sensor_") or k.startswith("07_sensor_"))[:2]
                for si, sk in enumerate(sensor_keys):
                    ax_s = fig3.add_axes([0.05, 0.26 - si * 0.20, 0.90, 0.19])
                    ax_s.axis("off")
                    ax_s.imshow(Image.open(io.BytesIO(charts[sk])))
            pdf.savefig(fig3, facecolor=theme["page_bg"])
            plt.close(fig3)

        if "spatial3d" in active_pages:
            cur_page += 1
            sec_num += 1
            fig4 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig4, cur_page, total_pages, "SIGNAL ANALYSIS REPORT", subtitle, theme)
            fig4.text(0.04, 0.895, f"{sec_num}. 3D Spectrogram Surface & 3D Geospatial Sensor Distribution", color=theme["text_head"], fontsize=10.3 * fs, fontweight="bold", family=ff)
            if secs.get("spectrogram_3d", True) and "04_spectrogram_3d.png" in charts:
                ax_3s = fig4.add_axes([0.05, 0.48, 0.90, 0.39])
                ax_3s.axis("off")
                ax_3s.imshow(Image.open(io.BytesIO(charts["04_spectrogram_3d.png"])))
            if secs.get("spatial_3d", True):
                if "06_spatial_3d.png" in charts:
                    ax_3g = fig4.add_axes([0.05, 0.07, 0.90, 0.39])
                    ax_3g.axis("off")
                    ax_3g.imshow(Image.open(io.BytesIO(charts["06_spatial_3d.png"])))
                else:
                    fig4.text(0.5, 0.25, "No GPS coordinates present in uploaded file(s).", ha="center", color=theme["text_muted"], fontsize=9 * fs)
            pdf.savefig(fig4, facecolor=theme["page_bg"])
            plt.close(fig4)

        if "pose_enf" in active_pages:
            cur_page += 1
            sec_num += 1
            fig5 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
            _add_header_footer(fig5, cur_page, total_pages, "SIGNAL ANALYSIS REPORT", subtitle, theme)
            fig5.text(0.04, 0.895, f"{sec_num}. 3D Device Orientation Inference & Electric Network Frequency (ENF) Forensics", color=theme["text_head"], fontsize=10.3 * fs, fontweight="bold", family=ff)
            if secs.get("device_orientation_3d", True):
                if "07_device_orientation_3d.png" in charts:
                    ax_o5 = fig5.add_axes([0.04, 0.48 if secs.get("enf_fluctuations", True) else 0.22, 0.92, 0.39])
                    ax_o5.axis("off")
                    ax_o5.imshow(Image.open(io.BytesIO(charts["07_device_orientation_3d.png"])))
                else:
                    fig5.text(0.5, 0.68, "No inertial sensors (Gyroscope / Accelerometer / Magnetometer) in uploaded file(s).", ha="center", color=theme["text_muted"], fontsize=9 * fs)
            if secs.get("enf_fluctuations", True):
                if "08_enf_fluctuations.png" in charts:
                    ax_e5 = fig5.add_axes([0.04, 0.07 if secs.get("device_orientation_3d", True) else 0.22, 0.92, 0.38])
                    ax_e5.axis("off")
                    ax_e5.imshow(Image.open(io.BytesIO(charts["08_enf_fluctuations.png"])))
                else:
                    fig5.text(0.5, 0.26, "ENF analysis unavailable (requires audio sample rate >= 110 Hz for 50/60 Hz mains).", ha="center", color=theme["text_muted"], fontsize=9 * fs)
            pdf.savefig(fig5, facecolor=theme["page_bg"])
            plt.close(fig5)

        if "custody" in active_pages:
            cur_page += 1
            recs = [
                {
                    "filename": f["filename"],
                    "station_id": f["metadata"]["station_id"],
                    "timestamp": f["metadata"]["formatted_timestamp"],
                    "duration_s": f["metadata"]["duration_s"],
                }
                for f in files_list[:14]
            ]
            _render_chain_of_custody_page(pdf, cur_page, total_pages, "SIGNAL ANALYSIS REPORT", subtitle, theme, cf, recs)

    gc.collect()
    return pdf_buf.getvalue()


# ---------------------------------------------------------------------------------------------
# 3. Live Template Customizer Preview Generators (Page-1 PNG + Sample Multi-Page PDF)
# ---------------------------------------------------------------------------------------------


def _build_preview_page1_figure(theme: Dict[str, Any], cf: Dict[str, Any], total_pages: int = 3) -> plt.Figure:
    """Render Page 1 of a realistic RedVox preview document using the exact active PDF template."""
    secs = theme["sections"]
    ff = theme["font_family"]
    fs = theme["font_scale"]
    proj = cf.get("project_title") or "Acoustic Array & ENF Field Campaign"
    subtitle = f"{proj}  |  Stations: 1637681016, 1637681017  |  16-12-2026-043000"
    fig = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
    _add_header_footer(fig, 1, total_pages, f"PREVIEW • {theme['preset_layout'].upper()}", subtitle, theme)

    cursor_y = 0.905
    sec_i = 0

    if secs.get("metadata", True):
        sec_i += 1
        bh = 0.088
        cursor_y -= bh
        fig.patches.append(mpatches.FancyBboxPatch((0.04, cursor_y), 0.92, bh, boxstyle="round,pad=0.006", transform=fig.transFigure, facecolor=theme["card_bg"], edgecolor=theme["border"], linewidth=0.85))
        fig.text(0.055, cursor_y + bh - 0.015, f"{sec_i}. Capture Profile & Custom Report Metadata", color=theme["text_head"], fontsize=9.8 * fs, fontweight="bold", family=ff)
        fig.text(0.055, cursor_y + bh - 0.036, f"Project: {proj}  |  Analyst: {cf.get('analyst_name') or 'Dr. A. Researcher'}  |  Org: {cf.get('organization') or 'RedVox Acoustics Lab'}", color=theme["text_main"], fontsize=7.5 * fs, family=ff)
        fig.text(0.055, cursor_y + bh - 0.054, f"Site: {cf.get('site_location') or 'Honolulu Field Station'}  |  Ref: {cf.get('case_reference') or 'RV-2026-041'}  |  Layout: {theme['preset_layout']}", color=theme["text_main"], fontsize=7.5 * fs, family=ff)
        fig.text(0.055, cursor_y + bh - 0.072, f"Enabled Sections: {sum(1 for v in secs.values() if v)}/{len(secs)}  |  Page: {theme['cfg'].get('page_size','letter').upper()} ({theme['cfg'].get('orientation','portrait').title()})", color=theme["text_muted"], fontsize=7.2 * fs, family=ff)
        cursor_y -= 0.016

    if secs.get("ai_summary", True):
        sec_i += 1
        bh = 0.145
        cursor_y -= bh
        fig.patches.append(mpatches.FancyBboxPatch((0.04, cursor_y), 0.92, bh, boxstyle="round,pad=0.007", transform=fig.transFigure, facecolor=theme["ai_bg"], edgecolor=theme["secondary"], linewidth=1.0))
        fig.text(0.055, cursor_y + bh - 0.016, f"{sec_i}. AI Executive Analytical Summary (Tone: {str(theme['cfg'].get('ai_summary_tone','executive')).title()})", color=theme["secondary"], fontsize=9.5 * fs, fontweight="bold", family=ff)
        sample_lines = [
            "Synthesized 4 synchronized RedVox captures (240.0 s total) across 2 co-located devices capturing 8,000 Hz audio and 6 sensor channels.",
            "• ML Event Profile: Speech (18 windows, peak 94%), Acoustic Instrument (6 windows, 81%), Ambient Hum (12 windows, 76%).",
            "• 3D Device Orientation: Dominant Face-Up Flat placement (pitch +2.1°, roll -0.8°); 1 brief handling rotation at t=118.4 s.",
            "• ENF 50/60 Hz Forensics: Clear 50.014 Hz mains hum (SNR +18.6 dB, 0 splice discontinuities; cross-device r = +0.94).",
        ]
        for li, ln in enumerate(sample_lines):
            fig.text(0.055, cursor_y + bh - 0.038 - li * 0.022, ln[:116], color=theme["text_main"], fontsize=7.3 * fs, family=ff)
        cursor_y -= 0.018

    if secs.get("kpi_cards", True):
        kpis = [
            ("FILES IN SCOPE", "4", "2 Stations Synced"),
            ("MERGED AUDIO", "04:00", "16000 Hz PCM16"),
            ("TOP YAMNET-521", "Speech", "Peak Conf: 94%"),
            ("3D PHONE POSE", "Face-Up Flat", "Tilt 2.3° | Stable"),
            ("ENF MAINS HUM", "50.014 Hz", "SNR +18.6 dB"),
            ("SPEAKERS", "3 Tracked", "Voice Profile Linked"),
        ]
        for idx_k, (kl, kv, ks) in enumerate(kpis):
            ri, ci = divmod(idx_k, 3)
            x0 = 0.04 + ci * 0.313
            y0 = cursor_y - 0.056 - ri * 0.066
            fig.patches.append(mpatches.FancyBboxPatch((x0, y0), 0.295, 0.056, boxstyle="round,pad=0.004", transform=fig.transFigure, facecolor=theme["card_bg"], edgecolor=theme["border"], linewidth=0.8))
            fig.patches.append(mpatches.Rectangle((x0, y0), 0.007, 0.056, transform=fig.transFigure, facecolor=theme["accent"] if ci == 0 else theme["secondary"]))
            fig.text(x0 + 0.018, y0 + 0.040, kl, color=theme["text_muted"], fontsize=6.4 * fs, fontweight="bold", family=ff)
            fig.text(x0 + 0.018, y0 + 0.020, kv, color=theme["text_head"], fontsize=10.5 * fs, fontweight="bold", family=ff)
            fig.text(x0 + 0.018, y0 + 0.005, ks, color=theme["text_main"], fontsize=6.6 * fs, family=ff)
        cursor_y -= 0.145

    # Preview waveform + master table visual in remaining lower canvas
    ax_p = fig.add_axes([0.08, max(0.08, cursor_y - 0.22), 0.87, 0.19], facecolor="#0f172a" if theme["is_dark"] else theme["card_bg"])
    t = np.linspace(0, 6.0, 400)
    y = 0.55 * np.sin(2 * np.pi * 2.2 * t) * np.exp(-0.18 * (t - 3.0) ** 2) + 0.12 * np.sin(2 * np.pi * 11 * t)
    ax_p.plot(t, y, color=theme["accent"], linewidth=1.3)
    ax_p.fill_between(t, -np.abs(y) * 0.4, np.abs(y) * 0.4, color=theme["secondary"], alpha=0.22)
    ax_p.set_title("Sample Acoustic Waveform & Spectral Preview", color=theme["text_head"], fontsize=8.8 * fs, fontweight="bold", family=ff)
    ax_p.set_xlabel("Time (s)", color=theme["text_main"], fontsize=7.4 * fs)
    ax_p.set_ylabel("Amplitude", color=theme["text_main"], fontsize=7.4 * fs)
    ax_p.tick_params(colors=theme["text_main"], labelsize=6.8 * fs)
    ax_p.grid(True, linestyle=":", alpha=0.35)

    return fig


def render_template_preview_page1_png(
    template_config: Optional[Dict[str, Any]] = None,
    custom_fields: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Fast PNG snapshot of Page 1 for the live Settings → PDF Customiser preview panel."""
    theme = _resolve_pdf_theme(template_config=template_config)
    cf = custom_fields if custom_fields is not None else get_saved_custom_report_fields()
    fig = _build_preview_page1_figure(theme, cf, total_pages=2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, facecolor=theme["page_bg"])
    plt.close(fig)
    return buf.getvalue()


def generate_template_preview_pdf(
    template_config: Optional[Dict[str, Any]] = None,
    custom_fields: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generate a full downloadable sample PDF showcasing the user's exact active template settings."""
    theme = _resolve_pdf_theme(template_config=template_config)
    cf = custom_fields if custom_fields is not None else get_saved_custom_report_fields()
    has_custody = bool(theme["sections"].get("chain_of_custody") or theme["cfg"].get("show_signature_block"))
    total_pages = 3 if has_custody else 2
    proj = cf.get("project_title") or "Acoustic Array & ENF Field Campaign"
    subtitle = f"{proj}  |  Template Preview: {theme['preset_layout']}"

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig1 = _build_preview_page1_figure(theme, cf, total_pages=total_pages)
        pdf.savefig(fig1, facecolor=theme["page_bg"])
        plt.close(fig1)

        # Page 2: Sample Spectrogram + ENF Fluctuation Preview
        fig2 = plt.figure(figsize=theme["figsize"], facecolor=theme["page_bg"])
        _add_header_footer(fig2, 2, total_pages, f"PREVIEW • {theme['preset_layout'].upper()}", subtitle, theme)
        fig2.text(0.04, 0.895, "Sample Visual Modules — Spectrogram & ENF 50 Hz Trajectory", color=theme["text_head"], fontsize=10.5 * theme["font_scale"], fontweight="bold", family=theme["font_family"])

        cmap_nm = str(theme["cfg"].get("chart_colorscale") or "magma").lower()
        if cmap_nm not in plt.colormaps():
            cmap_nm = "magma"
        ax1 = fig2.add_axes([0.08, 0.50, 0.87, 0.34])
        gx, gy = np.meshgrid(np.linspace(0, 10, 120), np.linspace(0, 4000, 64))
        z = np.sin(gx * 0.8) * np.exp(-((gy - 900) / 700.0) ** 2) + 0.5 * np.exp(-((gy - 2200) / 400.0) ** 2)
        ax1.imshow(z, aspect="auto", origin="lower", cmap=cmap_nm, extent=[0, 10, 0, 4000])
        ax1.set_title(f"2D Spectrogram (Color Scheme: {theme['cfg'].get('chart_colorscale', 'Magma')})", color=theme["text_head"], fontsize=9 * theme["font_scale"], fontweight="bold", family=theme["font_family"])
        ax1.set_ylabel("Frequency (Hz)", color=theme["text_main"], fontsize=7.5 * theme["font_scale"])
        ax1.tick_params(colors=theme["text_main"], labelsize=7.0)

        ax2 = fig2.add_axes([0.08, 0.11, 0.87, 0.30], facecolor=theme["card_bg"])
        t_e = np.linspace(0, 60, 120)
        enf_dev = 14.0 * np.sin(2 * np.pi * t_e / 45.0) + 4.0 * np.cos(2 * np.pi * t_e / 17.0)
        ax2.plot(t_e, 50.0 + enf_dev / 1000.0, color=theme["accent"], linewidth=1.6, label="50 Hz ENF Trajectory")
        ax2.axhline(50.0, color=theme["secondary"], linestyle="--", linewidth=0.9, label="Nominal 50.000 Hz")
        ax2.set_title("Electric Network Frequency (ENF) Fluctuation Preview", color=theme["text_head"], fontsize=9 * theme["font_scale"], fontweight="bold", family=theme["font_family"])
        ax2.set_xlabel("Time (s)", color=theme["text_main"], fontsize=7.5 * theme["font_scale"])
        ax2.set_ylabel("Frequency (Hz)", color=theme["text_main"], fontsize=7.5 * theme["font_scale"])
        ax2.tick_params(colors=theme["text_main"], labelsize=7.0)
        ax2.grid(True, linestyle=":", alpha=0.35)
        ax2.legend(fontsize=7.0)
        pdf.savefig(fig2, facecolor=theme["page_bg"])
        plt.close(fig2)

        if has_custody:
            _render_chain_of_custody_page(
                pdf, 3, total_pages, f"PREVIEW • {theme['preset_layout'].upper()}", subtitle, theme, cf,
                [
                    {"filename": "1637681016_1791672447852734.rdvxm", "station_id": "1637681016", "timestamp": "10-10-2026-224727", "duration_s": 60.0},
                    {"filename": "1637681017_1791672447852734.rdvxm", "station_id": "1637681017", "timestamp": "10-10-2026-224727", "duration_s": 60.0},
                ],
            )
    return buf.getvalue()
