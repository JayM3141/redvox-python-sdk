"""
Professionally Formatted Holistic RedVox PDF Report Generator.

Supports ALL three report scopes requested:
  - ``scope='overall'``: Entire RedVox archive summary & multi-station breakdown
  - ``scope='range'``: Any selected date range (12h, 1d, 3d, 7d, 1 month, or custom UTC)
  - ``scope='file'``: Deep single-file forensic breakdown

Uses ``matplotlib.backends.backend_pdf.PdfPages`` (always installed in both local `.venv`
and Docker containers with zero missing dependency risk) to produce crisp, branded US-Letter
multi-page PDFs containing:
  Page 1: Executive Header Banner, Scope & Hardware Metadata, 6 KPI Cards & RedPandas Master Table
  Page 2: Audio Waveform overlaid with YAMNet (521-Class) Classification Bands & Top Classes Bar Chart
  Page 3: Holistic Multi-Sensor Time Series & Sensor / Cross-Sensor Correlation Matrix Heatmap
  Page 4: 3D Spatial Sensor Deployment & Unified Merged/File Diarized Transcript
"""

from __future__ import annotations

import io
import textwrap
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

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
)
from .redpandas_engine import (
    build_redpandas_master_and_merged_sensors,
    compute_sensor_correlation_heatmap,
)
from .selective_engine import build_merged_audio_and_transcript

NAVY = "#1a2744"
CRIMSON = "#e84855"
SLATE = "#334155"
MUTED = "#64748b"
LIGHT_BG = "#f8fafc"
BORDER = "#cbd5e1"


def _add_header_footer(fig: plt.Figure, page_num: int, total_pages: int, scope_badge: str, subtitle: str) -> None:
    """Stamp consistent branded RedVox header bar and footer onto every PDF page."""
    # Top brand banner
    banner = mpatches.Rectangle((0.0, 0.935), 1.0, 0.065, transform=fig.transFigure, facecolor=NAVY, edgecolor="none", zorder=1)
    accent = mpatches.Rectangle((0.0, 0.930), 1.0, 0.005, transform=fig.transFigure, facecolor=CRIMSON, edgecolor="none", zorder=2)
    fig.patches.extend([banner, accent])

    fig.text(0.04, 0.968, "REDVOX", color="#ffffff", fontsize=14, fontweight="bold", va="center", zorder=3)
    fig.text(0.165, 0.968, "HOLISTIC ACOUSTIC & MULTI-SENSOR INTELLIGENCE REPORT", color="#cbd5e1", fontsize=9.5, fontweight="bold", va="center", zorder=3)
    fig.text(0.96, 0.968, scope_badge.upper(), color="#38bdf8", fontsize=8.5, fontweight="bold", ha="right", va="center", zorder=3)
    fig.text(0.04, 0.945, subtitle[:115], color="#94a3b8", fontsize=7.5, va="center", zorder=3)

    # Footer separator & metadata
    fline = mpatches.Rectangle((0.04, 0.036), 0.92, 0.001, transform=fig.transFigure, facecolor=BORDER, edgecolor="none")
    fig.patches.append(fline)
    gen_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    fig.text(0.04, 0.020, f"RedVox Scientific Platform  |  Generated {gen_str}", color=MUTED, fontsize=7.5)
    fig.text(0.96, 0.020, f"Page {page_num} of {total_pages}", color=SLATE, fontsize=8, fontweight="bold", ha="right")


def generate_holistic_pdf_report(
    items: Sequence[AudioPacketMetadata],
    scope: str = "range",
    range_label: str = "",
    title: Optional[str] = None,
    merged_bundle: Optional[Dict[str, Any]] = None,
    redpandas_bundle: Optional[Dict[str, Any]] = None,
    corr_bundle: Optional[Dict[str, Any]] = None,
    custom_fields: Optional[Dict[str, Any]] = None,
    colorscale: str = "magma",
) -> bytes:
    """
    Generate a succinct, 4-page professionally formatted holistic PDF report with AI LLM NLP/NLU
    Executive Summary, saved custom user metadata fields, spectrogram, ML event detections by
    type & frequency, cross-sensor correlation heatmap, 3D spatial view, and diarized transcript.
    """
    import gc
    from scipy import signal as sp_signal

    ordered = sorted((m for m in items if m.duration_s > 0), key=lambda m: (m.epoch_s, m.station_id))
    if not ordered:
        raise ValueError("No RedVox files available to generate holistic PDF report.")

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

    # Extract primary 3D Device Orientation & ENF Fluctuation data for AI summary + Page 5 figures
    from PIL import Image
    from .device_orientation_engine import render_3d_phone_matplotlib_png
    from .enf_engine import render_enf_matplotlib_png
    from .holistic_processor import extract_holistic_packet_data

    primary_hol: Dict[str, Any] = {}
    try:
        if ordered[0].file_path.exists():
            primary_hol = extract_holistic_packet_data(ordered[0].file_path)
    except Exception:  # noqa: BLE001
        primary_hol = {}
    primary_ori = primary_hol.get("device_orientation") or {}
    primary_enf = primary_hol.get("enf") or {}

    # Generate AI LLM NLP/NLU Executive Summary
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
    })

    scope_map = {
        "overall": "OVERALL ARCHIVE REPORT",
        "range": "DATE-RANGE HOLISTIC REPORT",
        "file": "INDIVIDUAL FILE REPORT",
    }
    scope_badge = scope_map.get(scope.lower(), "HOLISTIC REPORT")
    proj_title = cf.get("project_title") or title or f"Scope: {range_label or scope.title()}"
    subtitle = f"{proj_title}  |  Stations: {', '.join(stations[:6])}  |  {first_iso} -> {last_iso}"
    total_pages = 5

    pdf_buf = io.BytesIO()
    with PdfPages(pdf_buf) as pdf:
        # =====================================================================
        # PAGE 1: AI LLM Executive Summary, Custom Metadata, KPIs & Master Table
        # =====================================================================
        fig1 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig1, 1, total_pages, scope_badge, subtitle)

        # Section 1: Capture Scope + Persisted Custom User Metadata
        meta_box = mpatches.FancyBboxPatch(
            (0.04, 0.822), 0.92, 0.088, boxstyle="round,pad=0.007",
            transform=fig1.transFigure, facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=0.9
        )
        fig1.patches.append(meta_box)
        fig1.text(0.055, 0.896, "1. Capture Profile & Custom Report Metadata", color=NAVY, fontsize=10, fontweight="bold")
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
            fig1.text(0.055, 0.876 - li * 0.017, line[:120], color=SLATE, fontsize=7.6)

        # Section 2: AI LLM NLP/NLU Executive Summary Box
        ai_box = mpatches.FancyBboxPatch(
            (0.04, 0.652), 0.92, 0.155, boxstyle="round,pad=0.008",
            transform=fig1.transFigure, facecolor="#f0f9ff", edgecolor="#0284c7", linewidth=1.0
        )
        fig1.patches.append(ai_box)
        ai_badge = "AI LLM NLP/NLU" if ai_summary.get("used_external_llm") else "NLU/NLP ENGINE"
        fig1.text(0.055, 0.793, f"2. Executive Analytical Insights ({ai_badge}: {ai_summary['engine']})", color="#0369a1", fontsize=9.8, fontweight="bold")
        ai_lines: List[str] = textwrap.wrap(ai_summary.get("overview", ""), width=116)[:3]
        for b in (ai_summary.get("bullets") or [])[:4]:
            ai_lines.extend(textwrap.wrap(f"• {b}", width=116)[:2])
        for li, ln in enumerate(ai_lines[:9]):
            fig1.text(0.055, 0.774 - li * 0.0132, ln, color=SLATE, fontsize=7.3)

        # 6 KPI Metric Cards (2 rows x 3 columns)
        kpis = [
            ("FILES IN SCOPE", str(len(ordered)), f"{len(stations)} Station(s)"),
            ("MERGED AUDIO", format_duration(total_dur_s), f"{int(merged_bundle['continuous_info']['sample_rate_hz'])} Hz PCM16"),
            ("TOP YAMNET (521)", top_ym[:18], f"Peak Conf: {top_ym_conf or '—'}"),
            ("SPEAKERS DIARIZED", str(transcript["diarization"]["speaker_count"]), f"{transcript['transcription']['word_count']} transcript words"),
            ("SENSOR CHANNELS", str(len(sensor_types_all)), f"{len(merged_sensors_df):,} merged rows"),
            ("MEAN AUDIO RMS", f"{master_df['audio_rms_db'].mean():.1f} dBFS" if not master_df.empty and master_df["audio_rms_db"].notna().any() else "N/A",
             f"Dom Freq: {master_df['dominant_freq_hz'].mean():.0f} Hz" if not master_df.empty and master_df["dominant_freq_hz"].notna().any() else ""),
        ]
        for idx_k, (k_lbl, k_val, k_sub) in enumerate(kpis):
            row_i, col_i = divmod(idx_k, 3)
            x0 = 0.04 + col_i * 0.313
            y0 = 0.576 - row_i * 0.068
            card = mpatches.FancyBboxPatch(
                (x0, y0), 0.295, 0.058, boxstyle="round,pad=0.004",
                transform=fig1.transFigure, facecolor="#ffffff", edgecolor=BORDER, linewidth=0.8
            )
            stripe = mpatches.Rectangle((x0, y0), 0.007, 0.058, transform=fig1.transFigure, facecolor=CRIMSON if col_i == 0 else NAVY)
            fig1.patches.extend([card, stripe])
            fig1.text(x0 + 0.018, y0 + 0.042, k_lbl, color=MUTED, fontsize=6.6, fontweight="bold")
            fig1.text(x0 + 0.018, y0 + 0.021, k_val, color=NAVY, fontsize=11.0, fontweight="bold")
            fig1.text(x0 + 0.018, y0 + 0.006, k_sub[:34], color=SLATE, fontsize=6.8)

        # RedPandas Master Summary Table (Top 12 Files, Center-Aligned!)
        fig1.text(0.04, 0.484, "3. RedPandas Master File Breakdown (Top 12 Files in Scope)", color=NAVY, fontsize=10, fontweight="bold")
        ax_tbl = fig1.add_axes([0.04, 0.065, 0.92, 0.405])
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
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.0)
        tbl.scale(1.0, 1.35)
        for (r_i, c_i), cell in tbl.get_celld().items():
            cell.set_edgecolor(BORDER)
            cell.set_linewidth(0.5)
            if r_i == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#f1f5f9" if r_i % 2 == 0 else "#ffffff")
                cell.set_text_props(color=SLATE)
        if len(master_df) > 12:
            fig1.text(0.04, 0.050, f"Showing first 12 of {len(master_df)} files. Export full RedPandas Parquet / Excel / CSV for complete archive.", color=MUTED, fontsize=7.2, style="italic")

        pdf.savefig(fig1)
        plt.close(fig1)

        # =====================================================================
        # PAGE 2: Waveform + Spectrogram + ML Event Detections (Type & Frequency)
        # =====================================================================
        fig2 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig2, 2, total_pages, scope_badge, subtitle)
        fig2.text(0.04, 0.895, "4. Acoustic Waveform, Spectrogram & ML Event Frequency Breakdown", color=NAVY, fontsize=10.5, fontweight="bold")
        fig2.text(0.04, 0.876, f"Engine: {ym_wf['engine']}  |  Ontology: {ym_wf['total_yamnet_classes']} AudioSet Classes  |  Detected Windows: {len(ym_wf['bands'])}", color=MUTED, fontsize=7.8)

        # Top: Waveform with YAMNet bands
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
        ax_wf.set_ylabel("Amplitude", color=SLATE, fontsize=7.5)
        ax_wf.set_title("Normalized Audio Waveform with Overlaid YAMNet-521 Classification Regions", color=NAVY, fontsize=8.8, fontweight="bold")
        ax_wf.tick_params(colors=SLATE, labelsize=7.0)
        if legend_seen:
            ax_wf.legend(handles=list(legend_seen.values()), loc="lower right", fontsize=6.2, framealpha=0.85, ncol=3)

        # Middle: Low-RAM Spectrogram from merged WAV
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
                    im_sp = ax_sp.imshow(
                        spec_db, aspect="auto", origin="lower", cmap=colorscale if colorscale in plt.colormaps() else "magma",
                        extent=[float(t_sp[0]) if t_sp.size else 0.0, float(t_sp[-1]) if t_sp.size else dur_wf, float(f_sp[0]), float(f_sp[-1])],
                        interpolation="bilinear",
                    )
                    ax_sp.set_xlabel("Elapsed Time (s)", color=SLATE, fontsize=7.5)
                    ax_sp.set_ylabel("Frequency (Hz)", color=SLATE, fontsize=7.5)
                    ax_sp.set_title("Time-Frequency Acoustic Spectrogram (Power dB)", color=NAVY, fontsize=8.8, fontweight="bold")
                    ax_sp.tick_params(colors=SLATE, labelsize=7.0)
                    del sxx, spec_db
                else:
                    ax_sp.axis("off")
            else:
                ax_sp.axis("off")
        except Exception:  # noqa: BLE001
            ax_sp.axis("off")

        # Bottom Left: Top ML Classes Bar Chart | Bottom Right: ML Event Detections by Type & Frequency Table
        ax_bar = fig2.add_axes([0.19, 0.085, 0.31, 0.30])
        top_cls = ym_wf.get("top_classes", [])[:10]
        if top_cls:
            labels_b = [c["label"][:20] for c in reversed(top_cls)]
            vals_b = [c["max_confidence"] * 100.0 for c in reversed(top_cls)]
            cols_b = [c["color"] for c in reversed(top_cls)]
            bars = ax_bar.barh(labels_b, vals_b, color=cols_b, alpha=0.88, edgecolor=NAVY, linewidth=0.35)
            for bar, v in zip(bars, vals_b):
                ax_bar.text(min(96.0, v + 1.5), bar.get_y() + bar.get_height() / 2.0, f"{v:.0f}%", va="center", fontsize=6.5, color=SLATE, fontweight="bold")
            ax_bar.set_xlim(0, 108)
            ax_bar.set_xlabel("Peak Conf (%)", color=SLATE, fontsize=7.2)
            ax_bar.set_title("Top ML Event Classes", color=NAVY, fontsize=8.5, fontweight="bold")
            ax_bar.tick_params(labelsize=6.6, colors=SLATE)
            ax_bar.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax_bar.axis("off")

        ax_mlt = fig2.add_axes([0.53, 0.075, 0.43, 0.32])
        ax_mlt.axis("off")
        ax_mlt.set_title("ML Event Detections by Type & Occurrence Frequency", color=NAVY, fontsize=8.5, fontweight="bold", pad=4)
        ml_rows = []
        for c in top_cls:
            ml_rows.append([
                str(c.get("label", ""))[:22],
                str(c.get("category", ""))[:12],
                str(int(c.get("occurrences", 1))),
                f"{float(c.get('max_confidence', 0)) * 100:.0f}%",
                f"{float(c.get('mean_confidence', 0)) * 100:.0f}%",
            ])
        if not ml_rows:
            ml_rows = [["None detected", "—", "0", "—", "—"]]
        t_ml = ax_mlt.table(
            cellText=ml_rows,
            colLabels=["Event Type", "Category", "Freq (Count)", "Peak", "Mean"],
            loc="upper center",
            cellLoc="center",
            colWidths=[0.38, 0.22, 0.16, 0.12, 0.12],
        )
        t_ml.auto_set_font_size(False)
        t_ml.set_fontsize(6.4)
        t_ml.scale(1.0, 1.25)
        for (ri, ci), cell in t_ml.get_celld().items():
            cell.set_edgecolor(BORDER)
            cell.set_linewidth(0.4)
            if ri == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#f8fafc" if ri % 2 == 0 else "#ffffff")
                cell.set_text_props(color=SLATE)

        pdf.savefig(fig2)
        plt.close(fig2)

        # =====================================================================
        # PAGE 3: Multi-Sensor Time Series & Cross-Sensor Correlation Heatmap
        # =====================================================================
        fig3 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig3, 3, total_pages, scope_badge, subtitle)
        fig3.text(0.04, 0.895, "5. Holistic Multi-Sensor Time Series & Cross-Sensor Correlation Heatmap", color=NAVY, fontsize=11, fontweight="bold")

        # Top half: Multi-Sensor stacked traces
        plot_channels = [
            ("audio_rms_db", "Audio RMS (dBFS)", "#e84855"),
            ("pressure_kpa", "Barometer (kPa)", "#0ea5e9"),
            ("accel_mag", "Accel |a| (m/s²)", "#10b981"),
            ("light_lux", "Light (lux)", "#f59e0b"),
        ]
        avail_traces = [(c, lbl, col) for c, lbl, col in plot_channels if c in merged_sensors_df.columns and merged_sensors_df[c].notna().sum() >= 2]
        if avail_traces:
            t_rel = (merged_sensors_df["epoch_s"].to_numpy(dtype=np.float64) - float(merged_sensors_df["epoch_s"].iloc[0])) if not merged_sensors_df.empty else np.array([0.0])
            n_tr = len(avail_traces)
            panel_h = 0.34 / n_tr
            for ti, (col_name, y_lbl, line_col) in enumerate(avail_traces):
                ax_s = fig3.add_axes([0.11, 0.85 - (ti + 1) * panel_h, 0.84, panel_h - 0.018])
                vals = merged_sensors_df[col_name].to_numpy(dtype=np.float64)
                mask = np.isfinite(vals)
                ax_s.plot(t_rel[mask], vals[mask], color=line_col, linewidth=1.1)
                ax_s.set_ylabel(y_lbl, fontsize=7.2, color=SLATE)
                ax_s.grid(True, linestyle=":", alpha=0.4)
                ax_s.tick_params(labelsize=6.8, colors=SLATE)
                if ti < n_tr - 1:
                    ax_s.set_xticklabels([])
                else:
                    ax_s.set_xlabel("Elapsed Time in Scope (seconds)", fontsize=8, color=SLATE)
        else:
            ax_empty = fig3.add_axes([0.08, 0.54, 0.86, 0.30])
            ax_empty.axis("off")
            ax_empty.text(0.5, 0.5, "No multi-sample numeric sensor traces available in selected scope.", ha="center", va="center", color=MUTED)

        # Bottom half: Sensor & Cross-Sensor Correlation Heatmap
        ax_hm = fig3.add_axes([0.14, 0.09, 0.58, 0.36])
        if corr_bundle.get("available"):
            ch_names = corr_bundle["channels"]
            mat_np = np.array([[0.0 if v is None else float(v) for v in row] for row in corr_bundle["matrix"]], dtype=np.float64)
            im = ax_hm.imshow(mat_np, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
            ax_hm.set_xticks(range(len(ch_names)))
            ax_hm.set_yticks(range(len(ch_names)))
            ax_hm.set_xticklabels(ch_names, rotation=42, ha="right", fontsize=6.5, color=SLATE)
            ax_hm.set_yticklabels(ch_names, fontsize=6.5, color=SLATE)
            for i in range(len(ch_names)):
                for j in range(len(ch_names)):
                    val = mat_np[i, j]
                    ax_hm.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5.8,
                               color="#ffffff" if abs(val) > 0.45 else "#0f172a")
            ax_hm.set_title(f"Cross-Sensor Correlation ({corr_bundle['method'].title()} r)", fontsize=9, fontweight="bold", color=NAVY, pad=6)
            fig3.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

            # Strongest pairs callout box on the right
            fig3.text(0.76, 0.435, "Top Correlated Pairs", fontsize=8.5, fontweight="bold", color=NAVY)
            for pi, pair in enumerate(corr_bundle.get("strong_pairs", [])[:12]):
                p_txt = f"{pair['channel_a'][:11]} ↔ {pair['channel_b'][:11]}: r={pair['r']:+.2f}"
                fig3.text(0.76, 0.405 - pi * 0.024, p_txt, fontsize=6.6, color=CRIMSON if abs(pair["r"]) >= 0.7 else SLATE)
        else:
            ax_hm.axis("off")
            ax_hm.text(0.5, 0.5, corr_bundle.get("note", "Insufficient sensor variance for heatmap."), ha="center", va="center", color=MUTED, fontsize=8.5)

        pdf.savefig(fig3)
        plt.close(fig3)

        # =====================================================================
        # PAGE 4: 3D Spatial Deployment & Unified Diarized Transcript
        # =====================================================================
        fig4 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig4, 4, total_pages, scope_badge, subtitle)
        fig4.text(0.04, 0.895, "6. 3D Spatial Sensor Deployment & Unified Audio Transcription", color=NAVY, fontsize=11, fontweight="bold")

        # 3D Spatial plot (Lon, Lat, Alt colored by Audio RMS dB)
        ax_3d = fig4.add_axes([0.08, 0.52, 0.84, 0.35], projection="3d")
        geo_df = master_df.dropna(subset=["latitude", "longitude"]) if ("latitude" in master_df.columns and "longitude" in master_df.columns) else pd.DataFrame()
        if not geo_df.empty:
            lons = geo_df["longitude"].to_numpy(dtype=np.float64)
            lats = geo_df["latitude"].to_numpy(dtype=np.float64)
            alts = geo_df["altitude_m"].fillna(0.0).to_numpy(dtype=np.float64)
            c_vals = geo_df["audio_rms_db"].fillna(-40.0).to_numpy(dtype=np.float64)
            sc = ax_3d.scatter(lons, lats, alts, c=c_vals, cmap="plasma", s=48, edgecolors=NAVY, linewidth=0.5)
            if len(lons) > 1:
                ax_3d.plot(lons, lats, alts, color="#64748b", linewidth=0.8, alpha=0.6)
            ax_3d.set_xlabel("Longitude (°)", fontsize=7.5, color=SLATE)
            ax_3d.set_ylabel("Latitude (°)", fontsize=7.5, color=SLATE)
            ax_3d.set_zlabel("Altitude (m)", fontsize=7.5, color=SLATE)
            ax_3d.set_title("3D Geospatial Station / Capture Distribution (Colored by Acoustic RMS dBFS)", fontsize=9, fontweight="bold", color=NAVY)
            cb3 = fig4.colorbar(sc, ax=ax_3d, shrink=0.65, pad=0.08)
            cb3.set_label("Audio RMS (dBFS)", fontsize=7.5)
        else:
            ax_3d.text2D(0.5, 0.5, "No GPS coordinates recorded in selected packets.", transform=ax_3d.transAxes, ha="center", va="center", color=MUTED)
            ax_3d.set_title("3D Spatial Deployment (No GPS Data)", fontsize=9, color=NAVY)

        # Unified Merged / File Transcript & Speaker Diarization Box
        tr_box = mpatches.FancyBboxPatch(
            (0.04, 0.065), 0.92, 0.42, boxstyle="round,pad=0.008",
            transform=fig4.transFigure, facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=0.9
        )
        fig4.patches.append(tr_box)
        fig4.text(
            0.055, 0.468,
            f"Unified Diarized Transcript  |  ASR: {transcript['transcription']['engine']}  |  Diarization: {transcript['diarization']['engine']}  |  Speakers: {transcript['diarization']['speaker_count']}",
            color=NAVY, fontsize=9, fontweight="bold",
        )

        # Render wrapped diarized speaker lines + source file attribution cleanly inside the box
        render_lines: List[str] = []
        segs = transcript["diarization"].get("segments", [])
        if segs:
            for seg in segs:
                src_tag = f" [File: {seg['source_files'][0]}]" if seg.get("source_files") else ""
                snd_tag = f" (Sounds: {', '.join(seg.get('sound_labels', [])[:3])})" if seg.get("sound_labels") else ""
                raw_line = f"[{seg['start_s']:06.2f}s-{seg['end_s']:06.2f}s] {seg['speaker']}: {seg['text']}{snd_tag}{src_tag}"
                render_lines.extend(textwrap.wrap(raw_line, width=106))
        else:
            render_lines.extend(textwrap.wrap(transcript["transcription"].get("full_text", "No speech segments detected."), width=106))

        max_lines = 26
        for li, line in enumerate(render_lines[:max_lines]):
            fig4.text(0.055, 0.442 - li * 0.0138, line, color=SLATE, fontsize=7.0, family="monospace")
        if len(render_lines) > max_lines:
            fig4.text(0.055, 0.075, f"... ({len(render_lines) - max_lines} additional transcript lines — see attached .transcript.txt / .transcript.json)", color=MUTED, fontsize=7.0, style="italic")

        pdf.savefig(fig4)
        plt.close(fig4)

        # =====================================================================
        # PAGE 5: 3D Device Orientation & Placement + Electric Network Frequency (ENF)
        # =====================================================================
        fig5 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig5, 5, total_pages, scope_badge, subtitle)
        fig5.text(0.04, 0.895, "7. 3D Device Orientation Inference & Electric Network Frequency (ENF) Forensics", color=NAVY, fontsize=10.5, fontweight="bold")

        ori_png = render_3d_phone_matplotlib_png(
            primary_ori,
            title=f"3D Phone Orientation — Stn {ordered[0].station_id}",
        )
        ax_o = fig5.add_axes([0.04, 0.48, 0.92, 0.39])
        ax_o.axis("off")
        ax_o.imshow(Image.open(io.BytesIO(ori_png)))

        enf_png = render_enf_matplotlib_png(
            [{"metadata": {"station_id": ordered[0].station_id}, "enf": primary_enf}],
            title=f"Electric Network Frequency (ENF) Fluctuations — Stn {ordered[0].station_id}",
        )
        ax_e = fig5.add_axes([0.04, 0.07, 0.92, 0.38])
        ax_e.axis("off")
        ax_e.imshow(Image.open(io.BytesIO(enf_png)))

        pdf.savefig(fig5)
        plt.close(fig5)

    gc.collect()
    return pdf_buf.getvalue()


def generate_analysis_session_pdf_report(
    session_data: Dict[str, Any],
    colorscale: str = "Viridis",
    custom_fields: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Generate a succinct 4-page executive PDF report from an interactive ``/analysis/`` session
    containing:
      Page 1: Custom User Metadata + AI LLM NLP/NLU Executive Summary + KPIs + File Metadata Table
      Page 2: Audio Waveform + FFT + 2D Spectrogram + ML Event Detections (Type & Occurrence Frequency)
      Page 3: Auxiliary Multi-Sensor Plots + Cross-Sensor Correlation Matrix Heatmap
      Page 4: 3D Spectrogram Surface + 3D Geospatial Sensor & Event Distribution
    """
    import gc
    from PIL import Image
    from .views_analysis import _render_matplotlib_charts_from_session

    files_list = session_data.get("files") or []
    if not files_list:
        raise ValueError("No analyzed files in session to export PDF.")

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
    })

    charts = _render_matplotlib_charts_from_session(session_data, colorscale=colorscale)
    proj_title = cf.get("project_title") or f"Signal Analysis — {meta.get('filename', 'RedVox Session')}"
    subtitle = f"{proj_title}  |  Stations: {', '.join(stations[:6])}  |  {meta.get('formatted_timestamp', '—')}"
    total_pages = 5

    pdf_buf = io.BytesIO()
    with PdfPages(pdf_buf) as pdf:
        # PAGE 1: Custom Metadata + AI Executive Summary + File Summary Table
        fig1 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig1, 1, total_pages, "SIGNAL ANALYSIS REPORT", subtitle)

        # Custom metadata block
        meta_box = mpatches.FancyBboxPatch((0.04, 0.805), 0.92, 0.105, boxstyle="round,pad=0.007",
                                           transform=fig1.transFigure, facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=0.9)
        fig1.patches.append(meta_box)
        fig1.text(0.055, 0.895, "1. Analysis Session & Custom Metadata", color=NAVY, fontsize=10, fontweight="bold")
        cf_items = [
            f"Project: {cf.get('project_title') or 'RedVox Signal Analysis'}  |  Analyst: {cf.get('analyst_name') or '—'}  |  Org: {cf.get('organization') or '—'}",
            f"Site: {cf.get('site_location') or '—'}  |  Ref: {cf.get('case_reference') or '—'}  |  Color Scheme: {colorscale}",
            f"Files Analyzed: {len(files_list)}  |  Stations: {', '.join(stations[:6])}  |  Total Duration: {total_dur:.2f}s  |  Date Format: {session_data.get('date_format', 'DD-MM-YYYY-HHmmss')}",
            f"Notes: {str(cf.get('custom_notes') or cf.get('equipment_notes') or 'None')[:112]}",
        ]
        for li, ln in enumerate(cf_items):
            fig1.text(0.055, 0.875 - li * 0.017, ln[:120], color=SLATE, fontsize=7.6)

        # AI LLM NLP/NLU Executive Summary Box
        ai_box = mpatches.FancyBboxPatch((0.04, 0.615), 0.92, 0.175, boxstyle="round,pad=0.008",
                                         transform=fig1.transFigure, facecolor="#f0f9ff", edgecolor="#0284c7", linewidth=1.0)
        fig1.patches.append(ai_box)
        ai_tag = "AI LLM NLP/NLU" if ai_sum.get("used_external_llm") else "NLU/NLP ANALYTICAL ENGINE"
        fig1.text(0.055, 0.774, f"2. AI Executive Analytical Summary ({ai_tag})", color="#0369a1", fontsize=10, fontweight="bold")
        ai_lines = textwrap.wrap(ai_sum.get("overview", ""), width=116)[:3]
        for b in (ai_sum.get("bullets") or [])[:5]:
            ai_lines.extend(textwrap.wrap(f"• {b}", width=116)[:2])
        for li, ln in enumerate(ai_lines[:10]):
            fig1.text(0.055, 0.753 - li * 0.0135, ln, color=SLATE, fontsize=7.4)

        # File Metadata Table (Center-Aligned)
        fig1.text(0.04, 0.580, "3. Analyzed File & Device Metadata", color=NAVY, fontsize=10, fontweight="bold")
        ax_ft = fig1.add_axes([0.04, 0.34, 0.92, 0.225])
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
        t_f.auto_set_font_size(False)
        t_f.set_fontsize(7.2)
        t_f.scale(1.0, 1.35)
        for (ri, ci), cell in t_f.get_celld().items():
            cell.set_edgecolor(BORDER)
            if ri == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#f8fafc" if ri % 2 == 0 else "#ffffff")
                cell.set_text_props(color=SLATE)

        # ML Event Detections Frequency Summary Table on Page 1 Bottom
        fig1.text(0.04, 0.312, "4. ML Event Detections (Grouped by Event Type & Occurrence Frequency)", color=NAVY, fontsize=10, fontweight="bold")
        ax_ev = fig1.add_axes([0.04, 0.065, 0.92, 0.235])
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
        t_ev.auto_set_font_size(False)
        t_ev.set_fontsize(7.2)
        t_ev.scale(1.0, 1.30)
        for (ri, ci), cell in t_ev.get_celld().items():
            cell.set_edgecolor(BORDER)
            if ri == 0:
                cell.set_facecolor(CRIMSON)
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#f8fafc" if ri % 2 == 0 else "#ffffff")
                cell.set_text_props(color=SLATE)

        pdf.savefig(fig1)
        plt.close(fig1)

        # PAGE 2: Waveform + FFT + 2D Spectrogram
        fig2 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig2, 2, total_pages, "SIGNAL ANALYSIS REPORT", subtitle)
        fig2.text(0.04, 0.895, "5. Acoustic Waveform, FFT Frequency Spectrum & 2D Spectrogram", color=NAVY, fontsize=10.5, fontweight="bold")
        for idx_c, ck in enumerate(("01_waveform.png", "02_fft_spectrum.png", "03_spectrogram_2d.png")):
            if ck in charts:
                ax_im = fig2.add_axes([0.04, 0.61 - idx_c * 0.272, 0.92, 0.255])
                ax_im.axis("off")
                ax_im.imshow(Image.open(io.BytesIO(charts[ck])))
        pdf.savefig(fig2)
        plt.close(fig2)

        # PAGE 3: Cross-Sensor Correlation Heatmap + Auxiliary Sensors
        fig3 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig3, 3, total_pages, "SIGNAL ANALYSIS REPORT", subtitle)
        fig3.text(0.04, 0.895, "6. Cross-Sensor Correlation Heatmap & Auxiliary Sensor Telemetry", color=NAVY, fontsize=10.5, fontweight="bold")
        if "05_correlation_heatmap.png" in charts:
            ax_hm = fig3.add_axes([0.12, 0.48, 0.76, 0.39])
            ax_hm.axis("off")
            ax_hm.imshow(Image.open(io.BytesIO(charts["05_correlation_heatmap.png"])))
        else:
            fig3.text(0.5, 0.68, "Single-sensor recording (cross-sensor correlation requires >=2 sensors).", ha="center", color=MUTED, fontsize=9)
        sensor_keys = sorted(k for k in charts if k.startswith("09_sensor_") or k.startswith("07_sensor_"))[:2]
        for si, sk in enumerate(sensor_keys):
            ax_s = fig3.add_axes([0.05, 0.26 - si * 0.20, 0.90, 0.19])
            ax_s.axis("off")
            ax_s.imshow(Image.open(io.BytesIO(charts[sk])))
        pdf.savefig(fig3)
        plt.close(fig3)

        # PAGE 4: 3D Spectrogram Surface + 3D Geospatial Sensor Distribution
        fig4 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig4, 4, total_pages, "SIGNAL ANALYSIS REPORT", subtitle)
        fig4.text(0.04, 0.895, "7. 3D Spectrogram Surface & 3D Geospatial Sensor Distribution", color=NAVY, fontsize=10.5, fontweight="bold")
        if "04_spectrogram_3d.png" in charts:
            ax_3s = fig4.add_axes([0.05, 0.48, 0.90, 0.39])
            ax_3s.axis("off")
            ax_3s.imshow(Image.open(io.BytesIO(charts["04_spectrogram_3d.png"])))
        if "06_spatial_3d.png" in charts:
            ax_3g = fig4.add_axes([0.05, 0.07, 0.90, 0.39])
            ax_3g.axis("off")
            ax_3g.imshow(Image.open(io.BytesIO(charts["06_spatial_3d.png"])))
        else:
            fig4.text(0.5, 0.25, "No GPS coordinates present in uploaded file(s).", ha="center", color=MUTED, fontsize=9)
        pdf.savefig(fig4)
        plt.close(fig4)

        # PAGE 5: 3D Device Orientation Model + Electric Network Frequency (ENF) Fluctuations
        fig5 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig5, 5, total_pages, "SIGNAL ANALYSIS REPORT", subtitle)
        fig5.text(0.04, 0.895, "8. 3D Device Orientation Inference & Electric Network Frequency (ENF) Forensics", color=NAVY, fontsize=10.5, fontweight="bold")
        if "07_device_orientation_3d.png" in charts:
            ax_o5 = fig5.add_axes([0.04, 0.48, 0.92, 0.39])
            ax_o5.axis("off")
            ax_o5.imshow(Image.open(io.BytesIO(charts["07_device_orientation_3d.png"])))
        else:
            fig5.text(0.5, 0.68, "No inertial sensors (Gyroscope / Accelerometer / Magnetometer) in uploaded file(s).", ha="center", color=MUTED, fontsize=9)
        if "08_enf_fluctuations.png" in charts:
            ax_e5 = fig5.add_axes([0.04, 0.07, 0.92, 0.38])
            ax_e5.axis("off")
            ax_e5.imshow(Image.open(io.BytesIO(charts["08_enf_fluctuations.png"])))
        else:
            fig5.text(0.5, 0.26, "ENF analysis unavailable (requires audio sample rate >= 110 Hz for 50/60 Hz mains).", ha="center", color=MUTED, fontsize=9)
        pdf.savefig(fig5)
        plt.close(fig5)

    gc.collect()
    return pdf_buf.getvalue()
