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

from .audio_engine import AudioPacketMetadata, format_duration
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
) -> bytes:
    """
    Generate a complete, multi-page professionally formatted holistic PDF report for:
      - ``scope='overall'`` (all files in archive)
      - ``scope='range'`` (any selected date range)
      - ``scope='file'`` (single individual file)
    Returns raw PDF bytes.
    """
    ordered = sorted((m for m in items if m.duration_s > 0), key=lambda m: (m.epoch_s, m.station_id))
    if not ordered:
        raise ValueError("No RedVox files available to generate holistic PDF report.")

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
    first_iso = datetime.fromtimestamp(ordered[0].epoch_s, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    last_iso = datetime.fromtimestamp(ordered[-1].end_epoch_s, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    total_dur_s = float(merged_bundle["continuous_info"]["duration_s"])
    top_ym = ym_wf["top_classes"][0]["label"] if ym_wf.get("top_classes") else "N/A"
    top_ym_conf = f"{round(ym_wf['top_classes'][0]['max_confidence'] * 100)}%" if ym_wf.get("top_classes") else ""
    sensor_types_all = sorted({
        st.strip()
        for row_val in master_df.get("sensor_types", pd.Series(dtype=str)).dropna().tolist()
        for st in str(row_val).split(",")
        if st.strip()
    })

    scope_map = {
        "overall": "OVERALL ARCHIVE REPORT",
        "range": "DATE-RANGE HOLISTIC REPORT",
        "file": "INDIVIDUAL FILE REPORT",
    }
    scope_badge = scope_map.get(scope.lower(), "HOLISTIC REPORT")
    subtitle = title or f"Scope: {range_label or scope.title()}  |  Stations: {', '.join(stations[:6])}  |  {first_iso} -> {last_iso}"
    total_pages = 4

    pdf_buf = io.BytesIO()
    with PdfPages(pdf_buf) as pdf:
        # =====================================================================
        # PAGE 1: Executive Summary, KPI Cards & RedPandas Master File Table
        # =====================================================================
        fig1 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig1, 1, total_pages, scope_badge, subtitle)

        # Section 1: Executive Metadata Summary Box
        meta_box = mpatches.FancyBboxPatch(
            (0.04, 0.805), 0.92, 0.105, boxstyle="round,pad=0.008",
            transform=fig1.transFigure, facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=1.0
        )
        fig1.patches.append(meta_box)
        fig1.text(0.055, 0.890, "1. Executive Scope & Capture Profile", color=NAVY, fontsize=11, fontweight="bold")
        meta_lines = [
            f"Report Scope: {range_label or scope.title()}  ({len(ordered)} RedVox packet(s)  |  API: {', '.join(sorted({m.api_version for m in ordered}))})",
            f"Capture Window (UTC): {first_iso}  to  {last_iso}   |   Merged Continuous Duration: {format_duration(total_dur_s)} ({total_dur_s:.2f}s)",
            f"Station IDs ({len(stations)}): {', '.join(stations[:10])}{' ...' if len(stations) > 10 else ''}   |   Devices: {', '.join(devices[:4]) or 'RedVox'}",
            f"Holistic Sensors Captured ({len(sensor_types_all)}): {', '.join(sensor_types_all) or 'audio'}",
        ]
        for li, line in enumerate(meta_lines):
            fig1.text(0.055, 0.867 - li * 0.017, line[:118], color=SLATE, fontsize=8.2)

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
            y0 = 0.720 - row_i * 0.080
            card = mpatches.FancyBboxPatch(
                (x0, y0), 0.295, 0.068, boxstyle="round,pad=0.005",
                transform=fig1.transFigure, facecolor="#ffffff", edgecolor=BORDER, linewidth=0.9
            )
            stripe = mpatches.Rectangle((x0, y0), 0.007, 0.068, transform=fig1.transFigure, facecolor=CRIMSON if col_i == 0 else NAVY)
            fig1.patches.extend([card, stripe])
            fig1.text(x0 + 0.018, y0 + 0.050, k_lbl, color=MUTED, fontsize=7.0, fontweight="bold")
            fig1.text(x0 + 0.018, y0 + 0.025, k_val, color=NAVY, fontsize=12.5, fontweight="bold")
            fig1.text(x0 + 0.018, y0 + 0.008, k_sub[:34], color=SLATE, fontsize=7.2)

        # RedPandas Master Summary Table
        fig1.text(0.04, 0.610, "2. RedPandas Master Table Breakdown (Top 18 Files in Scope)", color=NAVY, fontsize=11, fontweight="bold")
        ax_tbl = fig1.add_axes([0.04, 0.07, 0.92, 0.525])
        ax_tbl.axis("off")

        table_cols = ["UTC Start", "Station", "Dur(s)", "RMS(dB)", "Freq(Hz)", "YAMNet-521 Top", "Sensors", "GPS (Lat,Lon)"]
        table_rows = []
        for _, r in master_df.head(18).iterrows():
            utc_s = str(r.get("packet_start_utc", ""))[:19].replace("T", " ")
            gps_s = f"{r['latitude']:.3f},{r['longitude']:.3f}" if pd.notna(r.get("latitude")) and pd.notna(r.get("longitude")) else "—"
            table_rows.append([
                utc_s,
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
            cellLoc="left",
            colWidths=[0.20, 0.11, 0.07, 0.09, 0.09, 0.20, 0.08, 0.16],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.2)
        tbl.scale(1.0, 1.38)
        for (r_i, c_i), cell in tbl.get_celld().items():
            cell.set_edgecolor(BORDER)
            cell.set_linewidth(0.5)
            if r_i == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#f1f5f9" if r_i % 2 == 0 else "#ffffff")
                cell.set_text_props(color=SLATE)
        if len(master_df) > 18:
            fig1.text(0.04, 0.052, f"Showing first 18 of {len(master_df)} files. Export the complete RedPandas Parquet / Excel / CSV master table for all rows.", color=MUTED, fontsize=7.5, style="italic")

        pdf.savefig(fig1)
        plt.close(fig1)

        # =====================================================================
        # PAGE 2: Acoustic Waveform + YAMNet (521-Class) Classification Overlay
        # =====================================================================
        fig2 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig2, 2, total_pages, scope_badge, subtitle)
        fig2.text(0.04, 0.895, "3. Acoustic Waveform & RedVox ML YAMNet (521-Class) Sound Classification", color=NAVY, fontsize=11, fontweight="bold")
        fig2.text(0.04, 0.875, f"Engine: {ym_wf['engine']}  |  Ontology: {ym_wf['total_yamnet_classes']} AudioSet Classes  |  Detected Segments: {len(ym_wf['bands'])}", color=MUTED, fontsize=8.2)

        ax_wf = fig2.add_axes([0.08, 0.56, 0.87, 0.28], facecolor="#0f172a")
        pos_p = np.asarray(ym_wf.get("waveform_peaks_pos") or [0.0], dtype=np.float64)
        neg_p = np.asarray(ym_wf.get("waveform_peaks_neg") or [0.0], dtype=np.float64)
        dur_wf = max(0.01, float(ym_wf.get("duration_s") or total_dur_s))
        t_wf = np.linspace(0.0, dur_wf, len(pos_p))

        # Colored YAMNet classification bands behind waveform
        legend_seen = {}
        for band in ym_wf.get("bands", []):
            ax_wf.axvspan(band["start_s"], band["end_s"], color=band["color"], alpha=0.22, zorder=1)
            lbl_short = band["label"][:22]
            if lbl_short not in legend_seen and len(legend_seen) < 6:
                legend_seen[lbl_short] = mpatches.Patch(color=band["color"], alpha=0.55, label=lbl_short)
            if (band["end_s"] - band["start_s"]) >= dur_wf * 0.08:
                mid_t = 0.5 * (band["start_s"] + band["end_s"])
                ax_wf.text(mid_t, 0.86, band["label"][:16], color="#f8fafc", fontsize=6.5, ha="center", va="top",
                           bbox=dict(boxstyle="round,pad=0.15", facecolor=band["color"], alpha=0.75, edgecolor="none"), zorder=4)

        ax_wf.fill_between(t_wf, neg_p, pos_p, color="#38bdf8", alpha=0.88, zorder=2)
        ax_wf.axhline(0, color="#475569", linewidth=0.6, zorder=1)
        ax_wf.set_xlim(0.0, dur_wf)
        ax_wf.set_ylim(-1.05, 1.05)
        ax_wf.set_xlabel("Merged / Recording Elapsed Time (seconds)", color=SLATE, fontsize=8.5)
        ax_wf.set_ylabel("Normalized Amplitude", color=SLATE, fontsize=8.5)
        ax_wf.set_title("Normalized Audio Waveform with Overlaid YAMNet-521 Classification Regions", color=NAVY, fontsize=9.5, fontweight="bold", pad=8)
        ax_wf.tick_params(colors=SLATE, labelsize=7.5)
        if legend_seen:
            ax_wf.legend(handles=list(legend_seen.values()), loc="lower right", fontsize=6.8, framealpha=0.85, ncol=3)

        # Horizontal bar chart of top 10 YAMNet 521 classes
        ax_bar = fig2.add_axes([0.28, 0.11, 0.67, 0.36])
        top_cls = ym_wf.get("top_classes", [])[:10]
        if top_cls:
            labels_b = [f"#{c['class_index']} {c['label'][:28]}" if c["class_index"] >= 0 else c["label"][:32] for c in reversed(top_cls)]
            vals_b = [c["max_confidence"] * 100.0 for c in reversed(top_cls)]
            cols_b = [c["color"] for c in reversed(top_cls)]
            bars = ax_bar.barh(labels_b, vals_b, color=cols_b, alpha=0.88, edgecolor=NAVY, linewidth=0.4)
            for bar, v in zip(bars, vals_b):
                ax_bar.text(min(98.0, v + 1.5), bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=7.5, color=SLATE, fontweight="bold")
            ax_bar.set_xlim(0, 108)
            ax_bar.set_xlabel("Peak Classification Confidence (%)", color=SLATE, fontsize=8.5)
            ax_bar.set_title("Top Detected YAMNet-521 Sound Classes Across Scope", color=NAVY, fontsize=9.5, fontweight="bold", pad=8)
            ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
            ax_bar.tick_params(labelsize=7.8, colors=SLATE)
        else:
            ax_bar.axis("off")
            ax_bar.text(0.5, 0.5, "No sound classes detected.", ha="center", va="center", color=MUTED)

        pdf.savefig(fig2)
        plt.close(fig2)

        # =====================================================================
        # PAGE 3: Multi-Sensor Time Series & Cross-Sensor Correlation Heatmap
        # =====================================================================
        fig3 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        _add_header_footer(fig3, 3, total_pages, scope_badge, subtitle)
        fig3.text(0.04, 0.895, "4. Holistic Multi-Sensor Time Series & Cross-Sensor Correlation Heatmap", color=NAVY, fontsize=11, fontweight="bold")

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
        fig4.text(0.04, 0.895, "5. 3D Spatial Sensor Deployment & Unified Audio Transcription", color=NAVY, fontsize=11, fontweight="bold")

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

    return pdf_buf.getvalue()
