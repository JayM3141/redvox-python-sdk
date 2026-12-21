"""
GIS Spatial Intelligence Engine for RedVox Data:
- Real geolocated GeoJSON FeatureCollections & 3D Spatial point clouds from RedVox packets
- Event filters (date range, station, YAMNet 521 class, SensorEventClassifier event, RMS dB)
- Freeform Polygon & N-Point Star spatial selection using Shapely
- Full KML, KMZ, and GMZ (gzipped/zipped KML) Import AND Export
- High-DPI 3D Geospatial visualization PNG + WebGL/Plotly 3D point payloads
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import logging
import math
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Point, Polygon, mapping, shape
from shapely.ops import unary_union

from .audio_engine import AudioPacketMetadata
from .redpandas_engine import build_redpandas_master_and_merged_sensors
from .yamnet_classes import CATEGORY_COLORS, classify_yamnet_category

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# 1. N-Point Star & Polygon Spatial Selection
# ---------------------------------------------------------------------------------------------


def build_star_polygon(
    center_lon: float,
    center_lat: float,
    outer_radius_km: float = 5.0,
    inner_radius_km: Optional[float] = None,
    points: int = 5,
    rotation_deg: float = 0.0,
) -> Dict[str, Any]:
    """
    Construct a closed GeoJSON ``Polygon`` shaped as an N-point Star centered at
    ``(center_lon, center_lat)`` using latitude-aware geodesic km-to-degree scaling.
    """
    n_pts = max(3, min(16, int(points)))
    outer_km = max(0.05, float(outer_radius_km))
    inner_km = max(0.02, float(inner_radius_km)) if inner_radius_km is not None else outer_km * 0.45

    cos_lat = max(0.05, math.cos(math.radians(center_lat)))
    km_per_deg_lat = 110.574
    km_per_deg_lon = 111.320 * cos_lat

    coords: List[List[float]] = []
    total_vertices = n_pts * 2
    rot_rad = math.radians(rotation_deg)
    for k in range(total_vertices):
        angle = rot_rad + (math.pi / 2.0) + (2.0 * math.pi * k / total_vertices)
        r_km = outer_km if (k % 2 == 0) else inner_km
        d_lat = (r_km * math.sin(angle)) / km_per_deg_lat
        d_lon = (r_km * math.cos(angle)) / km_per_deg_lon
        coords.append([round(center_lon + d_lon, 6), round(center_lat + d_lat, 6)])
    coords.append(coords[0])

    return {
        "type": "Feature",
        "properties": {
            "shape": "star",
            "points": n_pts,
            "center_lon": center_lon,
            "center_lat": center_lat,
            "outer_radius_km": round(outer_km, 3),
            "inner_radius_km": round(inner_km, 3),
            "rotation_deg": round(rotation_deg, 1),
        },
        "geometry": {
            "type": "Polygon",
            "coordinates": [coords],
        },
    }


def _extract_shapely_region(geojson_obj: Dict[str, Any]):
    """Normalize GeoJSON Polygon, MultiPolygon, Feature, or FeatureCollection into one Shapely geometry."""
    gtype = geojson_obj.get("type")
    if gtype == "FeatureCollection":
        geoms = []
        for feat in geojson_obj.get("features", []):
            g = feat.get("geometry")
            if g and g.get("type") in ("Polygon", "MultiPolygon"):
                geoms.append(shape(g))
        return unary_union(geoms) if geoms else None
    if gtype == "Feature":
        g = geojson_obj.get("geometry")
        return shape(g) if g else None
    if gtype in ("Polygon", "MultiPolygon"):
        return shape(geojson_obj)
    return None


def filter_features_by_geometry(
    features: Sequence[Dict[str, Any]],
    geojson_region: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Return all point features whose ``(lon, lat)`` falls inside or on the boundary of ``geojson_region``."""
    region = _extract_shapely_region(geojson_region)
    if region is None or region.is_empty:
        return []
    matched: List[Dict[str, Any]] = []
    for feat in features:
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        pt = Point(float(coords[0]), float(coords[1]))
        if region.covers(pt):
            matched.append(feat)
    return matched


# ---------------------------------------------------------------------------------------------
# 2. Real Spatial Dataset & 3D Geospatial Point Cloud Builder
# ---------------------------------------------------------------------------------------------


def build_spatial_dataset(
    items: Sequence[AudioPacketMetadata],
    yamnet_class: str = "",
    sensor_event: str = "",
    min_rms_db: Optional[float] = None,
    speaker: str = "",
    region_geojson: Optional[Dict[str, Any]] = None,
    redpandas_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build filtered GeoJSON FeatureCollection (point markers + per-station GPS tracks)
    and 3D spatial point cloud directly from real RedVox packets.
    """
    rp = redpandas_bundle or build_redpandas_master_and_merged_sensors(
        items, grid_hz=1.0, include_yamnet=True, max_timeseries_files=120
    )
    master_df = rp["master_df"]
    ym_filter = str(yamnet_class or "").strip().lower()
    ev_filter = str(sensor_event or "").strip().lower()
    spk_filter = str(speaker or "").strip().lower()

    point_features: List[Dict[str, Any]] = []
    tracks_by_station: Dict[str, List[List[float]]] = defaultdict(list)
    available_yamnet = set()
    available_sensor_events = set()
    stations_seen = set()

    if not master_df.empty:
        for _, row in master_df.iterrows():
            lat = row.get("latitude")
            lon = row.get("longitude")
            if lat is None or lon is None or (isinstance(lat, float) and math.isnan(lat)) or (isinstance(lon, float) and math.isnan(lon)):
                continue
            lat_f, lon_f = float(lat), float(lon)
            alt_raw = row.get("altitude_m")
            alt_f = float(alt_raw) if (alt_raw is not None and not (isinstance(alt_raw, float) and math.isnan(alt_raw))) else 0.0

            ym_lbl = str(row.get("yamnet_top_class") or "Environmental noise")
            ym_idx = int(row.get("yamnet_top_index") if row.get("yamnet_top_index") is not None else -1)
            ym_sc = float(row.get("yamnet_top_score") or 0.0)
            cat, color = classify_yamnet_category(ym_lbl, ym_idx if ym_idx >= 0 else None)
            s_events = str(row.get("sensor_events") or "")
            rms_raw = row.get("audio_rms_db")
            rms_f = float(rms_raw) if (rms_raw is not None and not (isinstance(rms_raw, float) and math.isnan(rms_raw))) else -60.0
            freq_raw = row.get("dominant_freq_hz")
            freq_f = float(freq_raw) if (freq_raw is not None and not (isinstance(freq_raw, float) and math.isnan(freq_raw))) else 0.0
            press_raw = row.get("pressure_mean_kpa")
            press_f = float(press_raw) if (press_raw is not None and not (isinstance(press_raw, float) and math.isnan(press_raw))) else None
            pspl_raw = row.get("pressure_db_spl_rms")
            pspl_f = float(pspl_raw) if (pspl_raw is not None and not (isinstance(pspl_raw, float) and math.isnan(pspl_raw))) else None
            ppk_raw = row.get("pressure_db_spl_peak")
            ppk_f = float(ppk_raw) if (ppk_raw is not None and not (isinstance(ppk_raw, float) and math.isnan(ppk_raw))) else None
            acc_raw = row.get("accel_mag_mean")
            acc_f = float(acc_raw) if (acc_raw is not None and not (isinstance(acc_raw, float) and math.isnan(acc_raw))) else None
            sid = str(row.get("station_id") or "Unknown")

            available_yamnet.add(ym_lbl)
            stations_seen.add(sid)
            for tok in s_events.split(";"):
                tok = tok.strip()
                if tok:
                    available_sensor_events.add(tok.split("(")[0].strip())

            # Apply event filters
            if ym_filter and ym_filter not in ym_lbl.lower() and ym_filter not in cat.lower():
                continue
            if ev_filter and ev_filter not in s_events.lower():
                continue
            if min_rms_db is not None and rms_f < float(min_rms_db):
                continue
            if spk_filter and spk_filter not in str(row.get("transcript_excerpt") or "").lower():
                continue

            feat = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(lon_f, 6), round(lat_f, 6), round(alt_f, 2)],
                },
                "properties": {
                    "file_id": str(row.get("file_id") or ""),
                    "canonical_stem": str(row.get("canonical_stem") or ""),
                    "station_id": sid,
                    "device": str(row.get("device") or "RedVox"),
                    "api_version": str(row.get("api_version") or ""),
                    "timestamp_utc": str(row.get("packet_start_utc") or ""),
                    "duration_s": round(float(row.get("duration_s") or 0.0), 3),
                    "latitude": round(lat_f, 6),
                    "longitude": round(lon_f, 6),
                    "altitude_m": round(alt_f, 2),
                    "audio_rms_db": round(rms_f, 2),
                    "dominant_freq_hz": round(freq_f, 1),
                    "pressure_mean_kpa": round(press_f, 4) if press_f is not None else None,
                    "pressure_db_spl_rms": round(pspl_f, 2) if pspl_f is not None else None,
                    "pressure_db_spl_peak": round(ppk_f, 2) if ppk_f is not None else None,
                    "accel_mag_mean": round(acc_f, 4) if acc_f is not None else None,
                    "yamnet_class": ym_lbl,
                    "yamnet_class_index": ym_idx,
                    "yamnet_confidence": round(ym_sc, 4),
                    "yamnet_category": cat,
                    "color": color,
                    "sensor_events": s_events,
                    "speaker_count": int(row.get("speaker_count") or 0),
                    "transcript_excerpt": str(row.get("transcript_excerpt") or ""),
                },
            }
            point_features.append(feat)

    # Optional spatial region filter (Freeform Polygon, Star, or Imported KML/KMZ/GMZ polygon)
    if region_geojson is not None:
        point_features = filter_features_by_geometry(point_features, region_geojson)

    # Build per-station trajectory LineStrings from matched points
    for f in point_features:
        p = f["properties"]
        tracks_by_station[p["station_id"]].append([p["longitude"], p["latitude"], p["altitude_m"]])

    track_features: List[Dict[str, Any]] = []
    for sid, coords in sorted(tracks_by_station.items()):
        if len(coords) >= 2:
            track_features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"station_id": sid, "feature_kind": "track", "point_count": len(coords)},
            })

    points_3d = [f["properties"] for f in point_features]
    if points_3d:
        center = [
            round(float(np.mean([p["longitude"] for p in points_3d])), 6),
            round(float(np.mean([p["latitude"] for p in points_3d])), 6),
        ]
    else:
        center = [-157.8171, 21.2969]

    return {
        "total_points": len(point_features),
        "total_tracks": len(track_features),
        "center": center,
        "stations": sorted(stations_seen),
        "available_yamnet_classes": sorted(available_yamnet),
        "available_sensor_events": sorted(available_sensor_events),
        "category_colors": CATEGORY_COLORS,
        "geojson": {
            "type": "FeatureCollection",
            "features": point_features + track_features,
        },
        "points_3d": points_3d,
        "matched_file_ids": [p["file_id"] for p in points_3d if p["file_id"]],
    }


def render_3d_spatial_png(points_3d: Sequence[Dict[str, Any]], color_by: str = "audio_rms_db") -> str:
    """Render a crisp dark-theme 3D Geospatial `(Longitude, Latitude, Altitude)` scatter & trajectory PNG (base64)."""
    fig = plt.figure(figsize=(10, 6.8), facecolor="#0f172a")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0f172a")
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#334155")
    ax.tick_params(colors="#cbd5e1", labelsize=8)

    if points_3d:
        lons = np.array([float(p["longitude"]) for p in points_3d])
        lats = np.array([float(p["latitude"]) for p in points_3d])
        alts = np.array([float(p.get("altitude_m") or 0.0) for p in points_3d])
        cvals = np.array([float(p.get(color_by) or 0.0) for p in points_3d])

        sc = ax.scatter(lons, lats, alts, c=cvals, cmap="plasma", s=65, edgecolors="#f8fafc", linewidth=0.5, alpha=0.92)
        by_st: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
        for p in points_3d:
            by_st[p["station_id"]].append((float(p["longitude"]), float(p["latitude"]), float(p.get("altitude_m") or 0.0)))
        for sid, pts in by_st.items():
            if len(pts) >= 2:
                xs, ys, zs = zip(*pts)
                ax.plot(xs, ys, zs, linewidth=1.2, alpha=0.65, label=f"Station {sid}")
            ax.text(pts[0][0], pts[0][1], pts[0][2], f" St-{sid}", color="#38bdf8", fontsize=8)
        cb = fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.08)
        cb.set_label(color_by.replace("_", " ").title(), color="#e2e8f0", fontsize=9)
        cb.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#e2e8f0")
    else:
        ax.text2D(0.5, 0.5, "No geolocated RedVox packets match current filters.", transform=ax.transAxes, ha="center", va="center", color="#94a3b8")

    ax.set_xlabel("Longitude (°)", color="#e2e8f0", fontsize=9)
    ax.set_ylabel("Latitude (°)", color="#e2e8f0", fontsize=9)
    ax.set_zlabel("Altitude (m)", color="#e2e8f0", fontsize=9)
    ax.set_title("RedVox 3D Spatial Sensor & Acoustic Event Distribution", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135, facecolor="#0f172a")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------------------------
# 3. Full KML / KMZ / GMZ Import & Export
# ---------------------------------------------------------------------------------------------


def _parse_kml_coords_text(coord_text: str) -> List[List[float]]:
    pts: List[List[float]] = []
    for tok in (coord_text or "").strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            try:
                lon = float(parts[0])
                lat = float(parts[1])
                if len(parts) >= 3:
                    pts.append([lon, lat, float(parts[2])])
                else:
                    pts.append([lon, lat])
            except ValueError:
                continue
    return pts


def parse_kml_kmz_gmz(raw_bytes: bytes, filename: str = "upload.kml") -> Dict[str, Any]:
    """
    Parse `.kml`, `.kmz` (ZIP containing `.kml`), OR `.gmz` (gzipped KML or zipped KMZ)
    into a clean GeoJSON ``FeatureCollection`` ready for rendering and Shapely spatial filtering.
    """
    kml_xml_bytes = raw_bytes
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "kml"

    # Unpack ZIP (.kmz / zip-encoded .gmz) or GZIP (.gmz / .kml.gz) transparently
    if raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            kml_members = [n for n in zf.namelist() if n.lower().endswith(".kml")]
            if not kml_members:
                raise ValueError("Uploaded KMZ/GMZ archive contains no .kml document.")
            kml_xml_bytes = zf.read(kml_members[0])
    elif raw_bytes[:2] == b"\x1f\x8b" or ext == "gmz":
        try:
            kml_xml_bytes = gzip.decompress(raw_bytes)
        except Exception:  # noqa: BLE001
            # Plain XML uploaded with .gmz extension
            kml_xml_bytes = raw_bytes

    root = ET.fromstring(kml_xml_bytes)

    def _strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    features: List[Dict[str, Any]] = []
    for elem in root.iter():
        if _strip_ns(elem.tag) != "Placemark":
            continue
        name = "Imported Region"
        desc = ""
        for child in elem:
            ctag = _strip_ns(child.tag)
            if ctag == "name" and child.text:
                name = child.text.strip()
            elif ctag == "description" and child.text:
                desc = child.text.strip()

        # Check for Polygon, LineString, or Point inside Placemark
        for sub in elem.iter():
            stag = _strip_ns(sub.tag)
            if stag == "Polygon":
                rings: List[List[List[float]]] = []
                for c_el in sub.iter():
                    if _strip_ns(c_el.tag) == "coordinates" and c_el.text:
                        ring = _parse_kml_coords_text(c_el.text)
                        if len(ring) >= 3:
                            if ring[0][:2] != ring[-1][:2]:
                                ring.append(ring[0])
                            rings.append([[p[0], p[1]] for p in ring])
                if rings:
                    features.append({
                        "type": "Feature",
                        "properties": {"name": name, "description": desc, "imported": True},
                        "geometry": {"type": "Polygon", "coordinates": rings},
                    })
            elif stag == "LineString":
                for c_el in sub.iter():
                    if _strip_ns(c_el.tag) == "coordinates" and c_el.text:
                        pts = _parse_kml_coords_text(c_el.text)
                        if len(pts) >= 2:
                            features.append({
                                "type": "Feature",
                                "properties": {"name": name, "description": desc, "imported": True},
                                "geometry": {"type": "LineString", "coordinates": pts},
                            })
            elif stag == "Point":
                for c_el in sub.iter():
                    if _strip_ns(c_el.tag) == "coordinates" and c_el.text:
                        pts = _parse_kml_coords_text(c_el.text)
                        if pts:
                            features.append({
                                "type": "Feature",
                                "properties": {"name": name, "description": desc, "imported": True},
                                "geometry": {"type": "Point", "coordinates": pts[0]},
                            })

    return {
        "type": "FeatureCollection",
        "filename": filename,
        "feature_count": len(features),
        "has_polygons": any(f["geometry"]["type"] in ("Polygon", "MultiPolygon") for f in features),
        "features": features,
    }


def export_kml_kmz_gmz(
    spatial_geojson: Dict[str, Any],
    fmt: str = "kml",
    title: str = "RedVox Spatial Export",
    selection_region: Optional[Dict[str, Any]] = None,
) -> Tuple[bytes, str, str]:
    """
    Export RedVox spatial markers, GPS trajectories, and optional Polygon/Star selection
    region as valid KML 2.2 (``.kml``), zipped ``.kmz``, or gzipped ``.gmz``.
    """
    fmt = str(fmt or "kml").strip().lower()
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document>",
        f"  <name>{xml_escape(title)}</name>",
        f"  <description>Generated by RedVox Scientific Platform at {datetime.now(timezone.utc).isoformat()}</description>",
        '  <Style id="redvoxPoint"><IconStyle><color>ff5548e8</color><scale>1.1</scale></IconStyle></Style>',
        '  <Style id="redvoxTrack"><LineStyle><color>fffe9000</color><width>3</width></LineStyle></Style>',
        '  <Style id="redvoxSelection"><LineStyle><color>ff5548e8</color><width>2.5</width></LineStyle><PolyStyle><color>405548e8</color></PolyStyle></Style>',
    ]

    for feat in spatial_geojson.get("features", []):
        geom = feat.get("geometry") or {}
        props = feat.get("properties") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []

        if gtype == "Point" and len(coords) >= 2:
            lon, lat = coords[0], coords[1]
            alt = coords[2] if len(coords) >= 3 else props.get("altitude_m", 0.0)
            sid = props.get("station_id", "Station")
            ym = props.get("yamnet_class", "Audio")
            ts = props.get("timestamp_utc", "")
            lines.append("  <Placemark>")
            lines.append(f"    <name>{xml_escape(f'Station {sid} — {ym}')}</name>")
            lines.append("    <styleUrl>#redvoxPoint</styleUrl>")
            if ts:
                lines.append(f"    <TimeStamp><when>{xml_escape(str(ts))}</when></TimeStamp>")
            desc_txt = (
                f"Device: {props.get('device', 'RedVox')} | RMS: {props.get('audio_rms_db', 'N/A')} dBFS | "
                f"YAMNet-521: {ym} ({round(float(props.get('yamnet_confidence', 0)) * 100)}%) | "
                f"Sensors: {props.get('sensor_events', 'None')}"
            )
            lines.append(f"    <description>{xml_escape(desc_txt)}</description>")
            lines.append("    <ExtendedData>")
            for ek in ("station_id", "device", "file_id", "canonical_stem", "yamnet_class", "yamnet_confidence", "audio_rms_db", "dominant_freq_hz", "altitude_m"):
                if ek in props and props[ek] is not None:
                    lines.append(f'      <Data name="{ek}"><value>{xml_escape(str(props[ek]))}</value></Data>')
            lines.append("    </ExtendedData>")
            lines.append(f"    <Point><altitudeMode>relativeToGround</altitudeMode><coordinates>{lon},{lat},{alt}</coordinates></Point>")
            lines.append("  </Placemark>")

        elif gtype == "LineString" and len(coords) >= 2:
            sid = props.get("station_id", "Station")
            coord_str = " ".join(f"{c[0]},{c[1]},{c[2] if len(c) >= 3 else 0}" for c in coords)
            lines.append("  <Placemark>")
            lines.append(f"    <name>{xml_escape(f'Station {sid} GPS Trajectory')}</name>")
            lines.append("    <styleUrl>#redvoxTrack</styleUrl>")
            lines.append(f"    <LineString><tessellate>1</tessellate><coordinates>{coord_str}</coordinates></LineString>")
            lines.append("  </Placemark>")

    if selection_region:
        reg_geom = selection_region.get("geometry") if selection_region.get("type") == "Feature" else selection_region
        if reg_geom and reg_geom.get("type") == "Polygon" and reg_geom.get("coordinates"):
            ring = reg_geom["coordinates"][0]
            coord_str = " ".join(f"{c[0]},{c[1]},0" for c in ring)
            lines.append("  <Placemark>")
            lines.append("    <name>Selected Polygon / Star Region</name>")
            lines.append("    <styleUrl>#redvoxSelection</styleUrl>")
            lines.append(f"    <Polygon><outerBoundaryIs><LinearRing><coordinates>{coord_str}</coordinates></LinearRing></outerBoundaryIs></Polygon>")
            lines.append("  </Placemark>")

    lines.append("</Document>")
    lines.append("</kml>")
    kml_bytes = "\n".join(lines).encode("utf-8")

    if fmt == "kmz":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("doc.kml", kml_bytes)
        return buf.getvalue(), "application/vnd.google-earth.kmz", "kmz"

    if fmt == "gmz":
        return gzip.compress(kml_bytes), "application/gzip", "gmz"

    return kml_bytes, "application/vnd.google-earth.kml+xml; charset=utf-8", "kml"
