"""
3D Device Orientation, AHRS Sensor Fusion & Placement Inference Engine for RedVox Packets.

Infers the 3D orientation (Roll, Pitch, Yaw / Compass Azimuth), physical placement posture
(e.g., Face-Up Flat, Face-Down Flat, Upright Portrait, Landscape Left/Right, Handheld/Tilted,
Pocket/Covered), motion/handling events, and 3D world-frame microphone pointing vector from
RedVox API 1000 (`.rdvxm`) and API 900 (`.rdvxz`) inertial & environmental sensors:
  - Gyroscope (angular velocity in rad/s)
  - Accelerometer & Gravity sensors (gravity vector for drift-free Roll/Pitch)
  - Magnetometer (tilt-compensated magnetic heading / Yaw azimuth)
  - Native OS Rotation Vector / Orientation sensor (when recorded)
  - Proximity & Ambient Light sensors (for covered/pocket vs. open-surface inference)

Designed for low-RAM (<512 MB) production execution and synchronized live rendering with
interactive Plotly 3D phone models, RedPandas master tables, correlation heatmaps, and PDF reports.
"""

from __future__ import annotations

import gc
import io
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

COMPASS_SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def _safe_f64(values: Any) -> np.ndarray:
    if values is None:
        return np.zeros(0, dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _azimuth_to_cardinal(deg: float) -> str:
    norm = float(deg) % 360.0
    idx = int(round(norm / 45.0)) % 8
    return COMPASS_SECTORS[idx]


def _wrap_angle_deg(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def _euler_to_rotation_matrix(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """
    Build 3x3 body-to-world rotation matrix R = Rz(yaw) @ Rx(pitch) @ Ry(-roll).
    Standard smartphone IMU body frame (Android / iOS / RedVox):
      +X = right edge of phone screen (rotation around X = Pitch)
      +Y = top edge of phone / earpiece / mic axis (rotation around Y = Roll)
      +Z = outward normal of phone screen (rotation around Z = Yaw / Compass heading)
    """
    cr, sr = math.cos(-roll_rad), math.sin(-roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)

    ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ rx @ ry


def _classify_placement(
    gx: float,
    gy: float,
    gz: float,
    gyro_mag: float,
    light_lux: Optional[float] = None,
    proximity_cm: Optional[float] = None,
) -> str:
    """Classify smartphone physical placement posture from gravity vector & context sensors."""
    g_norm = math.sqrt(gx * gx + gy * gy + gz * gz)
    if g_norm < 1e-3:
        return "Unknown / No Gravity"
    nx, ny, nz = gx / g_norm, gy / g_norm, gz / g_norm

    is_covered = (
        (proximity_cm is not None and proximity_cm <= 2.5)
        or (light_lux is not None and light_lux <= 3.0 and nz < -0.3)
    )

    if gyro_mag >= 0.65:
        return "In-Motion / Rotating"
    if nz >= 0.82:
        return "Face-Up Flat (Covered)" if is_covered else "Face-Up Flat on Surface"
    if nz <= -0.82:
        return "Face-Down / Pocket" if is_covered else "Face-Down Flat"
    if ny >= 0.78:
        return "Upright Portrait (Covered)" if is_covered else "Upright Portrait"
    if ny <= -0.78:
        return "Inverted Portrait"
    if nx >= 0.78:
        return "Landscape (Left Edge Down)"
    if nx <= -0.78:
        return "Landscape (Right Edge Down)"
    if nz > 0.25:
        return "Tilted Face-Up / Handheld"
    if nz < -0.25:
        return "Tilted Face-Down / Pocket"
    return "Tilted / Angled Mount"


def _extract_raw_imu_from_holistic(holistic_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pull raw XYZ sensor arrays + relative timestamps (seconds) for accelerometer, gravity,
    gyroscope, magnetometer, orientation, rotation_vector, light, and proximity from
    ``extract_holistic_packet_data`` output (supporting both API 1000 and API 900 packets).
    """
    pkt = holistic_data.get("packet_obj")
    api_ver = str(holistic_data.get("api_version") or "API 1000")
    start_us = float(holistic_data.get("packet_start_epoch_us") or 0.0)
    duration_s = float(holistic_data.get("duration_s") or 0.0)

    out: Dict[str, Any] = {
        "duration_s": duration_s,
        "sensors": {},
        "light_lux_mean": None,
        "proximity_cm_mean": None,
    }

    def _rel_t(ts_raw: Any, n: int, fallback_dur: float) -> np.ndarray:
        ts = _safe_f64(ts_raw)
        if ts.size == n and n > 0:
            t0 = start_us if start_us > 0 else float(ts[0])
            rel = (ts - t0) / 1e6
            if float(np.max(rel)) - float(np.min(rel)) > 0.0 and float(np.min(rel)) > -60.0:
                return np.clip(rel, 0.0, max(fallback_dur, float(np.max(rel)), 0.01))
        return np.linspace(0.0, max(fallback_dur, 0.01), n, dtype=np.float64)

    if pkt is not None:
        try:
            if api_ver == "API 1000":
                s = pkt.get_sensors()
                xyz_specs = (
                    ("gravity", "has_gravity", "get_gravity"),
                    ("accelerometer", "has_accelerometer", "get_accelerometer"),
                    ("gyroscope", "has_gyroscope", "get_gyroscope"),
                    ("magnetometer", "has_magnetometer", "get_magnetometer"),
                    ("orientation", "has_orientation", "get_orientation"),
                    ("rotation_vector", "has_rotation_vector", "get_rotation_vector"),
                )
                for key, has_m, get_m in xyz_specs:
                    if hasattr(s, has_m) and getattr(s, has_m)():
                        obj = getattr(s, get_m)()
                        xs = _safe_f64(obj.get_x_samples().get_values())
                        ys = _safe_f64(obj.get_y_samples().get_values())
                        zs = _safe_f64(obj.get_z_samples().get_values())
                        n = min(xs.size, ys.size, zs.size)
                        if n >= 1:
                            ts = obj.get_timestamps().get_timestamps() if hasattr(obj, "get_timestamps") else None
                            t_rel = _rel_t(ts, n, duration_s)
                            out["sensors"][key] = {"t": t_rel, "x": xs[:n], "y": ys[:n], "z": zs[:n]}
                            if t_rel.size > 0 and float(t_rel[-1]) > out["duration_s"]:
                                out["duration_s"] = float(t_rel[-1])
                if hasattr(s, "has_light") and s.has_light():
                    lv = _safe_f64(s.get_light().get_samples().get_values())
                    if lv.size:
                        out["light_lux_mean"] = float(np.mean(lv))
                if hasattr(s, "has_proximity") and s.has_proximity():
                    pv = _safe_f64(s.get_proximity().get_samples().get_values())
                    if pv.size:
                        out["proximity_cm_mean"] = float(np.mean(pv))
            else:
                # API 900 (.rdvxz)
                xyz900 = (
                    ("accelerometer", "has_accelerometer_sensor", "accelerometer_sensor"),
                    ("gyroscope", "has_gyroscope_sensor", "gyroscope_sensor"),
                    ("magnetometer", "has_magnetometer_sensor", "magnetometer_sensor"),
                )
                for key, has_m, get_m in xyz900:
                    if hasattr(pkt, has_m) and getattr(pkt, has_m)():
                        obj = getattr(pkt, get_m)()
                        xs = _safe_f64(obj.payload_values_x())
                        ys = _safe_f64(obj.payload_values_y())
                        zs = _safe_f64(obj.payload_values_z())
                        n = min(xs.size, ys.size, zs.size)
                        if n >= 1:
                            ts = obj.timestamps_microseconds_utc()
                            t_rel = _rel_t(ts, n, duration_s)
                            out["sensors"][key] = {"t": t_rel, "x": xs[:n], "y": ys[:n], "z": zs[:n]}
                            if t_rel.size > 0 and float(t_rel[-1]) > out["duration_s"]:
                                out["duration_s"] = float(t_rel[-1])
                if hasattr(pkt, "has_light_sensor") and pkt.has_light_sensor():
                    lv = _safe_f64(pkt.light_sensor().payload_values())
                    if lv.size:
                        out["light_lux_mean"] = float(np.mean(lv))
        except Exception as exc:  # noqa: BLE001
            logger.debug("IMU extraction fallback note: %s", exc)

    # Fallback to holistic ml_sensor_data if packet_obj wasn't passed
    ml_sd = holistic_data.get("ml_sensor_data") or {}
    for key in ("gravity", "accelerometer", "gyroscope", "magnetometer", "orientation", "rotation_vector"):
        if key not in out["sensors"] and isinstance(ml_sd.get(key), dict):
            entry = ml_sd[key]
            if "x" in entry and "y" in entry and "z" in entry:
                xs = _safe_f64(entry["x"])
                ys = _safe_f64(entry["y"])
                zs = _safe_f64(entry["z"])
                n = min(xs.size, ys.size, zs.size)
                if n >= 1:
                    t_rel = _rel_t(entry.get("timestamps"), n, max(out["duration_s"], 1.0))
                    out["sensors"][key] = {"t": t_rel, "x": xs[:n], "y": ys[:n], "z": zs[:n]}

    return out


def infer_device_orientation(
    holistic_data: Dict[str, Any],
    max_points: int = 320,
    complementary_alpha: float = 0.94,
) -> Dict[str, Any]:
    """
    Infer time-varying 3D phone orientation (Roll, Pitch, Yaw), tilt, physical placement posture,
    microphone pointing direction, and handling/rotation events from RedVox IMU & context sensors.
    """
    raw = _extract_raw_imu_from_holistic(holistic_data)
    sensors = raw["sensors"]
    duration_s = max(float(raw["duration_s"] or 0.0), 0.1)
    light_lux = raw["light_lux_mean"]
    prox_cm = raw["proximity_cm_mean"]

    has_grav = "gravity" in sensors
    has_acc = "accelerometer" in sensors
    has_gyro = "gyroscope" in sensors
    has_mag = "magnetometer" in sensors
    has_orient = "orientation" in sensors
    has_rotvec = "rotation_vector" in sensors

    sensors_used: List[str] = [
        k for k in ("gravity", "accelerometer", "gyroscope", "magnetometer", "orientation", "rotation_vector")
        if k in sensors
    ]
    if light_lux is not None:
        sensors_used.append("light")
    if prox_cm is not None:
        sensors_used.append("proximity")

    if not any((has_grav, has_acc, has_gyro, has_mag, has_orient, has_rotvec)):
        return {
            "available": False,
            "reason": "No inertial orientation sensors (accelerometer, gravity, gyroscope, magnetometer, or rotation vector) found in packet.",
            "sensors_used": [],
            "fusion_method": "none",
            "t": [],
            "roll_deg": [],
            "pitch_deg": [],
            "yaw_deg": [],
            "tilt_deg": [],
            "gyro_mag_rad_s": [],
            "accel_mag_ms2": [],
            "placement_series": [],
            "mic_axis_world": [],
            "screen_normal_world": [],
            "summary": {
                "dominant_placement": "Unavailable (Audio-Only)",
                "motion_state": "Unknown",
                "roll_deg_mean": None,
                "pitch_deg_mean": None,
                "yaw_deg_mean": None,
                "tilt_deg_mean": None,
                "gyro_rms_rad_s": None,
                "gyro_peak_rad_s": None,
                "compass_heading": "N/A",
                "mic_direction_summary": "No IMU sensors present",
                "handling_event_count": 0,
            },
            "handling_events": [],
            "placement_breakdown": {},
        }

    # Build a clean common chronological time grid (bounded <= max_points for snappy 3D rendering)
    max_n_raw = max(int(sensors[k]["t"].size) for k in sensors)
    n_grid = max(2, min(max_points, max(max_n_raw, 20)))
    t_grid = np.linspace(0.0, duration_s, n_grid, dtype=np.float64)

    def _interp_xyz(key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        entry = sensors[key]
        t_src = entry["t"]
        if t_src.size == 1:
            return (
                np.full(n_grid, float(entry["x"][0]), dtype=np.float64),
                np.full(n_grid, float(entry["y"][0]), dtype=np.float64),
                np.full(n_grid, float(entry["z"][0]), dtype=np.float64),
            )
        order = np.argsort(t_src)
        ts = t_src[order]
        return (
            np.interp(t_grid, ts, entry["x"][order]),
            np.interp(t_grid, ts, entry["y"][order]),
            np.interp(t_grid, ts, entry["z"][order]),
        )

    # Prefer dedicated gravity sensor over raw accelerometer for tilt estimation; still compute accel_mag
    gx = gy = gz = None
    ax = ay = az = None
    if has_grav:
        gx, gy, gz = _interp_xyz("gravity")
    if has_acc:
        ax, ay, az = _interp_xyz("accelerometer")
        if gx is None:
            # Smooth accelerometer gently to separate static gravity from high-freq vibration
            gx, gy, gz = ax.copy(), ay.copy(), az.copy()
    if has_gyro:
        wx, wy, wz = _interp_xyz("gyroscope")
    else:
        wx = wy = wz = np.zeros(n_grid, dtype=np.float64)
    if has_mag:
        mx, my, mz = _interp_xyz("magnetometer")
    else:
        mx = my = mz = None

    # Compute gravity-based reference roll & pitch when available
    if gx is not None:
        acc_roll = np.arctan2(gx, np.sqrt(gy ** 2 + gz ** 2) + 1e-9)
        acc_pitch = np.arctan2(gy, np.sqrt(gx ** 2 + gz ** 2) + 1e-9)
        # Full 360-degree flip awareness when phone is face-down (gz < 0)
        for i in range(n_grid):
            acc_roll[i] = math.atan2(gx[i], gz[i]) if (abs(gx[i]) + abs(gz[i])) > 1e-6 else 0.0
            acc_pitch[i] = math.atan2(gy[i], math.sqrt(gx[i] ** 2 + gz[i] ** 2) + 1e-9)
    else:
        acc_roll = np.zeros(n_grid, dtype=np.float64)
        acc_pitch = np.zeros(n_grid, dtype=np.float64)

    # Compute tilt-compensated magnetometer yaw when magnetometer is available
    mag_yaw = np.zeros(n_grid, dtype=np.float64)
    if mx is not None:
        for i in range(n_grid):
            r_i, p_i = float(acc_roll[i]), float(acc_pitch[i])
            cr, sr = math.cos(r_i), math.sin(r_i)
            cp, sp = math.cos(p_i), math.sin(p_i)
            # Tilt-compensated horizontal magnetic components
            xh = mx[i] * cp + mz[i] * sp
            yh = mx[i] * sr * sp + my[i] * cr - mz[i] * sr * cp
            yaw_i = math.atan2(-yh, xh)
            mag_yaw[i] = yaw_i

    # Complementary AHRS sensor fusion combining Gyroscope + Gravity/Accel + Magnetometer
    roll = np.zeros(n_grid, dtype=np.float64)
    pitch = np.zeros(n_grid, dtype=np.float64)
    yaw = np.zeros(n_grid, dtype=np.float64)

    if has_orient and not (has_acc or has_grav or has_gyro):
        ox, oy, oz = _interp_xyz("orientation")
        roll = np.deg2rad(ox) if np.max(np.abs(ox)) > 6.5 else ox
        pitch = np.deg2rad(oy) if np.max(np.abs(oy)) > 6.5 else oy
        yaw = np.deg2rad(oz) if np.max(np.abs(oz)) > 6.5 else oz
        fusion_method = "native_orientation_sensor"
    elif has_rotvec and not (has_acc or has_grav or has_gyro):
        rx_v, ry_v, rz_v = _interp_xyz("rotation_vector")
        for i in range(n_grid):
            q_w = math.sqrt(max(0.0, 1.0 - (rx_v[i] ** 2 + ry_v[i] ** 2 + rz_v[i] ** 2)))
            qx, qy, qz = float(rx_v[i]), float(ry_v[i]), float(rz_v[i])
            roll[i] = math.atan2(2.0 * (q_w * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
            sinp = max(-1.0, min(1.0, 2.0 * (q_w * qy - qz * qx)))
            pitch[i] = math.asin(sinp)
            yaw[i] = math.atan2(2.0 * (q_w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        fusion_method = "native_rotation_vector_quaternion"
    else:
        roll[0] = float(acc_roll[0])
        pitch[0] = float(acc_pitch[0])
        yaw[0] = float(mag_yaw[0]) if has_mag else 0.0
        alpha = float(complementary_alpha) if has_gyro else 0.0
        has_tilt_ref = has_grav or has_acc

        for i in range(1, n_grid):
            dt = max(1e-4, float(t_grid[i] - t_grid[i - 1]))
            # Integrate gyroscope angular rates (rad/s)
            r_gyro = roll[i - 1] + float(wy[i]) * dt
            p_gyro = pitch[i - 1] + float(wx[i]) * dt
            y_gyro = yaw[i - 1] + float(wz[i]) * dt

            if has_tilt_ref and has_gyro:
                # Shortest angular delta to avoid ±180° wrap jump
                dr = math.atan2(math.sin(acc_roll[i] - r_gyro), math.cos(acc_roll[i] - r_gyro))
                dp = math.atan2(math.sin(acc_pitch[i] - p_gyro), math.cos(acc_pitch[i] - p_gyro))
                roll[i] = r_gyro + (1.0 - alpha) * dr
                pitch[i] = p_gyro + (1.0 - alpha) * dp
            elif has_tilt_ref:
                roll[i] = float(acc_roll[i])
                pitch[i] = float(acc_pitch[i])
            else:
                roll[i] = r_gyro
                pitch[i] = p_gyro

            if has_mag and has_gyro:
                dy = math.atan2(math.sin(mag_yaw[i] - y_gyro), math.cos(mag_yaw[i] - y_gyro))
                yaw[i] = y_gyro + (1.0 - alpha) * dy
            elif has_mag:
                yaw[i] = float(mag_yaw[i])
            else:
                yaw[i] = y_gyro

        parts = []
        if has_gyro:
            parts.append("gyro")
        if has_grav:
            parts.append("gravity")
        elif has_acc:
            parts.append("accel")
        if has_mag:
            parts.append("mag")
        fusion_method = "ahrs_complementary_" + "_".join(parts)

    roll_deg = np.array([_wrap_angle_deg(math.degrees(r)) for r in roll], dtype=np.float64)
    pitch_deg = np.array([_wrap_angle_deg(math.degrees(p)) for p in pitch], dtype=np.float64)
    yaw_deg = np.array([math.degrees(y) % 360.0 for y in yaw], dtype=np.float64)

    gyro_mag = np.sqrt(wx ** 2 + wy ** 2 + wz ** 2)
    if ax is not None:
        accel_mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    elif gx is not None:
        accel_mag = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    else:
        accel_mag = np.full(n_grid, 9.81, dtype=np.float64)

    # Derive world-frame screen normal, microphone pointing axis, tilt angle & posture per frame
    tilt_deg = np.zeros(n_grid, dtype=np.float64)
    placement_series: List[str] = []
    mic_axis_world: List[List[float]] = []
    screen_normal_world: List[List[float]] = []
    placement_counts: Dict[str, int] = {}

    for i in range(n_grid):
        R = _euler_to_rotation_matrix(float(roll[i]), float(pitch[i]), float(yaw[i]))
        mic_vec = R @ np.array([0.0, 1.0, 0.0], dtype=np.float64)      # Top edge / primary mic axis
        scr_vec = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)      # Screen outward normal
        mic_axis_world.append([round(float(v), 4) for v in mic_vec])
        screen_normal_world.append([round(float(v), 4) for v in scr_vec])

        # Tilt angle from flat face-up horizontal (0° = face-up flat, 90° = vertical, 180° = face-down)
        cos_t = max(-1.0, min(1.0, float(scr_vec[2])))
        tilt_deg[i] = round(math.degrees(math.acos(cos_t)), 2)

        if gx is not None:
            g_i = (float(gx[i]), float(gy[i]), float(gz[i]))
        else:
            # Reconstruct gravity in body frame from world +Z via R^T
            g_body = R.T @ np.array([0.0, 0.0, 9.81], dtype=np.float64)
            g_i = (float(g_body[0]), float(g_body[1]), float(g_body[2]))
        pl = _classify_placement(g_i[0], g_i[1], g_i[2], float(gyro_mag[i]), light_lux=light_lux, proximity_cm=prox_cm)
        placement_series.append(pl)
        placement_counts[pl] = placement_counts.get(pl, 0) + 1

    # Detect handling / rotation / shock events
    handling_events: List[Dict[str, Any]] = []
    min_gap_s = max(0.35, duration_s / 25.0)
    last_ev_t = -999.0
    for i in range(1, n_grid):
        d_tilt = abs(float(tilt_deg[i] - tilt_deg[i - 1]))
        d_yaw = abs(_wrap_angle_deg(float(yaw_deg[i] - yaw_deg[i - 1])))
        ang_shift = max(d_tilt, d_yaw)
        w_mag = float(gyro_mag[i])
        if (w_mag >= 0.45 or ang_shift >= 12.0) and (float(t_grid[i]) - last_ev_t >= min_gap_s):
            label = "Rapid Rotation / Handling" if w_mag >= 1.2 or ang_shift >= 30.0 else "Orientation Shift"
            handling_events.append({
                "time_s": round(float(t_grid[i]), 3),
                "peak_rad_s": round(w_mag, 3),
                "delta_deg": round(ang_shift, 2),
                "placement": placement_series[i],
                "label": label,
            })
            last_ev_t = float(t_grid[i])

    # Circular mean for yaw
    yaw_rad_arr = np.deg2rad(yaw_deg)
    yaw_mean_deg = math.degrees(math.atan2(float(np.mean(np.sin(yaw_rad_arr))), float(np.mean(np.cos(yaw_rad_arr))))) % 360.0
    roll_mean = float(np.mean(roll_deg))
    pitch_mean = float(np.mean(pitch_deg))
    tilt_mean = float(np.mean(tilt_deg))
    gyro_rms = float(np.sqrt(np.mean(gyro_mag ** 2)))
    gyro_peak = float(np.max(gyro_mag))
    accel_std = float(np.std(accel_mag))

    if gyro_rms >= 0.55 or len(handling_events) >= 3 or float(np.ptp(tilt_deg)) >= 30.0:
        motion_state = "Active Rotation / Handling"
    elif gyro_rms >= 0.12 or accel_std >= 0.35 or float(np.ptp(tilt_deg)) >= 8.0:
        motion_state = "Handheld / Moving"
    elif gyro_rms >= 0.025 or accel_std >= 0.08:
        motion_state = "Stationary (Micro-Vibration)"
    else:
        motion_state = "Stationary / Fixed Mount"

    dominant_placement = max(placement_counts.items(), key=lambda kv: kv[1])[0]
    placement_breakdown = {
        k: round(100.0 * v / max(1, n_grid), 1)
        for k, v in sorted(placement_counts.items(), key=lambda kv: -kv[1])
    }

    mean_mic = np.mean(np.asarray(mic_axis_world, dtype=np.float64), axis=0)
    mic_elev_deg = round(math.degrees(math.asin(max(-1.0, min(1.0, float(mean_mic[2]))))), 1)
    compass_str = f"{_azimuth_to_cardinal(yaw_mean_deg)} ({yaw_mean_deg:.1f}°)" if has_mag else f"Rel {yaw_mean_deg:.1f}° (No Mag)"
    mic_dir_summary = f"{dominant_placement} | Heading {compass_str} | Mic Elev {mic_elev_deg:+.1f}°"

    return {
        "available": True,
        "sensors_used": sensors_used,
        "fusion_method": fusion_method,
        "has_magnetometer_compass": bool(has_mag),
        "t": [round(float(v), 4) for v in t_grid],
        "roll_deg": [round(float(v), 2) for v in roll_deg],
        "pitch_deg": [round(float(v), 2) for v in pitch_deg],
        "yaw_deg": [round(float(v), 2) for v in yaw_deg],
        "tilt_deg": [round(float(v), 2) for v in tilt_deg],
        "gyro_mag_rad_s": [round(float(v), 4) for v in gyro_mag],
        "accel_mag_ms2": [round(float(v), 3) for v in accel_mag],
        "placement_series": placement_series,
        "mic_axis_world": mic_axis_world,
        "screen_normal_world": screen_normal_world,
        "summary": {
            "dominant_placement": dominant_placement,
            "motion_state": motion_state,
            "roll_deg_mean": round(roll_mean, 2),
            "pitch_deg_mean": round(pitch_mean, 2),
            "yaw_deg_mean": round(yaw_mean_deg, 2),
            "tilt_deg_mean": round(tilt_mean, 2),
            "roll_range_deg": round(float(np.ptp(roll_deg)), 2),
            "pitch_range_deg": round(float(np.ptp(pitch_deg)), 2),
            "yaw_range_deg": round(float(np.ptp(yaw_deg)), 2),
            "gyro_rms_rad_s": round(gyro_rms, 4),
            "gyro_peak_rad_s": round(gyro_peak, 4),
            "compass_heading": compass_str,
            "mic_elev_deg": mic_elev_deg,
            "mic_direction_summary": mic_dir_summary,
            "handling_event_count": len(handling_events),
        },
        "handling_events": handling_events[:30],
        "placement_breakdown": placement_breakdown,
    }


def render_3d_phone_matplotlib_png(
    orientation_data: Dict[str, Any],
    time_s: Optional[float] = None,
    title: str = "3D Device Orientation & Placement Inference",
) -> bytes:
    """
    Render a publication-grade 3D smartphone pose + Euler trajectory figure as PNG bytes
    (used by Signal Analysis ZIP/Collage exports and Holistic/Signal Analysis PDF reports).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if not orientation_data or not orientation_data.get("available"):
        fig, ax = plt.subplots(figsize=(8.0, 3.8), facecolor="#0f172a")
        ax.axis("off")
        ax.text(0.5, 0.5, "No IMU sensors (Gyroscope / Accelerometer / Magnetometer) in recording.",
                ha="center", va="center", color="#94a3b8", fontsize=10)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140, facecolor="#0f172a")
        plt.close(fig)
        return buf.getvalue()

    t_arr = np.asarray(orientation_data["t"], dtype=np.float64)
    r_arr = np.asarray(orientation_data["roll_deg"], dtype=np.float64)
    p_arr = np.asarray(orientation_data["pitch_deg"], dtype=np.float64)
    y_arr = np.asarray(orientation_data["yaw_deg"], dtype=np.float64)
    summary = orientation_data.get("summary") or {}

    if time_s is not None and t_arr.size:
        idx = int(np.argmin(np.abs(t_arr - float(time_s))))
    else:
        idx = t_arr.size // 2 if t_arr.size else 0

    r_rad = math.radians(float(r_arr[idx]))
    p_rad = math.radians(float(p_arr[idx]))
    y_rad = math.radians(float(y_arr[idx]))
    R = _euler_to_rotation_matrix(r_rad, p_rad, y_rad)

    fig = plt.figure(figsize=(10.5, 4.4), facecolor="#0f172a")
    ax3 = fig.add_subplot(121, projection="3d", facecolor="#0b1120")

    # 3D Smartphone box geometry (half-extents: width=0.38, height=0.76, thickness=0.055)
    w, h, d = 0.38, 0.76, 0.055
    local_verts = np.array([
        [-w, -h, -d], [w, -h, -d], [w, h, -d], [-w, h, -d],
        [-w, -h,  d], [w, -h,  d], [w, h,  d], [-w, h,  d],
    ], dtype=np.float64)
    V = (R @ local_verts.T).T

    faces = [
        [V[0], V[1], V[2], V[3]],  # Back chassis
        [V[4], V[5], V[6], V[7]],  # Front glass screen
        [V[0], V[1], V[5], V[4]],  # Bottom edge
        [V[2], V[3], V[7], V[6]],  # Top edge (earpiece/mic)
        [V[1], V[2], V[6], V[5]],  # Right edge
        [V[4], V[7], V[3], V[0]],  # Left edge
    ]
    face_cols = ["#334155", "#0ea5e9", "#f59e0b", "#ef4444", "#475569", "#475569"]
    poly = Poly3DCollection(faces, facecolors=face_cols, edgecolors="#e2e8f0", linewidths=0.8, alpha=0.88)
    ax3.add_collection3d(poly)

    # Compass reference circle on horizontal Z = -0.85 plane
    ang = np.linspace(0, 2 * np.pi, 72)
    ax3.plot(0.95 * np.cos(ang), 0.95 * np.sin(ang), np.full_like(ang, -0.85), color="#334155", linestyle="--", linewidth=0.9)
    for lbl_c, cx, cy in (("N", 0.0, 1.05), ("E", 1.05, 0.0), ("S", 0.0, -1.05), ("W", -1.05, 0.0)):
        ax3.text(cx, cy, -0.85, lbl_c, color="#38bdf8" if lbl_c == "N" else "#94a3b8", fontsize=8, fontweight="bold", ha="center")

    # Screen normal (+Z_body) and Top Microphone Axis (+Y_body) vectors
    scr_v = R @ np.array([0.0, 0.0, 0.75])
    mic_v = R @ np.array([0.0, 1.05, 0.0])
    ax3.quiver(0, 0, 0, scr_v[0], scr_v[1], scr_v[2], color="#38bdf8", linewidth=2.0, arrow_length_ratio=0.2)
    ax3.quiver(0, 0, 0, mic_v[0], mic_v[1], mic_v[2], color="#f43f5e", linewidth=2.0, arrow_length_ratio=0.2)
    ax3.text(mic_v[0] * 1.12, mic_v[1] * 1.12, mic_v[2] * 1.12, "MIC", color="#fb7185", fontsize=7.5, fontweight="bold")
    ax3.text(scr_v[0] * 1.12, scr_v[1] * 1.12, scr_v[2] * 1.12, "SCREEN", color="#38bdf8", fontsize=7.5, fontweight="bold")

    ax3.set_xlim(-1.15, 1.15)
    ax3.set_ylim(-1.15, 1.15)
    ax3.set_zlim(-0.95, 1.15)
    ax3.set_xlabel("East (+X)", color="#94a3b8", fontsize=7.5)
    ax3.set_ylabel("North (+Y)", color="#94a3b8", fontsize=7.5)
    ax3.set_zlabel("Up (+Z)", color="#94a3b8", fontsize=7.5)
    ax3.tick_params(colors="#64748b", labelsize=6.5)
    pl_lbl = (orientation_data.get("placement_series") or ["Unknown"])[idx]
    ax3.set_title(
        f"3D Phone Pose @ t={t_arr[idx]:.2f}s\n{pl_lbl} | R:{r_arr[idx]:.1f}° P:{p_arr[idx]:.1f}° Y:{y_arr[idx]:.1f}°",
        color="#f8fafc", fontsize=8.8, fontweight="bold",
    )

    # Right subplot: Roll / Pitch / Yaw timeline + Tilt
    ax2 = fig.add_subplot(122, facecolor="#0b1120")
    ax2.plot(t_arr, r_arr, color="#38bdf8", linewidth=1.2, label="Roll (°)")
    ax2.plot(t_arr, p_arr, color="#4ade80", linewidth=1.2, label="Pitch (°)")
    ax2.plot(t_arr, orientation_data["tilt_deg"], color="#fbbf24", linewidth=1.1, linestyle="--", label="Tilt (°)")
    ax2.axvline(t_arr[idx], color="#f43f5e", linestyle=":", linewidth=1.1, label=f"Pose t={t_arr[idx]:.2f}s")
    ax2.set_title(
        f"{title}\n{summary.get('motion_state', '')} | Heading: {summary.get('compass_heading', 'N/A')}",
        color="#f8fafc", fontsize=8.8, fontweight="bold",
    )
    ax2.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8)
    ax2.set_ylabel("Angle (degrees)", color="#cbd5e1", fontsize=8)
    ax2.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax2.grid(color="#1e293b", linestyle="--", linewidth=0.5)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.2, loc="upper right")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    gc.collect()
    return buf.getvalue()
