import os
import io
import json
import base64
import sys
import time
import tempfile
import traceback
import subprocess
import uuid
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone as dt_timezone, timedelta
from pprint import pformat

import numpy as np
from django.shortcuts import render, redirect
from django.http import JsonResponse, HttpResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST
from .bulk_processing import BulkProcessor
from .ml_integration import MultiSensorClassifier, extract_sensor_data_for_ml, SensorEventClassifier
from .report_generator import ReportGenerator
from .ml_framework import RedVoxMLFramework
from .video_generator import generate_scientific_video
from .visualization_3d import generate_3d_visualizations
from .analytics import AdvancedAnalytics
from .device_manager import get_device_manager
from .scientific_containers import export_to_scientific_container

REDVOX_REPO_ROOT = Path(getattr(settings, 'REPO_ROOT', Path(__file__).resolve().parents[2]))

# ─── helpers ────────────────────────────────────────────────────────────────

def _b64_figure(fig):
    """Render a matplotlib figure to a base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120, facecolor='#1e1e2e')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def _read_rdvxz(path: str):
    from redvox.api900 import reader
    return reader.read_rdvxz_file(path)


def _read_rdvxm(path: str):
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM
    with open(path, 'rb') as f:
        data = f.read()
    return WrappedRedvoxPacketM.from_compressed_bytes(data)


def _redvox_cli_env():
    env = os.environ.copy()
    repo_root = str(REDVOX_REPO_ROOT)
    pythonpath = env.get('PYTHONPATH')
    env['PYTHONPATH'] = repo_root if not pythonpath else os.pathsep.join([repo_root, pythonpath])
    return env


def _run_redvox_cli(args, timeout: int):
    return subprocess.run(
        [sys.executable, '-m', 'redvox.cli.cli', *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(REDVOX_REPO_ROOT),
        env=_redvox_cli_env(),
    )


def _data_window_cache_root(ensure_exists: bool = False) -> Path:
    root = Path(settings.MEDIA_ROOT) / 'data_windows'
    if ensure_exists:
        root.mkdir(parents=True, exist_ok=True)
    return root


def _default_data_window_form_values() -> dict:
    return {
        'input_dir': '',
        'event_name': 'dw',
        'output_type': 'LZ4',
        'structured_layout': True,
        'start_datetime': '',
        'end_datetime': '',
        'start_buffer_seconds': '120',
        'end_buffer_seconds': '120',
        'drop_time_seconds': '0.2',
        'station_ids': '',
        'apply_correction': True,
        'use_model_correction': True,
        'copy_edge_points': 'COPY',
        'make_runme': False,
        'debug': False,
    }


def _data_window_form_values(post) -> dict:
    defaults = _default_data_window_form_values()
    return {
        'input_dir': post.get('input_dir', defaults['input_dir']).strip(),
        'event_name': post.get('event_name', defaults['event_name']).strip() or defaults['event_name'],
        'output_type': post.get('output_type', defaults['output_type']).strip().upper() or defaults['output_type'],
        'structured_layout': post.get('structured_layout') == 'on',
        'start_datetime': post.get('start_datetime', defaults['start_datetime']).strip(),
        'end_datetime': post.get('end_datetime', defaults['end_datetime']).strip(),
        'start_buffer_seconds': post.get('start_buffer_seconds', defaults['start_buffer_seconds']).strip() or defaults['start_buffer_seconds'],
        'end_buffer_seconds': post.get('end_buffer_seconds', defaults['end_buffer_seconds']).strip() or defaults['end_buffer_seconds'],
        'drop_time_seconds': post.get('drop_time_seconds', defaults['drop_time_seconds']).strip() or defaults['drop_time_seconds'],
        'station_ids': post.get('station_ids', defaults['station_ids']).strip(),
        'apply_correction': post.get('apply_correction') == 'on',
        'use_model_correction': post.get('use_model_correction') == 'on',
        'copy_edge_points': post.get('copy_edge_points', defaults['copy_edge_points']).strip().upper() or defaults['copy_edge_points'],
        'make_runme': post.get('make_runme') == 'on',
        'debug': post.get('debug') == 'on',
    }


def _sanitize_data_window_name(name: str) -> str:
    cleaned = ''.join(ch if ch.isalnum() or ch in {'-', '_'} else '_' for ch in (name or 'dw'))
    cleaned = cleaned.strip('._-')
    return cleaned or 'dw'


def _parse_data_window_datetime(value: str):
    if not value:
        return None
    dt_value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt_value.tzinfo is None:
        return dt_value.replace(tzinfo=timezone.utc)
    return dt_value.astimezone(timezone.utc)


def _parse_data_window_station_ids(raw: str):
    station_ids = [token for token in raw.replace(',', ' ').split() if token]
    return station_ids or None


def _format_utc_datetime(value) -> str:
    if not value:
        return '—'
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.strftime('%Y-%m-%d %H:%M:%S UTC')


import datetime as dt

def _format_epoch_micros(value) -> str:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return '—'
    if np.isnan(numeric_value) or np.isinf(numeric_value):
        return '—'
    return datetime.fromtimestamp(numeric_value / 1_000_000, tz=dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S.%f UTC')


def _format_filesystem_datetime(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')


def _looks_like_data_window_metadata(payload) -> bool:
    return isinstance(payload, dict) and {'event_name', 'config', 'out_type'}.issubset(payload.keys())


def _find_data_window_metadata_file(cache_target: Path):
    if cache_target.is_file():
        if cache_target.suffix.lower() != '.json':
            return None
        try:
            with open(cache_target, 'r', encoding='utf-8') as file_obj:
                payload = json.load(file_obj)
        except Exception:
            return None
        return cache_target if _looks_like_data_window_metadata(payload) else None
    if not cache_target.exists() or not cache_target.is_dir():
        return None
    json_files = sorted(path for path in cache_target.glob('*.json') if path.is_file())
    for path in json_files:
        try:
            with open(path, 'r', encoding='utf-8') as file_obj:
                payload = json.load(file_obj)
        except Exception:
            continue
        if _looks_like_data_window_metadata(payload):
            return path
    return None


def _summarize_station(station) -> dict:
    station_dict = station.as_dict()
    errors_dict = station_dict.get('errors') if isinstance(station_dict.get('errors'), dict) else {}
    return {
        'id': station.id() or '—',
        'uuid': station.uuid() or '—',
        'start_date': _format_epoch_micros(station.start_date()),
        'first_data_timestamp': _format_epoch_micros(station.first_data_timestamp()),
        'last_data_timestamp': _format_epoch_micros(station.last_data_timestamp()),
        'sensors': station_dict.get('sensors', []),
        'errors': errors_dict.get('errors', []),
        'error_count': errors_dict.get('num_errors', 0),
    }


def _summarize_data_window(data_window, metadata_path=None, cache_key: str = '') -> dict:
    config = data_window.config()
    errors_dict = data_window.errors().as_dict()
    cache_dir = metadata_path.parent if metadata_path else (Path(data_window.save_dir()) if data_window.save_dir() else None)
    saved_files = []
    if cache_dir and cache_dir.exists():
        saved_files = sorted(path.name for path in cache_dir.iterdir())
    return {
        'event_name': data_window.event_name,
        'out_type': str(data_window.out_type()).upper(),
        'sdk_version': data_window.sdk_version(),
        'cache_key': cache_key,
        'cache_dir': str(cache_dir) if cache_dir else '',
        'metadata_path': str(metadata_path) if metadata_path else '',
        'saved_artifact': '',
        'saved_files': saved_files,
        'station_count': len(data_window.stations()),
        'station_ids': data_window.station_ids(),
        'start_time': _format_epoch_micros(data_window.start_date()),
        'end_time': _format_epoch_micros(data_window.end_date()),
        'errors': errors_dict.get('errors', []),
        'error_count': errors_dict.get('num_errors', 0),
        'config': {
            'input_dir': config.input_dir,
            'structured_layout': config.structured_layout,
            'start_datetime': _format_utc_datetime(config.start_datetime),
            'end_datetime': _format_utc_datetime(config.end_datetime),
            'start_buffer_seconds': f'{config.start_buffer_td.total_seconds():g}',
            'end_buffer_seconds': f'{config.end_buffer_td.total_seconds():g}',
            'drop_time_seconds': f'{config.drop_time_s:g}',
            'station_ids': sorted(config.station_ids) if config.station_ids else [],
            'apply_correction': config.apply_correction,
            'use_model_correction': config.use_model_correction,
            'copy_edge_points': config.copy_edge_points.name,
        } if config else None,
        'stations': [_summarize_station(station) for station in data_window.stations()],
    }


def _list_cached_data_windows():
    cache_root = _data_window_cache_root()
    if not cache_root.exists():
        return []
    entries = []
    for child in sorted(cache_root.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True):
        metadata_path = _find_data_window_metadata_file(child)
        if metadata_path is None:
            continue
        try:
            with open(metadata_path, 'r', encoding='utf-8') as file_obj:
                metadata = json.load(file_obj)
            config = metadata.get('config') if isinstance(metadata.get('config'), dict) else {}
            errors_dict = metadata.get('errors') if isinstance(metadata.get('errors'), dict) else {}
            entries.append({
                'cache_key': child.name,
                'display_name': metadata.get('event_name') or child.stem,
                'out_type': str(metadata.get('out_type', 'UNKNOWN')).upper(),
                'station_count': len(metadata.get('stations') or []),
                'modified': _format_filesystem_datetime(metadata_path.stat().st_mtime),
                'input_dir': config.get('input_dir', ''),
                'metadata_name': metadata_path.name,
                'location': str(child),
                'errors': errors_dict.get('errors', []),
            })
        except Exception as exc:
            entries.append({
                'cache_key': child.name,
                'display_name': child.stem,
                'out_type': 'UNKNOWN',
                'station_count': 0,
                'modified': _format_filesystem_datetime(metadata_path.stat().st_mtime),
                'input_dir': '',
                'metadata_name': metadata_path.name,
                'location': str(child),
                'errors': [str(exc)],
            })
    return entries


def _resolve_cached_data_window_metadata(cache_key: str) -> Path:
    if not cache_key:
        raise ValueError('Please choose a cached DataWindow to load.')
    cache_root = _data_window_cache_root()
    if not cache_root.exists():
        raise FileNotFoundError('No cached DataWindows are available yet.')
    root_resolved = cache_root.resolve()
    candidate = (cache_root / cache_key).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError('Invalid cached DataWindow selection.')
    if not candidate.exists():
        raise FileNotFoundError(f'Cached DataWindow not found: {cache_key}')
    metadata_path = _find_data_window_metadata_file(candidate)
    if metadata_path is None:
        raise FileNotFoundError(f'No DataWindow metadata JSON found for cache entry: {cache_key}')
    return metadata_path


def _create_cached_data_window(form_values: dict) -> dict:
    from redvox.common.data_window import DataWindow, DataWindowConfig
    from redvox.common import gap_and_pad_utils as gpu

    input_dir_raw = form_values.get('input_dir', '').strip()
    if not input_dir_raw:
        raise ValueError('Input directory is required.')
    input_dir = Path(input_dir_raw).expanduser()
    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f'Input directory does not exist or is not a directory: {input_dir_raw}')

    event_name = _sanitize_data_window_name(form_values.get('event_name') or input_dir.name or 'dw')
    output_type = str(form_values.get('output_type', 'LZ4')).upper()
    if output_type not in {'LZ4', 'JSON', 'PARQUET'}:
        raise ValueError(f'Unsupported output type: {output_type}')

    try:
        copy_edge_points = gpu.DataPointCreationMode[form_values.get('copy_edge_points', 'COPY').upper()]
    except KeyError as exc:
        raise ValueError(f'Unsupported edge point mode: {form_values.get("copy_edge_points", "")}') from exc

    cache_key = f'{event_name}_{datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")}_{uuid.uuid4().hex[:8]}'
    output_dir = _data_window_cache_root(ensure_exists=True) / cache_key
    output_dir.mkdir(parents=True, exist_ok=True)

    config = DataWindowConfig(
        input_dir=str(input_dir.resolve()),
        structured_layout=form_values.get('structured_layout', True),
        start_datetime=_parse_data_window_datetime(form_values.get('start_datetime', '')),
        end_datetime=_parse_data_window_datetime(form_values.get('end_datetime', '')),
        start_buffer_td=timedelta(seconds=float(form_values.get('start_buffer_seconds', '120'))),
        end_buffer_td=timedelta(seconds=float(form_values.get('end_buffer_seconds', '120'))),
        drop_time_s=float(form_values.get('drop_time_seconds', '0.2')),
        station_ids=_parse_data_window_station_ids(form_values.get('station_ids', '')),
        apply_correction=form_values.get('apply_correction', True),
        use_model_correction=form_values.get('use_model_correction', True),
        copy_edge_points=copy_edge_points,
    )

    original_cwd = os.getcwd()
    try:
        data_window = DataWindow(
            event_name=event_name,
            config=config,
            output_dir=str(output_dir),
            out_type=output_type,
            make_runme=form_values.get('make_runme', False),
            debug=form_values.get('debug', False),
        )
        saved_artifact = data_window.save()
        metadata_path = _find_data_window_metadata_file(output_dir)
        if metadata_path is None:
            raise RuntimeError('DataWindow metadata JSON was not created.')
        summary = _summarize_data_window(data_window, metadata_path=metadata_path, cache_key=cache_key)
        summary['saved_artifact'] = str(saved_artifact) if saved_artifact else ''
        return summary
    finally:
        os.chdir(original_cwd)


def _load_cached_data_window_summary(cache_key: str) -> dict:
    from redvox.common.data_window import DataWindow

    metadata_path = _resolve_cached_data_window_metadata(cache_key)
    original_cwd = os.getcwd()
    try:
        data_window = DataWindow.load(str(metadata_path))
    finally:
        os.chdir(original_cwd)
    return _summarize_data_window(data_window, metadata_path=metadata_path, cache_key=cache_key)


# ─── Dashboard ──────────────────────────────────────────────────────────────

def dashboard(request):
    import redvox
    return render(request, 'viewer/dashboard.html', {
        'sdk_version': redvox.VERSION,
        'api900_sensors': [
            'Microphone', 'Barometer', 'Location', 'Accelerometer',
            'Gyroscope', 'Magnetometer', 'Light', 'Infrared', 'Time Sync',
        ],
        'api1000_sensors': [
            'Audio', 'Compressed Audio', 'Pressure', 'Location (GNSS)',
            'Accelerometer', 'Gyroscope', 'Magnetometer', 'Ambient Temp',
            'Humidity', 'Light', 'Proximity', 'Image',
        ],
    })


# ─── File Inspector ──────────────────────────────────────────────────────────

def inspect(request):
    from .views_workspace import _parse_int_list, resolve_unified_targets

    context = {}
    if request.method == 'POST' and request.FILES.get('file'):
        uploaded = request.FILES['file']
        filename = uploaded.name
        ext = Path(filename).suffix.lower()
        allowed = {'.rdvxz', '.rdvxm', '.json'}
        if ext not in allowed:
            context['error'] = f'Unsupported file type: {ext}. Please upload .rdvxz, .rdvxm, or .json.'
            return render(request, 'viewer/inspect.html', context)

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            for chunk in uploaded.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name

        try:
            if ext == '.rdvxz':
                result = _inspect_rdvxz(tmp_path)
            elif ext == '.rdvxm':
                result = _inspect_rdvxm_file(tmp_path)
            else:
                result = _inspect_json(tmp_path)
            context['filename'] = filename
            context['result'] = result
        except Exception as e:
            context['error'] = str(e)
            context['traceback'] = traceback.format_exc()
        finally:
            os.unlink(tmp_path)
    elif request.method == 'GET':
        sample_q = (request.GET.get('sample') or '').strip()
        file_id_q = (request.GET.get('file_id') or request.GET.get('file_ids') or '').split(',')[0].strip()
        packet_id_q = _parse_int_list(request.GET.get('packet_id') or request.GET.get('packet_ids'))[:1]
        extracted_id_q = _parse_int_list(request.GET.get('extracted_id') or request.GET.get('extracted_ids'))[:1]
        filename_q = (request.GET.get('filename') or request.GET.get('file') or '').strip()
        has_sel = bool(sample_q or file_id_q or packet_id_q or extracted_id_q or filename_q)
        latest_flag = 1 if (request.GET.get('latest') in ('1', 'true', 'yes') or not has_sel) else 0
        try:
            entries, _ = resolve_unified_targets(
                file_ids=[file_id_q] if file_id_q else (),
                packet_ids=packet_id_q,
                extracted_ids=extracted_id_q,
                sample=sample_q,
                filename=filename_q,
                latest=latest_flag,
                max_items=1,
            )
            if entries and entries[0].get('path') and entries[0]['path'].exists():
                target_path = entries[0]['path']
                ext = target_path.suffix.lower()
                if ext == '.rdvxz':
                    context['result'] = _inspect_rdvxz(str(target_path))
                elif ext == '.rdvxm':
                    context['result'] = _inspect_rdvxm_file(str(target_path))
                elif ext == '.json':
                    context['result'] = _inspect_json(str(target_path))
                if context.get('result') is not None:
                    context['filename'] = entries[0]['filename']
                    context['inspected_file_id'] = entries[0].get('file_id') or ''
                    context['inspected_packet_id'] = entries[0].get('packet_id') or ''
                    context['auto_loaded'] = not has_sel
            elif has_sel:
                context['error'] = 'Requested file was not found in the indexed catalog or sample directory.'
        except Exception as e:
            if has_sel:
                context['error'] = str(e)

    return render(request, 'viewer/inspect.html', context)


def _inspect_rdvxz(path: str) -> dict:
    p = _read_rdvxz(path)
    sensors = []
    if p.has_microphone_sensor():
        sensors.append(f'Microphone ({p.microphone_sensor().sample_rate_hz()} Hz)')
    if p.has_barometer_sensor():
        sensors.append('Barometer')
    if p.has_location_sensor():
        sensors.append('Location')
    if p.has_time_synchronization_sensor():
        sensors.append('Time Synchronization')
    if p.has_accelerometer_sensor():
        sensors.append('Accelerometer')
    if p.has_gyroscope_sensor():
        sensors.append('Gyroscope')
    if p.has_magnetometer_sensor():
        sensors.append('Magnetometer')
    if p.has_light_sensor():
        sensors.append('Light')
    if p.has_infrared_sensor():
        sensors.append('Infrared')

    ts = p.app_file_start_timestamp_epoch_microseconds_utc()
    ts_human = datetime.utcfromtimestamp(ts / 1_000_000).strftime('%Y-%m-%d %H:%M:%S UTC') if ts else 'N/A'

    return {
        'type': 'API 900 (.rdvxz)',
        'color': '#1d4ed8',
        'fields': [
            ('API Version', p.api()),
            ('Device ID', p.redvox_id()),
            ('UUID', p.uuid()),
            ('Device Make', p.device_make()),
            ('Device Model', p.device_model()),
            ('Device OS', p.device_os()),
            ('OS Version', p.device_os_version()),
            ('App Version', p.app_version()),
            ('Start Timestamp', ts_human),
            ('Duration (s)', p.duration_s()),
            ('Battery (%)', p.battery_level_percent()),
            ('Temperature (°C)', p.device_temperature_c()),
        ],
        'sensors': sensors,
    }


def _inspect_rdvxm_file(path: str) -> dict:
    p = _read_rdvxm(path)
    si = p.get_station_information()
    timing = p.get_timing_information()
    sensors_obj = p.get_sensors()

    sensors = []
    if sensors_obj.has_audio():
        sr = sensors_obj.get_audio().get_sample_rate()
        sensors.append(f'Audio ({sr:.1f} Hz)')
    if sensors_obj.has_compressed_audio():
        sensors.append('Compressed Audio')
    if sensors_obj.has_pressure():
        sensors.append('Pressure (Barometer)')
    if sensors_obj.has_location():
        sensors.append('Location (GNSS)')
    has_best_location = getattr(sensors_obj, 'has_best_location', None)
    if callable(has_best_location) and has_best_location():
        sensors.append('Best Location')
    if sensors_obj.has_accelerometer():
        sensors.append('Accelerometer')
    if sensors_obj.has_gyroscope():
        sensors.append('Gyroscope')
    if sensors_obj.has_magnetometer():
        sensors.append('Magnetometer')
    if sensors_obj.has_ambient_temperature():
        sensors.append('Ambient Temperature')
    if sensors_obj.has_relative_humidity():
        sensors.append('Relative Humidity')
    if sensors_obj.has_light():
        sensors.append('Light')
    if sensors_obj.has_proximity():
        sensors.append('Proximity')
    if sensors_obj.has_image():
        sensors.append('Image')

    start_ts = timing.get_packet_start_mach_timestamp()
    start_ts_human = (
        datetime.utcfromtimestamp(start_ts / 1_000_000).strftime('%Y-%m-%d %H:%M:%S UTC')
        if start_ts and start_ts > 0 else 'N/A'
    )

    server_acq_ts = None
    get_server_acq = getattr(timing, 'get_server_acquisition_arrival_timestamp', None)
    if callable(get_server_acq):
        try:
            server_acq_ts = get_server_acq()
        except Exception:
            server_acq_ts = None

    server_acq_human = 'N/A'
    if isinstance(server_acq_ts, (int, float)) and server_acq_ts and server_acq_ts > 0:
        # Expected unit is microseconds since Unix epoch. Ignore obviously invalid values.
        if server_acq_ts >= 1_000_000_000_000:  # >= ~2001-09-09 in microseconds
            try:
                server_acq_human = datetime.utcfromtimestamp(server_acq_ts / 1_000_000).strftime('%Y-%m-%d %H:%M:%S UTC')
            except Exception:
                server_acq_human = str(server_acq_ts)
        else:
            server_acq_human = f'N/A ({server_acq_ts})'

    return {
        'type': 'API 1000/M (.rdvxm)',
        'color': '#7c3aed',
        'fields': [
            ('Station ID', si.get_id()),
            ('UUID', si.get_uuid()),
            ('Make', si.get_make()),
            ('Model', si.get_model()),
            ('OS', str(si.get_os()).split('.')[-1]),
            ('OS Version', si.get_os_version()),
            ('App Version', si.get_app_version()),
            ('Auth ID', si.get_auth_id()),
            ('Start Timestamp', start_ts_human),
            ('Server Acquire Time', server_acq_human),
            ('Audio Sampling Rate', str(si.get_app_settings().get_audio_sampling_rate())),
            ('Audio Source Tuning', str(si.get_app_settings().get_audio_source_tuning())),
            ('Storage Allowance', f"{si.get_app_settings().get_storage_space_allowance() / 1e9:.1f} GB"),
        ],
        'sensors': sensors,
        'hardware_config': {
            'additional_sensors': [str(s) for s in si.get_app_settings().get_additional_input_sensors().get_values()],
            'fft_overlap': str(si.get_app_settings().get_fft_overlap()),
            'auto_record': si.get_app_settings().get_automatically_record(),
            'location_services': si.get_app_settings().get_use_location_services(),
        },
    }


def _inspect_json(path: str) -> dict:
    with open(path, 'r') as f:
        data = json.load(f)
    raw = json.dumps(data, indent=2)
    return {
        'type': 'JSON',
        'color': '#064e3b',
        'json_preview': raw[:8000],
        'truncated': len(raw) > 8000,
        'fields': [],
        'sensors': [],
    }


# ─── File Converter ──────────────────────────────────────────────────────────

def converter(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('file'):
        uploaded = request.FILES['file']
        filename = uploaded.name
        ext = Path(filename).suffix.lower()
        action = request.POST.get('action', '')

        valid_actions = {
            '.rdvxz': ['rdvxz_to_rdvxm', 'rdvxz_to_json'],
            '.rdvxm': ['rdvxm_to_rdvxz', 'rdvxm_to_json'],
            '.json': ['json_to_rdvxz', 'json_to_rdvxm'],
        }

        if ext not in valid_actions:
            context['error'] = f'Unsupported file type: {ext}'
            return render(request, 'viewer/converter.html', context)
        if action not in valid_actions.get(ext, []):
            context['error'] = f'Invalid action "{action}" for file type {ext}'
            return render(request, 'viewer/converter.html', context)

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = os.path.join(tmpdir, filename)
            with open(in_path, 'wb') as f:
                for chunk in uploaded.chunks():
                    f.write(chunk)

            out_dir = os.path.join(tmpdir, 'output')
            os.makedirs(out_dir, exist_ok=True)

            cmd_map = {
                'rdvxz_to_rdvxm': ['rdvxz-to-rdvxm', '--out-dir', out_dir, in_path],
                'rdvxm_to_rdvxz': ['rdvxm-to-rdvxz', '--out-dir', out_dir, in_path],
                'rdvxz_to_json': ['rdvxz-to-json', '--out-dir', out_dir, in_path],
                'rdvxm_to_json': ['rdvxm-to-json', '--out-dir', out_dir, in_path],
                'json_to_rdvxz': ['json-to-rdvxz', '--out-dir', out_dir, in_path],
                'json_to_rdvxm': ['json-to-rdvxm', '--out-dir', out_dir, in_path],
            }

            try:
                result = _run_redvox_cli(cmd_map[action], timeout=30)
                out_files = list(Path(out_dir).glob('*'))
                if out_files:
                    out_file = out_files[0]
                    with open(out_file, 'rb') as f:
                        content = f.read()
                    response = HttpResponse(content, content_type='application/octet-stream')
                    response['Content-Disposition'] = f'attachment; filename="{out_file.name}"'
                    return response
                else:
                    stdout = result.stdout or ''
                    stderr = result.stderr or ''
                    context['error'] = (
                        f'Conversion produced no output file.\n'
                        f'stdout: {stdout}\nstderr: {stderr}'
                    )
            except subprocess.TimeoutExpired:
                context['error'] = 'Conversion timed out after 30 seconds.'
            except Exception as e:
                context['error'] = str(e)
                context['traceback'] = traceback.format_exc()

    return render(request, 'viewer/converter.html', context)


# ─── Validator ───────────────────────────────────────────────────────────────

def validator(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('file'):
        uploaded = request.FILES['file']
        filename = uploaded.name
        ext = Path(filename).suffix.lower()

        if ext not in ('.rdvxm', '.rdvxz'):
            context['error'] = 'Validator supports .rdvxm and .rdvxz files.'
            return render(request, 'viewer/validator.html', context)

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            for chunk in uploaded.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name

        try:
            if ext == '.rdvxm':
                result = _run_redvox_cli(['validate-m', tmp_path], timeout=30)
            else:
                # For API 900, just try to read it as validation
                p = _read_rdvxz(tmp_path)
                class FakeResult:
                    returncode = 0
                    stdout = f"API 900 file valid.\nDevice: {p.redvox_id()} | Make: {p.device_make()} | OS: {p.device_os()}"
                    stderr = ''
                result = FakeResult()

            context['filename'] = filename
            context['ext'] = ext
            context['returncode'] = result.returncode
            context['stdout'] = (result.stdout or '').strip()
            stderr = result.stderr or ''
            stderr_lines = [
                line for line in stderr.splitlines()
                if 'GUI dependencies are not installed' not in line
                and 'cloud_data_retrieval.py' not in line
                and not line.strip().startswith('warnings.warn')
                and 'UserWarning' not in line
            ]
            context['stderr'] = '\n'.join(stderr_lines).strip()
            context['valid'] = result.returncode == 0
        except Exception as e:
            context['error'] = str(e)
            context['traceback'] = traceback.format_exc()
        finally:
            os.unlink(tmp_path)

    return render(request, 'viewer/validator.html', context)


# ─── CLI Runner ──────────────────────────────────────────────────────────────

def cli_runner(request):
    commands = [
        {'cmd': '--help', 'desc': 'Show help / available commands'},
        {'cmd': 'rdvxz-to-rdvxm --help', 'desc': 'Convert API 900 → API 1000/M (help)'},
        {'cmd': 'rdvxm-to-rdvxz --help', 'desc': 'Convert API 1000/M → API 900 (help)'},
        {'cmd': 'rdvxz-to-json --help', 'desc': 'Export API 900 → JSON (help)'},
        {'cmd': 'rdvxm-to-json --help', 'desc': 'Export API 1000/M → JSON (help)'},
        {'cmd': 'validate-m --help', 'desc': 'Validate API 1000/M file (help)'},
        {'cmd': 'sort-unstructured --help', 'desc': 'Sort unstructured RedVox files (help)'},
        {'cmd': 'print-z --help', 'desc': 'Print .rdvxz contents (help)'},
        {'cmd': 'print-m --help', 'desc': 'Print .rdvxm contents (help)'},
        {'cmd': 'data-req --help', 'desc': 'Data request from cloud (help)'},
        {'cmd': 'cloud-download --help', 'desc': 'Cloud data download (help)'},
    ]
    context = {'commands': commands}

    if request.method == 'POST':
        cmd = request.POST.get('command', '').strip()
        args = request.POST.get('args', '').strip()
        if not cmd:
            context['error'] = 'No command selected.'
            return render(request, 'viewer/cli_runner.html', context)

        cli_args = cmd.split() + (args.split() if args else [])
        try:
            result = _run_redvox_cli(cli_args, timeout=15)
            context['ran_cmd'] = ' '.join([sys.executable, '-m', 'redvox.cli.cli', *cli_args])
            context['stdout'] = result.stdout
            context['stderr'] = result.stderr
            context['returncode'] = result.returncode
        except subprocess.TimeoutExpired:
            context['error'] = 'Command timed out after 15 seconds.'
        except Exception as e:
            context['error'] = str(e)

    return render(request, 'viewer/cli_runner.html', context)


# ─── Signal Analysis ─────────────────────────────────────────────────────────

def _resolve_sample_file_path(sample_name: str) -> Optional[Path]:
    """Safely resolve a sample filename from bundled test_data or MEDIA_ROOT/samples."""
    safe_name = Path(sample_name).name
    if not safe_name or safe_name != sample_name:
        return None
    candidates = [
        Path(settings.MEDIA_ROOT) / 'samples' / safe_name,
        REDVOX_REPO_ROOT / 'redvox' / 'tests' / 'test_data' / safe_name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def analysis(request):
    from .views_analysis import (
        SUPPORTED_COLORSCALES,
        _analysis_sessions_dir,
        analyze_single_packet_interactive,
    )
    from .profile_settings import (
        get_active_date_format,
        get_saved_chart_preferences,
        get_saved_custom_report_fields,
    )

    date_fmt = get_active_date_format()
    context = {
        'colorscales_json': json.dumps(list(SUPPORTED_COLORSCALES.keys())),
        'chart_prefs_json': json.dumps(get_saved_chart_preferences()),
        'custom_report_fields_json': json.dumps(get_saved_custom_report_fields()),
    }
    analyzed_files = []

    if request.method == 'POST':
        uploads = request.FILES.getlist('files') or request.FILES.getlist('file')
        if not uploads:
            context['warning'] = 'Please select one or more .rdvxm or .rdvxz files before clicking Analyze.'
            return render(request, 'viewer/analysis.html', context)

        first_upload = uploads[0]
        first_ext = Path(first_upload.name).suffix.lower()
        if first_ext not in ('.rdvxz', '.rdvxm'):
            context['error'] = 'Signal analysis requires .rdvxz or .rdvxm files.'
            return render(request, 'viewer/analysis.html', context)

        tmp_paths = []
        try:
            for idx, up in enumerate(uploads):
                ext = Path(up.name).suffix.lower()
                if ext not in ('.rdvxz', '.rdvxm'):
                    continue
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                    for chunk in up.chunks():
                        tmp.write(chunk)
                    tp = Path(tmp.name)
                tmp_paths.append((tp, up.name, ext))
                analyzed_files.append(analyze_single_packet_interactive(tp, up.name, date_format=date_fmt))

            # Keep classic template context keys populated for the first file (100% backward compatibility)
            if tmp_paths:
                tp0, fn0, ext0 = tmp_paths[0]
                if ext0 == '.rdvxz':
                    context.update(_analyze_rdvxz(str(tp0), fn0))
                else:
                    context.update(_analyze_rdvxm(str(tp0), fn0))
        except Exception as e:
            context['error'] = str(e)
            context['traceback'] = traceback.format_exc()
        finally:
            for tp, _, _ in tmp_paths:
                try:
                    os.unlink(str(tp))
                except OSError:
                    pass
    elif request.method == 'GET' and request.GET.get('sample'):
        sample_name = request.GET.get('sample', '').strip()
        sample_path = _resolve_sample_file_path(sample_name)
        if sample_path is None:
            context['error'] = f'Sample file not found: {sample_name}'
        else:
            ext = sample_path.suffix.lower()
            try:
                analyzed_files.append(analyze_single_packet_interactive(sample_path, sample_path.name, date_format=date_fmt))
                if ext == '.rdvxz':
                    context.update(_analyze_rdvxz(str(sample_path), sample_path.name))
                elif ext == '.rdvxm':
                    context.update(_analyze_rdvxm(str(sample_path), sample_path.name))
                else:
                    context['error'] = 'Signal analysis requires .rdvxz or .rdvxm files.'
            except Exception as e:
                context['error'] = str(e)
                context['traceback'] = traceback.format_exc()

    if analyzed_files:
        from .enf_engine import compute_cross_file_enf_correlation
        from .spl_metrology_engine import build_spl_validation_certificate
        session_id = f"an_{datetime.now(dt_timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        sess_payload = {
            'session_id': session_id,
            'created_utc': datetime.now(dt_timezone.utc).isoformat(),
            'date_format': date_fmt,
            'file_count': len(analyzed_files),
            'files': analyzed_files,
            'cross_file_enf': compute_cross_file_enf_correlation(analyzed_files),
            'spl_validation_certificate': build_spl_validation_certificate(),
        }
        try:
            (_analysis_sessions_dir() / f'{session_id}.json').write_text(json.dumps(sess_payload), encoding='utf-8')
        except Exception:  # noqa: BLE001
            pass
        context['initial_session_json'] = json.dumps(sess_payload)
        if not context.get('audio_url') and analyzed_files[0].get('audio_url'):
            context['audio_url'] = analyzed_files[0]['audio_url']

    # Provide sample file names for quick one-click loading
    sample_names = []
    samples_dir = Path(settings.MEDIA_ROOT) / 'samples'
    if samples_dir.exists():
        sample_names = sorted(f.name for f in samples_dir.iterdir() if f.is_file() and f.suffix.lower() in ('.rdvxm', '.rdvxz'))
    context['sample_names'] = sample_names
    return render(request, 'viewer/analysis.html', context)


def _analyze_rdvxz(path: str, filename: str) -> dict:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as e:
        return {
            'filename': filename,
            'api': 'API 900',
            'error': (
                f'{e}. Install matplotlib to enable Signal Analysis. '
                'Example: pip install matplotlib'
            ),
        }
    
    try:
        from scipy import signal as scipy_signal
    except ImportError:
        return {
            'filename': filename,
            'api': 'API 900',
            'error': 'scipy module not installed. Install scipy to enable spectrogram generation. Example: pip install scipy',
        }

    p = _read_rdvxz(path)
    result = {'filename': filename, 'api': 'API 900'}

    if not p.has_microphone_sensor():
        result['warning'] = 'No microphone sensor found in this file. Cannot perform audio analysis.'
        return result

    mic = p.microphone_sensor()
    samples = np.array(mic.payload_values(), dtype=np.float64)
    sr = float(mic.sample_rate_hz())
    duration = len(samples) / sr
    t = np.linspace(0, duration, len(samples))

    result['stats'] = {
        'Sample Rate': f'{sr:.2f} Hz',
        'Num Samples': len(samples),
        'Duration': f'{duration:.3f} s',
        'Min Value': f'{samples.min():.4f}',
        'Max Value': f'{samples.max():.4f}',
        'Mean': f'{samples.mean():.4f}',
        'Std Dev': f'{samples.std():.4f}',
        'RMS': f'{np.sqrt(np.mean(samples**2)):.4f}',
    }

    # Waveform
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(t, samples, color='#89b4fa', linewidth=0.5)
    ax.set_xlabel('Time (s)', color='#cdd6f4')
    ax.set_ylabel('Amplitude', color='#cdd6f4')
    ax.set_title(f'Audio Waveform — {filename}', color='#cdd6f4')
    ax.tick_params(colors='#cdd6f4')
    for spine in ax.spines.values():
        spine.set_color('#313244')
    fig.patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#181825')
    result['waveform_img'] = _b64_figure(fig)
    plt.close(fig)

    # FFT
    fft_vals = np.abs(np.fft.rfft(samples))
    fft_freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    fig2, ax2 = plt.subplots(figsize=(10, 2.5))
    ax2.semilogy(fft_freqs, fft_vals + 1e-12, color='#a6e3a1', linewidth=0.8)
    ax2.set_xlabel('Frequency (Hz)', color='#cdd6f4')
    ax2.set_ylabel('Magnitude', color='#cdd6f4')
    ax2.set_title('FFT Spectrum', color='#cdd6f4')
    ax2.tick_params(colors='#cdd6f4')
    for spine in ax2.spines.values():
        spine.set_color('#313244')
    fig2.patch.set_facecolor('#1e1e2e')
    ax2.set_facecolor('#181825')
    result['fft_img'] = _b64_figure(fig2)
    plt.close(fig2)

    # Spectrogram (memory-efficient imshow avoids Gouraud pcolormesh OOM on 48 kHz recordings)
    if len(samples) >= 256:
        nperseg = min(1024, max(256, len(samples) // 64)) if len(samples) > 32768 else min(256, len(samples) // 4)
        f, tt, Sxx = scipy_signal.spectrogram(samples.astype(np.float32, copy=False), fs=sr, nperseg=nperseg)
        spec_db = (10.0 * np.log10(Sxx + 1e-12)).astype(np.float32)
        if spec_db.shape[1] > 600:
            col_step = max(1, spec_db.shape[1] // 600)
            spec_db = spec_db[:, ::col_step]
        fig3, ax3 = plt.subplots(figsize=(10, 3))
        ax3.imshow(
            spec_db,
            aspect='auto',
            origin='lower',
            extent=[float(tt[0]) if tt.size else 0.0, float(tt[-1]) if tt.size else duration, float(f[0]) if f.size else 0.0, float(f[-1]) if f.size else sr / 2.0],
            cmap='magma',
            interpolation='bilinear',
        )
        ax3.set_ylabel('Frequency (Hz)', color='#cdd6f4')
        ax3.set_xlabel('Time (s)', color='#cdd6f4')
        ax3.set_title('Spectrogram', color='#cdd6f4')
        ax3.tick_params(colors='#cdd6f4')
        for spine in ax3.spines.values():
            spine.set_color('#313244')
        fig3.patch.set_facecolor('#1e1e2e')
        ax3.set_facecolor('#181825')
        result['spectrogram_img'] = _b64_figure(fig3)
        plt.close(fig3)
        del Sxx, spec_db

    # Peak frequency
    peak_idx = np.argmax(fft_vals)
    result['peak_freq'] = f'{fft_freqs[peak_idx]:.2f} Hz'

    return result


def _extract_hardware_info(packet, filename: str) -> dict:
    """Extract comprehensive hardware and device information from an API 1000 packet."""
    try:
        station_info = packet.get_station_information()
        app_settings = station_info.get_app_settings()
        timing = packet.get_timing_information()

        def _enum_str(val):
            return getattr(val, 'name', str(val)) if val is not None else ''

        try:
            extra_sensors = [
                _enum_str(s) for s in app_settings.get_additional_input_sensors().get_values()
            ]
        except Exception:
            extra_sensors = []

        hardware_info = {
            'filename': filename,
            'device_hardware': {
                'station_id': station_info.get_id(),
                'uuid': station_info.get_uuid(),
                'make': station_info.get_make(),
                'model': station_info.get_model(),
                'os': _enum_str(station_info.get_os()),
                'os_version': station_info.get_os_version(),
                'app_version': station_info.get_app_version(),
                'is_private': station_info.get_is_private(),
            },
            'sensor_configuration': {
                'audio_sampling_rate': _enum_str(app_settings.get_audio_sampling_rate()),
                'audio_source_tuning': _enum_str(app_settings.get_audio_source_tuning()),
                'additional_input_sensors': extra_sensors,
                'fft_overlap': _enum_str(app_settings.get_fft_overlap()),
                'samples_per_window': app_settings.get_samples_per_window(),
            },
            'device_state': {
                'automatically_record': app_settings.get_automatically_record(),
                'storage_space_allowance': app_settings.get_storage_space_allowance(),
                'use_location_services': app_settings.get_use_location_services(),
                'use_sd_card': app_settings.get_use_sd_card_for_data_storage(),
            },
            'timing_info': {
                'packet_start_mach_time': timing.get_packet_start_mach_timestamp(),
                'packet_start_os': timing.get_packet_start_os_timestamp(),
                'packet_end_mach_time': timing.get_packet_end_mach_timestamp(),
                'packet_end_os': timing.get_packet_end_os_timestamp(),
            },
        }

        # Add station metrics if available
        if hasattr(station_info, 'has_station_metrics') and station_info.has_station_metrics():
            metrics = station_info.get_station_metrics()
            if hasattr(metrics, 'get_timestamps') and metrics.get_timestamps() is not None:
                ts = metrics.get_timestamps()
                ts_vals = ts.get_timestamps()
                hardware_info['performance_metrics'] = {
                    'timestamp_count': len(ts_vals),
                    'mean_sample_rate': ts.get_mean_sample_rate() if hasattr(ts, 'get_mean_sample_rate') else None,
                    'stdev_sample_rate': ts.get_stdev_sample_rate() if hasattr(ts, 'get_stdev_sample_rate') else None,
                }

        return hardware_info
    except Exception as e:
        return {'filename': filename, 'error': f'Hardware extraction failed: {str(e)}'}


def _build_sensor_time_axis(sensor_obj, n_samples: int) -> np.ndarray:
    """Safely compute a relative time axis (in seconds) for any RedVox API 1000 sensor."""
    if n_samples <= 0:
        return np.array([], dtype=np.float64)
    if hasattr(sensor_obj, 'get_timestamps'):
        try:
            ts_obj = sensor_obj.get_timestamps()
            raw_ts = np.asarray(ts_obj.get_timestamps(), dtype=np.float64)
            if raw_ts.size == n_samples:
                # RedVox API 1000 timestamps are in microseconds (us)
                return (raw_ts - raw_ts[0]) / 1e6
        except Exception:
            pass
    if hasattr(sensor_obj, 'get_sample_rate'):
        try:
            sr = float(sensor_obj.get_sample_rate() or 0.0)
            if sr > 0:
                return np.arange(n_samples, dtype=np.float64) / sr
        except Exception:
            pass
    return np.arange(n_samples, dtype=np.float64)


def _extract_sensor_data(sensor_obj, sensor_name: str, filename: str) -> dict:
    """Extract and visualize data from a single API 1000 sensor safely."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return {'sensor_name': sensor_name, 'error': 'matplotlib not installed'}

    result = {'sensor_name': sensor_name}

    # Single-channel sensors (audio, pressure, temperature, humidity, light, proximity, etc.)
    if hasattr(sensor_obj, 'get_samples'):
        samples = np.nan_to_num(np.asarray(sensor_obj.get_samples().get_values(), dtype=np.float64), copy=False)
        if samples.size == 0:
            return {'sensor_name': sensor_name, 'error': 'No data available'}

        time_axis = _build_sensor_time_axis(sensor_obj, samples.size)
        result['stats'] = {
            'Num Samples': int(samples.size),
            'Min Value': f'{samples.min():.4f}',
            'Max Value': f'{samples.max():.4f}',
            'Mean': f'{samples.mean():.4f}',
            'Std Dev': f'{samples.std():.4f}',
        }
        if hasattr(sensor_obj, 'get_sample_rate'):
            try:
                sr = float(sensor_obj.get_sample_rate() or 0.0)
                if sr > 0:
                    result['stats']['Sample Rate'] = f'{sr:.2f} Hz'
            except Exception:
                pass

        # Decimate very dense arrays (>50k points) for snappy PNG rendering
        step = max(1, samples.size // 50000)
        fig, ax = plt.subplots(figsize=(10, 2.5))
        ax.plot(time_axis[::step], samples[::step], color='#89b4fa', linewidth=0.5)
        ax.set_xlabel('Time (s)', color='#cdd6f4')
        ax.set_ylabel(sensor_name, color='#cdd6f4')
        ax.set_title(f'{sensor_name} — {filename}', color='#cdd6f4')
        ax.tick_params(colors='#cdd6f4')
        for spine in ax.spines.values():
            spine.set_color('#313244')
        fig.patch.set_facecolor('#1e1e2e')
        ax.set_facecolor('#181825')
        result['timeseries_img'] = _b64_figure(fig)
        plt.close(fig)
        return result

    # XYZ 3-axis sensors (accelerometer, gyroscope, magnetometer, gravity, orientation, etc.)
    elif hasattr(sensor_obj, 'get_x_samples'):
        x_samples = np.nan_to_num(np.asarray(sensor_obj.get_x_samples().get_values(), dtype=np.float64), copy=False)
        y_samples = np.nan_to_num(np.asarray(sensor_obj.get_y_samples().get_values(), dtype=np.float64), copy=False)
        z_samples = np.nan_to_num(np.asarray(sensor_obj.get_z_samples().get_values(), dtype=np.float64), copy=False)
        n = min(x_samples.size, y_samples.size, z_samples.size)
        if n == 0:
            return {'sensor_name': sensor_name, 'error': 'No data available'}
        x_samples, y_samples, z_samples = x_samples[:n], y_samples[:n], z_samples[:n]

        time_axis = _build_sensor_time_axis(sensor_obj, n)
        result['stats'] = {
            'Num Samples': int(n),
            'X Min/Max': f'{x_samples.min():.4f} / {x_samples.max():.4f}',
            'Y Min/Max': f'{y_samples.min():.4f} / {y_samples.max():.4f}',
            'Z Min/Max': f'{z_samples.min():.4f} / {z_samples.max():.4f}',
        }

        step = max(1, n // 50000)
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(time_axis[::step], x_samples[::step], color='#f38ba8', linewidth=0.5, label='X')
        ax.plot(time_axis[::step], y_samples[::step], color='#a6e3a1', linewidth=0.5, label='Y')
        ax.plot(time_axis[::step], z_samples[::step], color='#89b4fa', linewidth=0.5, label='Z')
        ax.set_xlabel('Time (s)', color='#cdd6f4')
        ax.set_ylabel(sensor_name, color='#cdd6f4')
        ax.set_title(f'{sensor_name} — {filename}', color='#cdd6f4')
        ax.legend(facecolor='#1e1e2e', edgecolor='#313244', labelcolor='#cdd6f4')
        ax.tick_params(colors='#cdd6f4')
        for spine in ax.spines.values():
            spine.set_color('#313244')
        fig.patch.set_facecolor('#1e1e2e')
        ax.set_facecolor('#181825')
        result['xyz_timeseries_img'] = _b64_figure(fig)
        plt.close(fig)
        return result

    # Location (GPS) sensor
    elif hasattr(sensor_obj, 'get_latitude_samples'):
        lat_samples = np.nan_to_num(np.asarray(sensor_obj.get_latitude_samples().get_values(), dtype=np.float64), copy=False)
        lon_samples = np.nan_to_num(np.asarray(sensor_obj.get_longitude_samples().get_values(), dtype=np.float64), copy=False)
        alt_samples = np.nan_to_num(np.asarray(sensor_obj.get_altitude_samples().get_values(), dtype=np.float64), copy=False)
        n = min(lat_samples.size, lon_samples.size)
        if n == 0:
            return {'sensor_name': sensor_name, 'error': 'No data available'}
        lat_samples, lon_samples = lat_samples[:n], lon_samples[:n]

        stats_loc = {
            'Num Points': int(n),
            'Lat Range': f'{lat_samples.min():.6f} / {lat_samples.max():.6f}',
            'Lon Range': f'{lon_samples.min():.6f} / {lon_samples.max():.6f}',
        }
        has_alt = alt_samples.size == n and n > 0
        if has_alt:
            stats_loc['Alt Range'] = f'{alt_samples.min():.2f} / {alt_samples.max():.2f} m'
        result['stats'] = stats_loc

        fig, ax = plt.subplots(figsize=(10, 3))
        if has_alt:
            sc = ax.scatter(lon_samples, lat_samples, c=alt_samples, cmap='viridis', s=18)
            cbar = plt.colorbar(sc, ax=ax)
            cbar.set_label('Altitude (m)', color='#cdd6f4')
            cbar.ax.yaxis.set_tick_params(colors='#cdd6f4')
        else:
            ax.scatter(lon_samples, lat_samples, color='#89b4fa', s=18)
        ax.set_xlabel('Longitude', color='#cdd6f4')
        ax.set_ylabel('Latitude', color='#cdd6f4')
        ax.set_title(f'Location — {filename}', color='#cdd6f4')
        ax.tick_params(colors='#cdd6f4')
        for spine in ax.spines.values():
            spine.set_color('#313244')
        fig.patch.set_facecolor('#1e1e2e')
        ax.set_facecolor('#181825')
        result['location_map_img'] = _b64_figure(fig)
        plt.close(fig)
        return result

    # Compressed Audio (FLAC/Opus) or Image sensors
    elif hasattr(sensor_obj, 'get_audio_bytes'):
        raw = sensor_obj.get_audio_bytes() or b''
        sr = float(sensor_obj.get_sample_rate() or 0.0) if hasattr(sensor_obj, 'get_sample_rate') else 0.0
        codec = getattr(sensor_obj.get_audio_codec(), 'name', str(sensor_obj.get_audio_codec())) if hasattr(sensor_obj, 'get_audio_codec') else 'compressed'
        result['stats'] = {
            'Codec': codec,
            'Sample Rate': f'{sr:.2f} Hz' if sr > 0 else 'N/A',
            'Compressed Bytes': f'{len(raw):,} B',
        }
        return result

    elif hasattr(sensor_obj, 'get_samples_bytes') or hasattr(sensor_obj, 'get_image_codec'):
        codec = getattr(sensor_obj.get_image_codec(), 'name', str(sensor_obj.get_image_codec())) if hasattr(sensor_obj, 'get_image_codec') else 'image'
        count = len(sensor_obj.get_samples()) if hasattr(sensor_obj, 'get_samples') else 0
        result['stats'] = {'Codec': codec, 'Frame Count': count}
        return result

    return {'sensor_name': sensor_name, 'error': 'Unsupported sensor payload format'}


def _analyze_rdvxm(path: str, filename: str) -> dict:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as e:
        return {
            'filename': filename,
            'api': 'API 1000/M',
            'error': (
                f'{e}. Install matplotlib to enable Signal Analysis. '
                'Example: pip install matplotlib'
            ),
        }
    
    try:
        from scipy import signal as scipy_signal
    except ImportError:
        return {
            'filename': filename,
            'api': 'API 1000/M',
            'error': 'scipy module not installed. Install scipy to enable spectrogram generation. Example: pip install scipy',
        }

    p = _read_rdvxm(path)
    sensors_obj = p.get_sensors()
    result = {'filename': filename, 'api': 'API 1000/M', 'sensors': []}
    
    # Extract hardware information
    hardware_info = _extract_hardware_info(p, filename)
    result['hardware_info'] = hardware_info

    # Extract all available sensors
    sensor_mapping = {
        'accelerometer': sensors_obj.has_accelerometer,
        'ambient_temperature': sensors_obj.has_ambient_temperature,
        'audio': sensors_obj.has_audio,
        'compressed_audio': sensors_obj.has_compressed_audio,
        'gravity': sensors_obj.has_gravity,
        'gyroscope': sensors_obj.has_gyroscope,
        'image': sensors_obj.has_image,
        'light': sensors_obj.has_light,
        'linear_acceleration': sensors_obj.has_linear_acceleration,
        'location': sensors_obj.has_location,
        'magnetometer': sensors_obj.has_magnetometer,
        'orientation': sensors_obj.has_orientation,
        'pressure': sensors_obj.has_pressure,
        'proximity': sensors_obj.has_proximity,
        'relative_humidity': sensors_obj.has_relative_humidity,
        'rotation_vector': sensors_obj.has_rotation_vector,
        'velocity': sensors_obj.has_velocity,
    }

    sensor_getters = {
        'accelerometer': sensors_obj.get_accelerometer,
        'ambient_temperature': sensors_obj.get_ambient_temperature,
        'audio': sensors_obj.get_audio,
        'compressed_audio': sensors_obj.get_compressed_audio,
        'gravity': sensors_obj.get_gravity,
        'gyroscope': sensors_obj.get_gyroscope,
        'image': sensors_obj.get_image,
        'light': sensors_obj.get_light,
        'linear_acceleration': sensors_obj.get_linear_acceleration,
        'location': sensors_obj.get_location,
        'magnetometer': sensors_obj.get_magnetometer,
        'orientation': sensors_obj.get_orientation,
        'pressure': sensors_obj.get_pressure,
        'proximity': sensors_obj.get_proximity,
        'relative_humidity': sensors_obj.get_relative_humidity,
        'rotation_vector': sensors_obj.get_rotation_vector,
        'velocity': sensors_obj.get_velocity,
    }

    for sensor_name, has_sensor in sensor_mapping.items():
        if has_sensor():
            title_name = sensor_name.replace('_', ' ').title()
            # Audio already gets dedicated high-res Waveform, FFT, and Spectrogram plots below;
            # keep a lightweight stats entry here to avoid duplicate dense figure RAM on 48 kHz files.
            if sensor_name == 'audio':
                try:
                    aud_obj = sensor_getters['audio']()
                    aud_vals = np.nan_to_num(np.asarray(aud_obj.get_samples().get_values(), dtype=np.float32), copy=False)
                    aud_sr = float(aud_obj.get_sample_rate() or 0.0)
                    result['sensors'].append({
                        'sensor_name': 'Audio',
                        'stats': {
                            'Num Samples': int(aud_vals.size),
                            'Sample Rate': f'{aud_sr:.2f} Hz' if aud_sr > 0 else 'N/A',
                            'Min Value': f'{float(aud_vals.min()):.4f}' if aud_vals.size else '0.0000',
                            'Max Value': f'{float(aud_vals.max()):.4f}' if aud_vals.size else '0.0000',
                        },
                    })
                except Exception as exc:
                    result['sensors'].append({'sensor_name': 'Audio', 'error': f'Failed to extract Audio: {exc}'})
                continue
            try:
                sensor_obj = sensor_getters[sensor_name]()
                sensor_data = _extract_sensor_data(sensor_obj, title_name, filename)
            except Exception as exc:
                sensor_data = {'sensor_name': title_name, 'error': f'Failed to extract {title_name}: {exc}'}
            result['sensors'].append(sensor_data)

    # If no sensors found, return error
    if not result['sensors']:
        result['error'] = 'No sensors found in this file'
        return result

    # Perform audio analysis if uncompressed OR compressed audio is available
    samples = np.array([], dtype=np.float32)
    sr = 0.0
    if sensors_obj.has_audio():
        audio = sensors_obj.get_audio()
        samples = np.nan_to_num(np.asarray(audio.get_samples().get_values(), dtype=np.float32), copy=False)
        sr = float(audio.get_sample_rate() or 0.0)
        result['sensor_used'] = 'Audio Microphone'
    elif sensors_obj.has_compressed_audio():
        try:
            from .audio_engine import extract_audio_samples

            dec_samples, dec_sr = extract_audio_samples(Path(path))
            samples = np.nan_to_num(np.asarray(dec_samples, dtype=np.float32), copy=False)
            sr = float(dec_sr or 0.0)
            result['sensor_used'] = 'Compressed Audio (Decoded)'
        except Exception as exc:
            result['warning'] = f'Compressed audio decoding failed: {exc}'

    if samples.size > 0 and sr > 0:
        try:
            from .holistic_processor import convert_samples_to_wav_bytes
            out_dir = Path(settings.MEDIA_ROOT) / 'generated'
            out_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{Path(filename).stem}_{uuid.uuid4().hex[:8]}.wav"
            out_path = out_dir / out_name
            wav_bytes, _ = convert_samples_to_wav_bytes(samples, sr)
            out_path.write_bytes(wav_bytes)
            result['audio_url'] = f"/media/generated/{out_name}"
        except Exception:
            # Audio playback is optional; ignore failures and continue analysis.
            pass

        duration = len(samples) / sr
        step = max(1, len(samples) // 25000)
        t_plot = np.linspace(0.0, duration, len(samples[::step]), dtype=np.float32)

        result['stats'] = {
            'Sample Rate': f'{sr:.2f} Hz',
            'Num Samples': len(samples),
            'Duration': f'{duration:.3f} s',
            'Min Value': f'{float(samples.min()):.4f}',
            'Max Value': f'{float(samples.max()):.4f}',
            'Mean': f'{float(samples.mean()):.6f}',
            'Std Dev': f'{float(samples.std()):.6f}',
            'RMS': f'{float(np.sqrt(np.mean(samples.astype(np.float64)**2))):.6f}',
        }

        # Waveform (decimated to <=25k points for instant low-RAM rendering)
        fig, ax = plt.subplots(figsize=(10, 2.5))
        ax.plot(t_plot, samples[::step], color='#cba6f7', linewidth=0.5)
        ax.set_xlabel('Time (s)', color='#cdd6f4')
        ax.set_ylabel('Amplitude', color='#cdd6f4')
        ax.set_title(f'Waveform — {filename} ({result.get("sensor_used", "audio")})', color='#cdd6f4')
        ax.tick_params(colors='#cdd6f4')
        for spine in ax.spines.values():
            spine.set_color('#313244')
        fig.patch.set_facecolor('#1e1e2e')
        ax.set_facecolor('#181825')
        result['waveform_img'] = _b64_figure(fig)
        plt.close(fig)
        del t_plot

        # FFT (bounded window avoids OOM on multi-minute 48 kHz packets)
        if len(samples) > 1:
            fft_input = samples[:262144]
            fft_vals = np.abs(np.fft.rfft(fft_input)).astype(np.float32)
            fft_freqs = np.fft.rfftfreq(len(fft_input), d=1.0 / sr).astype(np.float32)
            peak_idx = int(np.argmax(fft_vals))
            result['peak_freq'] = f'{float(fft_freqs[peak_idx]):.2f} Hz'

            fft_step = max(1, len(fft_vals) // 20000)
            fig2, ax2 = plt.subplots(figsize=(10, 2.5))
            ax2.semilogy(fft_freqs[::fft_step], fft_vals[::fft_step] + 1e-12, color='#f38ba8', linewidth=0.8)
            ax2.set_xlabel('Frequency (Hz)', color='#cdd6f4')
            ax2.set_ylabel('Magnitude', color='#cdd6f4')
            ax2.set_title('FFT Spectrum', color='#cdd6f4')
            ax2.tick_params(colors='#cdd6f4')
            for spine in ax2.spines.values():
                spine.set_color('#313244')
            fig2.patch.set_facecolor('#1e1e2e')
            ax2.set_facecolor('#181825')
            result['fft_img'] = _b64_figure(fig2)
            plt.close(fig2)
            del fft_vals, fft_freqs

            # Spectrogram (memory-efficient imshow avoids Gouraud pcolormesh OOM on 48 kHz recordings)
            if len(samples) >= 256:
                spec_input = samples[:480000]
                nperseg = min(1024, max(256, len(spec_input) // 64)) if len(spec_input) > 32768 else min(256, len(spec_input) // 4)
                f, tt, Sxx = scipy_signal.spectrogram(spec_input, fs=sr, nperseg=nperseg)
                spec_db = (10.0 * np.log10(Sxx + 1e-12)).astype(np.float32)
                if spec_db.shape[1] > 600:
                    col_step = max(1, spec_db.shape[1] // 600)
                    spec_db = spec_db[:, ::col_step]
                fig3, ax3 = plt.subplots(figsize=(10, 3))
                ax3.imshow(
                    spec_db,
                    aspect='auto',
                    origin='lower',
                    extent=[float(tt[0]) if tt.size else 0.0, float(tt[-1]) if tt.size else duration, float(f[0]) if f.size else 0.0, float(f[-1]) if f.size else sr / 2.0],
                    cmap='magma',
                    interpolation='bilinear',
                )
                ax3.set_ylabel('Frequency (Hz)', color='#cdd6f4')
                ax3.set_xlabel('Time (s)', color='#cdd6f4')
                ax3.set_title('Spectrogram', color='#cdd6f4')
                ax3.tick_params(colors='#cdd6f4')
                for spine in ax3.spines.values():
                    spine.set_color('#313244')
                fig3.patch.set_facecolor('#1e1e2e')
                ax3.set_facecolor('#181825')
                result['spectrogram_img'] = _b64_figure(fig3)
                plt.close(fig3)
                del Sxx, spec_db
    else:
        # Provide summary stats even for sensor-only .rdvxm packets without audio
        result['stats'] = {
            'Sensors Detected': len(result['sensors']),
            'Audio Channel': 'Not Present',
        }

    import gc
    gc.collect()

    # Generate Cross-Sensor Heatmap
    try:
        from viewer.ml_integration import extract_sensor_data_for_ml
        from viewer.analytics import AdvancedAnalytics
        sensor_data = extract_sensor_data_for_ml(p)
        correlation_data = {}
        for sensor_name, data in sensor_data.items():
            if isinstance(data, dict):
                if 'x' in data: correlation_data[f'{sensor_name}_x'] = data['x']
                if 'y' in data: correlation_data[f'{sensor_name}_y'] = data['y']
                if 'z' in data: correlation_data[f'{sensor_name}_z'] = data['z']
                if 'samples' in data: correlation_data[sensor_name] = data['samples']
            else:
                correlation_data[sensor_name] = data
        analytics = AdvancedAnalytics()
        corr_results = analytics.correlation_analyzer.calculate_correlation(correlation_data)
        if 'error' not in corr_results:
            heatmap = analytics.correlation_analyzer.generate_heatmap(corr_results)
            result['heatmap_img'] = heatmap
    except Exception as e:
        result['heatmap_error'] = str(e)

    return result


@csrf_exempt
@require_POST
def bulk_process_directory(request):
    """Process all RedVox files in a directory."""
    try:
        data = json.loads(request.body)
        directory = data.get('directory')
        recursive = data.get('recursive', True)
        export_format = data.get('export_format', 'json')
        
        if not directory:
            return JsonResponse({'error': 'Directory path required'}, status=400)
        
        processor = BulkProcessor(directory)
        results = processor.process_directory(recursive)
        
        # Handle different export formats
        if export_format == 'csv':
            output_dir = Path(settings.MEDIA_ROOT) / 'bulk_exports'
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f'bulk_export_{uuid.uuid4().hex[:8]}.csv'
            processor.export_to_csv(str(output_file))
            return JsonResponse({
                'success': True,
                'export_url': f"/media/bulk_exports/{output_file.name}",
                'stats': {
                    'total_files': results['total_files'],
                    'successful': results['successful'],
                    'failed': results['failed']
                }
            })
        elif export_format == 'excel':
            output_dir = Path(settings.MEDIA_ROOT) / 'bulk_exports'
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f'bulk_export_{uuid.uuid4().hex[:8]}.xlsx'
            processor.export_to_excel(str(output_file))
            return JsonResponse({
                'success': True,
                'export_url': f"/media/bulk_exports/{output_file.name}",
                'stats': {
                    'total_files': results['total_files'],
                    'successful': results['successful'],
                    'failed': results['failed']
                }
            })
        elif export_format == 'parquet':
            output_dir = Path(settings.MEDIA_ROOT) / 'bulk_exports'
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f'bulk_export_{uuid.uuid4().hex[:8]}.parquet'
            processor.export_to_parquet(str(output_file))
            return JsonResponse({
                'success': True,
                'export_url': f"/media/bulk_exports/{output_file.name}",
                'stats': {
                    'total_files': results['total_files'],
                    'successful': results['successful'],
                    'failed': results['failed']
                }
            })
        else:
            return JsonResponse({
                'success': True,
                'results': results['results'],
                'errors': results['errors'],
                'stats': {
                    'total_files': results['total_files'],
                    'successful': results['successful'],
                    'failed': results['failed']
                }
            })
            
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_POST
def classify_sensors(request):
    """Classify sensor data using ML models and event classification."""
    try:
        data = json.loads(request.body)
        file_path = data.get('file_path')
        
        if not file_path:
            return JsonResponse({'error': 'File path required'}, status=400)
        
        # Load RedVox packet
        packet = _read_rdvxm(file_path)
        
        # Extract sensor data for ML
        sensor_data = extract_sensor_data_for_ml(packet)
        
        # Initialize classifiers
        classifier = MultiSensorClassifier()
        event_classifier = SensorEventClassifier()
        
        # Classify all available sensors using ML models
        classification_results = classifier.classify_all_sensors(sensor_data)
        
        # Get sample rates for event classification
        sensors = packet.get_sensors()
        sample_rates = {}
        
        if sensors.has_audio():
            sample_rates['audio'] = sensors.get_audio().get_sample_rate()
        if sensors.has_accelerometer():
            sample_rates['accelerometer'] = sensors.get_accelerometer().get_sample_rate()
        if sensors.has_gyroscope():
            sample_rates['gyroscope'] = sensors.get_gyroscope().get_sample_rate()
        if sensors.has_magnetometer():
            sample_rates['magnetometer'] = sensors.get_magnetometer().get_sample_rate()
        if sensors.has_light():
            sample_rates['light'] = sensors.get_light().get_sample_rate()
        if sensors.has_pressure():
            sample_rates['pressure'] = sensors.get_pressure().get_sample_rate()
        if sensors.has_location():
            sample_rates['location'] = sensors.get_location().get_sample_rate()
        
        # Classify events for all available sensors
        event_classification_results = event_classifier.classify_all_sensor_events(sensor_data, sample_rates)
        
        return JsonResponse({
            'success': True,
            'classifications': classification_results,
            'event_classifications': event_classification_results,
            'sensors_available': list(sensor_data.keys())
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_POST
def generate_dashboard_report(request):
    """Generate synthesized dashboard report with actionable insights."""
    try:
        data = json.loads(request.body)
        file_path = data.get('file_path')
        export_format = data.get('export_format', 'json')
        
        if not file_path:
            return JsonResponse({'error': 'File path required'}, status=400)
        
        # Load RedVox packet
        packet = _read_rdvxm(file_path)
        
        # Extract sensor data
        sensor_data = extract_sensor_data_for_ml(packet)
        
        # Generate metadata
        station_info = packet.get_station_information()
        metadata = {
            'start_time': packet.get_timing_information().get_packet_start_mach(),
            'end_time': packet.get_timing_information().get_packet_end_mach(),
            'duration': 'auto',
            'station_id': station_info.get_id(),
            'device': f"{station_info.get_make()} {station_info.get_model()}"
        }
        
        # Generate report
        report_generator = ReportGenerator()
        report = report_generator.generate_dashboard_report(sensor_data, metadata)
        
        # Export report
        output_dir = Path(settings.MEDIA_ROOT) / 'reports'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if export_format == 'json':
            output_file = output_dir / f"{report.report_id}.json"
            report_generator.export_report_to_json(report, str(output_file))
            return JsonResponse({
                'success': True,
                'download_url': f"/media/reports/{output_file.name}",
                'report_id': report.report_id
            })
        elif export_format == 'html':
            output_file = output_dir / f"{report.report_id}.html"
            report_generator.export_report_to_html(report, str(output_file))
            return JsonResponse({
                'success': True,
                'download_url': f"/media/reports/{output_file.name}",
                'report_id': report.report_id
            })
        elif export_format == 'pdf':
            output_file = output_dir / f"{report.report_id}.pdf"
            pdf_success = report_generator.export_report_to_pdf(report, str(output_file))
            if pdf_success:
                return JsonResponse({
                    'success': True,
                    'download_url': f"/media/reports/{output_file.name}",
                    'report_id': report.report_id
                })
            else:
                return JsonResponse({
                    'error': 'PDF generation failed. Install reportlab: pip install reportlab'
                }, status=500)
        else:
            return JsonResponse({
                'success': True,
                'report': report.__dict__
            })
            
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_POST
def advanced_ml_classification(request):
    """Advanced ML classification using multiple models."""
    try:
        data = json.loads(request.body)
        file_path = data.get('file_path')
        classification_type = data.get('classification_type', 'auto')
        
        if not file_path:
            return JsonResponse({'error': 'File path required'}, status=400)
        
        # Load RedVox packet
        packet = _read_rdvxm(file_path)
        
        # Extract sensor data
        sensor_data = extract_sensor_data_for_ml(packet)
        
        # Initialize advanced ML framework
        ml_framework = RedVoxMLFramework()
        
        # Route to appropriate classification
        if classification_type == 'audio':
            audio_data = sensor_data.get('audio', {}).get('samples', np.array([]))
            sample_rate = sensor_data.get('audio', {}).get('sample_rate', 16000)
            results = ml_framework.classify_audio(audio_data, sample_rate)
        elif classification_type == 'motion':
            motion_data = {
                'accelerometer': sensor_data.get('accelerometer', {}).get('x', np.array([])),
                'gyroscope': sensor_data.get('gyroscope', {}).get('x', np.array([]))
            }
            results = ml_framework.classify_motion(motion_data)
        elif classification_type == 'environmental':
            env_data = {
                'pressure': sensor_data.get('pressure', {}).get('samples', np.array([])),
                'temperature': sensor_data.get('temperature', {}).get('samples', np.array([])),
                'humidity': sensor_data.get('humidity', {}).get('samples', np.array([]))
            }
            results = ml_framework.classify_environmental(env_data)
        elif classification_type == 'multi_sensor':
            results = ml_framework.multi_sensor_fusion(sensor_data)
        else:
            # Auto-detect and classify all available
            results = {}
            if 'audio' in sensor_data:
                audio_data = sensor_data['audio']
                results['audio'] = ml_framework.classify_audio(
                    audio_data['samples'], audio_data['sample_rate']
                )
            if 'accelerometer' in sensor_data and 'gyroscope' in sensor_data:
                results['motion'] = ml_framework.classify_motion(sensor_data)
            if 'pressure' in sensor_data or 'temperature' in sensor_data:
                results['environmental'] = ml_framework.classify_environmental(sensor_data)
        
        # List available models
        available_models = ml_framework.list_models()
        
        return JsonResponse({
            'success': True,
            'classification_results': results,
            'available_models': available_models,
            'classification_type': classification_type
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_POST
def generate_scientific_video(request):
    """Generate synchronized multi-track scientific video from RedVox data."""
    try:
        data = json.loads(request.body)
        file_path = data.get('file_path')
        include_audio = data.get('include_audio', True)
        include_accelerometer = data.get('include_accelerometer', True)
        include_location = data.get('include_location', True)
        fps = data.get('fps', 30)
        
        if not file_path:
            return JsonResponse({'error': 'File path required'}, status=400)
        
        # Load RedVox packet
        packet = _read_rdvxm(file_path)
        
        # Generate output path
        output_dir = Path(settings.MEDIA_ROOT) / 'videos'
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"scientific_video_{uuid.uuid4().hex[:8]}.mp4"
        
        # Generate video
        video_path = generate_scientific_video(
            packet,
            str(output_file),
            include_audio=include_audio,
            include_accelerometer=include_accelerometer,
            include_location=include_location,
            fps=fps
        )
        
        return JsonResponse({
            'success': True,
            'video_url': f"/media/videos/{output_file.name}",
            'video_path': video_path
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_POST
def generate_3d_visualization(request):
    """Generate 3D spatial visualizations for sensor data."""
    try:
        data = json.loads(request.body)
        file_path = data.get('file_path')
        
        if not file_path:
            return JsonResponse({'error': 'File path required'}, status=400)
        
        # Load RedVox packet
        packet = _read_rdvxm(file_path)
        
        # Generate 3D visualizations
        visualizations = generate_3d_visualizations(packet)
        
        return JsonResponse({
            'success': True,
            'visualizations': visualizations,
            'available_visualizations': list(visualizations.keys())
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_POST
def advanced_analytics(request):
    """Perform advanced analytics on RedVox packet data."""
    try:
        data = json.loads(request.body)
        file_path = data.get('file_path')
        analysis_type = data.get('analysis_type', 'all')
        
        if not file_path:
            return JsonResponse({'error': 'File path required'}, status=400)
        
        # Load RedVox packet
        packet = _read_rdvxm(file_path)
        
        # Initialize analytics
        analytics = AdvancedAnalytics()
        
        if analysis_type == 'all':
            results = analytics.analyze_packet(packet)
        elif analysis_type == 'correlation':
            from viewer.ml_integration import extract_sensor_data_for_ml
            sensor_data = extract_sensor_data_for_ml(packet)
            
            # Prepare correlation data
            correlation_data = {}
            for sensor_name, data in sensor_data.items():
                if isinstance(data, dict):
                    if 'x' in data:
                        correlation_data[f'{sensor_name}_x'] = data['x']
                    if 'y' in data:
                        correlation_data[f'{sensor_name}_y'] = data['y']
                    if 'z' in data:
                        correlation_data[f'{sensor_name}_z'] = data['z']
                    if 'samples' in data:
                        correlation_data[sensor_name] = data['samples']
                else:
                    correlation_data[sensor_name] = data
            
            corr_results = analytics.correlation_analyzer.calculate_correlation(correlation_data)
            if 'error' not in corr_results:
                heatmap = analytics.correlation_analyzer.generate_heatmap(corr_results)
                strong_corrs = analytics.correlation_analyzer.get_strong_correlations()
                results = {
                    'correlation_analysis': {
                        'matrix': corr_results['correlation_matrix'].tolist(),
                        'sensor_names': corr_results['sensor_names'],
                        'method': corr_results['method'],
                        'heatmap': heatmap,
                        'strong_correlations': strong_corrs
                    }
                }
            else:
                results = {'error': corr_results['error']}
        elif analysis_type == 'drift':
            from viewer.ml_integration import extract_sensor_data_for_ml
            sensor_data = extract_sensor_data_for_ml(packet)
            
            results = {'drift_analysis': {}}
            for sensor_name, data in sensor_data.items():
                if isinstance(data, dict):
                    if 'samples' in data:
                        drift_results = analytics.drift_detector.detect_drift(data['samples'])
                        results['drift_analysis'][sensor_name] = drift_results
                else:
                    drift_results = analytics.drift_detector.detect_drift(data)
                    results['drift_analysis'][sensor_name] = drift_results
        else:
            return JsonResponse({'error': f'Unknown analysis type: {analysis_type}'}, status=400)
        
        return JsonResponse({
            'success': True,
            'analysis_results': results,
            'analysis_type': analysis_type
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
def get_device_info(request):
    """Get available computing devices and their information."""
    try:
        device_manager = get_device_manager()
        
        return JsonResponse({
            'success': True,
            'device_info': device_manager.get_device_info(),
            'available_devices': device_manager.get_available_devices(),
            'current_device': device_manager.get_current_device(),
            'optimal_device': device_manager.get_optimal_device(),
            'memory_info': device_manager.get_memory_info()
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def data_window(request):
    context = {
        'form_values': _default_data_window_form_values(),
        'cache_entries': _list_cached_data_windows(),
    }

    if request.method == 'POST':
        action = request.POST.get('action', 'create').strip().lower() or 'create'
        try:
            if action == 'load':
                cache_key = request.POST.get('cache_key', '').strip()
                summary = _load_cached_data_window_summary(cache_key)
                context['data_window_summary'] = summary
                context['selected_cache_key'] = summary.get('cache_key', cache_key)
                context['success'] = f'Loaded DataWindow "{summary["event_name"]}".'
            else:
                form_values = _data_window_form_values(request.POST)
                summary = _create_cached_data_window(form_values)
                context['form_values'] = form_values
                context['data_window_summary'] = summary
                context['selected_cache_key'] = summary.get('cache_key')
                context['success'] = f'Created DataWindow "{summary["event_name"]}".'
        except Exception as e:
            if action != 'load':
                context['form_values'] = _data_window_form_values(request.POST)
            context['error'] = str(e)
            context['traceback'] = traceback.format_exc()
        context['cache_entries'] = _list_cached_data_windows()

    return render(request, 'viewer/data_window.html', context)


# ─── RedVox Cloud ─────────────────────────────────────────────────────────────

def cloud(request):
    from .audio_engine import audio_catalog
    from .profile_settings import (
        compute_data_driven_years,
        disconnect_profile,
        get_or_create_profile,
        parse_station_ids,
        serialize_profile,
        sync_profile_to_session,
    )

    audio_catalog.ensure_scanned()
    prof = get_or_create_profile()
    sync_profile_to_session(request, prof)
    prof_data = serialize_profile(prof)
    years_info = compute_data_driven_years(station_ids=prof_data.get('station_ids') or None)

    context = {
        'auth_token': request.session.get('rv_auth_token') or (prof.cloud_auth_token if (prof and prof.is_connected) else ''),
        'username': request.session.get('rv_username') or prof_data.get('cloud_username', ''),
        'host': request.session.get('rv_host') or prof_data.get('cloud_host', 'redvox.io'),
        'port': request.session.get('rv_port') or prof_data.get('cloud_port', 8080),
        'protocol': request.session.get('rv_protocol') or prof_data.get('cloud_protocol', 'https'),
        'station_ids_str': prof_data.get('station_ids_str', ''),
        'discovered_sessions': prof_data.get('discovered_sessions', []),
        'station_stats_text': None,
        'selectable_years': years_info['selectable_years'],
        'data_years': years_info['data_years'],
        'date_format': prof_data.get('date_format', 'DD-MM-YYYY-HHmmss'),
    }

    if request.method == 'POST':
        action = request.POST.get('action')

        if action == 'login':
            return _cloud_login(request, context)
        elif action == 'logout':
            disconnect_profile(request, clear_saved_credentials=False)
            return redirect('cloud')
        elif action == 'discover_all':
            return _cloud_discover_all(request, context)
        elif action == 'station_stats':
            return _cloud_station_stats(request, context)
        elif action == 'validate_token':
            return _cloud_validate(request, context)
        elif action == 'sync_audio':
            return _cloud_sync_audio(request, context)

    return render(request, 'viewer/cloud.html', context)


def _cloud_discover_all(request, context):
    from redvox.cloud.config import RedVoxConfig
    from .cloud_audio_sync import query_cloud_sessions
    from .profile_settings import compute_data_driven_years, parse_station_ids, save_cloud_auth_to_profile

    auth_token = context.get('auth_token') or request.session.get('rv_auth_token')
    if not auth_token:
        context['error'] = 'Not logged in.'
        return render(request, 'viewer/cloud.html', context)
    try:
        host = request.session.get('rv_host', context.get('host', 'redvox.io'))
        port = int(request.session.get('rv_port', context.get('port', 8080)))
        protocol = request.session.get('rv_protocol', context.get('protocol', 'https'))
        sids = parse_station_ids(request.POST.get('station_ids') or context.get('station_ids_str'))
        cfg = RedVoxConfig.from_auth_token(auth_token, protocol=protocol, host=host, port=port)
        res = query_cloud_sessions(cfg, station_ids=sids or None, owner=context.get('username') or None)
        merged_sids = parse_station_ids(list(sids) + list(res.get('stations') or []))
        save_cloud_auth_to_profile(
            request=request,
            station_ids=merged_sids,
            discovered_years=res.get('available_years') or [],
            discovered_sessions=res.get('sessions') or [],
            is_connected=True,
        )
        years_info = compute_data_driven_years(station_ids=merged_sids or None)
        context['station_ids_str'] = ', '.join(merged_sids)
        context['discovered_sessions'] = res.get('sessions') or []
        context['selectable_years'] = years_info['selectable_years']
        context['data_years'] = years_info['data_years']
        context['success'] = (
            f"Discovered {res['total_remote_sessions']} session(s) ({res['total_remote_packets']} packets) "
            f"across {len(res['stations'])} station(s) and year(s): {', '.join(str(y) for y in res['available_years']) or 'None yet'}."
        )
    except Exception as e:
        context['error'] = f'Cloud discovery error: {e}'
    return render(request, 'viewer/cloud.html', context)


def _cloud_sync_audio(request, context):
    from .profile_settings import parse_station_ids, save_cloud_auth_to_profile

    auth_token = context.get('auth_token') or request.session.get('rv_auth_token')
    if not auth_token:
        context['error'] = 'Not logged in.'
        return render(request, 'viewer/cloud.html', context)
    try:
        from redvox.cloud.config import RedVoxConfig
        from .cloud_audio_sync import sync_cloud_audio

        host = request.session.get('rv_host', context.get('host', 'redvox.io'))
        port = int(request.session.get('rv_port', context.get('port', 8080)))
        protocol = request.session.get('rv_protocol', context.get('protocol', 'https'))
        station_ids = parse_station_ids(request.POST.get('station_ids') or context.get('station_ids_str'))
        if station_ids:
            save_cloud_auth_to_profile(request=request, station_ids=station_ids, is_connected=True)
            context['station_ids_str'] = ', '.join(station_ids)
        year = (request.POST.get('custom_year') or request.POST.get('year') or '').strip() or None
        start = request.POST.get('start_datetime', '').strip() or None
        end = request.POST.get('end_datetime', '').strip() or None
        api_type = request.POST.get('api_type', 'API_900_1000')

        cfg = RedVoxConfig.from_auth_token(auth_token, protocol=protocol, host=host, port=port)
        res = sync_cloud_audio(cfg, station_ids=station_ids, start=start, end=end, year=year, api_type=api_type)
        context['sync_result'] = res
        context['success'] = (
            f"Synced {res['downloaded_files']} new + {res['skipped_existing']} cached packets "
            f"across {len(res['station_ids'])} station(s). Ready in Next-Gen Continuous & Multi-Device Player!"
        )
    except Exception as e:
        context['error'] = f'Cloud audio sync error: {e}'
    return render(request, 'viewer/cloud.html', context)


def _cloud_login(request, context):
    from .cloud_audio_sync import query_cloud_sessions
    from .profile_settings import (
        compute_data_driven_years,
        decode_secret,
        get_or_create_profile,
        parse_station_ids,
        save_cloud_auth_to_profile,
    )

    prof = get_or_create_profile()
    username = request.POST.get('username', '').strip() or (prof.cloud_username if prof else '')
    password = request.POST.get('password', '').strip()
    if not password and prof is not None and prof.cloud_password_stored:
        password = decode_secret(prof.cloud_password_stored)
    host = request.POST.get('host', 'redvox.io').strip()
    port = int(request.POST.get('port', 8080))
    protocol = request.POST.get('protocol', 'https')
    station_ids = parse_station_ids(request.POST.get('station_ids') or context.get('station_ids_str'))

    try:
        from redvox.cloud.config import RedVoxConfig
        from redvox.cloud.client import CloudClient

        config = RedVoxConfig(
            username=username,
            password=password,
            protocol=protocol,
            host=host,
            port=port,
        )
        client = CloudClient(config)
        health = client.health_check()
        if not health:
            context['error'] = 'Cloud server health check failed. Check host/port settings.'
            client.close()
            return render(request, 'viewer/cloud.html', context)

        auth = client.authenticate_user(username, password)
        if auth is None or not auth.is_success():
            context['error'] = f'Authentication failed. Status: {getattr(auth, "status", "unknown")}. Check your credentials.'
            client.close()
            return render(request, 'viewer/cloud.html', context)

        token = auth.auth_token
        client.close()

        # Automatically discover all available remote sessions & data years right on login (NO dates required!)
        disc_years = []
        disc_sessions = []
        disc_stations = list(station_ids)
        try:
            cfg_tok = RedVoxConfig.from_auth_token(token, protocol=protocol, host=host, port=port)
            res_disc = query_cloud_sessions(cfg_tok, station_ids=station_ids or None, owner=username or None)
            disc_years = res_disc.get('available_years') or []
            disc_sessions = res_disc.get('sessions') or []
            disc_stations = parse_station_ids(list(station_ids) + list(res_disc.get('stations') or []))
        except Exception:  # noqa: BLE001
            pass

        save_cloud_auth_to_profile(
            request=request,
            username=username,
            password=password,
            auth_token=token,
            host=host,
            port=port,
            protocol=protocol,
            station_ids=disc_stations,
            discovered_years=disc_years,
            discovered_sessions=disc_sessions,
            is_connected=True,
        )

        years_info = compute_data_driven_years(station_ids=disc_stations or None)
        context['success'] = (
            f"Logged in as {username} on {host} (synced across all pages). "
            f"Discovered {len(disc_sessions)} remote session(s)."
        )
        context['auth_token'] = token
        context['username'] = username
        context['host'] = host
        context['station_ids_str'] = ', '.join(disc_stations)
        context['discovered_sessions'] = disc_sessions
        context['selectable_years'] = years_info['selectable_years']
        context['data_years'] = years_info['data_years']
    except Exception as e:
        context['error'] = f'Login error: {e}'
        context['traceback'] = traceback.format_exc()

    return render(request, 'viewer/cloud.html', context)


def _cloud_validate(request, context):
    from .profile_settings import disconnect_profile

    auth_token = context.get('auth_token') or request.session.get('rv_auth_token')
    if not auth_token:
        context['error'] = 'Not logged in.'
        return render(request, 'viewer/cloud.html', context)
    try:
        from redvox.cloud.config import RedVoxConfig
        from redvox.cloud.client import CloudClient

        host = request.session.get('rv_host', 'redvox.io')
        port = int(request.session.get('rv_port', 8080))
        protocol = request.session.get('rv_protocol', 'https')
        config = RedVoxConfig.from_auth_token(auth_token, protocol=protocol, host=host, port=port)
        client = CloudClient(config)
        result = client.validate_own_auth_token()
        client.close()
        if result:
            context['success'] = f'Token valid. Claims: sub={result.sub}, tier={result.tier}, exp={result.exp}'
        else:
            context['error'] = 'Token validation failed. You may need to log in again.'
            disconnect_profile(request, clear_saved_credentials=False)
            context['auth_token'] = None
    except Exception as e:
        context['error'] = f'Validation error: {e}'

    return render(request, 'viewer/cloud.html', context)


def _cloud_station_stats(request, context):
    from .profile_settings import parse_station_ids, parse_user_datetime, save_cloud_auth_to_profile

    auth_token = context.get('auth_token') or request.session.get('rv_auth_token')
    if not auth_token:
        context['error'] = 'Not logged in.'
        return render(request, 'viewer/cloud.html', context)
    try:
        from redvox.cloud.config import RedVoxConfig
        from redvox.cloud.client import CloudClient

        host = request.session.get('rv_host', 'redvox.io')
        port = int(request.session.get('rv_port', 8080))
        protocol = request.session.get('rv_protocol', 'https')
        station_ids = parse_station_ids(request.POST.get('station_ids') or context.get('station_ids_str'))
        if not station_ids:
            context['error'] = 'Please provide one or more Station IDs (or save them in your Profile).'
            return render(request, 'viewer/cloud.html', context)
        save_cloud_auth_to_profile(request=request, station_ids=station_ids, is_connected=True)
        context['station_ids_str'] = ', '.join(station_ids)

        raw_end = (request.POST.get('end_ts_s') or '').strip()
        raw_start = (request.POST.get('start_ts_s') or '').strip()
        end_ts_s = int(parse_user_datetime(raw_end) or time.time()) if raw_end else int(time.time())
        start_ts_s = int(parse_user_datetime(raw_start) or (end_ts_s - 86400 * 30)) if raw_start else max(0, end_ts_s - 86400 * 30)

        config = RedVoxConfig.from_auth_token(auth_token, protocol=protocol, host=host, port=port)
        client = CloudClient(config)
        stats = client.request_station_stats(start_ts_s, end_ts_s, station_ids)
        client.close()
        context['station_stats'] = stats
        if stats is None:
            context['station_stats_text'] = 'No station stats returned (None).'
            context['error'] = 'Station stats request returned no data. Verify station IDs and time range.'
        else:
            context['station_stats_text'] = pformat(stats)
            context['success'] = 'Retrieved station stats.'
    except Exception as e:
        context['error'] = f'Error fetching station stats: {e}'

    return render(request, 'viewer/cloud.html', context)


# ─── Sample Files ─────────────────────────────────────────────────────────────

def samples(request):
    samples_dir = Path(settings.MEDIA_ROOT) / 'samples'
    files = []
    if samples_dir.exists():
        for f in sorted(samples_dir.iterdir()):
            if f.is_file() and f.suffix in ('.rdvxz', '.rdvxm', '.json'):
                files.append({
                    'name': f.name,
                    'ext': f.suffix,
                    'size': f'{f.stat().st_size / 1024:.1f} KB',
                    'url': f'/media/samples/{f.name}',
                })
    return render(request, 'viewer/samples.html', {'files': files})


def download_sample(request, filename):
    safe_name = Path(filename).name
    path = Path(settings.MEDIA_ROOT) / 'samples' / safe_name
    if not path.exists() or not path.is_file():
        from django.http import Http404
        raise Http404
    with open(path, 'rb') as f:
        content = f.read()
    response = HttpResponse(content, content_type='application/octet-stream')
    response['Content-Disposition'] = f'attachment; filename="{safe_name}"'
    return response


# ─── API Info ─────────────────────────────────────────────────────────────────

def api_info(request):
    import redvox
    return JsonResponse({
        'version': redvox.VERSION,
        'api900_formats': ['.rdvxz'],
        'api1000_formats': ['.rdvxm'],
        'features': ['inspect', 'convert', 'validate', 'analysis', 'data_window', 'cloud', 'samples'],
        'signal_analysis': ['waveform', 'fft', 'spectrogram'],
        'cloud_endpoints': [
            'authenticate', 'validate_token', 'station_stats',
        ],
        'cli_commands': [
            'rdvxz-to-rdvxm', 'rdvxm-to-rdvxz',
            'rdvxz-to-json', 'rdvxm-to-json',
            'json-to-rdvxz', 'json-to-rdvxm',
            'sort-unstructured', 'print-z', 'print-m', 'validate-m',
            'data-req', 'data-req-report', 'cloud-download',
        ],
    })


def map_dashboard(request):
    import folium
    from folium.plugins import TimestampedGeoJson
    from datetime import datetime, timedelta

    m = folium.Map(location=[19.43, -155.23], zoom_start=8, tiles='CartoDB positron')

    # Event color coding mapping for 93 event classes (using categories for simplicity here)
    event_colors = {
        'Explosion': 'orange',
        'Helicopter': 'red',
        'Speech': 'blue',
        'Earthquake': 'purple',
        'Vehicle': 'green',
        'Default': 'gray'
    }

    # Mock some data for demonstration of color coding and time-lapse
    base_time = datetime.now() - timedelta(days=1)
    
    features = []
    events = [
        {"type": "Explosion", "lat": 19.42, "lon": -155.28, "time": base_time},
        {"type": "Helicopter", "lat": 19.5, "lon": -155.1, "time": base_time + timedelta(hours=2)},
        {"type": "Speech", "lat": 19.45, "lon": -155.2, "time": base_time + timedelta(hours=4)},
        {"type": "Earthquake", "lat": 19.3, "lon": -155.4, "time": base_time + timedelta(hours=6)},
    ]

    for i, event in enumerate(events):
        color = event_colors.get(event['type'], event_colors['Default'])
        
        # Add normal markers for color coding
        folium.Marker(
            location=[event['lat'], event['lon']],
            popup=f"{event['type']} at {event['time'].strftime('%H:%M:%S')}",
            icon=folium.Icon(color=color, icon='info-sign')
        ).add_to(m)

        # Add feature for TimestampedGeoJson (Time-Lapse Analysis)
        features.append({
            'type': 'Feature',
            'geometry': {
                'type': 'Point',
                'coordinates': [event['lon'], event['lat']],
            },
            'properties': {
                'time': event['time'].isoformat(),
                'style': {'color': color},
                'icon': 'circle',
                'iconstyle': {
                    'fillColor': color,
                    'fillOpacity': 0.8,
                    'stroke': 'true',
                    'radius': 8
                },
                'popup': f"<b>{event['type']}</b>"
            }
        })

    # Add Time-lapse Analysis layer
    TimestampedGeoJson({
        'type': 'FeatureCollection',
        'features': features
    }, period='PT1H', add_last_point=True, auto_play=False, loop=False).add_to(m)

    from folium.plugins import Draw
    Draw(export=True).add_to(m)

    # Actual KML parsing using fastkml
    if request.method == 'POST' and 'kml_file' in request.FILES:
        try:
            kml_file = request.FILES['kml_file']
            kml_bytes = kml_file.read()
            
            from fastkml import kml
            import shapely.geometry
            k = kml.KML()
            k.from_string(kml_bytes)
            
            features_list = []
            def extract_features(doc):
                for feature in doc:
                    if getattr(feature, 'geometry', None):
                        features_list.append({
                            "type": "Feature",
                            "geometry": shapely.geometry.mapping(feature.geometry),
                            "properties": {"name": getattr(feature, 'name', 'Imported Region'), "style": {"color": "red", "weight": 2}}
                        })
                    if hasattr(feature, 'features'):
                        extract_features(list(feature.features()))
            
            extract_features(list(k.features()))
            
            if features_list:
                folium.GeoJson(
                    {
                        "type": "FeatureCollection",
                        "features": features_list
                    },
                    name="Imported KML/GMZ",
                    style_function=lambda feature: feature['properties'].get('style', {})
                ).add_to(m)
        except Exception as e:
            pass # Or handle error appropriately
            
    folium.LayerControl().add_to(m)

    from folium import Element
    js_inject = Element("""
    <script>
    document.addEventListener('DOMContentLoaded', function() {
        // Find the leafmap object
        for (var key in window) {
            if (key.startsWith('map_') && window[key] instanceof L.Map) {
                var map = window[key];
                map.on('draw:created', function(e) {
                    var layer = e.layer;
                    var geojson = layer.toGeoJSON();
                    
                    fetch('/api/gis/filter/', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify(geojson)
                    })
                    .then(response => response.json())
                    .then(data => {
                        if (data.filtered_ids) {
                            alert("GIS Filter successful. Found " + data.filtered_ids.length + " sensors in region: " + data.filtered_ids.join(', '));
                        } else if (data.error) {
                            alert("GIS Error: " + data.error);
                        }
                    })
                    .catch(error => console.error('Error:', error));
                });
                break;
            }
        }
    });
    </script>
    """)
    m.get_root().html.add_child(js_inject)

    import redvox
    return render(request, 'viewer/map.html', {
        'map_html': m._repr_html_(),
        'event_colors': event_colors,
        'sdk_version': redvox.VERSION,
    })


from django.http import FileResponse, JsonResponse
import os
import uuid

@csrf_exempt
def export_pdf_report(request):
    try:
        from viewer.selective_engine import select_catalog_items
        from viewer.holistic_pdf_report import generate_holistic_pdf_report

        scope = (request.GET.get('scope') or request.POST.get('scope') or 'overall').strip().lower()
        file_id = (request.GET.get('file_id') or request.POST.get('file_id') or '').strip()
        if scope == 'file' and file_id:
            items, range_label, _, _ = select_catalog_items(file_ids=[file_id])
        else:
            items, range_label, _, _ = select_catalog_items(
                preset=request.GET.get('preset') or request.POST.get('preset') or 'all',
                date=request.GET.get('date') or request.POST.get('date'),
                start=request.GET.get('start') or request.POST.get('start'),
                end=request.GET.get('end') or request.POST.get('end'),
            )
        if items:
            pdf_bytes = generate_holistic_pdf_report(items, scope=scope, range_label=range_label)
            resp = HttpResponse(pdf_bytes, content_type='application/pdf')
            resp['Content-Disposition'] = f'attachment; filename="redvox_holistic_report_{scope}.pdf"'
            return resp

        from viewer.report_generator import ReportGenerator, DashboardReport
        from viewer.pdf_export import export_report_to_pdf
        
        report = DashboardReport(
            report_id=f'RPT-{uuid.uuid4().hex[:8].upper()}',
            generated_at=datetime.now().isoformat(),
            data_period={'start': 'N/A', 'end': 'N/A', 'station_id': 'REDVOX_ARCHIVE'},
            sensor_insights=[],
            environmental_insights=None,
            motion_insights=None,
            health_insights=None,
            actionable_recommendations=['Sync or upload RedVox packets to include full sensor & YAMNet-521 analysis.'],
            key_metrics={'Total Packets': 0},
            visualizations={},
            executive_summary='RedVox Scientific Data Platform PDF Report.'
        )
        out_dir = Path(settings.MEDIA_ROOT) / 'reports'
        out_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = out_dir / f'report_{report.report_id}.pdf'
        success = export_report_to_pdf(ReportGenerator(), report, str(pdf_path))
        if success and os.path.exists(pdf_path):
            return FileResponse(open(pdf_path, 'rb'), content_type='application/pdf')
        return JsonResponse({'error': 'No packets available for PDF report.'}, status=404)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


from django.utils import timezone
from datetime import timedelta
from .models import DashboardShareToken
from django.shortcuts import get_object_or_404, redirect

@csrf_exempt
def create_dashboard_share(request):
    try:
        if request.method == 'POST' and request.body:
            data = json.loads(request.body)
        else:
            data = {}
        # Create token expiring in 7 days
        token = DashboardShareToken.objects.create(
            expires_at=timezone.now() + timedelta(days=7),
            state=data
        )
        share_url = f'/shared/{token.token}/'
        return JsonResponse({'status': 'success', 'share_url': share_url, 'token': str(token.token)})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JsonResponse({'error': str(e)}, status=400)

def view_shared_dashboard(request, token_id):
    from django.shortcuts import get_object_or_404
    from .models import DashboardShareToken
    token = get_object_or_404(DashboardShareToken, token=token_id)
    if not token.is_valid:
        return render(request, 'viewer/error.html', {'message': 'This share link has expired.'})
    
    # In a real app, use token.state to filter the dashboard data
    return dashboard(request)

@csrf_exempt
def gis_filter(request):
    """
    Takes a GeoJSON Polygon, MultiPolygon, Star polygon, or FeatureCollection from the
    frontend and returns filtered real RedVox packets/stations (plus legacy demo fallback
    when no real geolocated packets fall inside the test polygon).
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    try:
        data = json.loads(request.body)
        from shapely.geometry import Point, shape
        from viewer.gis_spatial_engine import build_spatial_dataset, _extract_shapely_region
        from viewer.audio_engine import audio_catalog

        region = _extract_shapely_region(data)
        if region is None or region.is_empty:
            return JsonResponse({'error': 'No valid polygon coordinates provided'}, status=400)

        # Evaluate real catalog packets first (safe even inside SimpleTestCase with no DB!)
        matched_file_ids = []
        matched_stations = []
        try:
            items = audio_catalog.all_items()
            if items:
                sp = build_spatial_dataset(items, region_geojson=data)
                matched_file_ids = sp['matched_file_ids']
                matched_stations = sorted({p['station_id'] for p in sp['points_3d']})
        except Exception:
            pass

        # Retain legacy Hawaii demo coordinates check when real catalog has no hits inside region
        demo_events = [
            {"id": "Explosion_1", "type": "Explosion", "lat": 19.42, "lon": -155.28},
            {"id": "Helicopter_1", "type": "Helicopter", "lat": 19.5, "lon": -155.1},
            {"id": "Speech_1", "type": "Speech", "lat": 19.45, "lon": -155.2},
            {"id": "Earthquake_1", "type": "Earthquake", "lat": 19.3, "lon": -155.4},
        ]
        demo_hits = [ev['id'] for ev in demo_events if region.covers(Point(ev['lon'], ev['lat']))]
        filtered = matched_file_ids if matched_file_ids else demo_hits

        return JsonResponse({
            'filtered_ids': filtered,
            'matched_file_ids': matched_file_ids,
            'matched_stations': matched_stations,
            'matched_count': len(filtered),
        })
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def _generate_dummy_packet():
    # Helper to generate a packet to export if actual data isn't loaded
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM
    packet = WrappedRedvoxPacketM.new()
    packet.get_station_information().set_id("1234567890").set_make("Dummy").set_model("Model1")
    packet.get_timing_information().set_packet_start_mach_timestamp(int(time.time() * 1e6))
    return packet

def export_hdf5(request):
    """
    Exports RedVox data to HDF5 format.
    """
    from .scientific_containers import HDF5Exporter
    from django.http import FileResponse
    packet = _generate_dummy_packet()
    
    with tempfile.NamedTemporaryFile(suffix='.hdf5', delete=False) as tmp:
        tmp_path = tmp.name
    
    exporter = HDF5Exporter()
    success = exporter.export_to_hdf5(packet, tmp_path)
    
    if success and os.path.exists(tmp_path):
        response = FileResponse(open(tmp_path, 'rb'), content_type='application/x-hdf5')
        response['Content-Disposition'] = 'attachment; filename="redvox_data.hdf5"'
        return response
    return JsonResponse({'error': 'Failed to generate HDF5'}, status=500)

def export_netcdf(request):
    """
    Exports RedVox data to NetCDF format.
    """
    from .scientific_containers import NetCDFExporter
    from django.http import FileResponse
    packet = _generate_dummy_packet()
    
    with tempfile.NamedTemporaryFile(suffix='.nc', delete=False) as tmp:
        tmp_path = tmp.name
    
    exporter = NetCDFExporter()
    success = exporter.export_to_netcdf(packet, tmp_path)
    
    if success and os.path.exists(tmp_path):
        response = FileResponse(open(tmp_path, 'rb'), content_type='application/x-netcdf')
        response['Content-Disposition'] = 'attachment; filename="redvox_data.nc"'
        return response
    return JsonResponse({'error': 'Failed to generate NetCDF'}, status=500)


import threading
from django.core.cache import cache

@csrf_exempt
def export_cloud(request):
    """Exports data to HDF5 then uploads to AWS or GCP based on provider parameter."""
    if request.method != 'POST':
        return JsonResponse({'error': 'Must be POST'}, status=405)
    
    provider = request.POST.get('provider', 'aws') # 'aws' or 'gcp'
    if provider not in ['aws', 'gcp']:
        return JsonResponse({'error': 'Invalid provider'}, status=400)
        
    bucket = request.POST.get('bucket', 'redvox-data-exports')
    
    packet = _generate_dummy_packet()
    from .scientific_containers import HDF5Exporter
    from .cloud_integration import CloudUploader
    
    with tempfile.NamedTemporaryFile(suffix='.hdf5', delete=False) as tmp:
        tmp_path = tmp.name
        
    exporter = HDF5Exporter()
    if exporter.export_to_hdf5(packet, tmp_path):
        object_name = f"redvox_export_{uuid.uuid4().hex[:8]}.hdf5"
        
        # Async upload so we don't block
        def _do_upload():
            if provider == 'aws':
                CloudUploader.upload_to_s3(tmp_path, bucket, object_name)
            else:
                CloudUploader.upload_to_gcp(tmp_path, bucket, object_name)
            try:
                os.unlink(tmp_path)
            except:
                pass
                
        threading.Thread(target=_do_upload).start()
        return JsonResponse({'status': 'uploading', 'object_name': object_name, 'provider': provider})
        
    return JsonResponse({'error': 'Failed to generate HDF5 for upload'}, status=500)


@csrf_exempt
def api_ml_analyze_audio(request):
    """
    Triggers YAMNet ML inference on simulated packet audio data asynchronously.
    UI can poll this endpoint by passing 'job_id' to get the result from Redis cache.
    """
    job_id = request.GET.get('job_id')
    if job_id:
        # Check cache for result
        result = cache.get(f"ml_job_{job_id}")
        if result:
            return JsonResponse({'status': 'complete', 'result': result})
        return JsonResponse({'status': 'processing'})
        
    if request.method == 'POST':
        # Start new ML job using real RedVox packet audio when available via ONNX/Intelligent Router
        new_job = uuid.uuid4().hex
        cache.set(f"ml_job_{new_job}", None, timeout=3600)
        file_id = request.GET.get('file_id')
        if not file_id:
            if (request.content_type or '').startswith('application/json'):
                try:
                    if request.body:
                        body_j = json.loads(request.body.decode('utf-8'))
                        file_id = body_j.get('file_id')
                except Exception:
                    pass
            else:
                file_id = request.POST.get('file_id')

        def _run_ml():
            import numpy as np
            from .audio_engine import audio_catalog, load_normalized_samples
            from .ml_framework import get_ml_framework

            samples = None
            sr = 16000.0
            source_file = "synthetic_fallback"
            try:
                meta = audio_catalog.get_metadata_by_id(file_id) if file_id else None
                if meta is None:
                    items = audio_catalog.all_items()
                    meta = items[0] if items else None
                if meta is not None:
                    samples = load_normalized_samples(meta)
                    sr = float(meta.sample_rate_hz or 16000.0)
                    source_file = meta.filename
            except Exception:
                samples = None

            if samples is None or len(samples) == 0:
                t = np.linspace(0.0, 2.0, 32000, dtype=np.float32)
                samples = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
                sr = 16000.0

            results = get_ml_framework().classify_audio(samples, sr)
            results["source_file"] = source_file
            cache.set(f"ml_job_{new_job}", results, timeout=3600)

        threading.Thread(target=_run_ml, daemon=True).start()
        return JsonResponse({'status': 'started', 'job_id': new_job})
        
    return JsonResponse({'error': 'Invalid request'}, status=400)



def aggregate_player(request):
    return render(request, 'aggregate_player.html')
