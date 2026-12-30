"""
Views and REST API endpoints for Unified Mobile Device USB & Wireless Auto-Sync
(Android ADB, Zero-Install Browser WebUSB ADB, Apple iOS USB/Files, Watch Folders & Host Bridge).
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from django.db.models import Q, Sum
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .device_sync_engine import (
    build_host_bridge_zip,
    check_existing_device_files,
    connect_adb_wifi,
    detect_device_sync_capabilities,
    detect_host_usb_android_diagnostics,
    device_sync_watcher,
    disconnect_adb_wifi,
    get_or_create_device_sync_config,
    ingest_uploaded_device_files,
    mark_remote_files_deleted,
    one_click_extract_devices,
    refresh_connected_devices,
    release_adb_usb_lock,
    render_host_bridge_script,
    resume_adb_usb_lock,
    run_forensic_device_integrity_audit,
    sync_all_devices,
    usb_devices_root,
)
from .models import ConnectedMobileDevice, DeviceExtractedFile, DeviceSyncRun
from .views_audio import _as_bool, _parse_json_or_query

logger = logging.getLogger(__name__)


def _lines_or_list(val: Any) -> List[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [ln.strip() for ln in val.replace(",", "\n").splitlines() if ln.strip()]
    return []


def _public_server_url(request) -> str:
    try:
        return request.build_absolute_uri("/").rstrip("/")
    except Exception:  # noqa: BLE001
        return "http://127.0.0.1:8000"


def device_sync_view(request):
    """Render the Unified Mobile Device USB & Wireless Auto-Sync Console."""
    import redvox

    cfg = get_or_create_device_sync_config()
    caps = detect_device_sync_capabilities(cfg)
    return render(
        request,
        "viewer/device_sync.html",
        {
            "sdk_version": redvox.VERSION,
            "server_url": _public_server_url(request),
            "capabilities_json": json.dumps(caps),
            "webusb_bundle_available": caps["webusb_bundle_available"],
        },
    )


@require_GET
def api_devices_status(request):
    cfg = get_or_create_device_sync_config()
    caps = detect_device_sync_capabilities(cfg)
    devices = [d.to_dict() for d in ConnectedMobileDevice.objects.all()]
    runs = [r.to_dict() for r in DeviceSyncRun.objects.all()[:20]]
    files_qs = DeviceExtractedFile.objects.select_related("device").all()
    recent_files = [f.to_dict() for f in files_qs[:40]]
    agg_bytes = ConnectedMobileDevice.objects.aggregate(total=Sum("total_bytes_pulled"))
    totals = {
        "devices_total": len(devices),
        "devices_connected": sum(1 for d in devices if d["connection_state"] in ("connected", "syncing")),
        "android_devices": sum(1 for d in devices if d["platform"] == "android"),
        "ios_devices": sum(1 for d in devices if d["platform"] == "ios"),
        "files_pulled": sum(int(d["total_files_pulled"]) for d in devices),
        "files_ingested": files_qs.filter(status="ingested").count(),
        "files_duplicate": files_qs.filter(status="duplicate").count(),
        "files_deleted_remote": sum(int(d["total_files_deleted_remote"]) for d in devices),
        "total_bytes_pulled": int(agg_bytes["total"] or 0),
    }
    active_adb_serials = [
        d["serial"] for d in devices
        if d.get("platform") == "android" and d.get("connection_state") in ("connected", "syncing")
    ]
    usb_diagnostics = detect_host_usb_android_diagnostics(active_adb_serials=active_adb_serials) if caps.get("server_adb_usb_capable") else []
    return JsonResponse({
        "server_url": _public_server_url(request),
        "capabilities": caps,
        "watcher": device_sync_watcher.status(),
        "config": cfg.to_dict(),
        "totals": totals,
        "devices": devices,
        "usb_diagnostics": usb_diagnostics,
        "recent_runs": runs,
        "recent_files": recent_files,
    })


@require_GET
def api_devices_forensic_audit(request):
    """
    Forensic hardware attribution integrity audit verifying that every extracted `.rdvxm`/`.rdvxz`
    packet on disk and every DB row matches its immutable internal protobuf Make, Model & Station ID
    with zero cross-device misattribution.
    """
    verify_disk = _as_bool(request.GET.get("verify_disk", "true"), default=True)
    return JsonResponse(run_forensic_device_integrity_audit(verify_disk_headers=verify_disk))


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_devices_config(request):
    cfg = get_or_create_device_sync_config()
    if request.method == "GET":
        return JsonResponse({"config": cfg.to_dict()})

    body = _parse_json_or_query(request)
    for bfield in (
        "enabled", "auto_pull_on_connect", "auto_ingest_into_passive",
        "delete_after_verified_pull", "include_rdvxz", "ios_enabled",
        "require_redvox_installed", "auto_launch_on_connect",
    ):
        if bfield in body:
            setattr(cfg, bfield, _as_bool(body[bfield], default=getattr(cfg, bfield)))
    if "min_file_age_seconds" in body:
        try:
            cfg.min_file_age_seconds = max(0, min(3600, int(body["min_file_age_seconds"])))
        except (TypeError, ValueError):
            pass
    if "poll_interval_seconds" in body:
        try:
            cfg.poll_interval_seconds = max(5, min(600, int(body["poll_interval_seconds"])))
        except (TypeError, ValueError):
            pass
    if "adb_server_port" in body:
        try:
            cfg.adb_server_port = max(1, min(65535, int(body["adb_server_port"])))
        except (TypeError, ValueError):
            pass
    for sfield in ("custom_extract_root", "adb_binary_path", "adb_server_host"):
        if sfield in body:
            setattr(cfg, sfield, str(body[sfield] or "").strip()[:512])
    if "android_remote_paths" in body:
        paths = [p for p in _lines_or_list(body["android_remote_paths"]) if p.startswith("/")]
        if paths:
            cfg.android_remote_paths_json = paths
    if "ios_bundle_ids" in body:
        bids = _lines_or_list(body["ios_bundle_ids"])
        if bids:
            cfg.ios_bundle_ids_json = bids
    if "android_redvox_packages" in body:
        pkgs = _lines_or_list(body["android_redvox_packages"])
        if pkgs:
            cfg.android_redvox_packages_json = pkgs
    if "watch_folders" in body:
        # Preserve paths with commas when supplied as newline text
        raw_wf = body["watch_folders"]
        if isinstance(raw_wf, list):
            cfg.watch_folders_json = [str(x).strip() for x in raw_wf if str(x).strip()]
        elif isinstance(raw_wf, str):
            cfg.watch_folders_json = [ln.strip() for ln in raw_wf.splitlines() if ln.strip()]
    cfg.save()
    if cfg.enabled:
        device_sync_watcher.trigger_scan()
    return JsonResponse({"status": "ok", "config": cfg.to_dict(), "capabilities": detect_device_sync_capabilities(cfg)})


@csrf_exempt
@require_POST
def api_devices_scan(request):
    cfg = get_or_create_device_sync_config()
    devices = refresh_connected_devices(cfg)
    return JsonResponse({
        "status": "ok",
        "count": len(devices),
        "devices": [d.to_dict() for d in devices],
        "capabilities": detect_device_sync_capabilities(cfg),
    })


@csrf_exempt
@require_POST
def api_devices_sync(request):
    body = _parse_json_or_query(request)
    device_uid = str(body.get("device_uid") or "").strip() or None
    delete_override = None
    if "delete_after_verified_pull" in body and body["delete_after_verified_pull"] is not None:
        delete_override = _as_bool(body["delete_after_verified_pull"], default=False)
    run = sync_all_devices(trigger="manual_api", device_uid=device_uid, respect_auto_sync=False, delete_override=delete_override)
    return JsonResponse({
        "status": "ok",
        "run": run.to_dict(),
        "devices": [d.to_dict() for d in ConnectedMobileDevice.objects.all()],
    })


@csrf_exempt
@require_POST
def api_devices_one_click_extract(request):
    """
    Conflict-free one-click extraction across one or multiple connected RedVox Android/iOS
    devices with strict per-device folder isolation and per-device progress breakdown.
    """
    body = _parse_json_or_query(request)
    device_uid = str(body.get("device_uid") or "").strip() or None
    serial = str(body.get("serial") or "").strip() or None
    delete_override = None
    if "delete_after_verified_pull" in body and body["delete_after_verified_pull"] is not None:
        delete_override = _as_bool(body["delete_after_verified_pull"], default=False)
    res = one_click_extract_devices(
        device_uid=device_uid,
        serial=serial,
        delete_override=delete_override,
        trigger="one_click",
    )
    return JsonResponse(res)


@csrf_exempt
@require_POST
def api_devices_adb_release(request):
    """Silently release local ADB USB locks so Browser WebUSB can claim Android interfaces without conflict."""
    body = _parse_json_or_query(request)
    try:
        pause_s = int(body.get("pause_seconds") or 120)
    except (TypeError, ValueError):
        pause_s = 120
    return JsonResponse(release_adb_usb_lock(pause_seconds=pause_s))


@csrf_exempt
@require_POST
def api_devices_adb_resume(request):
    """Resume background ADB tracking after Browser WebUSB finishes."""
    return JsonResponse(resume_adb_usb_lock())


@csrf_exempt
@require_http_methods(["GET", "PATCH", "POST", "DELETE"])
def api_device_item(request, device_id: int):
    dev = get_object_or_404(ConnectedMobileDevice, pk=device_id)
    if request.method == "GET":
        return JsonResponse({"device": dev.to_dict()})
    if request.method == "DELETE":
        uid = dev.device_uid
        dev.delete()
        return JsonResponse({"status": "deleted", "device_uid": uid})
    body = _parse_json_or_query(request)
    dirty: List[str] = ["updated_at"]
    if "friendly_name" in body:
        dev.friendly_name = str(body["friendly_name"] or "").strip()[:160]
        dirty.append("friendly_name")
    if "color_hex" in body:
        import re as _re
        ch = str(body["color_hex"] or "").strip()
        if _re.match(r"^#[0-9a-fA-F]{6}$", ch):
            dev.color_hex = ch.lower()
            dirty.append("color_hex")
    if "auto_sync" in body:
        dev.auto_sync = _as_bool(body["auto_sync"], default=dev.auto_sync)
        dirty.append("auto_sync")
    if "delete_after_pull_override" in body:
        raw_ov = body["delete_after_pull_override"]
        if raw_ov in (None, "", "inherit"):
            dev.delete_after_pull_override = None
        else:
            dev.delete_after_pull_override = _as_bool(raw_ov, default=False)
        dirty.append("delete_after_pull_override")
    dev.save(update_fields=dirty)
    return JsonResponse({"status": "updated", "device": dev.to_dict()})


@require_GET
def api_device_archive_zip(request, device_id: int):
    dev = get_object_or_404(ConnectedMobileDevice, pk=device_id)
    root = usb_devices_root().resolve()
    dev_dir = (root / dev.platform / dev.folder_name).resolve()
    try:
        dev_dir.relative_to(root)
    except ValueError as exc:
        raise Http404("Invalid device archive path.") from exc
    if not dev_dir.is_dir():
        raise Http404("No extracted files found on disk for this device yet.")
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for fpath in sorted(dev_dir.rglob("*")):
            if fpath.is_file() and fpath.suffix.lower() in (".rdvxm", ".rdvxz"):
                zf.write(str(fpath), arcname=fpath.relative_to(dev_dir).as_posix())
                count += 1
    if count == 0:
        raise Http404("No .rdvxm/.rdvxz files inside this device folder.")
    resp = HttpResponse(buf.getvalue(), content_type="application/zip")
    resp["Content-Disposition"] = f'attachment; filename="{dev.folder_name}.zip"'
    resp["X-RedVox-File-Count"] = str(count)
    return resp


@require_GET
def api_devices_files(request):
    qs = DeviceExtractedFile.objects.select_related("device").all()
    device_uid = (request.GET.get("device_uid") or "").strip()
    if device_uid:
        qs = qs.filter(device__device_uid=device_uid)
    platform = (request.GET.get("platform") or "").strip().lower()
    if platform and platform != "all":
        qs = qs.filter(device__platform=platform)
    status = (request.GET.get("status") or "").strip().lower()
    if status and status != "all":
        qs = qs.filter(status=status)
    q = (request.GET.get("q") or "").strip()
    if q:
        qs = qs.filter(
            Q(filename__icontains=q)
            | Q(station_id__icontains=q)
            | Q(device__folder_name__icontains=q)
            | Q(device__friendly_name__icontains=q)
            | Q(remote_path__icontains=q)
        )
    total = qs.count()
    try:
        offset = max(0, int(request.GET.get("offset", 0)))
        limit = min(500, max(1, int(request.GET.get("limit", 100))))
    except ValueError:
        offset, limit = 0, 100
    items = [f.to_dict() for f in qs[offset : offset + limit]]
    return JsonResponse({"total": total, "count": len(items), "offset": offset, "limit": limit, "files": items})


@csrf_exempt
@require_POST
def api_devices_wifi_connect(request):
    body = _parse_json_or_query(request)
    target = str(body.get("target") or "").strip()
    res = connect_adb_wifi(target)
    return JsonResponse(res, status=200 if res.get("success") else 400)


@csrf_exempt
@require_POST
def api_devices_wifi_disconnect(request):
    body = _parse_json_or_query(request)
    target = str(body.get("target") or "").strip()
    res = disconnect_adb_wifi(target)
    return JsonResponse(res)


@csrf_exempt
@require_POST
def api_devices_check_hashes(request):
    body = _parse_json_or_query(request)
    device_uid = str(body.get("device_uid") or "").strip()
    items = body.get("items") or []
    if not isinstance(items, list):
        return JsonResponse({"error": "items must be a JSON array."}, status=400)
    return JsonResponse(check_existing_device_files(device_uid, items))


@csrf_exempt
@require_POST
def api_devices_upload(request):
    files = request.FILES.getlist("files") or ([request.FILES["file"]] if "file" in request.FILES else [])
    if not files:
        return JsonResponse({"error": "No .rdvxm / .rdvxz files uploaded (field name: 'files' or 'file')."}, status=400)
    remote_paths = request.POST.getlist("remote_paths") or ([request.POST["remote_path"]] if "remote_path" in request.POST else None)
    raw_mtimes = request.POST.getlist("remote_mtimes") or ([request.POST["remote_mtime"]] if "remote_mtime" in request.POST else None)
    remote_mtimes = None
    if raw_mtimes:
        remote_mtimes = []
        for m in raw_mtimes:
            try:
                remote_mtimes.append(int(float(m)))
            except (TypeError, ValueError):
                remote_mtimes.append(0)
    res = ingest_uploaded_device_files(
        uploaded_files=files,
        platform=str(request.POST.get("platform") or "").strip(),
        serial=str(request.POST.get("serial") or "").strip(),
        transport=str(request.POST.get("transport") or "browser_folder").strip(),
        manufacturer=str(request.POST.get("manufacturer") or "").strip(),
        model=str(request.POST.get("model") or "").strip(),
        os_version=str(request.POST.get("os_version") or "").strip(),
        friendly_name=str(request.POST.get("friendly_name") or "").strip(),
        remote_paths=remote_paths,
        remote_mtimes=remote_mtimes,
        base_root=str(request.POST.get("base_root") or "").strip(),
        trigger=str(request.POST.get("trigger") or "webusb").strip(),
    )
    return JsonResponse(res, status=200 if res["pulled"] > 0 or res["skipped_duplicate"] > 0 else 400)


@csrf_exempt
@require_POST
def api_devices_mark_deleted(request):
    body = _parse_json_or_query(request)
    device_uid = str(body.get("device_uid") or "").strip()
    remote_paths = body.get("remote_paths") or []
    if not device_uid or not isinstance(remote_paths, list):
        return JsonResponse({"error": "device_uid and remote_paths[] are required."}, status=400)
    updated = mark_remote_files_deleted(device_uid, [str(p) for p in remote_paths])
    return JsonResponse({"status": "ok", "updated": updated})


@require_GET
def api_devices_agent_download(request):
    fmt = (request.GET.get("format") or "zip").strip().lower()
    server_url = (request.GET.get("server_url") or _public_server_url(request)).strip()
    if fmt == "py":
        script = render_host_bridge_script(server_url)
        resp = HttpResponse(script, content_type="text/x-python; charset=utf-8")
        resp["Content-Disposition"] = 'attachment; filename="redvox_usb_agent.py"'
        return resp
    payload = build_host_bridge_zip(server_url)
    resp = HttpResponse(payload, content_type="application/zip")
    resp["Content-Disposition"] = 'attachment; filename="redvox-usb-bridge.zip"'
    return resp


# ---------------------------------------------------------------------------------------------
# OS Auto-Launch, Local Filesystem Move/Scan-in-Place, Device Registry & Colour-Coded Calendar
# ---------------------------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_devices_autolaunch(request):
    from .device_sync_engine import (
        get_autolaunch_status,
        install_autolaunch_watcher,
        uninstall_autolaunch_watcher,
    )

    if request.method == "GET":
        return JsonResponse(get_autolaunch_status())
    body = _parse_json_or_query(request)
    action = str(body.get("action") or "status").strip().lower()
    if action == "install":
        mode = str(body.get("mode") or "auto").strip().lower()
        open_browser = _as_bool(body.get("open_browser"), default=True)
        start_now = _as_bool(body.get("start_now"), default=True)
        res = install_autolaunch_watcher(mode=mode, open_browser=open_browser, start_now=start_now)
        return JsonResponse(res, status=200 if res.get("success") else 400)
    if action == "uninstall":
        return JsonResponse(uninstall_autolaunch_watcher())
    return JsonResponse(get_autolaunch_status())


@require_GET
def api_devices_fs_browse(request):
    from .library_import_engine import browse_server_filesystem

    path_str = request.GET.get("path", "")
    return JsonResponse(browse_server_filesystem(path_str))


@csrf_exempt
@require_POST
def api_devices_library_import(request):
    from .library_import_engine import import_filesystem_packets

    body = _parse_json_or_query(request)
    raw_paths = body.get("source_paths") or body.get("paths") or body.get("path") or []
    if isinstance(raw_paths, str):
        source_paths = [ln.strip() for ln in raw_paths.splitlines() if ln.strip()]
    elif isinstance(raw_paths, list):
        source_paths = [str(x).strip() for x in raw_paths if str(x).strip()]
    else:
        source_paths = []
    if not source_paths:
        return JsonResponse({"success": False, "error": "Provide at least one folder or .rdvxm file path in source_paths."}, status=400)
    res = import_filesystem_packets(
        source_paths=source_paths,
        mode=str(body.get("mode") or "move").strip().lower(),
        dry_run=_as_bool(body.get("dry_run"), default=False),
        delete_duplicate_sources=_as_bool(body.get("delete_duplicate_sources"), default=False),
        auto_ingest=_as_bool(body.get("auto_ingest"), default=True),
        auto_convert_wav=_as_bool(body.get("auto_convert_wav"), default=True),
        auto_transcribe=_as_bool(body.get("auto_transcribe"), default=True),
        auto_diarize=_as_bool(body.get("auto_diarize"), default=True),
        auto_sound_label=_as_bool(body.get("auto_sound_label"), default=True),
        recursive=_as_bool(body.get("recursive"), default=True),
    )
    return JsonResponse(res, status=200 if res.get("discovered", 0) >= 0 and "disabled on cloud Railway" not in str(res.get("error", "")) else 400)


@csrf_exempt
@require_http_methods(["GET", "POST"])
def api_devices_library_sources(request):
    from .models import ExternalLibrarySource

    if request.method == "GET":
        items = [s.to_dict() for s in ExternalLibrarySource.objects.all()]
        return JsonResponse({"count": len(items), "sources": items})
    body = _parse_json_or_query(request)
    rp = str(body.get("root_path") or "").strip()
    if not rp:
        return JsonResponse({"error": "root_path is required."}, status=400)
    obj, created = ExternalLibrarySource.objects.update_or_create(
        root_path=str(Path(rp).expanduser().resolve()) if Path(rp).expanduser().exists() else rp,
        defaults={
            "label": str(body.get("label") or Path(rp).name or rp).strip()[:160],
            "enabled": _as_bool(body.get("enabled"), default=True),
            "recursive": _as_bool(body.get("recursive"), default=True),
        },
    )
    return JsonResponse({"status": "created" if created else "updated", "source": obj.to_dict()})


@csrf_exempt
@require_http_methods(["DELETE", "POST"])
def api_devices_library_source_detail(request, source_id: int):
    from .audio_engine import audio_catalog
    from .library_import_engine import import_filesystem_packets
    from .models import ExternalLibrarySource

    obj = get_object_or_404(ExternalLibrarySource, pk=source_id)
    if request.method == "DELETE":
        obj.delete()
        audio_catalog.scan_catalog(force=True)
        return JsonResponse({"status": "deleted"})
    res = import_filesystem_packets(source_paths=[obj.root_path], mode="scan_in_place", dry_run=False, recursive=obj.recursive)
    obj.refresh_from_db()
    return JsonResponse({"status": "rescanned", "source": obj.to_dict(), "summary": res})


@require_GET
def api_devices_registry(request):
    from .device_calendar_engine import get_unified_device_registry

    items = get_unified_device_registry(ensure_all=True)
    return JsonResponse({"count": len(items), "devices": items})


@csrf_exempt
@require_http_methods(["PATCH", "POST"])
def api_devices_registry_item(request, device_id: int):
    from .device_calendar_engine import get_unified_device_registry, update_device_appearance

    body = _parse_json_or_query(request)
    try:
        update_device_appearance(
            device_id,
            friendly_name=body.get("friendly_name") if "friendly_name" in body else None,
            color_hex=body.get("color_hex") if "color_hex" in body else None,
        )
    except ConnectedMobileDevice.DoesNotExist:
        raise Http404("Device not found.")
    return JsonResponse({"status": "updated", "devices": get_unified_device_registry(ensure_all=False)})


def device_calendar_view(request):
    """Render the Colour-Coded Device Availability Calendar & Side-by-Side Overlap Studio."""
    import redvox

    return render(
        request,
        "viewer/device_calendar.html",
        {
            "sdk_version": redvox.VERSION,
            "server_url": _public_server_url(request),
        },
    )


@require_GET
def api_calendar_data(request):
    from .device_calendar_engine import build_calendar_payload

    view_mode = (request.GET.get("view") or "month").strip().lower()
    year_raw = request.GET.get("year")
    month_raw = request.GET.get("month")
    date_str = request.GET.get("date")
    stations_raw = (request.GET.get("stations") or "").strip()
    station_ids = [s.strip() for s in stations_raw.split(",") if s.strip()] if stations_raw else None
    device_query = (request.GET.get("device_name") or "").strip()
    try:
        year = int(year_raw) if year_raw else None
        month = int(month_raw) if month_raw else None
    except ValueError:
        year, month = None, None
    payload = build_calendar_payload(
        view_mode=view_mode,
        year=year,
        month=month,
        date_str=date_str,
        station_ids=station_ids,
        device_query=device_query,
    )
    return JsonResponse({"success": True, **payload})


@csrf_exempt
@require_POST
def api_calendar_compare(request):
    from .device_calendar_engine import compare_overlapping_devices

    body = _parse_json_or_query(request)
    stations = body.get("stations") or []
    if isinstance(stations, str):
        stations = [s.strip() for s in stations.split(",") if s.strip()]
    try:
        start_s = float(body["start_s"])
        end_s = float(body["end_s"])
    except (KeyError, TypeError, ValueError):
        return JsonResponse({"success": False, "error": "Provide numeric start_s and end_s (epoch seconds)."}, status=400)
    offsets_ms = body.get("offsets_ms") or {}
    if isinstance(offsets_ms, str):
        try:
            offsets_ms = json.loads(offsets_ms)
        except Exception:  # noqa: BLE001
            offsets_ms = {}
    auto_align = _as_bool(body.get("auto_align"), default=False)
    res = compare_overlapping_devices(
        stations=stations,
        start_s=start_s,
        end_s=end_s,
        offsets_ms=offsets_ms,
        auto_align=auto_align,
        waveform_points=int(body.get("points") or 240),
    )
    return JsonResponse(res, status=200 if res.get("success") else 400)
