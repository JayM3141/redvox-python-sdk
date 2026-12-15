try:
    from celery import shared_task
except Exception:
    def shared_task(*dargs, **dkwargs):
        def decorator(func):
            def delay(*args, **kwargs):
                return func(*args, **kwargs)
            func.delay = delay
            return func
        if len(dargs) == 1 and callable(dargs[0]):
            return decorator(dargs[0])
        return decorator
import os
import glob
from pathlib import Path


@shared_task
def process_rdvxm_file(file_path):
    """
    Background task to process a single rdvxm or rdvxz file and extract WAV audio into cache.
    """
    if not os.path.exists(file_path):
        return f"File {file_path} not found."
    
    try:
        from .audio_engine import parse_packet_metadata, extract_wav_bytes
        meta = parse_packet_metadata(Path(file_path))
        if meta:
            wav_bytes, rate, samples = extract_wav_bytes(meta)
            return f"Processed {meta.station_id} ({meta.api_version}): {len(wav_bytes)} bytes WAV cached."
        return f"No audio sensor in {file_path}"
    except Exception as e:
        return f"Error processing {file_path}: {e}"

@shared_task
def discover_and_process_all(directory_path):
    """
    Bulk task to find all rdvxm and rdvxz files in a directory and spawn sub-tasks.
    """
    if not os.path.exists(directory_path):
        return f"Directory {directory_path} not found."
        
    files = []
    for ext in ("*.rdvxm", "*.rdvxz"):
        pattern = os.path.join(directory_path, "**", ext)
        files.extend(glob.glob(pattern, recursive=True))
    
    for f in files:
        process_rdvxm_file.delay(f)
        
    return f"Spawned {len(files)} tasks."

@shared_task
def bulk_cache_audio_task():
    """
    Scans the RedVox audio catalog and pre-extracts/caches all audio files to WAV.
    """
    from .audio_engine import audio_catalog, extract_wav_bytes
    summary = audio_catalog.scan_catalog(force=True)
    count = 0
    for track in summary.get("tracks", []):
        meta = audio_catalog.get_metadata_by_id(track["id"])
        if meta:
            extract_wav_bytes(meta)
            count += 1
    return f"Successfully pre-cached {count} audio files."


@shared_task(name="viewer.tasks.passive_ingest_poll_task")
def passive_ingest_poll_task(force: bool = False, station_ids=None):
    """
    Periodic Celery Beat / Worker task that polls all active monitored RedVox stations
    when online, processes ONLY unseen packets through the holistic sensor + WAV +
    transcription + speaker diarization + RedVox sound labeling pipeline, and stores
    correlated results in the database.
    """
    from .passive_ingest import poll_all_active_stations

    run = poll_all_active_stations(
        trigger="celery_beat",
        force=bool(force),
        station_ids=station_ids,
    )
    return {
        "run_id": run.id,
        "status": run.status,
        "stations_checked": run.stations_checked,
        "stations_online": run.stations_online,
        "packets_discovered": run.packets_discovered,
        "packets_processed": run.packets_processed,
        "packets_skipped_duplicate": run.packets_skipped_duplicate,
        "packets_failed": run.packets_failed,
    }


@shared_task(name="viewer.tasks.process_single_packet_task")
def process_single_packet_task(file_path: str, station_id: str = None, source: str = "manual_upload"):
    """
    Process a single RedVox (.rdvxm / .rdvxz) file asynchronously through the full
    holistic sensor extraction, WAV conversion, transcription, diarization, and
    RedVox sound labeling pipeline.
    """
    from .models import MonitoredStation
    from .passive_ingest import process_redvox_packet_file

    if not os.path.exists(file_path):
        return {"error": f"File not found: {file_path}"}

    station_obj = MonitoredStation.objects.filter(station_id=station_id).first() if station_id else None
    pkt, was_skipped = process_redvox_packet_file(
        Path(file_path),
        monitored_station=station_obj,
        source=source,
    )
    return {
        "packet_id": pkt.id,
        "canonical_stem": pkt.canonical_stem,
        "station_id": pkt.station_id,
        "was_skipped_duplicate": was_skipped,
    }


@shared_task(name="viewer.tasks.train_custom_ml_model_task")
def train_custom_ml_model_task(payload: dict):
    """
    Celery worker task (routes cleanly to optional GPU workers for Keras 3 / PyTorch
    fine-tuning or executes on CPU workers) that compiles a personalized ONNX INT8 model
    and hot-registers it into the live RedVox ModelRouter.
    """
    from .finetune_engine import train_and_deploy_custom_model

    return train_and_deploy_custom_model(**payload)


@shared_task(name="viewer.tasks.evaluate_ml_drift_task")
def evaluate_ml_drift_task(model_id: str = "yamnet_audio_onnx_int8", max_packets: int = 20):
    """
    Periodic MLOps drift monitoring task comparing recent RedVox catalog embeddings
    against historical baseline embeddings via RBF-MMD & PSI.
    """
    import numpy as np
    from .analytics import MLEmbeddingDriftMonitor
    from .audio_engine import audio_catalog, load_normalized_samples
    from .yamnet_classes import extract_yamnet_embeddings_and_spectrogram

    items = audio_catalog.all_items()[: max(4, int(max_packets))]
    if len(items) < 4:
        return {"status": "insufficient_packets", "count": len(items)}

    embs = []
    for meta in items:
        try:
            s = load_normalized_samples(meta)
            sr = float(meta.sample_rate_hz or 16000.0)
            res = extract_yamnet_embeddings_and_spectrogram(s, sr)
            embs.append(res["pooled_mean"])
        except Exception:
            continue
    if len(embs) < 4:
        return {"status": "insufficient_embeddings", "count": len(embs)}

    mat = np.vstack(embs)
    mid = mat.shape[0] // 2
    mon = MLEmbeddingDriftMonitor()
    return mon.evaluate_drift(model_id, mat[:mid], mat[mid:], window_label="celery_rolling")


