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

