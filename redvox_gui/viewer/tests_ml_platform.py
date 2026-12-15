"""
Comprehensive End-to-End Test Suite for RedVox ML Platform (Phases A, B, C, D + Qiskit Quantum):
  - Phase A: ONNX Runtime INT8 serving, retained YAMNet 1024-d embeddings, RAM-budgeted LRU pool,
    5-dimension Intelligent Model Router, streaming chunked ONNX inference, binary RedvoxPacketM
    protobuf & EventStream.byte_payload FP16 embedding persistence, redpandas/quantum_inferno shim.
  - Phase B: Real ONNX INT8 Gated Modality-Dropout Late-Fusion CNN, Multi-Station Activity Graph
    CNN (GCC-PHAT + MSC + 2-hop GAT), Infrasound CWT CNN, ONNX AdaBoost (skl2onnx), LightGBM,
    and scientific DSP (Morse CWT, Stockwell, Bispectrum, Cyclostationary SCF, ObsPy STA/LTA, MVDR).
  - Phase C: Non-Accent Voice Forensics (glottal, sibilance M1-M4, F3-F5 VTL, VOT/nPVI), Voice
    Unmasking, VoiceProfile enrollment, Soft-DTW side-by-side alignment + calibrated LLR,
    CorpusDocument ingestion, forced word/sibilant alignment & CLAP-style audio-text search.
  - Phase D: Open-Ended Personalized Fine-Tuning (custom classes, granular feature blocks, plugins,
    zero-leakage chronological/station-grouped CV, INT8 ONNX export & live router promotion),
    Custom Audio Plugin DAG, Active Learning queue & RBF-MMD/PSI drift monitoring.
  - Quantum: Real Qiskit ZZFeatureMap Fidelity Quantum Kernel SVM benchmark & QAOA QUBO RedVox
    multi-station sensor array placement optimizer.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from django.test import Client, TestCase, override_settings

from .analytics import MLEmbeddingDriftMonitor
from .audio_engine import audio_catalog
from .corpus_alignment import (
    extract_domain_hotwords,
    force_align_transcript_to_audio,
    search_corpus_and_transcripts,
    semantic_audio_text_match,
)
from .finetune_engine import get_finetuning_catalog, train_and_deploy_custom_model
from .ml_framework import ModelRegistry, RedVoxMLFramework, get_ml_framework
from .models import ActiveLearningTask, CorpusDocument, MLDriftSnapshot, MLModelArtifact, VoiceProfile
from .plugin_engine import get_plugin_registry
from .quantum_ml_engine import (
    fit_predict_quantum_kernel_svm,
    get_quantum_backend_status,
    optimize_sensor_array_placement_qaoa,
)
from .scientific_dsp_engine import (
    compute_bispectrum_bicoherence,
    compute_cwt_morse_tfr,
    compute_cyclostationary_scf,
    compute_sta_lta_triggers,
    compute_stockwell_tfr,
    enhance_audio_signal,
    ensure_redpandas_quantum_inferno_compat,
    estimate_gcc_phat_delay,
    mvdr_beamform_array,
)
from .voice_intelligence import (
    analyze_voice_unmasking,
    compare_and_align_voice_samples,
    extract_non_accent_voice_profile,
)
from .yamnet_classes import extract_yamnet_embeddings_and_spectrogram


def _synth_voice_clip(
    sr: float = 16000.0,
    dur_s: float = 2.0,
    f0_hz: float = 130.0,
    sibilant_hz: float = 5800.0,
    formant_shift: float = 1.0,
    seed: int = 1,
) -> np.ndarray:
    """Synthesize a realistic voiced + sibilant speech-like waveform with controlled F0, formants & sibilance."""
    rng = np.random.default_rng(seed)
    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float64) / sr
    # Syllabic modulation ~4.2 Hz with natural micro-jitter
    f0_t = f0_hz * (1.0 + 0.04 * np.sin(2 * np.pi * 1.3 * t) + 0.008 * rng.normal(size=n))
    phase = 2.0 * math.pi * np.cumsum(f0_t) / sr
    # Glottal harmonic comb shaped by vocal-tract formants
    sig = np.zeros(n, dtype=np.float64)
    for h in range(1, 14):
        hf = h * f0_hz
        # Emphasize harmonics near F1(500), F2(1500), F3(2600), F4(3600) scaled by formant_shift
        w = 0.25 / h
        for fm in (500.0 * formant_shift, 1500.0 * formant_shift, 2600.0 * formant_shift, 3600.0 * formant_shift):
            w += 0.55 * math.exp(-0.5 * ((hf - fm) / 220.0) ** 2)
        sig += w * np.sin(h * phase)
    # Syllabic amplitude envelope
    env = 0.5 + 0.5 * np.maximum(0.0, np.sin(2.0 * math.pi * 3.8 * t))
    sig *= env
    # Inject distinct high-frequency sibilant bursts (`/s/`) around 0.4–0.55s and 1.3–1.45s
    for s0_s, s1_s in ((0.40, 0.55), (1.30, 1.45)):
        i0, i1 = int(s0_s * sr), min(n, int(s1_s * sr))
        if i1 > i0:
            noise = rng.normal(0.0, 1.0, size=i1 - i0)
            from scipy import signal as sp_sig
            nyq = sr * 0.5
            lo = max(3100.0, sibilant_hz - 700.0) / nyq
            hi = min(nyq * 0.94, sibilant_hz + 700.0) / nyq
            if hi > lo:
                sos = sp_sig.butter(4, [lo, hi], btype="bandpass", output="sos")
                sib = sp_sig.sosfiltfilt(sos, noise)
                sig[i0:i1] = 0.45 * (sib / (np.max(np.abs(sib)) + 1e-9))
    sig += rng.normal(0.0, 0.015, size=n)
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * 0.8
    return sig.astype(np.float32)


def _write_test_rdvxm(out_dir: Path, station_id: str, epoch_s: float, samples: np.ndarray, sr: float, lat: float, lon: float) -> Path:
    from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

    pkt = WrappedRedvoxPacketM.new()
    pkt.set_api(1000.0)
    pkt.get_station_information().set_id(station_id).set_uuid(f"ml-{station_id}").set_make("Google").set_model("Pixel 9 Pro")
    start_us = epoch_s * 1e6
    dur_s = samples.size / sr
    pkt.get_timing_information().set_packet_start_mach_timestamp(start_us)
    pkt.get_timing_information().set_packet_end_mach_timestamp((epoch_s + dur_s) * 1e6)
    a = pkt.get_sensors().new_audio()
    a.set_sample_rate(sr).set_first_sample_timestamp(start_us)
    a.get_samples().set_values(samples.astype(np.float32))
    loc = pkt.get_sensors().new_location()
    loc.get_latitude_samples().set_values(np.array([lat], dtype=np.float64))
    loc.get_longitude_samples().set_values(np.array([lon], dtype=np.float64))
    loc.get_altitude_samples().set_values(np.array([25.0], dtype=np.float64))
    loc.get_timestamps().set_timestamps(np.array([start_us], dtype=np.float64))
    baro = pkt.get_sensors().new_pressure()
    baro.get_samples().set_values(np.linspace(101.2, 101.25, 20, dtype=np.float32))
    baro.get_timestamps().set_timestamps(start_us + np.arange(20, dtype=np.float64) * 1e5)
    fname = f"{station_id}_{int(round(start_us))}.rdvxm"
    return Path(pkt.write_compressed_to_file(str(out_dir), filename=fname))


class RedVoxMLPlatformComprehensiveTests(TestCase):
    """End-to-end validation of Phases A, B, C, D and Qiskit Quantum integration."""

    def setUp(self):
        self.tmp_media = Path(tempfile.mkdtemp(prefix="rv_ml_plat_"))
        self.media_override = override_settings(MEDIA_ROOT=self.tmp_media)
        self.media_override.enable()
        audio_catalog.search_paths = None
        audio_catalog._last_scan = 0
        self.client = Client()

        # Seed 3 real geolocated `.rdvxm` packets in MEDIA_ROOT/samples/
        samples_dir = self.tmp_media / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        base_s = datetime(2026, 8, 10, 12, 0, 0, tzinfo=timezone.utc).timestamp()
        self.voice_a = _synth_voice_clip(sr=16000.0, dur_s=2.0, f0_hz=125.0, sibilant_hz=6000.0, formant_shift=0.95, seed=10)
        self.voice_a2 = _synth_voice_clip(sr=16000.0, dur_s=2.0, f0_hz=128.0, sibilant_hz=5950.0, formant_shift=0.96, seed=11)
        self.voice_b = _synth_voice_clip(sr=16000.0, dur_s=2.0, f0_hz=245.0, sibilant_hz=4200.0, formant_shift=1.22, seed=22)

        _write_test_rdvxm(samples_dir, "20265001", base_s, self.voice_a, 16000.0, 21.2969, -157.8171)
        _write_test_rdvxm(samples_dir, "20265002", base_s + 5.0, self.voice_a2, 16000.0, 21.2975, -157.8165)
        _write_test_rdvxm(samples_dir, "20265003", base_s + 10.0, self.voice_b, 16000.0, 21.2980, -157.8155)
        audio_catalog.scan_catalog(force=True)
        self.tracks = audio_catalog.all_items()

    def tearDown(self):
        self.media_override.disable()
        audio_catalog.search_paths = None
        audio_catalog._last_scan = 0
        shutil.rmtree(self.tmp_media, ignore_errors=True)

    def test_phase_a_onnx_int8_lru_pool_embeddings_and_5d_router(self):
        # 1. Retained YAMNet 1024-d embeddings + 64-bin log-mel spectrogram + FP16 bytes
        emb_res = extract_yamnet_embeddings_and_spectrogram(self.voice_a, 16000.0)
        self.assertEqual(emb_res["embedding_dim"], 1024)
        self.assertEqual(emb_res["embeddings"].shape[1], 1024)
        self.assertEqual(emb_res["log_mel_spectrogram"].shape[1], 64)
        self.assertEqual(len(emb_res["fp16_embedding_bytes"]), 2048)  # 1024 * 2 bytes

        # 2. RedPandas / quantum_inferno compatibility shim (optional in slim Docker images)
        import importlib.util as _ilu
        shim_ok = ensure_redpandas_quantum_inferno_compat()
        self.assertIsInstance(shim_ok, bool)
        if _ilu.find_spec("quantum_inferno") is not None:
            self.assertTrue(shim_ok)

        # 3. 5-Dimension Intelligent Model Router + ONNX Runtime INT8 + LRU Pool hits & eviction
        fw = RedVoxMLFramework(max_memory_mb=1.2)
        # Stage-0 silence early exit
        silent = np.zeros(8000, dtype=np.float32)
        r_sil = fw.router.route_auto({"audio": silent, "sample_rate": 16000.0})
        self.assertEqual(r_sil["routed_task"], "stage0_early_exit")
        self.assertEqual(r_sil["top_label"], "Silence")

        # Infrasound (<= 800 Hz) physical bandwidth routing -> infrasound_cwt_onnx_int8
        t_inf = np.arange(800, dtype=np.float32) / 200.0
        infra_sig = (0.7 * np.sin(2 * np.pi * 3.5 * t_inf)).astype(np.float32)
        r_inf = fw.router.route_auto({"audio": infra_sig, "sample_rate": 200.0})
        self.assertEqual(r_inf["routed_task"], "infrasound_classification")
        self.assertEqual(r_inf["runtime"], "onnxruntime")
        self.assertEqual(r_inf["bandwidth_regime"], "infrasound")

        # Audible audio routing -> ONNX INT8 + warm LRU pool hit on repeat call!
        r_aud1 = fw.router.route_auto({"audio": self.voice_a, "sample_rate": 16000.0})
        self.assertEqual(r_aud1["runtime"], "onnxruntime")
        self.assertIn("all_scores", r_aud1)
        r_aud2 = fw.router.route_auto({"audio": self.voice_a, "sample_rate": 16000.0})
        self.assertEqual(r_aud2["runtime"], "onnxruntime")
        pool_stats = fw.registry.get_pool_telemetry()
        self.assertGreaterEqual(pool_stats["pool_hits"], 1)
        self.assertLessEqual(pool_stats["resident_memory_mb"], 1.2 + 0.5)

        # Streaming O(1)-RAM chunked ONNX inference on long audio
        mdl = fw.registry.acquire_model("yamnet_audio_onnx_int8")
        stream_res = mdl.predict_streaming(np.tile(self.voice_a, 8), 16000.0, chunk_s=4.0, overlap_s=0.5)
        self.assertGreaterEqual(stream_res["streaming_chunks"], 4)
        self.assertTrue(stream_res["top_label"])

        # 4. Native binary RedvoxPacketM protobuf + EventStream.byte_payload FP16 embedding roundtrip!
        raw_pb = fw.protobuf_interface.serialize_prediction_request({
            "station_id": "20265001",
            "audio": self.voice_a[:1600],
            "sample_rate": 16000.0,
            "model_id": "yamnet_audio_onnx_int8",
            "scores": r_aud1["all_scores"],
            "embedding": emb_res["pooled_mean"],
        })
        self.assertGreater(len(raw_pb), 2200)
        decoded = fw.protobuf_interface.deserialize_prediction_response(raw_pb)
        self.assertEqual(decoded["station_id"], "20265001")
        self.assertEqual(len(decoded["ml_streams"]), 1)
        self.assertEqual(decoded["ml_streams"][0]["embedding_dim"], 1024)

    def test_phase_b_late_fusion_activity_graph_adaboost_lightgbm_and_dsp(self):
        fw = RedVoxMLFramework()

        # 1. Gated Modality-Dropout Late-Fusion CNN (ONNX INT8) with full AND missing sensors!
        full_sensors = {
            "audio": self.voice_a,
            "sample_rate": 16000.0,
            "accelerometer": {"x": np.random.normal(0, 0.2, 100), "y": np.random.normal(0, 0.2, 100), "z": np.random.normal(9.81, 0.2, 100)},
            "gyroscope": {"x": np.random.normal(0, 0.05, 100), "y": np.random.normal(0, 0.05, 100), "z": np.random.normal(0, 0.05, 100)},
            "pressure": {"samples": np.linspace(101.2, 101.3, 40)},
            "location": {"speed": np.full(10, 0.1)},
        }
        lf_full = fw.multi_sensor_fusion(full_sensors)
        self.assertEqual(lf_full["runtime"], "onnxruntime")
        self.assertIn("modality_attributions", lf_full["details"])
        self.assertAlmostEqual(sum(lf_full["details"]["modality_attributions"].values()), 1.0, places=2)

        # Missing GPS + missing Pressure + missing Audio -> Modality-Dropout still runs cleanly!
        lf_partial = fw.classify_motion({"accelerometer": full_sensors["accelerometer"], "gyroscope": full_sensors["gyroscope"]})
        self.assertEqual(lf_partial["runtime"], "onnxruntime")
        self.assertEqual(lf_partial["details"]["modality_attributions"]["audio"], 0.0)

        # 2. Multi-Station Activity Graph CNN (ONNX INT8 + GCC-PHAT + MSC + 2-hop GAT)
        # Create 3 phones receiving the same propagating acoustic wave delayed by 2.5 ms and 5.0 ms!
        sr = 16000.0
        sig0 = self.voice_a
        shift1 = int(round(0.0025 * sr))  # 40 samples
        shift2 = int(round(0.0050 * sr))  # 80 samples
        sig1 = np.roll(sig0, shift1)
        sig2 = np.roll(sig0, shift2)
        gcc = estimate_gcc_phat_delay(sig0, sig1, sr)
        self.assertAlmostEqual(abs(gcc["delay_ms"]), 2.5, delta=0.4)

        ag_res = fw.classify_activity_graph({
            "stations": [
                {"station_id": "20265001", "audio": sig0, "sample_rate": sr, "latitude": 21.2969, "longitude": -157.8171, "altitude_m": 10.0},
                {"station_id": "20265002", "audio": sig1, "sample_rate": sr, "latitude": 21.29695, "longitude": -157.81705, "altitude_m": 10.0},
                {"station_id": "20265003", "audio": sig2, "sample_rate": sr, "latitude": 21.2970, "longitude": -157.8170, "altitude_m": 10.0},
            ]
        })
        self.assertEqual(ag_res["runtime"], "onnxruntime")
        self.assertEqual(ag_res["details"]["graph_mode"], "multi_station_spatial_array")
        self.assertEqual(ag_res["details"]["node_count"], 3)
        self.assertEqual(ag_res["details"]["edge_count"], 3)
        self.assertGreater(ag_res["details"]["wavefront_coherence_score"], 0.35)

        # 3. AdaBoost (ONNX via skl2onnx) + LightGBM Tier-2 Environmental Classification + Shadow A/B
        fw.router.bind_shadow_model("adaboost_env_v2_onnx", "gbdt_env_tier2")
        env_res = fw.classify_environmental({
            "pressure": {"samples": np.linspace(98.8, 98.1, 40)},
            "temperature": {"samples": np.full(40, 14.0)},
            "humidity": {"samples": np.full(40, 88.0)},
            "light": {"samples": np.full(40, 250.0)},
        })
        self.assertIn("all_scores", env_res)
        self.assertTrue(len(env_res.get("feature_attributions", [])) > 0)
        self.assertIn("shadow_eval", env_res)

        # 4. Scientific DSP: quantum_inferno CWT, Stockwell, Bispectrum, SCF, ObsPy STA/LTA, MVDR
        cwt = compute_cwt_morse_tfr(sig0[:4096], sr)
        stx = compute_stockwell_tfr(sig0[:2048], sr)
        self.assertEqual(len(cwt["band_energies"]), 8)
        self.assertGreater(stx["spectral_concentration"], 0.0)

        # Bispectrum: quadratically phase-coupled signal must exceed pure white noise!
        t_b = np.arange(4096, dtype=np.float64) / 4000.0
        coupled = np.sin(2 * np.pi * 200 * t_b) + np.sin(2 * np.pi * 350 * t_b) + 0.8 * np.sin(2 * np.pi * 550 * t_b)
        rng = np.random.default_rng(9)
        white = rng.normal(0.0, 1.0, size=4096)
        b_coupled = compute_bispectrum_bicoherence(coupled, 4000.0)
        b_white = compute_bispectrum_bicoherence(white, 4000.0)
        self.assertGreater(b_coupled["max_bicoherence"], b_white["max_bicoherence"])

        scf = compute_cyclostationary_scf(sig0, sr)
        self.assertGreater(scf["syllabic_band_modulation"], 0.05)

        impulsive = rng.normal(0.0, 0.02, size=8000)
        impulsive[4000:4150] += 1.5
        stalta = compute_sta_lta_triggers(impulsive, 1000.0, threshold=2.5)
        self.assertGreaterEqual(stalta["trigger_count"], 1)

        enh, enh_meta = enhance_audio_signal(sig0 + rng.normal(0, 0.12, size=sig0.size).astype(np.float32), sr)
        self.assertEqual(enh.size, sig0.size)
        self.assertIn("snr_gain_db_est", enh_meta)

        bf, bf_meta = mvdr_beamform_array([sig0, sig1, sig2], sr)
        self.assertEqual(bf.size, sig0.size)
        self.assertEqual(bf_meta["method"], "mvdr_adaptive_beamformer")

    def test_phase_c_voice_forensics_unmasking_non_accent_alignment_and_corpus(self):
        # 1. Extract non-accent voice profiles for Speaker A (2 clips) and Speaker B (distinct voice)
        pa1 = extract_non_accent_voice_profile(self.voice_a, 16000.0)
        pa2 = extract_non_accent_voice_profile(self.voice_a2, 16000.0)
        pb = extract_non_accent_voice_profile(self.voice_b, 16000.0)

        self.assertEqual(len(pa1["embedding_192"]), 192)
        self.assertEqual(len(pa1["accent_invariant_vector"]), 20)
        self.assertGreater(pa1["tonality_glottal"]["f0_median_hz"], 90.0)
        self.assertGreater(pa1["sibilance_fricatives"]["sibilant_frame_count"], 0)
        self.assertGreater(pa1["sibilance_fricatives"]["m1_centroid_hz"], 4500.0)
        self.assertGreater(pa1["vocal_tract_formants"]["estimated_vtl_cm"], 10.0)

        # 2. Soft-DTW Alignment + Calibrated LLR: same speaker (A1 vs A2) MUST beat different speaker (A1 vs B)!
        same_cmp = compare_and_align_voice_samples(pa1, pa2)
        diff_cmp = compare_and_align_voice_samples(pa1, pb)
        self.assertGreater(same_cmp["log_likelihood_ratio"], diff_cmp["log_likelihood_ratio"])
        self.assertGreater(same_cmp["same_speaker_probability"], diff_cmp["same_speaker_probability"])
        self.assertIn("dtw_f0_alignment", same_cmp)

        # 3. Voice Unmasking (including multi-mic MVDR unmasking)
        unmask = analyze_voice_unmasking(self.voice_a, 16000.0, multi_channel_array=[self.voice_a, np.roll(self.voice_a, 24)])
        self.assertIn("spoof_synthetic_probability", unmask)
        self.assertIn("pitch_formant_disguise_probability", unmask)
        self.assertIsNotNone(unmask["multimic_unmasking"])

        # 4. REST Voice Profile Enrollment + Probe Matching
        enroll_resp = self.client.post(
            "/api/ml-studio/voice/profile/",
            data=json.dumps({"file_id": self.tracks[0].file_id, "enroll_name": "Operator_Alpha"}),
            content_type="application/json",
        )
        self.assertEqual(enroll_resp.status_code, 200, enroll_resp.content)
        self.assertEqual(VoiceProfile.objects.count(), 1)

        match_resp = self.client.post(
            "/api/ml-studio/voice/compare/",
            data=json.dumps({"file_id_a": self.tracks[1].file_id}),
            content_type="application/json",
        )
        self.assertEqual(match_resp.status_code, 200)
        self.assertEqual(match_resp.json()["matches"][0]["profile_name"], "Operator_Alpha")

        # 5. Corpus Ingestion, Hotwords, Forced Sibilant/Word Alignment & CLAP Audio-Text Search
        c_resp = self.client.post(
            "/api/ml-studio/corpus/",
            data=json.dumps({
                "title": "Acoustic Field Procedure SOP-42",
                "domain": "forensic",
                "content": "Operators verify sibilance bursts, turbine RPM harmonics, and seismic blast triggers at Station 20265001.",
            }),
            content_type="application/json",
        )
        self.assertEqual(c_resp.status_code, 201)
        self.assertEqual(CorpusDocument.objects.count(), 1)
        self.assertTrue(len(c_resp.json()["document"]["hotwords"]) >= 3)

        al_resp = self.client.post(
            "/api/ml-studio/corpus/align/",
            data=json.dumps({"file_id": self.tracks[0].file_id, "text": "Seven acoustic sensors scanning speech sibilance sharply."}),
            content_type="application/json",
        )
        self.assertEqual(al_resp.status_code, 200)
        al_j = al_resp.json()["alignment"]
        self.assertEqual(al_j["word_count"], 7)
        self.assertGreaterEqual(al_j["sibilant_word_count"], 5)

        srch_resp = self.client.post(
            "/api/ml-studio/corpus/search/",
            data=json.dumps({"query": "spoken human voice and sibilance", "search_audio": True}),
            content_type="application/json",
        )
        self.assertEqual(srch_resp.status_code, 200)
        self.assertGreaterEqual(len(srch_resp.json()["text_matches"]), 1)
        self.assertGreaterEqual(len(srch_resp.json()["clap_audio_matches"]["matches"]), 1)

    def test_phase_d_open_ended_finetuning_onnx_export_plugins_active_learning_and_drift(self):
        # 1. Open-Ended Fine-Tuning with arbitrary user-defined classes + granular feature blocks + plugin features -> INT8 ONNX!
        cat = get_finetuning_catalog()
        self.assertIn("custom_blank", cat["presets"])
        self.assertIn("voice_forensic", cat["presets"])
        self.assertIn("geophysics_infrasound", cat["presets"])

        ft_resp = self.client.post(
            "/api/ml-studio/finetune/train/",
            data=json.dumps({
                "model_name": "Custom Quadrotor vs Bearing Fault",
                "preset_template": "custom_blank",
                "model_family": "yamnet_mlp_onnx",
                "custom_classes": ["Drone_Quad", "Bearing_Fault", "Normal_Ambient"],
                "feature_blocks": ["yamnet_1024_pooled", "dsp_spectral_stats", "quantum_inferno_cwt", "cyclostationary_scf"],
                "custom_plugin_ids": ["bioacoustic_aci"],
                "validation_strategy": "station_grouped",
                "quantize_int8": True,
                "generate_demo_training_set": True,
            }),
            content_type="application/json",
        )
        self.assertEqual(ft_resp.status_code, 200, ft_resp.content)
        ft_j = ft_resp.json()
        self.assertTrue(ft_j["registered_in_router"])
        self.assertEqual(ft_j["framework"], "onnx")
        self.assertTrue(Path(ft_j["artifact_path"]).exists())
        self.assertEqual(set(ft_j["class_labels"]), {"Drone_Quad", "Bearing_Fault", "Normal_Ambient"})
        self.assertGreaterEqual(ft_j["metrics"]["macro_f1"], 0.65)
        self.assertIn("ece_calibration_error", ft_j["metrics"])
        self.assertIn("macro_f1_95ci", ft_j["metrics"])
        self.assertEqual(MLModelArtifact.objects.filter(model_id=ft_j["model_id"]).count(), 1)

        # Immediately execute live ONNX Runtime inference on the newly promoted custom model!
        live_pred = get_ml_framework().router.route_request(
            "audio_classification",
            {"audio": self.voice_a, "sample_rate": 16000.0},
            model_id=ft_j["model_id"],
        )
        self.assertEqual(live_pred["runtime"], "onnxruntime")
        self.assertIn(live_pred["top_label"], ft_j["class_labels"])

        # Also verify AdaBoost ONNX & IsolationForest zero-label anomaly families!
        ada_resp = self.client.post(
            "/api/ml-studio/finetune/train/",
            data=json.dumps({
                "model_name": "Custom AdaBoost Infrasound",
                "model_family": "adaboost_onnx",
                "custom_classes": ["Blast", "Wind"],
                "feature_blocks": ["dsp_spectral_stats", "quantum_inferno_cwt"],
                "calibration_method": "sigmoid_platt",
                "generate_demo_training_set": True,
            }),
            content_type="application/json",
        )
        self.assertEqual(ada_resp.status_code, 200, ada_resp.content)
        self.assertEqual(ada_resp.json()["framework"], "onnx")

        # 2. Custom Audio Plugin DAG Pipeline
        pl_resp = self.client.post(
            "/api/ml-studio/plugins/",
            data=json.dumps({
                "file_id": self.tracks[0].file_id,
                "steps": [
                    {"plugin_id": "wiener_mmse_denoiser", "params": {"highpass_hz": 70.0}},
                    {"plugin_id": "bandpass_isolator", "params": {"low_hz": 100.0, "high_hz": 6500.0}},
                    {"plugin_id": "pedalboard_studio_chain", "params": {"highpass_hz": 80.0}},
                    {"plugin_id": "quantum_inferno_wavelets", "params": {}},
                    {"plugin_id": "bioacoustic_aci", "params": {}},
                    {"plugin_id": "forensic_sibilance_glottal", "params": {}},
                ],
            }),
            content_type="application/json",
        )
        self.assertEqual(pl_resp.status_code, 200, pl_resp.content)
        pl_j = pl_resp.json()
        self.assertEqual(len(pl_j["pipeline_trace"]), 6)
        self.assertIn("bioacoustic_aci", pl_j["extracted_features"])
        self.assertIn("forensic_sibilance_glottal", pl_j["extracted_features"])
        self.assertEqual(len(pl_j["provenance_sha256"]), 16)

        # 3. Active Learning Verification + RBF-MMD / PSI Drift Monitor
        al = ActiveLearningTask.objects.create(
            file_id=self.tracks[0].file_id,
            station_id="20265001",
            model_id="yamnet_audio_onnx_int8",
            predicted_label="Speech",
            confidence=0.48,
            entropy=0.78,
        )
        al_ver = self.client.post(
            "/api/ml-studio/active_learning/",
            data=json.dumps({"task_id": al.id, "action": "verify", "verified_label": "Speech"}),
            content_type="application/json",
        )
        self.assertEqual(al_ver.status_code, 200)
        self.assertEqual(al_ver.json()["task"]["status"], "verified")

        mon = MLEmbeddingDriftMonitor(psi_alert_threshold=0.25, mmd_alert_threshold=0.15)
        rng = np.random.default_rng(123)
        ref_e = rng.normal(0.0, 0.2, size=(60, 32))
        same_e = rng.normal(0.0, 0.2, size=(60, 32))
        shifted_e = rng.normal(2.5, 0.2, size=(60, 32))
        d_ok = mon.evaluate_drift("yamnet_audio_onnx_int8", ref_e, same_e, persist=True)
        d_bad = mon.evaluate_drift("yamnet_audio_onnx_int8", ref_e, shifted_e, persist=True)
        self.assertFalse(d_ok["alert_triggered"], f"d_ok={d_ok}")
        self.assertTrue(d_bad["alert_triggered"], f"d_bad={d_bad}")
        self.assertGreater(d_bad["mmd_score"], d_ok["mmd_score"])
        self.assertEqual(MLDriftSnapshot.objects.count(), 2)

    def test_quantum_qiskit_fidelity_kernel_svm_and_qaoa_array_placement(self):
        q_stat = get_quantum_backend_status()
        self.assertIn("opportunities", q_stat)
        self.assertGreaterEqual(len(q_stat["opportunities"]), 4)

        # 1. Qiskit ZZFeatureMap Fidelity Quantum Kernel SVM vs. Classical RBF-SVM
        qk_resp = self.client.post(
            "/api/ml-studio/quantum/kernel_benchmark/",
            data=json.dumps({"n_qubits": 4, "reps": 2}),
            content_type="application/json",
        )
        self.assertEqual(qk_resp.status_code, 200, qk_resp.content)
        qk = qk_resp.json()
        self.assertEqual(qk["n_qubits"], 4)
        self.assertEqual(qk["hilbert_space_dim"], 16)
        self.assertIn("quantum_accuracy", qk)
        self.assertIn("classical_rbf_accuracy", qk)
        if q_stat["qiskit_installed"]:
            self.assertEqual(qk["engine"], "qiskit_statevector")

        # 2. Qiskit QAOA / QUBO Multi-Station Sensor Array Placement Optimizer
        qa_resp = self.client.post(
            "/api/ml-studio/quantum/array_optimize/",
            data=json.dumps({"budget_k": 3, "p_layers": 1}),
            content_type="application/json",
        )
        self.assertEqual(qa_resp.status_code, 200, qa_resp.content)
        qa = qa_resp.json()
        self.assertEqual(qa["budget_k"], 3)
        self.assertEqual(len(qa["selected_sites"]), 3)
        self.assertGreater(qa["mean_array_aperture_m"], 1000.0)
        self.assertGreater(qa["approximation_ratio"], 0.6)
        if q_stat["qiskit_installed"]:
            self.assertEqual(qa["engine"], "qiskit_qaoa_circuit")

    def test_ml_studio_ui_and_core_endpoints(self):
        for url in (
            "/ml-studio/",
            "/api/ml-studio/status/",
            "/api/ml-studio/finetune/catalog/",
            "/api/ml-studio/plugins/",
            "/api/ml-studio/active_learning/",
            "/api/ml-studio/drift/",
            "/api/ml-studio/quantum/status/",
        ):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200, f"GET {url} failed: {resp.status_code}")

        r_route = self.client.post(
            "/api/ml-studio/route/",
            data=json.dumps({"file_id": self.tracks[0].file_id, "task": "auto", "include_protobuf_summary": True}),
            content_type="application/json",
        )
        self.assertEqual(r_route.status_code, 200, r_route.content)
        self.assertEqual(r_route.json()["protobuf_summary"]["decoded_ml_streams"], 1)

        r_dsp = self.client.post(
            "/api/ml-studio/dsp_analyze/",
            data=json.dumps({"file_id": self.tracks[0].file_id, "run_enhancement": True}),
            content_type="application/json",
        )
        self.assertEqual(r_dsp.status_code, 200, r_dsp.content)
        self.assertEqual(r_dsp.json()["yamnet_embedding_info"]["embedding_dim"], 1024)
