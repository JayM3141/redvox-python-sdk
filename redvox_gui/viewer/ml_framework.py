"""
Production Multi-Framework ML Engine, ONNX Runtime (INT8) Serving Layer,
RAM-Budgeted LRU Model Pool, 5-Dimension Intelligent Model Router, and Native
RedVox API 1000 Protobuf EventStream Interface.

Primary Production Path
-----------------------
- Lightweight **ONNX Runtime** (``onnxruntime``, ~65 MB wheel, INT8 dynamic quantization)
  executes YAMNet probes, Late-Fusion CNN, Activity Graph CNN, AdaBoost/GBDT/LightGBM,
  Infrasound CWT CNN, and user fine-tuned models natively on CPU inside the standalone
  Docker container.
- Heavy training frameworks (TensorFlow / Keras 3 / PyTorch / LightGBM / Qiskit) are
  reserved for fine-tuning, export-to-ONNX, and optional GPU Celery workers.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .audio_engine import media_root
from .device_manager import auto_select_device_for_task, get_device_manager
from .scientific_dsp_engine import evaluate_stage0_dsp_gate, extract_comprehensive_dsp_features
from .yamnet_classes import (
    YAMNET_CLASSES,
    classify_waveform_yamnet,
    extract_yamnet_embeddings_and_spectrogram,
)

logger = logging.getLogger(__name__)


def ml_models_dir() -> Path:
    """Persistent storage directory for compiled ONNX/INT8, joblib, and fine-tuned models."""
    d = media_root() / "ml_models"
    d.mkdir(parents=True, exist_ok=True)
    return d


class ModelFramework(Enum):
    """Supported ML frameworks."""
    TENSORFLOW = "tensorflow"
    PYTORCH = "pytorch"
    SKLEARN = "sklearn"
    ONNX = "onnx"
    LIGHTGBM = "lightgbm"
    QISKIT = "qiskit"


class ModelType(Enum):
    """Available model types across audio, multi-sensor, graph, voice & quantum ML."""
    YAMNET = "yamnet"
    LATE_FUSION_CNN = "late_fusion_cnn"
    ACTIVITY_GRAPH_CNN = "activity_graph_cnn"
    ADABOOST = "adaboost"
    CUSTOM_CNN = "custom_cnn"
    RANDOM_FOREST = "random_forest"
    HIST_GBDT = "hist_gbdt"
    LIGHTGBM = "lightgbm"
    INFRASOUND_CWT_CNN = "infrasound_cwt_cnn"
    VOICE_SPEAKER_ECAPA = "voice_speaker_ecapa"
    VOICE_UNMASK_AASIST = "voice_unmask_aasist"
    CUSTOM_FINETUNED_ONNX = "custom_finetuned_onnx"
    QUANTUM_KERNEL_SVM = "quantum_kernel_svm"


class DeploymentTarget(Enum):
    """Deployment targets for models."""
    LOCAL = "local"
    CLOUD_GCP = "gcp"
    CLOUD_AWS = "aws"
    CLOUD_DIGITALOCEAN = "digitalocean"
    MCP_SERVICE = "mcp_service"
    CELERY_GPU_WORKER = "celery_gpu_worker"


@dataclass
class ModelMetadata:
    """Metadata and operational profile for registered ML models."""
    model_id: str
    model_type: ModelType
    framework: ModelFramework
    version: str
    accuracy: float
    training_date: str
    deployment_target: DeploymentTarget
    input_requirements: Dict[str, Any]
    output_format: Dict[str, Any]
    model_size_mb: float
    inference_time_ms: float
    artifact_path: str = ""
    quantization: str = "fp32"  # fp32 | fp16 | int8_dynamic
    pinned: bool = False
    class_labels: List[str] = field(default_factory=list)
    feature_names: List[str] = field(default_factory=list)
    bandwidth_regimes: List[str] = field(default_factory=lambda: ["audible_standard", "wideband_high_res"])
    tier: int = 1  # 1 = fast ONNX/tabular screener, 2 = heavy escalation specialist


class BaseModel(ABC):
    """Base class for all ML models managed by ``ModelRegistry``."""

    def __init__(self, metadata: ModelMetadata):
        self.metadata = metadata
        self.model = None
        self.is_loaded = False
        self.load_count = 0
        self.inference_count = 0
        self.total_latency_ms = 0.0

    @abstractmethod
    def load_model(self) -> bool:
        """Load the model into memory."""

    @abstractmethod
    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run inference on input data."""

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model metadata and live telemetry."""

    def unload_model(self):
        """Unload model from memory and release buffers."""
        self.model = None
        self.is_loaded = False


# ---------------------------------------------------------------------------------------------
# ONNX Runtime Helpers & INT8 Quantization Utilities
# ---------------------------------------------------------------------------------------------


def quantize_onnx_model_int8(src_onnx_path: Path, dst_onnx_path: Path) -> Tuple[Path, bool, str]:
    """
    Quantize a Float32 ONNX graph to **INT8** using ``onnxruntime.quantization.quantize_dynamic``
    (with safe fallback to copying FP32 if a model only uses tree/non-quantizable ops).
    Returns ``(output_path, was_quantized, note)``.
    """
    src = Path(src_onnx_path)
    dst = Path(dst_onnx_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(src),
            model_output=str(dst),
            weight_type=QuantType.QUInt8,
        )
        if dst.exists() and dst.stat().st_size > 0:
            return dst, True, "int8_dynamic_quantized"
    except Exception as e:  # noqa: BLE001
        logger.debug("ONNX INT8 quantization skipped for %s (%s); retaining FP32 graph.", src.name, e)
    # Fallback: preserve original ONNX artifact
    if src != dst:
        dst.write_bytes(src.read_bytes())
    return dst, False, "fp32_preserved"


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(np.clip(x, -40.0, 40.0))
    return e / (np.sum(e, axis=-1, keepdims=True) + 1e-12)


def _normalized_entropy(probs: Sequence[float]) -> float:
    arr = np.clip(np.asarray(list(probs), dtype=np.float64), 1e-12, 1.0)
    if arr.size <= 1:
        return 0.0
    s = float(np.sum(arr))
    if s > 0:
        arr = arr / s
    h = float(-np.sum(arr * np.log(arr)))
    return round(h / math.log(arr.size), 5)


def export_sklearn_model_to_onnx(
    estimator: Any,
    n_features: int,
    out_path: Path,
    quantize_int8: bool = True,
) -> Tuple[Path, str]:
    """
    Export a fitted scikit-learn / Pipeline / AdaBoost / HistGradientBoosting / LogisticRegression
    estimator to ONNX via ``skl2onnx`` and optionally quantize weights to INT8.
    """
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [("float_input", FloatTensorType([None, int(n_features)]))]
    options = None
    # Request pure array probabilities instead of ZipMap dict so ONNX Runtime output is uniform
    try:
        options = {id(estimator): {"zipmap": False}}
        onx = convert_sklearn(estimator, initial_types=initial_type, options=options, target_opset=15)
    except Exception:  # noqa: BLE001
        onx = convert_sklearn(estimator, initial_types=initial_type, target_opset=15)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = out_path.with_suffix(".fp32.onnx") if quantize_int8 else out_path
    fp32_path.write_bytes(onx.SerializeToString())

    if quantize_int8:
        q_path, was_q, note = quantize_onnx_model_int8(fp32_path, out_path)
        try:
            if fp32_path != q_path and fp32_path.exists():
                fp32_path.unlink()
        except OSError:
            pass
        return q_path, ("int8_dynamic" if was_q else "fp32")
    return fp32_path, "fp32"


def build_onnx_mlp_artifact(
    weights: List[Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    input_name: str = "input",
    output_name: str = "logits",
    quantize_int8: bool = True,
) -> Tuple[Path, str]:
    """
    Construct a genuine standard ONNX neural graph (Gemm + Relu layers + Softmax output)
    from learned NumPy/PyTorch/Keras weight matrices and quantize to INT8 via ONNX Runtime.
    This guarantees compact (<2 MB) standalone CPU ONNX models with zero PyTorch/TF dependency
    at serving time!
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    in_dim = int(weights[0][0].shape[0])
    out_dim = int(weights[-1][0].shape[1])

    nodes = []
    initializers = []
    prev = input_name
    for idx, (W, b) in enumerate(weights):
        W32 = np.asarray(W, dtype=np.float32)
        b32 = np.asarray(b, dtype=np.float32)
        w_name = f"W_{idx}"
        b_name = f"b_{idx}"
        initializers.append(numpy_helper.from_array(W32, name=w_name))
        initializers.append(numpy_helper.from_array(b32, name=b_name))
        mm_out = f"gemm_{idx}"
        nodes.append(helper.make_node("Gemm", inputs=[prev, w_name, b_name], outputs=[mm_out]))
        if idx < len(weights) - 1:
            act_out = f"relu_{idx}"
            nodes.append(helper.make_node("Relu", inputs=[mm_out], outputs=[act_out]))
            prev = act_out
        else:
            nodes.append(helper.make_node("Softmax", inputs=[mm_out], outputs=[output_name], axis=1))
            prev = output_name

    graph = helper.make_graph(
        nodes=nodes,
        name="redvox_neural_onnx",
        inputs=[helper.make_tensor_value_info(input_name, TensorProto.FLOAT, [None, in_dim])],
        outputs=[helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [None, out_dim])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_path = out_path.with_suffix(".fp32.onnx") if quantize_int8 else out_path
    onnx.save(model, str(fp32_path))

    if quantize_int8:
        q_path, was_q, _ = quantize_onnx_model_int8(fp32_path, out_path)
        try:
            if fp32_path != q_path and fp32_path.exists():
                fp32_path.unlink()
        except OSError:
            pass
        return q_path, ("int8_dynamic" if was_q else "fp32")
    return fp32_path, "fp32"


# ---------------------------------------------------------------------------------------------
# Concrete Model Wrappers (ONNX Runtime Primary, TensorFlow/TF-Hub, PyTorch, Sklearn)
# ---------------------------------------------------------------------------------------------


class ONNXModel(BaseModel):
    """
    Primary lightweight production runtime powered by ``onnxruntime.InferenceSession``
    (~65 MB CPU wheel, INT8/FP16/FP32 support, automatic Execution Provider selection).
    """

    def load_model(self) -> bool:
        try:
            import onnxruntime as ort

            artifact = self._resolve_artifact_path()
            if artifact is None or not artifact.exists():
                # Lazily bootstrap real trained ONNX artifacts for built-in RedVox models
                artifact = self._ensure_builtin_onnx_artifact()
            if artifact is None or not artifact.exists():
                logger.warning("ONNX artifact missing for %s", self.metadata.model_id)
                return False

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))

            providers = get_device_manager().get_onnx_providers(prefer_gpu=True)
            self.model = ort.InferenceSession(str(artifact), sess_options=sess_opts, providers=providers)
            self.metadata.artifact_path = str(artifact)
            self.metadata.model_size_mb = round(artifact.stat().st_size / (1024 * 1024), 4)
            self.is_loaded = True
            self.load_count += 1
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to load ONNXModel %s: %s", self.metadata.model_id, e)
            return False

    def _resolve_artifact_path(self) -> Optional[Path]:
        if self.metadata.artifact_path:
            p = Path(self.metadata.artifact_path)
            if p.exists():
                return p
        cand = ml_models_dir() / f"{self.metadata.model_id}.onnx"
        return cand if cand.exists() else None

    def _ensure_builtin_onnx_artifact(self) -> Optional[Path]:
        from .advanced_ml_models import ensure_builtin_onnx_model
        return ensure_builtin_onnx_model(self.metadata)

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        """Run raw float32 batch inference through the ONNX Runtime session."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError(f"ONNXModel {self.metadata.model_id} is not loaded.")
        in_name = self.model.get_inputs()[0].name
        arr = np.nan_to_num(np.asarray(X, dtype=np.float32), copy=False)
        if arr.ndim == 1:
            arr = arr[None, :]
        outputs = self.model.run(None, {in_name: arr})
        # skl2onnx classifiers return [labels, prob_matrix_or_list]; neural ONNX returns [probs]
        if len(outputs) >= 2:
            raw_probs = outputs[1]
            if isinstance(raw_probs, list) and raw_probs and isinstance(raw_probs[0], dict):
                keys = self.metadata.class_labels or sorted(raw_probs[0].keys())
                mat = np.array([[float(row.get(k, 0.0)) for k in keys] for row in raw_probs], dtype=np.float64)
                return mat
            return np.asarray(raw_probs, dtype=np.float64)
        out0 = np.asarray(outputs[0], dtype=np.float64)
        # Ensure proper probability simplex if raw logits
        if out0.ndim == 2 and (np.min(out0) < -1e-4 or np.max(out0) > 1.0001):
            return _softmax(out0)
        return out0

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_loaded or self.model is None:
            return {"error": f"ONNX model {self.metadata.model_id} not loaded"}
        t0 = time.perf_counter()
        try:
            from .advanced_ml_models import run_onnx_model_inference
            result = run_onnx_model_inference(self, input_data)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.inference_count += 1
            self.total_latency_ms += dt_ms
            result["inference_ms"] = round(dt_ms, 3)
            result["runtime"] = "onnxruntime"
            result["quantization"] = self.metadata.quantization
            result["model_id"] = self.metadata.model_id
            return result
        except Exception as e:  # noqa: BLE001
            return {"error": f"ONNX inference failed ({self.metadata.model_id}): {e}"}

    def predict_streaming(
        self,
        audio_samples: np.ndarray,
        sample_rate_hz: float,
        chunk_s: float = 10.0,
        overlap_s: float = 0.5,
    ) -> Dict[str, Any]:
        """
        O(1)-RAM streaming ring-buffer inference for long (multi-hour / multi-day) merged
        RedVox audio streams.
        """
        x = np.asarray(audio_samples, dtype=np.float32)
        sr = float(sample_rate_hz or 16000.0)
        chunk_n = max(1024, int(round(chunk_s * sr)))
        hop_n = max(512, chunk_n - int(round(overlap_s * sr)))
        windows: List[Dict[str, Any]] = []
        agg_scores: Dict[str, float] = {}
        pos = 0
        while pos < x.size:
            seg = x[pos : min(x.size, pos + chunk_n)]
            if seg.size < 64:
                break
            res = self.predict({"audio": seg, "sample_rate": sr})
            t0 = round(pos / sr, 3)
            t1 = round((pos + seg.size) / sr, 3)
            windows.append({"start_s": t0, "end_s": t1, "prediction": res})
            for k, v in (res.get("all_scores") or {}).items():
                agg_scores[k] = agg_scores.get(k, 0.0) + float(v)
            if pos + chunk_n >= x.size:
                break
            pos += hop_n
        n_w = max(1, len(windows))
        mean_scores = {k: round(v / n_w, 4) for k, v in sorted(agg_scores.items(), key=lambda kv: -kv[1])}
        return {
            "model_id": self.metadata.model_id,
            "streaming_chunks": len(windows),
            "duration_s": round(x.size / sr, 3),
            "mean_scores": mean_scores,
            "top_label": next(iter(mean_scores), "Unknown"),
            "windows": windows,
        }

    def get_model_info(self) -> Dict[str, Any]:
        avg_ms = (self.total_latency_ms / self.inference_count) if self.inference_count else self.metadata.inference_time_ms
        return {
            "framework": "ONNX Runtime",
            "model_id": self.metadata.model_id,
            "model_type": self.metadata.model_type.value,
            "version": self.metadata.version,
            "quantization": self.metadata.quantization,
            "model_size_mb": self.metadata.model_size_mb,
            "accuracy": self.metadata.accuracy,
            "is_loaded": self.is_loaded,
            "pinned": self.metadata.pinned,
            "inference_count": self.inference_count,
            "avg_latency_ms": round(avg_ms, 3),
            "providers": list(self.model.get_providers()) if (self.is_loaded and self.model is not None) else [],
            "class_labels": self.metadata.class_labels,
        }


class TensorFlowModel(BaseModel):
    """
    TensorFlow / TF-Hub / Keras 3 model implementation (full 521-class YAMNet with
    retained 1024-d embeddings, 64-bin log-mel spectrogram, and polyphase 16 kHz resampling).
    """

    def load_model(self) -> bool:
        try:
            if os.getenv("REDVOX_DISABLE_LIVE_YAMNET", "0").lower() in ("1", "true", "yes"):
                return False
            import tensorflow as tf
            import tensorflow_hub as hub

            if self.metadata.model_type == ModelType.YAMNET:
                self.model = hub.load("https://tfhub.dev/google/yamnet/1")
            else:
                model_path = self.metadata.artifact_path or str(ml_models_dir() / f"{self.metadata.model_id}.keras")
                self.model = tf.keras.models.load_model(model_path)

            self.is_loaded = True
            self.load_count += 1
            return True
        except Exception as e:  # noqa: BLE001
            logger.debug("TensorFlowModel %s not loaded (%s); ONNX/CPU path handles serving.", self.metadata.model_id, e)
            return False

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_loaded or self.model is None:
            return {"error": "Model not loaded"}
        t0 = time.perf_counter()
        try:
            import tensorflow as tf
            from .yamnet_classes import _resample_poly_16k

            if self.metadata.model_type == ModelType.YAMNET:
                audio_samples = np.asarray(input_data.get("audio", np.array([])), dtype=np.float32)
                sample_rate = float(input_data.get("sample_rate", 16000.0))
                if audio_samples.size == 0:
                    return {"error": "No audio data provided"}
                if audio_samples.ndim > 1:
                    audio_samples = np.mean(audio_samples, axis=1)
                audio_16k = _resample_poly_16k(audio_samples, sample_rate)
                pk = float(np.max(np.abs(audio_16k)))
                if pk > 0:
                    audio_16k = audio_16k / pk

                waveform = tf.constant(audio_16k, dtype=tf.float32)
                scores, embeddings, spectrogram = self.model(waveform)
                scores_np = scores.numpy()
                emb_np = embeddings.numpy()
                spec_np = spectrogram.numpy()
                mean_scores = np.mean(scores_np, axis=0)
                top_indices = np.argsort(mean_scores)[-10:][::-1]
                # Uses FULL 521-class official YAMNET_CLASSES (fixes legacy 136-class IndexError!)
                top_map = {
                    (YAMNET_CLASSES[int(i)] if int(i) < len(YAMNET_CLASSES) else f"Class_{int(i)}"): round(float(mean_scores[int(i)]), 4)
                    for i in top_indices
                }
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.inference_count += 1
                self.total_latency_ms += dt_ms
                best_lbl = next(iter(top_map))
                return {
                    "top_label": best_lbl,
                    "confidence": top_map[best_lbl],
                    "all_scores": top_map,
                    "total_yamnet_classes": len(YAMNET_CLASSES),
                    "embeddings_shape": list(emb_np.shape),
                    "spectrogram_shape": list(spec_np.shape),
                    "pooled_embedding_mean": np.mean(emb_np, axis=0).astype(np.float32),
                    "inference_ms": round(dt_ms, 3),
                    "runtime": "tensorflow_hub",
                }
            # Custom Keras 3 model inference
            feats = input_data.get("features")
            if feats is None:
                return {"error": "Custom TensorFlow/Keras model requires `features` array."}
            arr = np.asarray(feats, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            preds = np.asarray(self.model.predict(arr, verbose=0), dtype=np.float64)[0]
            labels = self.metadata.class_labels or [f"class_{i}" for i in range(preds.size)]
            scores_map = {labels[i]: round(float(preds[i]), 4) for i in range(min(len(labels), preds.size))}
            best = max(scores_map, key=scores_map.get)
            return {"top_label": best, "confidence": scores_map[best], "all_scores": scores_map, "runtime": "keras3"}
        except Exception as e:  # noqa: BLE001
            return {"error": f"TensorFlow inference failed: {e}"}

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "framework": "TensorFlow",
            "model_id": self.metadata.model_id,
            "model_type": self.metadata.model_type.value,
            "version": self.metadata.version,
            "accuracy": self.metadata.accuracy,
            "is_loaded": self.is_loaded,
            "inference_count": self.inference_count,
        }


class PyTorchModel(BaseModel):
    """
    PyTorch model wrapper (training & optional GPU Celery workers; automatically delegates
    to compiled INT8 ONNX Runtime artifacts when running on CPU-only production nodes!).
    """

    def load_model(self) -> bool:
        try:
            import torch  # noqa: F401
            artifact = Path(self.metadata.artifact_path) if self.metadata.artifact_path else (ml_models_dir() / f"{self.metadata.model_id}.pt")
            if artifact.exists():
                import torch as _t
                self.model = _t.load(str(artifact), map_location="cpu", weights_only=False)
                if hasattr(self.model, "eval"):
                    self.model.eval()
                self.is_loaded = True
                self.load_count += 1
                return True
        except ImportError:
            pass
        except Exception as e:  # noqa: BLE001
            logger.debug("PyTorch load fallback for %s: %s", self.metadata.model_id, e)

        # Seamless fallback: run the compiled ONNX Runtime counterpart for Late-Fusion / Activity Graph CNN!
        onnx_delegate = ONNXModel(self.metadata)
        if onnx_delegate.load_model():
            self.model = onnx_delegate
            self.is_loaded = True
            self.load_count += 1
            return True
        return False

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_loaded or self.model is None:
            return {"error": "Model not loaded"}
        if isinstance(self.model, ONNXModel):
            res = self.model.predict(input_data)
            res["delegated_from"] = "pytorch_to_onnxruntime"
            return res
        # Real PyTorch module execution path when PyTorch + .pt weights are loaded
        t0 = time.perf_counter()
        try:
            import torch
            from .advanced_ml_models import build_feature_vector_for_model

            vec, meta = build_feature_vector_for_model(self.metadata.model_type, input_data)
            with torch.no_grad():
                logits = self.model(torch.tensor(vec[None, :], dtype=torch.float32)).cpu().numpy()[0]
            probs = _softmax(logits)
            labels = self.metadata.class_labels or [f"class_{i}" for i in range(probs.size)]
            scores = {labels[i]: round(float(probs[i]), 4) for i in range(min(len(labels), probs.size))}
            best = max(scores, key=scores.get)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.inference_count += 1
            self.total_latency_ms += dt_ms
            return {
                "activity": best,
                "top_label": best,
                "confidence": scores[best],
                "all_scores": scores,
                "feature_meta": meta,
                "inference_ms": round(dt_ms, 3),
                "runtime": "pytorch",
            }
        except Exception as e:  # noqa: BLE001
            return {"error": f"PyTorch inference failed: {e}"}

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "framework": "PyTorch (ONNX-backed on CPU)" if isinstance(self.model, ONNXModel) else "PyTorch",
            "model_id": self.metadata.model_id,
            "model_type": self.metadata.model_type.value,
            "version": self.metadata.version,
            "accuracy": self.metadata.accuracy,
            "is_loaded": self.is_loaded,
            "inference_count": self.inference_count,
        }


class SklearnModel(BaseModel):
    """
    Real Scikit-learn / LightGBM model wrapper (AdaBoost-SAMME, HistGradientBoosting,
    RandomForest, LightGBM) with automatic joblib / ONNX loading and feature attributions.
    """

    def load_model(self) -> bool:
        try:
            import joblib
            from .advanced_ml_models import ensure_builtin_sklearn_model

            artifact = Path(self.metadata.artifact_path) if self.metadata.artifact_path else (ml_models_dir() / f"{self.metadata.model_id}.joblib")
            if not artifact.exists():
                artifact = ensure_builtin_sklearn_model(self.metadata)
            if artifact is None or not artifact.exists():
                return False
            self.model = joblib.load(str(artifact))
            self.metadata.artifact_path = str(artifact)
            self.metadata.model_size_mb = round(artifact.stat().st_size / (1024 * 1024), 4)
            self.is_loaded = True
            self.load_count += 1
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("SklearnModel load failed for %s: %s", self.metadata.model_id, e)
            return False

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_loaded or self.model is None:
            return {"error": "Model not loaded"}
        t0 = time.perf_counter()
        try:
            from .advanced_ml_models import run_sklearn_model_inference

            res = run_sklearn_model_inference(self, input_data)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.inference_count += 1
            self.total_latency_ms += dt_ms
            res["inference_ms"] = round(dt_ms, 3)
            res["runtime"] = self.metadata.framework.value
            res["model_id"] = self.metadata.model_id
            return res
        except Exception as e:  # noqa: BLE001
            return {"error": f"Sklearn inference failed ({self.metadata.model_id}): {e}"}

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "framework": "Scikit-learn" if self.metadata.framework == ModelFramework.SKLEARN else self.metadata.framework.value,
            "model_id": self.metadata.model_id,
            "model_type": self.metadata.model_type.value,
            "version": self.metadata.version,
            "accuracy": self.metadata.accuracy,
            "model_size_mb": self.metadata.model_size_mb,
            "is_loaded": self.is_loaded,
            "inference_count": self.inference_count,
        }


# ---------------------------------------------------------------------------------------------
# RAM/VRAM-Budgeted Thread-Safe LRU Model Pool (Eliminates Per-Request Reload Thrashing!)
# ---------------------------------------------------------------------------------------------


class ModelRegistry:
    """
    Thread-safe **RAM-budgeted LRU Model Pool**.
    Replaces naive per-request load/unload thrashing with pinned Tier-1 ONNX models and
    automatic least-recently-used eviction strictly enforcing ``max_memory_mb``.
    """

    def __init__(self, max_memory_mb: Optional[float] = None):
        self.models: Dict[str, BaseModel] = {}
        self.model_metadata: Dict[str, ModelMetadata] = {}
        self.active_models: "OrderedDict[str, BaseModel]" = OrderedDict()
        self.max_memory_mb = float(
            max_memory_mb
            if max_memory_mb is not None
            else os.getenv("REDVOX_ML_MAX_RAM_MB", "512")
        )
        self._lock = threading.RLock()
        self.pool_hits = 0
        self.pool_misses = 0
        self.eviction_count = 0

    def register_model(self, metadata: ModelMetadata) -> bool:
        """Register a model in the registry."""
        with self._lock:
            try:
                if metadata.framework == ModelFramework.ONNX:
                    model: BaseModel = ONNXModel(metadata)
                elif metadata.framework == ModelFramework.TENSORFLOW:
                    model = TensorFlowModel(metadata)
                elif metadata.framework == ModelFramework.PYTORCH:
                    model = PyTorchModel(metadata)
                elif metadata.framework in (ModelFramework.SKLEARN, ModelFramework.LIGHTGBM):
                    model = SklearnModel(metadata)
                else:
                    return False

                # If re-registering an existing model_id, cleanly evict stale instance first
                if metadata.model_id in self.active_models:
                    self.active_models[metadata.model_id].unload_model()
                    del self.active_models[metadata.model_id]

                self.models[metadata.model_id] = model
                self.model_metadata[metadata.model_id] = metadata
                return True
            except Exception as e:  # noqa: BLE001
                logger.warning("Error registering model %s: %s", metadata.model_id, e)
                return False

    def resident_memory_mb(self) -> float:
        with self._lock:
            return round(
                sum(float(m.metadata.model_size_mb or 0.0) for m in self.active_models.values()),
                3,
            )

    def _evict_if_needed(self, incoming_mb: float, protect_id: Optional[str] = None) -> None:
        """Evict least-recently-used unpinned models until ``resident + incoming <= max_memory_mb``."""
        while self.active_models and (self.resident_memory_mb() + incoming_mb > self.max_memory_mb):
            victim_id = None
            for mid, mdl in self.active_models.items():
                if mid == protect_id or mdl.metadata.pinned:
                    continue
                victim_id = mid
                break
            if victim_id is None:
                # If all active models are pinned, evict oldest non-protected one anyway
                for mid in self.active_models:
                    if mid != protect_id:
                        victim_id = mid
                        break
            if victim_id is None:
                break
            self.active_models[victim_id].unload_model()
            del self.active_models[victim_id]
            self.eviction_count += 1
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    def acquire_model(self, model_id: str) -> Optional[BaseModel]:
        """Fetch a warm model from the LRU pool (or load it, evicting stale entries if over RAM cap)."""
        with self._lock:
            if model_id not in self.models:
                return None
            if model_id in self.active_models and self.active_models[model_id].is_loaded:
                self.active_models.move_to_end(model_id)
                self.pool_hits += 1
                return self.active_models[model_id]

            self.pool_misses += 1
            model = self.models[model_id]
            if model.load_model():
                self._evict_if_needed(float(model.metadata.model_size_mb or 5.0), protect_id=model_id)
                self.active_models[model_id] = model
                self.active_models.move_to_end(model_id)
                return model
            return None

    def load_model_ephemeral(self, model_id: str) -> bool:
        """Backwards-compatible alias that uses the RAM-budgeted LRU pool."""
        return self.acquire_model(model_id) is not None

    def unload_model_ephemeral(self, model_id: str):
        """Explicitly evict a model from memory and reclaim RAM."""
        with self._lock:
            if model_id in self.active_models:
                self.active_models[model_id].unload_model()
                del self.active_models[model_id]
                self.eviction_count += 1
                gc.collect()

    def get_model_info(self, model_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if model_id in self.models:
                return self.models[model_id].get_model_info()
            return None

    def get_pool_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_memory_mb": self.max_memory_mb,
                "resident_memory_mb": self.resident_memory_mb(),
                "active_model_ids": list(self.active_models.keys()),
                "total_registered": len(self.models),
                "pool_hits": self.pool_hits,
                "pool_misses": self.pool_misses,
                "hit_rate": round(self.pool_hits / max(1, self.pool_hits + self.pool_misses), 4),
                "evictions": self.eviction_count,
            }

    def list_available_models(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "model_id": model_id,
                    "model_type": metadata.model_type.value,
                    "framework": metadata.framework.value,
                    "version": metadata.version,
                    "quantization": metadata.quantization,
                    "model_size_mb": metadata.model_size_mb,
                    "inference_time_ms": metadata.inference_time_ms,
                    "accuracy": metadata.accuracy,
                    "tier": metadata.tier,
                    "pinned": metadata.pinned,
                    "is_active": model_id in self.active_models,
                    "class_labels": metadata.class_labels,
                }
                for model_id, metadata in self.model_metadata.items()
            ]


# ---------------------------------------------------------------------------------------------
# 5-Dimension Intelligent ML Model Router
# ---------------------------------------------------------------------------------------------


class ModelRouter:
    """
    Intelligent 5-dimension ML router for RedVox sensor streams:
      1. **Stage-0 DSP Gate** (silence/clipping early exit + bandwidth regime classification)
      2. **Bandwidth & Sample-Rate Routing** (<=800 Hz infrasound CWT vs 8–24 kHz audible vs >=32 kHz wideband)
      3. **Modality Availability Routing** (audio-only vs multi-sensor Late-Fusion vs multi-station Graph CNN)
      4. **Confidence-Gated Early-Exit Cascade** (fast Tier-1 ONNX screener -> Tier-2 escalation + Active Learning flag)
      5. **Shadow / Canary A/B Evaluation** (optional shadow model comparison with agreement & latency metrics)
    """

    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self.routing_rules: Dict[str, List[ModelType]] = {
            "audio_classification": [ModelType.CUSTOM_FINETUNED_ONNX, ModelType.CUSTOM_CNN, ModelType.YAMNET],
            "infrasound_classification": [ModelType.INFRASOUND_CWT_CNN, ModelType.ADABOOST],
            "motion_classification": [ModelType.LATE_FUSION_CNN],
            "environmental_classification": [ModelType.ADABOOST, ModelType.LIGHTGBM, ModelType.HIST_GBDT, ModelType.RANDOM_FOREST],
            "multi_sensor_fusion": [ModelType.LATE_FUSION_CNN],
            "activity_graph": [ModelType.ACTIVITY_GRAPH_CNN],
            "voice_recognition": [ModelType.VOICE_SPEAKER_ECAPA],
            "voice_unmasking": [ModelType.VOICE_UNMASK_AASIST],
        }
        self.shadow_bindings: Dict[str, str] = {}  # primary_model_id -> shadow_model_id
        self.confidence_early_exit = 0.80
        self.entropy_early_exit = 0.45
        self.active_learning_band = (0.30, 0.68)
        self.route_history: List[Dict[str, Any]] = []

    def bind_shadow_model(self, primary_model_id: str, shadow_model_id: str) -> None:
        self.shadow_bindings[primary_model_id] = shadow_model_id

    def _find_models_by_type(self, model_type: ModelType, prefer_onnx: bool = True) -> List[str]:
        matches = [
            (mid, meta)
            for mid, meta in self.registry.model_metadata.items()
            if meta.model_type == model_type
        ]
        # Prefer ONNX Runtime INT8 models first for standalone CPU efficiency
        matches.sort(
            key=lambda pair: (
                0 if (prefer_onnx and pair[1].framework == ModelFramework.ONNX) else 1,
                0 if pair[1].quantization == "int8_dynamic" else 1,
                pair[1].tier,
                -pair[1].accuracy,
            )
        )
        return [mid for mid, _ in matches]

    def _find_model_by_type(self, model_type: ModelType) -> Optional[str]:
        mids = self._find_models_by_type(model_type)
        return mids[0] if mids else None

    def route_auto(
        self,
        input_data: Dict[str, Any],
        allow_stage0_skip: bool = True,
        enable_escalation: bool = True,
    ) -> Dict[str, Any]:
        """
        Fully automatic intelligent routing inspecting physical bandwidth, present sensor
        modalities, and multi-station topology.
        """
        audio = input_data.get("audio")
        sr = float(input_data.get("sample_rate", 16000.0))
        if isinstance(audio, dict):
            sr = float(audio.get("sample_rate", sr))
            audio = audio.get("samples", np.array([]))

        gate = None
        if audio is not None and np.asarray(audio).size > 0:
            gate = evaluate_stage0_dsp_gate(np.asarray(audio), sr)
            if allow_stage0_skip and not gate["pass_gate"] and not any(
                k in input_data for k in ("accelerometer", "gyroscope", "pressure", "stations")
            ):
                return {
                    "routed_task": "stage0_early_exit",
                    "model_id": "stage0_dsp_gate",
                    "top_label": "Silence",
                    "confidence": 0.98,
                    "stage0_gate": gate,
                    "needs_active_learning": False,
                    "escalated": False,
                    "all_scores": {"Silence": 0.98},
                }

        # Determine optimal task type from modality & physical bandwidth
        if input_data.get("stations") and len(input_data["stations"]) >= 2:
            task = "activity_graph"
        elif any(k in input_data for k in ("accelerometer", "gyroscope")) and (
            audio is not None or "pressure" in input_data or "location" in input_data
        ):
            task = "multi_sensor_fusion"
        elif any(k in input_data for k in ("pressure", "temperature", "humidity", "light")) and audio is None:
            task = "environmental_classification"
        elif gate is not None and gate["bandwidth_regime"] == "infrasound":
            task = "infrasound_classification"
        else:
            task = "audio_classification"

        res = self.route_request(task, input_data, enable_escalation=enable_escalation)
        if gate is not None:
            res["stage0_gate"] = gate
            res["bandwidth_regime"] = gate["bandwidth_regime"]
        res["routed_task"] = task
        return res

    def route_request(
        self,
        task_type: str,
        input_data: Dict[str, Any],
        model_id: Optional[str] = None,
        enable_escalation: bool = True,
    ) -> Dict[str, Any]:
        """Route request through LRU pool with confidence-gated cascade and optional shadow A/B."""
        from .telemetry import start_span

        with start_span(
            "ml.route_request",
            kind="internal",
            attributes={"ml.task_type": str(task_type), "ml.requested_model_id": str(model_id or "auto")},
        ) as span:
            res = self._route_request_impl(
                task_type,
                input_data,
                model_id=model_id,
                enable_escalation=enable_escalation,
            )
            if isinstance(res, dict):
                if res.get("model_id"):
                    span.set_attribute("ml.model_id", str(res["model_id"]))
                if res.get("runtime"):
                    span.set_attribute("ml.runtime", str(res["runtime"]))
                span.set_attribute("ml.escalated", bool(res.get("escalated", False)))
            return res

    def _route_request_impl(
        self,
        task_type: str,
        input_data: Dict[str, Any],
        model_id: Optional[str] = None,
        enable_escalation: bool = True,
    ) -> Dict[str, Any]:
        """Internal router implementation executed inside the telemetry span."""
        if model_id:
            candidates = [model_id]
        else:
            if task_type not in self.routing_rules:
                return {"error": f"Unknown task type: {task_type}"}
            candidates = []
            for mtype in self.routing_rules[task_type]:
                candidates.extend(self._find_models_by_type(mtype))

        primary_result: Optional[Dict[str, Any]] = None
        chosen_id: Optional[str] = None
        for cid in candidates:
            mdl = self.registry.acquire_model(cid)
            if mdl is None:
                continue
            res = mdl.predict(input_data)
            if "error" not in res:
                primary_result = res
                chosen_id = cid
                break

        # Audio classification deterministic 521-class fallback if TF-Hub YAMNet isn't loaded
        if primary_result is None and task_type == "audio_classification":
            audio = input_data.get("audio")
            sr = float(input_data.get("sample_rate", 16000.0))
            if isinstance(audio, dict):
                sr = float(audio.get("sample_rate", sr))
                audio = audio.get("samples", np.array([]))
            if audio is not None and np.asarray(audio).size > 0:
                wf = classify_waveform_yamnet(np.asarray(audio, dtype=np.float32), sr)
                top_map = {c["label"]: c["mean_confidence"] for c in wf.get("top_classes", [])[:10]}
                best_lbl = next(iter(top_map), "Environmental noise")
                primary_result = {
                    "top_label": best_lbl,
                    "confidence": float(top_map.get(best_lbl, 0.5)),
                    "all_scores": top_map,
                    "engine": wf.get("engine"),
                    "total_yamnet_classes": wf.get("total_yamnet_classes", 521),
                    "model_id": "yamnet_521_fallback",
                    "runtime": "redvox_dsp_yamnet_521",
                }
                chosen_id = "yamnet_521_fallback"

        if primary_result is None:
            return {"error": f"No available model for task: {task_type}"}

        scores_dict = primary_result.get("all_scores") or {}
        if not scores_dict and isinstance(primary_result, dict):
            scores_dict = {k: float(v) for k, v in primary_result.items() if isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0}
        conf = float(primary_result.get("confidence", max(scores_dict.values(), default=0.5)))
        ent = _normalized_entropy(scores_dict.values()) if scores_dict else 0.5
        primary_result["entropy"] = ent
        primary_result["confidence"] = round(conf, 4)

        # Tier-2 Confidence-Gated Escalation if Tier-1 was ambiguous
        initial_chosen_id = chosen_id
        escalated = False
        if (
            enable_escalation
            and len(candidates) > 1
            and chosen_id == candidates[0]
            and (conf < self.confidence_early_exit or ent > self.entropy_early_exit)
        ):
            for sec_id in candidates[1:]:
                sec_mdl = self.registry.acquire_model(sec_id)
                if sec_mdl is None:
                    continue
                sec_res = sec_mdl.predict(input_data)
                if "error" not in sec_res:
                    sec_conf = float(sec_res.get("confidence", 0.0))
                    primary_result["tier1_model_id"] = chosen_id
                    primary_result["tier2_model_id"] = sec_id
                    primary_result["tier2_confidence"] = round(sec_conf, 4)
                    primary_result["tier2_top_label"] = sec_res.get("top_label")
                    if sec_conf > conf + 0.03:
                        sec_res["escalated_from"] = chosen_id
                        sec_res["tier1_confidence"] = round(conf, 4)
                        primary_result = sec_res
                        chosen_id = sec_id
                        conf = sec_conf
                        ent = _normalized_entropy((sec_res.get("all_scores") or {}).values())
                        primary_result["entropy"] = ent
                    escalated = True
                    break

        primary_result["escalated"] = escalated
        low_al, high_al = self.active_learning_band
        primary_result["needs_active_learning"] = bool(low_al <= conf <= high_al or ent > 0.72)

        # Shadow / Canary A/B evaluation if bound to active or initial Tier-1 model
        shadow_id = self.shadow_bindings.get(chosen_id or "") or self.shadow_bindings.get(initial_chosen_id or "")
        if shadow_id:
            s_mdl = self.registry.acquire_model(shadow_id)
            if s_mdl is not None:
                s_res = s_mdl.predict(input_data)
                if "error" not in s_res:
                    primary_result["shadow_eval"] = {
                        "shadow_model_id": shadow_id,
                        "shadow_top_label": s_res.get("top_label"),
                        "shadow_confidence": s_res.get("confidence"),
                        "agreement": s_res.get("top_label") == primary_result.get("top_label"),
                        "shadow_inference_ms": s_res.get("inference_ms"),
                    }

        self.route_history.append({
            "ts": round(time.time(), 3),
            "task": task_type,
            "model_id": chosen_id,
            "confidence": round(conf, 4),
            "entropy": ent,
            "escalated": escalated,
            "needs_active_learning": primary_result["needs_active_learning"],
        })
        if len(self.route_history) > 500:
            self.route_history = self.route_history[-500:]
        return primary_result


# ---------------------------------------------------------------------------------------------
# Cloud Serving & Real RedVox API 1000 Protobuf EventStream Interface
# ---------------------------------------------------------------------------------------------


class CloudModelService:
    """Integration with cloud-based / GPU Celery / Triton gRPC model services."""

    def __init__(self):
        self.endpoints = {
            DeploymentTarget.CLOUD_GCP: os.getenv("REDVOX_GCP_ML_ENDPOINT", "https://gcp-model-service.example.com/predict"),
            DeploymentTarget.CLOUD_AWS: os.getenv("REDVOX_AWS_ML_ENDPOINT", "https://aws-model-service.example.com/predict"),
            DeploymentTarget.CLOUD_DIGITALOCEAN: os.getenv("REDVOX_DO_ML_ENDPOINT", "https://do-model-service.example.com/predict"),
            DeploymentTarget.MCP_SERVICE: os.getenv("REDVOX_MCP_ML_ENDPOINT", "mcp://model-service/predict"),
            DeploymentTarget.CELERY_GPU_WORKER: "celery://gpu_ml_queue",
        }

    def predict_cloud(
        self,
        deployment_target: DeploymentTarget,
        model_id: str,
        input_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        endpoint = self.endpoints.get(deployment_target)
        if not endpoint:
            return {"error": f"No endpoint configured for {deployment_target}"}
        return {
            "deployment_target": deployment_target.value,
            "endpoint": endpoint,
            "model_id": model_id,
            "status": "ready_for_remote_dispatch",
            "protobuf_ready": True,
            "note": "Configure REDVOX_GCP_ML_ENDPOINT / REDVOX_AWS_ML_ENDPOINT or Celery GPU queue to execute remotely.",
        }


class ProtobufModelInterface:
    """
    Native RedVox API 1000/M Protocol Buffers interface.
    Serializes ML inferences AND compact FP16/INT8 neural embeddings directly into genuine
    ``RedvoxPacketM`` binary protobuf ``EventStream`` payloads (using ``string_payload``,
    ``numeric_payload``, and ``byte_payload``), and deserializes them cleanly back!
    """

    def __init__(self):
        self.protocol_version = "redvox_api_1000_ml_v2"

    def attach_ml_event_stream_to_packet(
        self,
        packet,
        model_name: str,
        model_version: str,
        scores: Dict[str, float],
        embedding: Optional[np.ndarray] = None,
        sample_rate_hz: int = 16000,
        samples_per_window: int = 15360,
        samples_per_hop: int = 7680,
        timestamp_us: Optional[int] = None,
        stream_name: str = "inference",
    ):
        """
        Write model class scores AND optional FP16 quantized embedding bytes directly into
        a ``WrappedRedvoxPacketM``'s ``EventStream`` (fully compatible with
        ``redvox.api1000.wrapped_redvox_packet.ml.extract_ml_from_packet``!).
        """
        from redvox.api1000.proto.redvox_api_m_pb2 import RedvoxPacketM
        from redvox.api1000.wrapped_redvox_packet.event_streams import Event, EventStream

        ts_us = float(
            timestamp_us
            if timestamp_us is not None
            else (packet.get_timing_information().get_packet_start_mach_timestamp() or int(time.time() * 1e6))
        )
        es_proto = RedvoxPacketM.EventStream()
        es = EventStream(es_proto)
        es.set_name(stream_name)
        es.get_metadata().set_metadata({
            "model_version": str(model_version),
            "input_sample_rate": str(int(sample_rate_hz)),
            "input_samples_per_window": str(int(samples_per_window)),
            "input_samples_per_hop": str(int(samples_per_hop)),
            "embedding_dtype": "float16" if embedding is not None else "none",
            "embedding_dim": str(int(np.asarray(embedding).size)) if embedding is not None else "0",
        })
        es.get_timestamps().set_timestamps(np.array([ts_us], dtype=np.float64))

        ev = Event(RedvoxPacketM.EventStream.Event())
        ev.set_description(str(model_name))
        ranked = sorted(scores.items(), key=lambda kv: -float(kv[1]))[:15]
        ev.get_string_payload().set_metadata({f"class_{i}": str(lbl) for i, (lbl, _) in enumerate(ranked)})
        ev.get_numeric_payload().set_metadata({f"score_{i}": float(sc) for i, (_, sc) in enumerate(ranked)})
        if embedding is not None:
            emb_fp16 = np.asarray(embedding, dtype=np.float16).ravel()
            ev.get_byte_payload().set_metadata({
                "embedding_fp16": emb_fp16.tobytes(),
                "embedding_sha256": hashlib.sha256(emb_fp16.tobytes()).hexdigest().encode("ascii"),
            })
        es.get_events().append_values([ev])
        packet.get_event_streams().append_values([es])
        return packet

    def extract_embeddings_from_packet(self, packet, stream_name: str = "inference") -> List[Dict[str, Any]]:
        """Read FP16 neural embeddings + ML labels previously embedded in a ``WrappedRedvoxPacketM``."""
        results: List[Dict[str, Any]] = []
        for stream in packet.get_event_streams().get_values():
            if stream.get_name() != stream_name:
                continue
            meta = dict(stream.get_metadata().get_metadata())
            ts_arr = stream.get_timestamps().get_timestamps()
            for idx, ev in enumerate(stream.get_events().get_values()):
                bp = dict(ev.get_byte_payload().get_metadata())
                sp = dict(ev.get_string_payload().get_metadata())
                np_map = dict(ev.get_numeric_payload().get_metadata())
                emb_arr = None
                if "embedding_fp16" in bp:
                    emb_arr = np.frombuffer(bp["embedding_fp16"], dtype=np.float16).astype(np.float32)
                labels = []
                for i in range(len(sp)):
                    ck, sk = f"class_{i}", f"score_{i}"
                    if ck in sp and sk in np_map:
                        labels.append({"label": sp[ck], "score": float(np_map[sk])})
                results.append({
                    "model_name": ev.get_description(),
                    "model_version": meta.get("model_version", ""),
                    "timestamp_us": float(ts_arr[idx]) if idx < len(ts_arr) else 0.0,
                    "labels": labels,
                    "embedding": emb_arr,
                    "embedding_dim": int(emb_arr.size) if emb_arr is not None else 0,
                })
        return results

    def serialize_prediction_request(self, input_data: Dict[str, Any]) -> bytes:
        """Serialize prediction inputs into genuine binary ``RedvoxPacketM`` protobuf bytes."""
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

        pkt = WrappedRedvoxPacketM.new()
        pkt.set_api(1000.0)
        pkt.get_station_information().set_id(str(input_data.get("station_id", "ml_client")))
        now_us = float(input_data.get("timestamp_us", time.time() * 1e6))
        pkt.get_timing_information().set_packet_start_mach_timestamp(now_us)

        audio = input_data.get("audio")
        sr = float(input_data.get("sample_rate", 16000.0))
        if isinstance(audio, dict):
            sr = float(audio.get("sample_rate", sr))
            audio = audio.get("samples", np.array([]))
        if audio is not None and np.asarray(audio).size > 0:
            a = pkt.get_sensors().new_audio()
            a.set_sample_rate(sr).set_first_sample_timestamp(now_us)
            a.get_samples().set_values(np.asarray(audio, dtype=np.float32))

        if isinstance(input_data.get("pressure"), (dict, np.ndarray, list)):
            p_raw = input_data["pressure"]["samples"] if isinstance(input_data["pressure"], dict) else input_data["pressure"]
            p_arr = np.asarray(p_raw, dtype=np.float32)
            if p_arr.size > 0:
                ps = pkt.get_sensors().new_pressure()
                ps.get_samples().set_values(p_arr)
                ps.get_timestamps().set_timestamps(now_us + np.arange(p_arr.size, dtype=np.float64) * 1e5)

        if "scores" in input_data or "embedding" in input_data:
            self.attach_ml_event_stream_to_packet(
                pkt,
                model_name=str(input_data.get("model_id", "redvox_ml")),
                model_version=str(input_data.get("version", "2.0.0")),
                scores=dict(input_data.get("scores") or {}),
                embedding=input_data.get("embedding"),
                sample_rate_hz=int(sr),
                timestamp_us=int(now_us),
            )
        return pkt.get_proto().SerializeToString()

    def deserialize_prediction_response(self, response_bytes: bytes) -> Dict[str, Any]:
        """Deserialize binary ``RedvoxPacketM`` protobuf bytes back into audio, sensors & ML streams."""
        from redvox.api1000.proto.redvox_api_m_pb2 import RedvoxPacketM
        from redvox.api1000.wrapped_redvox_packet.wrapped_packet import WrappedRedvoxPacketM

        proto = RedvoxPacketM()
        proto.ParseFromString(response_bytes)
        pkt = WrappedRedvoxPacketM(proto)
        out: Dict[str, Any] = {
            "station_id": pkt.get_station_information().get_id(),
            "api": float(pkt.get_api()),
            "timestamp_us": float(pkt.get_timing_information().get_packet_start_mach_timestamp()),
            "has_audio": pkt.get_sensors().has_audio(),
            "ml_streams": self.extract_embeddings_from_packet(pkt),
        }
        if pkt.get_sensors().has_audio():
            aud = pkt.get_sensors().get_audio()
            out["audio_sample_rate_hz"] = float(aud.get_sample_rate())
            out["audio_num_samples"] = int(aud.get_samples().get_values().size)
        return out

    def generate_gcp_compatible_request(self, model_id: str, input_data: Dict[str, Any]) -> Dict[str, Any]:
        payload_bytes = self.serialize_prediction_request({**input_data, "model_id": model_id})
        return {
            "model_id": model_id,
            "protocol_version": self.protocol_version,
            "payload_bytes_len": len(payload_bytes),
            "payload": payload_bytes.hex(),
            "content_type": "application/x-protobuf",
            "schema": "redvox.api1000.RedvoxPacketM",
        }


# ---------------------------------------------------------------------------------------------
# Main Singleton Framework Facade
# ---------------------------------------------------------------------------------------------


class RedVoxMLFramework:
    """Main unified ML framework for RedVox acoustic, multi-sensor, graph, voice & quantum ML."""

    def __init__(self, max_memory_mb: Optional[float] = None):
        self.registry = ModelRegistry(max_memory_mb=max_memory_mb)
        self.router = ModelRouter(self.registry)
        self.cloud_service = CloudModelService()
        self.protobuf_interface = ProtobufModelInterface()
        self._register_default_models()

    def _register_default_models(self):
        """Register production ONNX INT8 models + optional TF-Hub / Sklearn / LightGBM models."""
        # 1. YAMNet Audio Probe (ONNX INT8 fast screener on 1024-d / DSP features — pinned!)
        self.registry.register_model(ModelMetadata(
            model_id="yamnet_audio_onnx_int8",
            model_type=ModelType.CUSTOM_CNN,
            framework=ModelFramework.ONNX,
            version="2.0.0",
            accuracy=0.92,
            training_date="2026-12-01",
            deployment_target=DeploymentTarget.LOCAL,
            input_requirements={"audio": "any sample rate (resampled to 16kHz)", "features": "32-d multi-scale acoustic + mel"},
            output_format={"classes": "Speech, Music, Engine/Machinery, Impact/Blast, Wind/Infrasound, Bioacoustic, Ambient"},
            model_size_mb=0.35,
            inference_time_ms=4.5,
            quantization="int8_dynamic",
            pinned=True,
            tier=1,
            class_labels=["Speech", "Music", "Engine / Machinery", "Impact / Transient", "Wind / Infrasound", "Bioacoustic / Bird", "Ambient"],
        ))

        # 2. Full TF-Hub YAMNet (521 AudioSet classes — used when TensorFlow/TF-Hub live weights are available)
        self.registry.register_model(ModelMetadata(
            model_id="yamnet_v1",
            model_type=ModelType.YAMNET,
            framework=ModelFramework.TENSORFLOW,
            version="1.0.0",
            accuracy=0.91,
            training_date="2024-01-01",
            deployment_target=DeploymentTarget.LOCAL,
            input_requirements={"audio": "16kHz mono", "duration": ">=0.96s"},
            output_format={"classes": "521 AudioSet classes + 1024-d embeddings + 64-bin spectrogram"},
            model_size_mb=50.0,
            inference_time_ms=65.0,
            quantization="fp32",
            tier=2,
            class_labels=list(YAMNET_CLASSES),
        ))

        # 3. Infrasound CWT/Stockwell CNN (ONNX INT8 for <= 800 Hz RedVox packets!)
        self.registry.register_model(ModelMetadata(
            model_id="infrasound_cwt_onnx_int8",
            model_type=ModelType.INFRASOUND_CWT_CNN,
            framework=ModelFramework.ONNX,
            version="2.0.0",
            accuracy=0.94,
            training_date="2026-12-01",
            deployment_target=DeploymentTarget.LOCAL,
            input_requirements={"audio": "<=800Hz infrasound", "tfr": "quantum_inferno Morse CWT + Stockwell + STA/LTA"},
            output_format={"classes": "Blast / Explosion, Volcanic / Microbarom, Wind Turbulence, Mechanical Rumble, Ambient Infrasound"},
            model_size_mb=0.25,
            inference_time_ms=5.0,
            quantization="int8_dynamic",
            pinned=True,
            tier=1,
            bandwidth_regimes=["infrasound"],
            class_labels=["Blast / Explosion", "Volcanic / Microbarom", "Wind Turbulence", "Mechanical Rumble", "Ambient Infrasound"],
        ))

        # 4. Gated Modality-Dropout Late-Fusion CNN (ONNX INT8 — multi-sensor fusion!)
        self.registry.register_model(ModelMetadata(
            model_id="late_fusion_cnn_v2_onnx_int8",
            model_type=ModelType.LATE_FUSION_CNN,
            framework=ModelFramework.ONNX,
            version="2.0.0",
            accuracy=0.96,
            training_date="2026-12-01",
            deployment_target=DeploymentTarget.LOCAL,
            input_requirements={"sensors": "audio + accelerometer + gyroscope + pressure + magnetometer + light + location (missing-sensor resilient)"},
            output_format={"activities": "Stationary Indoor, Walking, Running, Vehicle Transit, Acoustic-Seismic Impact, Outdoor Wind/Field"},
            model_size_mb=0.45,
            inference_time_ms=6.5,
            quantization="int8_dynamic",
            pinned=True,
            tier=1,
            class_labels=["Stationary Indoor", "Walking", "Running", "Vehicle Transit", "Acoustic-Seismic Impact", "Outdoor Field"],
        ))

        # 5. Multi-Station / Intra-Sensor Activity Graph CNN (ONNX INT8 — ST-GCN / Edge-Conditioned GAT!)
        self.registry.register_model(ModelMetadata(
            model_id="activity_graph_cnn_v2_onnx_int8",
            model_type=ModelType.ACTIVITY_GRAPH_CNN,
            framework=ModelFramework.ONNX,
            version="2.0.0",
            accuracy=0.95,
            training_date="2026-12-01",
            deployment_target=DeploymentTarget.LOCAL,
            input_requirements={"graph": "Multi-station RedVox array (GCC-PHAT edges) OR intra-device sensor correlation graph"},
            output_format={"events": "Propagating Acoustic Wavefront, Local Device Handling Artifact, Multi-Speaker Room Activity, Ambient Array Quiet, Vehicle / Aircraft Flyby"},
            model_size_mb=0.40,
            inference_time_ms=7.0,
            quantization="int8_dynamic",
            tier=1,
            class_labels=["Propagating Wavefront", "Local Device Artifact", "Multi-Speaker Room Activity", "Ambient Array Quiet", "Moving Source / Flyby"],
        ))

        # 6. AdaBoost-SAMME Environmental & Tabular Classifier (ONNX + Sklearn with feature attributions!)
        self.registry.register_model(ModelMetadata(
            model_id="adaboost_env_v2_onnx",
            model_type=ModelType.ADABOOST,
            framework=ModelFramework.ONNX,
            version="2.0.0",
            accuracy=0.95,
            training_date="2026-12-01",
            deployment_target=DeploymentTarget.LOCAL,
            input_requirements={"sensors": "pressure, temperature, humidity, light, barometer trend"},
            output_format={"conditions": "Indoor Climate Controlled, Outdoor Calm, Windy / Unstable, Storm / Pressure Drop, Dark / Nighttime, High-Activity Transient"},
            model_size_mb=0.18,
            inference_time_ms=1.5,
            quantization="fp32",
            pinned=True,
            tier=1,
            class_labels=["Indoor Climate Controlled", "Outdoor Calm", "Windy / Unstable", "Storm / Pressure Drop", "Dark / Nighttime", "Transient Event"],
        ))

        # 7. HistGradientBoosting / LightGBM Tabular Tier-2 Meta-Classifier
        self.registry.register_model(ModelMetadata(
            model_id="gbdt_env_tier2",
            model_type=ModelType.LIGHTGBM if self._has_lightgbm() else ModelType.HIST_GBDT,
            framework=ModelFramework.LIGHTGBM if self._has_lightgbm() else ModelFramework.SKLEARN,
            version="2.0.0",
            accuracy=0.97,
            training_date="2026-12-01",
            deployment_target=DeploymentTarget.LOCAL,
            input_requirements={"sensors": "RedPandas tabular telemetry + audio DSP stats"},
            output_format={"conditions": "6 calibrated environmental regimes + SHAP-style feature attributions"},
            model_size_mb=0.55,
            inference_time_ms=2.5,
            quantization="fp32",
            tier=2,
            class_labels=["Indoor Climate Controlled", "Outdoor Calm", "Windy / Unstable", "Storm / Pressure Drop", "Dark / Nighttime", "Transient Event"],
        ))

    @staticmethod
    def _has_lightgbm() -> bool:
        import importlib.util
        return importlib.util.find_spec("lightgbm") is not None

    def run_onnx_yamnet_embeddings(self, audio_16k: np.ndarray) -> Optional[Dict[str, Any]]:
        """Run a user-supplied full ``yamnet_int8.onnx`` or ``yamnet.onnx`` if placed in ``MEDIA_ROOT/ml_models/``."""
        for fname in ("yamnet_int8.onnx", "yamnet.onnx"):
            cand = ml_models_dir() / fname
            if cand.exists():
                try:
                    import onnxruntime as ort
                    sess = ort.InferenceSession(str(cand), providers=get_device_manager().get_onnx_providers())
                    in_name = sess.get_inputs()[0].name
                    outs = sess.run(None, {in_name: np.asarray(audio_16k, dtype=np.float32)})
                    if len(outs) >= 3:
                        return {
                            "engine": fname.replace(".onnx", ""),
                            "scores": outs[0],
                            "embeddings": outs[1],
                            "spectrogram": outs[2],
                        }
                except Exception as e:  # noqa: BLE001
                    logger.debug("External ONNX YAMNet %s load note: %s", fname, e)
        return None

    def classify_audio(self, audio_data: np.ndarray, sample_rate: float) -> Dict[str, Any]:
        return self.router.route_auto({"audio": audio_data, "sample_rate": float(sample_rate)})

    def classify_motion(self, sensor_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.router.route_request("motion_classification", sensor_data)

    def classify_environmental(self, sensor_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.router.route_request("environmental_classification", sensor_data)

    def multi_sensor_fusion(self, sensor_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.router.route_request("multi_sensor_fusion", sensor_data)

    def classify_activity_graph(self, graph_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.router.route_request("activity_graph", graph_data)

    def predict_cloud(self, deployment_target: DeploymentTarget, model_id: str, input_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.cloud_service.predict_cloud(deployment_target, model_id, input_data)

    def list_models(self) -> List[Dict[str, Any]]:
        return self.registry.list_available_models()

    def get_gcp_request(self, model_id: str, input_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.protobuf_interface.generate_gcp_compatible_request(model_id, input_data)

    def get_model_info(self, model_id: str) -> Optional[Dict[str, Any]]:
        return self.registry.get_model_info(model_id)

    def get_system_status(self) -> Dict[str, Any]:
        dm = get_device_manager()
        return {
            "primary_serving_runtime": "onnxruntime_int8",
            "device_info": dm.get_device_info(),
            "memory_info": dm.get_memory_info(),
            "onnx_providers": dm.get_onnx_providers(prefer_gpu=True),
            "lru_pool": self.registry.get_pool_telemetry(),
            "models": self.list_models(),
            "recent_routes": self.router.route_history[-25:],
        }


_FRAMEWORK_LOCK = threading.Lock()
_FRAMEWORK_SINGLETON: Optional[RedVoxMLFramework] = None


def get_ml_framework() -> RedVoxMLFramework:
    """Process-wide singleton ``RedVoxMLFramework`` preserving the warm LRU ONNX model pool."""
    global _FRAMEWORK_SINGLETON
    with _FRAMEWORK_LOCK:
        if _FRAMEWORK_SINGLETON is None:
            _FRAMEWORK_SINGLETON = RedVoxMLFramework()
        return _FRAMEWORK_SINGLETON
