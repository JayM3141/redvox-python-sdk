"""
Quantum Computing & Hybrid Quantum-Classical ML Sandbox for RedVox (Powered by Qiskit).

Provides a technically rigorous, hype-free integration of gate-model quantum computing
(``qiskit`` 2.x, with exact pure-NumPy statevector fallback when Qiskit isn't installed)
alongside clear guidance on where quantum computing adds scientific/research value vs.
where classical ONNX Runtime & DSP strictly dominate:

1. **Quantum Feature Map & Fidelity Quantum Kernel SVM** (``ZZFeatureMap`` + ``Statevector``):
   Projects compact PCA-compressed RedVox acoustic/multi-sensor vectors onto an
   entangled $2^n$-dimensional Hilbert space and computes exact pairwise quantum state
   fidelities $K(x, z) = |\langle \phi(x) | \phi(z) \rangle|^2$ for small-$N$ rare-event
   classification, benchmarked head-to-head against a classical RBF-SVM!
2. **QAOA / Ising QUBO Combinatorial Optimizer for RedVox Sensor Array Placement**:
   Models selecting $k$ RedVox phone/station sites out of $N$ candidate locations to
   maximize spatial aperture / geometric dilution of precision (GDOP) coverage and TDOA
   localization diversity as an Ising Hamiltonian $H_C = \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_i Z_j$,
   evaluating a real Qiskit QAOA ansatz circuit (depth $p$) and optimizing variational
   parameters $(\gamma, \beta)$ via SciPy COBYLA!
3. **Quantum-Readiness & Post-Quantum Cryptography (PQC) Assessment**:
   Clarifies the distinction between RedVox's classical Gabor/Morse wavelet library
   (``quantum_inferno``) vs. gate-model Qiskit circuits, and documents ML-KEM/ML-DSA
   quantum-safe sealing opportunities for forensic `.rdvxm` archives.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

logger = logging.getLogger(__name__)


def get_quantum_backend_status() -> Dict[str, Any]:
    """Inspect whether Qiskit (and optional IBM Runtime / Aer) is installed."""
    info: Dict[str, Any] = {
        "qiskit_installed": False,
        "qiskit_version": None,
        "backend_mode": "numpy_exact_statevector_simulator",
        "max_recommended_qubits": 8,
        "opportunities": [
            {
                "id": "quantum_kernel_small_n",
                "title": "Fidelity Quantum Kernel SVM (ZZFeatureMap) for Small-N Rare Events",
                "readiness": "Research / Experimental Benchmark",
                "fit_for_redvox": "High-value rare events (<200 labeled blasts, volcanic precursors, rare mechanical faults) compressed via PCA to 4–8 qubits.",
            },
            {
                "id": "qaoa_array_placement",
                "title": "QAOA / QUBO Multi-Station Sensor Array Placement & GDOP Optimization",
                "readiness": "Combinatorial Optimization Sandbox",
                "fit_for_redvox": "Selects optimal k-of-N RedVox phone placements maximizing 3D acoustic TDOA triangulation aperture & coverage under budget constraints.",
            },
            {
                "id": "quantum_signal_note",
                "title": "Clarification: quantum_inferno vs. Gate-Model Qiskit",
                "readiness": "Production Classical DSP (quantum_inferno)",
                "fit_for_redvox": "RedVox's installed `quantum_inferno` library uses 'quantum' for Gabor/Morse time-frequency wavelet atoms (classical FFT/CWT), whereas `qiskit` executes gate-model quantum circuits on simulators or IBM Quantum QPUs.",
            },
            {
                "id": "post_quantum_custody",
                "title": "Post-Quantum Forensic Archive Sealing (NIST ML-DSA / ML-KEM)",
                "readiness": "Production Security Roadmap",
                "fit_for_redvox": "Future-proofs long-term forensic & geophysical `.rdvxm` + transcript SHA-256 chain-of-custody signatures against harvest-now-decrypt-later threats.",
            },
        ],
    }
    try:
        import importlib.metadata
        import importlib.util
        if importlib.util.find_spec("qiskit") is not None:
            info["qiskit_installed"] = True
            info["qiskit_version"] = importlib.metadata.version("qiskit")
            info["backend_mode"] = "qiskit_statevector_circuit_simulator"
    except Exception:  # noqa: BLE001
        pass
    return info


# ---------------------------------------------------------------------------------------------
# 1. Exact ZZFeatureMap Quantum Statevector Encoder (Real Qiskit 2.x + NumPy Fallback)
# ---------------------------------------------------------------------------------------------


def _zz_feature_statevector_qiskit(x: np.ndarray, reps: int = 2) -> Tuple[np.ndarray, int, str]:
    """Build and simulate an exact Qiskit ``ZZFeatureMap``-equivalent entangled quantum circuit."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    n = int(x.size)
    qc = QuantumCircuit(n)
    for _ in range(reps):
        for i in range(n):
            qc.h(i)
            qc.p(2.0 * float(x[i]), i)
        for i in range(n - 1):
            phi = 2.0 * (math.pi - float(x[i])) * (math.pi - float(x[i + 1]))
            qc.cx(i, i + 1)
            qc.p(phi, i + 1)
            qc.cx(i, i + 1)
    sv = Statevector.from_instruction(qc).data
    return np.asarray(sv, dtype=np.complex128), int(qc.depth()), "qiskit_statevector"


def _zz_feature_statevector_numpy(x: np.ndarray, reps: int = 2) -> Tuple[np.ndarray, int, str]:
    """Exact $2^n$-amplitude statevector simulation of the identical ZZFeatureMap circuit."""
    n = int(x.size)
    dim = 1 << n
    state = np.zeros(dim, dtype=np.complex128)
    state[0] = 1.0
    idx = np.arange(dim, dtype=np.int64)

    for _ in range(reps):
        # Hadamard on all qubits (Walsh-Hadamard transform)
        for q in range(n):
            bit = 1 << q
            mask0 = (idx & bit) == 0
            s0 = state[mask0].copy()
            s1 = state[~mask0].copy()
            state[mask0] = (s0 + s1) / math.sqrt(2.0)
            state[~mask0] = (s0 - s1) / math.sqrt(2.0)
        # Single-qubit phase rotations P(2 * x_i)
        phases = np.zeros(dim, dtype=np.float64)
        for q in range(n):
            bit = (idx >> q) & 1
            phases += bit * (2.0 * float(x[q]))
        # Nearest-neighbor ZZ entanglement phases: parity(q, q+1)
        for q in range(n - 1):
            b0 = (idx >> q) & 1
            b1 = (idx >> (q + 1)) & 1
            parity = b0 ^ b1
            phi = 2.0 * (math.pi - float(x[q])) * (math.pi - float(x[q + 1]))
            phases += parity * phi
        state *= np.exp(1j * phases)

    return state, reps * (3 * n - 1), "numpy_exact_statevector"


def _encode_quantum_states(X: np.ndarray, reps: int = 2) -> Tuple[np.ndarray, int, str]:
    use_qiskit = False
    try:
        import qiskit  # noqa: F401
        use_qiskit = True
    except ImportError:
        use_qiskit = False

    states = []
    depth = 0
    engine = "numpy_exact_statevector"
    for row in X:
        if use_qiskit:
            sv, depth, engine = _zz_feature_statevector_qiskit(row, reps=reps)
        else:
            sv, depth, engine = _zz_feature_statevector_numpy(row, reps=reps)
        states.append(sv)
    return np.vstack(states), depth, engine


def compute_quantum_fidelity_kernel(
    X_a: np.ndarray,
    X_b: Optional[np.ndarray] = None,
    reps: int = 2,
) -> Tuple[np.ndarray, int, str]:
    """
    Compute exact quantum fidelity Gram matrix $K_{ij} = |\langle \phi(x_i) | \phi(z_j) \rangle|^2$.
    """
    S_a, depth, engine = _encode_quantum_states(X_a, reps=reps)
    S_b = S_a if X_b is None else _encode_quantum_states(X_b, reps=reps)[0]
    inner = S_a @ S_b.conj().T
    K = np.real(inner * np.conj(inner))
    return np.clip(K, 0.0, 1.0), depth, engine


def fit_predict_quantum_kernel_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: Optional[np.ndarray] = None,
    n_qubits: int = 4,
    reps: int = 2,
) -> Dict[str, Any]:
    """
    Fit a **Qiskit ZZFeatureMap Fidelity Quantum Kernel SVM** alongside a **Classical RBF-SVM**
    baseline on the exact same strict fit-after-split PCA projection so researchers can compare
    Quantum vs. Classical performance transparently!
    """
    t0 = time.perf_counter()
    nq = max(2, min(8, int(n_qubits), X_train.shape[1], max(2, X_train.shape[0] - 1)))

    # Strict fit-after-split PCA + angle scaling to [0, pi]
    pca = PCA(n_components=nq, random_state=42)
    scaler = MinMaxScaler(feature_range=(0.0, math.pi))
    X_tr_q = scaler.fit_transform(pca.fit_transform(X_train))
    X_va_q = scaler.transform(pca.transform(X_val))

    K_tr, depth, engine = compute_quantum_fidelity_kernel(X_tr_q, reps=reps)
    K_va, _, _ = compute_quantum_fidelity_kernel(X_va_q, X_tr_q, reps=reps)

    q_svm = SVC(kernel="precomputed", probability=True, C=2.0, random_state=42)
    q_svm.fit(K_tr, y_train)
    q_probs = q_svm.predict_proba(K_va)
    q_preds = q_svm.predict(K_va)
    q_ms = (time.perf_counter() - t0) * 1000.0

    # Classical RBF-SVM baseline on the exact same projected features
    t1 = time.perf_counter()
    c_svm = SVC(kernel="rbf", probability=True, C=2.0, random_state=42)
    c_svm.fit(X_tr_q, y_train)
    c_preds = c_svm.predict(X_va_q)
    c_ms = (time.perf_counter() - t1) * 1000.0

    out: Dict[str, Any] = {
        "engine": engine,
        "n_qubits": nq,
        "hilbert_space_dim": int(1 << nq),
        "circuit_depth": depth,
        "feature_map": f"ZZFeatureMap(qubits={nq}, reps={reps})",
        "pca_explained_variance_ratio": round(float(np.sum(pca.explained_variance_ratio_)), 4),
        "quantum_runtime_ms": round(q_ms, 2),
        "classical_rbf_runtime_ms": round(c_ms, 2),
        "val_preds": [int(v) for v in q_preds],
        "val_probs": q_probs.tolist(),
        "gram_matrix_mean": round(float(np.mean(K_tr)), 4),
    }
    if y_val is not None:
        yv = np.asarray(y_val, dtype=np.int64)
        out["quantum_accuracy"] = round(float(accuracy_score(yv, q_preds)), 4)
        out["quantum_macro_f1"] = round(float(f1_score(yv, q_preds, average="macro", zero_division=0)), 4)
        out["classical_rbf_accuracy"] = round(float(accuracy_score(yv, c_preds)), 4)
        out["classical_rbf_macro_f1"] = round(float(f1_score(yv, c_preds, average="macro", zero_division=0)), 4)
    return out


# ---------------------------------------------------------------------------------------------
# 2. QAOA / QUBO RedVox Sensor-Array Placement Optimizer (Maximizes 3D TDOA Spatial Aperture)
# ---------------------------------------------------------------------------------------------


def optimize_sensor_array_placement_qaoa(
    candidate_sites: Sequence[Dict[str, Any]],
    budget_k: int = 3,
    p_layers: int = 1,
) -> Dict[str, Any]:
    """
    Solve the combinatorial **RedVox Multi-Phone Sensor Array Placement** problem using a
    real **Qiskit QAOA** (Quantum Approximate Optimization Algorithm) circuit + COBYLA
    variational optimizer:

    Given $N \le 8$ candidate phone coordinates `(lat, lon, alt, quality_weight)` and a
    deployment budget of $k$ stations, maximize pairwise acoustic triangulation aperture
    (distance spread / inverse GDOP) + site quality subject to $\sum_i x_i = k$:

    $$E(x) = -\sum_i q_i x_i - \sum_{i<j} d_{ij}^{\text{norm}} x_i x_j + P \left(\sum_i x_i - k\right)^2$$
    """
    t0 = time.perf_counter()
    sites = list(candidate_sites)[:8]  # Statevector exact simulation cap <= 8 qubits (256 basis states)
    n = len(sites)
    if n < 2:
        raise ValueError("Provide at least 2 candidate RedVox sensor locations.")
    k = max(1, min(int(budget_k), n))

    # Build normalized pairwise 3D distance matrix (meters)
    coords = []
    qualities = []
    for idx, s in enumerate(sites):
        lat = float(s.get("lat", s.get("latitude", 0.0)))
        lon = float(s.get("lon", s.get("longitude", 0.0)))
        alt = float(s.get("alt", s.get("altitude_m", 0.0)))
        q_w = float(s.get("quality", 1.0))
        coords.append((lat, lon, alt))
        qualities.append(q_w)

    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            # Local ENU approximation (meters)
            dlat = (coords[i][0] - coords[j][0]) * 111320.0
            mean_lat = math.radians(0.5 * (coords[i][0] + coords[j][0]))
            dlon = (coords[i][1] - coords[j][1]) * 111320.0 * math.cos(mean_lat)
            dalt = coords[i][2] - coords[j][2]
            dist = math.sqrt(dlat ** 2 + dlon ** 2 + dalt ** 2)
            D[i, j] = D[j, i] = dist
    d_max = float(np.max(D)) if np.max(D) > 1e-6 else 1.0
    D_norm = D / d_max

    # Construct QUBO matrix Q (minimize x^T Q x)
    penalty = float(n * 1.5)
    Q = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        Q[i, i] = -0.35 * qualities[i] + penalty * (1.0 - 2.0 * k)
        for j in range(i + 1, n):
            # Reward large baseline separation (better acoustic TDOA GDOP!) + cardinality penalty
            Q[i, j] = -1.2 * D_norm[i, j] + 2.0 * penalty

    # Precompute diagonal cost Hamiltonian eigenvalues E(z) for all 2^n bitstrings
    dim = 1 << n
    energies = np.zeros(dim, dtype=np.float64)
    bits_table = np.zeros((dim, n), dtype=np.int8)
    for b in range(dim):
        x_vec = np.array([(b >> i) & 1 for i in range(n)], dtype=np.float64)
        bits_table[b] = x_vec
        e_val = penalty * (k ** 2)
        for i in range(n):
            e_val += Q[i, i] * x_vec[i]
            for j in range(i + 1, n):
                e_val += Q[i, j] * x_vec[i] * x_vec[j]
        energies[b] = e_val

    # Convert QUBO (x_i in {0,1}) to Ising (Z_i in {-1,+1}, x_i = (1 - Z_i)/2) for real Qiskit QAOA circuit!
    h_ising = np.zeros(n, dtype=np.float64)
    J_ising = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        h_ising[i] -= 0.5 * Q[i, i]
        for j in range(i + 1, n):
            h_ising[i] -= 0.25 * Q[i, j]
            h_ising[j] -= 0.25 * Q[i, j]
            J_ising[i, j] += 0.25 * Q[i, j]

    use_qiskit = False
    try:
        import qiskit  # noqa: F401
        use_qiskit = True
    except ImportError:
        use_qiskit = False

    def _qaoa_probs(params: np.ndarray) -> Tuple[np.ndarray, int, str]:
        gammas = params[:p_layers]
        betas = params[p_layers:]
        if use_qiskit:
            from qiskit import QuantumCircuit
            from qiskit.quantum_info import Statevector

            qc = QuantumCircuit(n)
            for i in range(n):
                qc.h(i)
            for layer in range(p_layers):
                g = float(gammas[layer])
                b = float(betas[layer])
                for i in range(n):
                    if abs(h_ising[i]) > 1e-9:
                        qc.rz(2.0 * g * float(h_ising[i]), i)
                for i in range(n):
                    for j in range(i + 1, n):
                        if abs(J_ising[i, j]) > 1e-9:
                            qc.rzz(2.0 * g * float(J_ising[i, j]), i, j)
                for i in range(n):
                    qc.rx(2.0 * b, i)
            sv = Statevector.from_instruction(qc).data
            return np.real(sv * np.conj(sv)), int(qc.depth()), "qiskit_qaoa_circuit"

        # Exact NumPy statevector QAOA evolution
        state = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
        idx = np.arange(dim, dtype=np.int64)
        for layer in range(p_layers):
            g = float(gammas[layer])
            b = float(betas[layer])
            state *= np.exp(-1j * g * energies)
            # Transverse-field mixer exp(-i * beta * sum_q X_q)
            cb, sb = math.cos(b), -1j * math.sin(b)
            for q in range(n):
                bit = 1 << q
                m0 = (idx & bit) == 0
                s0, s1 = state[m0].copy(), state[~m0].copy()
                state[m0] = cb * s0 + sb * s1
                state[~m0] = sb * s0 + cb * s1
        return np.real(state * np.conj(state)), p_layers * (n * n), "numpy_exact_qaoa"

    def _objective(params: np.ndarray) -> float:
        probs, _, _ = _qaoa_probs(params)
        return float(np.dot(probs, energies))

    init_p = np.concatenate([np.full(p_layers, 0.35), np.full(p_layers, 0.45)])
    opt = minimize(_objective, init_p, method="COBYLA", options={"maxiter": 45})
    final_probs, circuit_depth, engine = _qaoa_probs(opt.x)

    # Pick highest-probability valid cardinality-k bitstring measured from the QAOA distribution
    valid_mask = np.sum(bits_table, axis=1) == k
    valid_indices = np.where(valid_mask)[0]
    best_qaoa_idx = int(valid_indices[int(np.argmax(final_probs[valid_indices]))])
    exact_opt_idx = int(valid_indices[int(np.argmin(energies[valid_indices]))])

    chosen_bits = bits_table[best_qaoa_idx]
    selected_indices = [int(i) for i in range(n) if chosen_bits[i] == 1]
    selected_sites = [
        {
            "index": i,
            "name": str(sites[i].get("name", f"Site_{i + 1}")),
            "lat": coords[i][0],
            "lon": coords[i][1],
            "alt": coords[i][2],
            "quality": qualities[i],
        }
        for i in selected_indices
    ]

    # Compute mean baseline aperture (m) of chosen RedVox array
    pair_dists = [D[i, j] for idx_a, i in enumerate(selected_indices) for j in selected_indices[idx_a + 1 :]]
    mean_aperture_m = float(np.mean(pair_dists)) if pair_dists else 0.0
    exact_bits = bits_table[exact_opt_idx]
    exact_indices = [int(i) for i in range(n) if exact_bits[i] == 1]
    exact_dists = [D[i, j] for idx_a, i in enumerate(exact_indices) for j in exact_indices[idx_a + 1 :]]
    exact_aperture_m = float(np.mean(exact_dists)) if exact_dists else 0.0

    approx_ratio = (
        round(min(1.0, mean_aperture_m / max(exact_aperture_m, 1e-6)), 4)
        if exact_aperture_m > 0
        else 1.0
    )

    return {
        "engine": engine,
        "n_qubits": n,
        "budget_k": k,
        "qaoa_layers_p": p_layers,
        "circuit_depth": circuit_depth,
        "qaoa_energy_expectation": round(float(opt.fun), 4),
        "selected_bitstring": "".join(str(int(b)) for b in chosen_bits),
        "selected_probability": round(float(final_probs[best_qaoa_idx]), 4),
        "selected_sites": selected_sites,
        "mean_array_aperture_m": round(mean_aperture_m, 2),
        "exact_optimal_aperture_m": round(exact_aperture_m, 2),
        "approximation_ratio": approx_ratio,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
