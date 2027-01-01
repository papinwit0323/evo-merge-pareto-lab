"""Pure-NumPy model merging operators: Linear, SLERP, TIES, DARE, and Layer-Wise Genome."""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def map_key_to_gene_idx(param_name: str, num_layers: int = 28, num_blocks: int = 7) -> int:
    """Map a Qwen2 state-dict key to genome gene index in ``[0, num_blocks]``.

    - Gene ``0``: embeddings / final norm / ``lm_head``
    - Genes ``1..num_blocks``: transformer layer blocks partitioned evenly across ``num_layers``.
    """
    m = _LAYER_RE.search(param_name)
    if m is None:
        return 0
    layer_idx = int(m.group(1))
    layer_idx = max(0, min(num_layers - 1, layer_idx))
    block = (layer_idx * num_blocks) // num_layers
    return 1 + max(0, min(num_blocks - 1, block))


def linear_merge_array(fast: np.ndarray, slow: np.ndarray, alpha_slow: float) -> np.ndarray:
    """Blend ``(1 - alpha_slow) * fast + alpha_slow * slow``."""
    t = float(alpha_slow)
    return ((1.0 - t) * fast.astype(np.float32) + t * slow.astype(np.float32)).astype(np.float32)


def slerp_merge_array(
    fast: np.ndarray,
    slow: np.ndarray,
    alpha_slow: float,
    *,
    dot_threshold: float = 0.9995,
) -> np.ndarray:
    """Spherical linear interpolation with safe collinear & zero-norm fallback to Linear."""
    v0 = fast.astype(np.float32)
    v1 = slow.astype(np.float32)
    t = float(alpha_slow)
    if t <= 0.0:
        return v0.copy()
    if t >= 1.0:
        return v1.copy()

    n0 = float(np.linalg.norm(v0))
    n1 = float(np.linalg.norm(v1))
    if n0 < 1e-12 or n1 < 1e-12:
        return linear_merge_array(v0, v1, t)

    dot = float(np.sum((v0 / n0) * (v1 / n1), dtype=np.float64))
    dot = max(-1.0, min(1.0, dot))
    if abs(dot) > dot_threshold:
        return linear_merge_array(v0, v1, t)

    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    if abs(sin_theta_0) < 1e-8:
        return linear_merge_array(v0, v1, t)

    theta_t = theta_0 * t
    w0 = math.sin(theta_0 - theta_t) / sin_theta_0
    w1 = math.sin(theta_t) / sin_theta_0
    # Match exact interpolated magnitude along the arc
    target_norm = (1.0 - t) * n0 + t * n1
    merged_dir = w0 * (v0 / n0) + w1 * (v1 / n1)
    m_norm = float(np.linalg.norm(merged_dir))
    if m_norm < 1e-12:
        return linear_merge_array(v0, v1, t)
    return (merged_dir * (target_norm / m_norm)).astype(np.float32)


def ties_merge_array(
    base: np.ndarray,
    fast: np.ndarray,
    slow: np.ndarray,
    *,
    weight_slow: float = 0.6,
    density: float = 0.5,
) -> np.ndarray:
    """Exact TIES-Merging (Trim -> Elect Sign -> Disjoint Weighted Mean) for 2 task vectors."""
    b = base.astype(np.float32)
    tau_f = fast.astype(np.float32) - b
    tau_s = slow.astype(np.float32) - b

    def _trim(tau: np.ndarray) -> np.ndarray:
        if density >= 1.0:
            return tau
        if density <= 0.0:
            return np.zeros_like(tau)
        flat = np.abs(tau).ravel()
        k = max(1, int(math.ceil(flat.size * density)))
        if k >= flat.size:
            return tau
        thresh = float(np.partition(flat, flat.size - k)[flat.size - k])
        return np.where(np.abs(tau) >= thresh, tau, 0.0).astype(np.float32)

    tf = _trim(tau_f)
    ts = _trim(tau_s)

    ws = float(weight_slow)
    wf = 1.0 - ws
    weighted_sum = wf * tf + ws * ts
    elected_sign = np.sign(weighted_sum)

    agree_f = (np.sign(tf) == elected_sign) & (tf != 0.0)
    agree_s = (np.sign(ts) == elected_sign) & (ts != 0.0)

    num = np.where(agree_f, wf * tf, 0.0) + np.where(agree_s, ws * ts, 0.0)
    den = np.where(agree_f, wf, 0.0) + np.where(agree_s, ws, 0.0)
    merged_tau = np.where(den > 0.0, num / np.maximum(den, 1e-12), 0.0)
    return (b + merged_tau).astype(np.float32)


def dare_merge_array(
    base: np.ndarray,
    fast: np.ndarray,
    slow: np.ndarray,
    *,
    weight_slow: float = 0.6,
    drop_rate: float = 0.3,
    seed: int = 42,
) -> np.ndarray:
    """DARE-Linear merging: randomly drops task-vector entries and rescales by ``1 / (1 - drop_rate)``."""
    if not (0.0 <= float(drop_rate) < 1.0):
        raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate!r}")
    b = base.astype(np.float32)
    tau_f = fast.astype(np.float32) - b
    tau_s = slow.astype(np.float32) - b
    rng = np.random.default_rng(seed)
    scale = 1.0 / (1.0 - float(drop_rate)) if drop_rate > 0.0 else 1.0

    keep_f = (rng.random(tau_f.shape, dtype=np.float32) >= drop_rate).astype(np.float32)
    keep_s = (rng.random(tau_s.shape, dtype=np.float32) >= drop_rate).astype(np.float32)
    ws = float(weight_slow)
    merged_tau = (1.0 - ws) * (tau_f * keep_f * scale) + ws * (tau_s * keep_s * scale)
    return (b + merged_tau).astype(np.float32)


def apply_genome_layer_weights(
    param_name: str,
    fast: np.ndarray,
    slow: np.ndarray,
    genome: Sequence[float],
    *,
    num_layers: int = 28,
    num_blocks: int = 7,
    mode: str = "slerp",
) -> np.ndarray:
    """Merge one parameter tensor using its assigned gene weight from ``genome``."""
    if len(genome) != num_blocks + 1:
        raise ValueError(f"Expected genome length {num_blocks + 1}, got {len(genome)}")
    g_idx = map_key_to_gene_idx(param_name, num_layers=num_layers, num_blocks=num_blocks)
    alpha = max(0.0, min(1.0, float(genome[g_idx])))
    if mode == "linear":
        return linear_merge_array(fast, slow, alpha)
    if mode == "slerp":
        return slerp_merge_array(fast, slow, alpha)
    raise ValueError(f"Unknown genome blend mode: {mode!r}")
