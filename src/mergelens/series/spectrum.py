"""Bounded exact CPU spectra of parameter changes and plain low-rank products."""

from __future__ import annotations

import math

import numpy as np
import torch

from mergelens.precise.measure import _deltas
from mergelens.precise.storage import Tensor
from mergelens.utils.tensor_ops import (
    MAX_ELEMENTS_FOR_SVD,
    MAX_SVD_DIMENSION,
    bounded_singular_values,
)


def scaled_float(value: float, exponent: int) -> float | None:
    """Restore a scaled nonnegative value, preserving an explicit range failure."""
    try:
        result = math.ldexp(value, exponent)
    except OverflowError:
        return None
    return None if not math.isfinite(result) or (result == 0 and value != 0) else result


def describe_spectrum(
    s: np.ndarray, exponent: int, shape: tuple[int, ...], *, top: int = 10
) -> dict:
    """Summarize s * 2**exponent for the original matrix dimensions."""
    largest = float(s[0]) if s.size else 0.0
    normalized = s / largest if largest else np.zeros_like(s)
    energy = float(normalized @ normalized)
    threshold = max(shape) * np.finfo(np.float64).eps
    relative = normalized[:top] ** 2 / energy if energy else None
    absolute = [scaled_float(float(v), exponent) for v in s[:top]]
    magnitude = scaled_float(largest * math.sqrt(energy), exponent)
    return {
        "status": "measured"
        if magnitude is not None and None not in absolute
        else "numerical_range",
        "frobenius_norm": magnitude,
        "numerical_rank": int(np.count_nonzero(normalized > threshold)),
        "rank_relative_tolerance": float(threshold),
        "singular_values_top": absolute,
        "singular_energy_fractions_top": relative.tolist() if relative is not None else None,
        "energy_status": "measured" if energy else "zero_update",
        "singular_value_count": min(shape),
        "retained_values": len(absolute),
    }


def delta_spectrum(a: Tensor, b: Tensor, cap: int) -> dict:
    if len(a.shape) != 2 or min(a.shape) == 0:
        return {"status": "not_matrix"}
    if a.size > cap or a.size > MAX_ELEMENTS_FOR_SVD or min(a.shape) > MAX_SVD_DIMENSION:
        return {"status": "resource_limit"}
    # Each materialized matrix is independently within the bounded SVD policy.
    x = a.read(0, a.size).astype("float64", copy=False)
    y = b.read(0, b.size).astype("float64", copy=False)
    delta, exponent = _deltas(x, y)
    if np.any((x != y) & (delta == 0)):
        return {
            "status": "numerical_range",
            "reason": "A nonzero update coordinate vanished during binary64 scaling.",
        }
    try:
        vals = bounded_singular_values(torch.from_numpy(delta.reshape(a.shape))).numpy()
    except RuntimeError as exc:
        return {"status": "decomposition_failed", "reason": str(exc)}
    return describe_spectrum(vals, exponent, a.shape)
