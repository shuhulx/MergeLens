"""Geometry of two declared affine maps on the same finite set of vectors."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np


def _operator(mapping, width):
    a = np.asarray(mapping["matrix"], dtype=np.float64)
    b = np.asarray(mapping["offset"], dtype=np.float64)
    if (
        a.shape != (width, width)
        or b.shape != (width,)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected a finite square matrix and matching offset")
    return a, b


def _summary(a, b, x):
    y = x @ a.T + b
    sv = np.linalg.svd(a, compute_uv=False)
    tol = 64 * np.finfo(float).eps * len(sv) * max(1.0, float(sv[0]))
    return {
        "singular_values": sv.tolist(),
        "operator_norm": float(sv[0]),
        "expanding_modes": int(sum(sv > 1 + tol)),
        "contracting_modes": int(sum(sv < 1 - tol)),
        "unit_modes": int(sum(np.abs(sv - 1) <= tol)),
        "mode_comparison_tolerance": float(tol),
        "sample_displacement": np.linalg.norm(y - x, axis=1).tolist(),
    }, y


def analyze_operators(path: str | Path) -> dict:
    """Apply y = Ax + b analytically to supplied observations and compare both orders."""
    path = Path(path)
    if path.stat().st_size > 8_388_608:
        raise ValueError("Affine geometry input exceeds 8 MiB")
    raw = path.read_bytes()
    spec = json.loads(raw)
    if spec.get("schema_version") != "mergelens.affine-study.v1":
        raise ValueError("Expected affine-study.v1")
    ids = spec["sample_ids"]
    x = np.asarray(spec["samples"], dtype=np.float64)
    if (
        x.ndim != 2
        or not 0 < x.shape[1] <= 256
        or not 0 < len(x) <= 8192
        or not np.isfinite(x).all()
        or len(ids) != len(x)
        or len(set(ids)) != len(x)
        or not all(isinstance(s, str) and s for s in ids)
    ):
        raise ValueError(
            "Expected finite samples with unique IDs, at most 8192 rows and 256 features"
        )
    a, b = _operator(spec["intervention"], x.shape[1])
    c, d = _operator(spec["control"], x.shape[1])
    if not spec.get("hook") or not spec.get("model") or not spec.get("interpretation"):
        raise ValueError("Declare the model, hook and intended comparison")
    with np.errstate(over="raise", invalid="raise"):
        try:
            intervention, y = _summary(a, b, x)
            control, z = _summary(c, d, x)
            followed_by_control = y @ c.T + d
            followed_by_intervention = z @ a.T + b
            operator_order = float(np.linalg.norm(c @ a - a @ c, ord=2))
            offset_order = float(np.linalg.norm(c @ b + d - (a @ d + b)))
            order_by_sample = np.linalg.norm(
                followed_by_control - followed_by_intervention, axis=1
            ).tolist()
            distance = np.linalg.norm(y - z, axis=1).tolist()
            joint = None
            # For zero-offset orthogonal projectors the joint projector maps onto the
            # intersection of ranges, the null space of the stacked residual maps.
            tol = 64 * np.finfo(float).eps * x.shape[1]
            if (
                all(
                    np.allclose(m, m.T, atol=tol, rtol=0)
                    and np.allclose(m @ m, m, atol=tol, rtol=0)
                    for m in (a, c)
                )
                and not np.any(b)
                and not np.any(d)
            ):
                identity = np.eye(x.shape[1])
                _, s, vt = np.linalg.svd(
                    np.vstack((identity - a, identity - c)), full_matrices=False
                )
                basis = vt[s <= tol]
                projected = x @ basis.T @ basis
                joint = {
                    "intersection_dimension": len(basis),
                    "absolute_tolerance": float(tol),
                    "difference_from_intervention_then_control": np.linalg.norm(
                        projected - followed_by_control, axis=1
                    ).tolist(),
                    "difference_from_control_then_intervention": np.linalg.norm(
                        projected - followed_by_intervention, axis=1
                    ).tolist(),
                }
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError(
                "Affine measurement exceeded numerical range or decomposition failed"
            ) from exc
    binding = spec.get("model_weight_sha256")
    if binding is not None and (
        not isinstance(binding, str) or not re.fullmatch("[0-9a-f]{64}", binding)
    ):
        raise ValueError("Expected a lowercase weight-content SHA-256")
    operator_hashes = {}
    for role in ("control", "intervention"):
        obj = {key: spec[role][key] for key in ("matrix", "offset")}
        operator_hashes[role] = hashlib.sha256(
            json.dumps(
                obj,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode()
        ).hexdigest()
    result = {
        "operator_sha256": operator_hashes,
        "model_weight_sha256": binding,
        "schema_version": "mergelens.affine-geometry.v1",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "sample_ids": ids,
        "model": spec["model"],
        "hook": spec["hook"],
        "intervention": intervention,
        "control": control,
        "between_outputs_l2": distance,
        "linear_commutator_norm": operator_order,
        "composition_offset_difference_l2": offset_order,
        "order_difference_l2": order_by_sample,
        "joint_projection": joint,
        "scope": "Geometry on supplied vectors. Behavioural outcomes require separately measured records.",
    }
    json.dumps(result, allow_nan=False)
    return result
