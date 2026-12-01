"""Describe drift between digest-bound, strictly aligned saved activations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mergelens.compare.metrics import cka_similarity
from mergelens.precise.storage import FLOATS, Checkpoint
from mergelens.research.io import json_object, pinned_path, text_fields

SHARED = (
    "dataset",
    "dataset_revision",
    "tokenizer_revision",
    "prompt_configuration",
    "pooling",
    "truncation",
    "hook",
)
LIMIT = 2_000_000


def _load(path: Path):
    doc = json_object(path, "mergelens.activations.v1")
    text_fields(doc, (*SHARED, "model", "model_revision", "coordinate_space"))
    samples = doc["samples"]
    if not isinstance(samples, list) or not 2 <= len(samples) <= 4096:
        raise ValueError("Require 2 to 4096 ordered sample records")
    ids = set()
    for sample in samples:
        text_fields(sample, ("id",))
        tokens = sample["token_ids"]
        if (
            sample["id"] in ids
            or not isinstance(tokens, list)
            or not tokens
            or not all(type(t) is int and t >= 0 for t in tokens)
        ):
            raise ValueError("Duplicate sample ID or missing/invalid attended token sequence")
        ids.add(sample["id"])
    artifact = doc["activations"]
    cp = Checkpoint(pinned_path(path.parent, artifact))
    t = cp.tensors[artifact["key"]]
    if (
        len(t.shape) != 2
        or not t.shape[1]
        or t.shape[0] != len(samples)
        or t.size > LIMIT
        or min(t.shape) > 2048
    ):
        raise ValueError("Activation dimensions exceed bounds or differ from the sample records")
    if (
        t.dtype not in FLOATS
        or t.info()["shape"] != artifact["shape"]
        or t.dtype != artifact["dtype"]
    ):
        raise ValueError("Activation shape/dtype declaration mismatch")
    x = t.read(0, t.size).reshape(t.shape).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite activation")
    return doc, x


def _sample_basis(x, k):
    scale = np.max(np.abs(x))
    if scale == 0:
        return None
    centered = x / scale
    centered -= centered[0].copy()
    centered -= centered.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    tol = s[0] * max(x.shape) * np.finfo(float).eps
    if k > len(s) or s[k - 1] <= tol or (k < len(s) and s[k - 1] - s[k] <= tol):
        return None
    return u[:, :k]


def compare_representations(baseline: Path, candidate: Path, *, rank: int = 2) -> dict:
    """Biased linear CKA and principal angles of centered sample-space modes."""
    if type(rank) is not int or not 1 <= rank <= 64:
        raise ValueError("Rank must be an integer between 1 and 64")
    a, x = _load(Path(baseline))
    b, y = _load(Path(candidate))
    for field in (*SHARED, "samples"):
        if a[field] != b[field]:
            raise ValueError(f"Representation alignment mismatch in {field}")
    if (
        x.shape[1] != y.shape[1]
        and a["coordinate_space"] == b["coordinate_space"] != "unregistered"
    ):
        raise ValueError("Declared common coordinate system has different widths")
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    if min(x.shape[0], max(x.shape[1], y.shape[1])) ** 2 > LIMIT:
        raise ValueError("CKA Gram workspace exceeds the 2M-element limit")
    try:
        cka = cka_similarity(xt, yt)
        control = cka_similarity(xt, torch.roll(yt, shifts=1, dims=0))
    except ValueError:
        cka = control = None
    u, v = _sample_basis(x, rank), _sample_basis(y, rank)
    angles = (
        None
        if u is None or v is None
        else np.arccos(np.clip(np.linalg.svd(u.T @ v, compute_uv=False), 0, 1)).tolist()
    )
    row_changes = None
    if a["coordinate_space"] == b["coordinate_space"] != "unregistered":
        row_changes = []
        for sample, left, right in zip(a["samples"], x, y):
            scale = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))))
            if scale:
                left, right = left / scale, right / scale
            denom = np.linalg.norm(left) + np.linalg.norm(right)
            row_changes.append(
                {
                    "id": sample["id"],
                    "symmetric_l2": float(2 * np.linalg.norm(right - left) / denom)
                    if denom
                    else 0.0,
                }
            )
    return {
        "schema_version": "mergelens.representation-drift.v1",
        "baseline": a,
        "candidate": b,
        "sample_count": x.shape[0],
        "cka": cka,
        "cka_status": "measured" if cka is not None else "undefined_constant",
        "control": {
            "method": "cyclic row shift by one; descriptive alignment contrast",
            "cka": control,
        },
        "rank": rank,
        "principal_angles_radians": angles,
        "angle_status": "measured"
        if angles is not None
        else "insufficient_rank_or_degenerate_cutoff",
        "high_dimension": max(x.shape[1], y.shape[1]) >= x.shape[0],
        "coordinate_changes": row_changes,
        "estimand": "finite saved sample set; centered sample-space modes; no population interval",
    }
