"""Bounded decoder-norm inspection of standard SAE Lens artifacts."""

import json
from pathlib import Path

import numpy as np

from mergelens.bundle import _read
from mergelens.precise.storage import Checkpoint


def inspect_sae(directory: Path, *, features: list[int]) -> dict:
    """Read selected decoder rows; feature numbers are local to one dictionary."""
    root = Path(directory)
    if (
        not features
        or len(features) > 256
        or len(set(features)) != len(features)
        or not all(type(i) is int and i >= 0 for i in features)
    ):
        raise ValueError("Supply 1-256 distinct nonnegative feature indices")
    cfg, config_digest = _read(root / "cfg.json")
    legacy = (
        "architecture" not in cfg
        and cfg.get("model_name") == "gpt2-small"
        and cfg.get("hook_point", "").endswith(".hook_resid_pre")
    )
    if cfg.get("architecture") != "standard" and not legacy:
        raise ValueError("Only SAE Lens standard architecture is supported")
    cp = Checkpoint(root / "sae_weights.safetensors")
    decoder = cp.tensors["W_dec"]
    if decoder.shape != (cfg["d_sae"], cfg["d_in"]) or decoder.dtype not in {"F16", "F32", "BF16"}:
        raise ValueError("Decoder shape or dtype differs from supported SAE Lens layout")
    n, d = decoder.shape
    if not 0 < d <= 16384 or max(features) >= n:
        raise ValueError("Selected feature or decoder width exceeds supported bounds")
    vectors = np.stack([decoder.read(i * d, (i + 1) * d).astype(float) for i in features])
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite decoder row")
    norms = np.linalg.norm(vectors, axis=1)
    pairs = []
    for j, i in enumerate(features):
        for k in range(j):
            denom = norms[j] * norms[k]
            pairs.append(
                {
                    "features": [features[k], i],
                    "cosine": float(np.clip(vectors[j] @ vectors[k] / denom, -1, 1))
                    if denom
                    else None,
                }
            )
    return {
        "schema_version": "mergelens.sae-decoder.v1",
        "format": "SAE Lens standard W_dec [d_sae,d_in]",
        "configuration_sha256": config_digest,
        "hook": cfg.get("hook_point", cfg.get("hook_name")),
        "weights": cp.identity(65536),
        "dimension": d,
        "feature_count": n,
        "rows": [{"feature": i, "l2": float(v)} for i, v in zip(features, norms)],
        "within_dictionary_pairs": pairs,
    }
