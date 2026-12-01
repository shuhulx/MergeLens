"""Spectral diagnostics of supported plain LoRA updates without forming B @ A."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from mergelens.__about__ import __version__
from mergelens.precise.measure import Sum, _scaled
from mergelens.precise.recipe import _lora_targets, _require_dense
from mergelens.precise.storage import Checkpoint, Tensor
from mergelens.series.spectrum import describe_spectrum, scaled_float
from mergelens.utils.tensor_ops import (
    MAX_ELEMENTS_FOR_SVD,
    MAX_SVD_DIMENSION,
    bounded_singular_values,
)


def _module(
    a: Tensor, b: Tensor, weight: Tensor, scale: float, chunk: int, cap: int
) -> tuple[dict, tuple[float, int] | None]:
    rank = a.shape[0]
    if max(a.size, b.size, rank**2) > cap or rank > MAX_SVD_DIMENSION or min(weight.shape) == 0:
        return {"status": "resource_limit" if min(weight.shape) else "empty"}, None
    x = a.read(0, a.size).astype("float64").reshape(a.shape)
    y = b.read(0, b.size).astype("float64").reshape(b.shape)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return {"status": "nonfinite_factors"}, None

    # Left/right multiplication by orthonormal thin Q factors preserves the
    # nonzero singular values. mode='r' avoids materializing either Q.
    x, xe = _scaled(x)
    y, ye = _scaled(y)
    sm, se = math.frexp(abs(scale))
    exponent = xe + ye + se
    try:
        rb = np.asarray(np.linalg.qr(y, mode="r"))
        ra = np.asarray(np.linalg.qr(x.T, mode="r"))
        core = rb @ ra.T
        s = bounded_singular_values(torch.from_numpy(core)).numpy() * sm
    except (np.linalg.LinAlgError, RuntimeError) as exc:
        return {"status": "decomposition_failed", "reason": str(exc)}, None

    info = describe_spectrum(s, exponent, weight.shape)
    # Relative rank measured against the largest core singular value alone
    # is unstable when factor terms nearly cancel. Record a floor expressed
    # in the scale of the two input factors (conservative descriptive policy).
    floor = (
        np.finfo(np.float64).eps
        * max(*weight.shape, rank)
        * np.linalg.norm(x)
        * np.linalg.norm(y)
        * sm
    )
    info["rank_tolerance"] = scaled_float(float(floor), exponent)
    info["rank_policy"] = "sigma > eps64 * max(out,in,r) * abs(scale) * ||A||F * ||B||F"
    info.pop("rank_relative_tolerance")
    info["numerical_rank"] = int(np.count_nonzero(s > floor))
    magnitude = float(np.linalg.norm(s))
    energy: tuple[float, int] | None = (magnitude * magnitude, 2 * exponent)
    if np.any(x) and np.any(y) and sm and info["numerical_rank"] == 0:
        info.update(
            status="below_factor_resolution",
            energy_status="below_factor_resolution",
            singular_energy_fractions_top=None,
        )
        energy = None
    # The base norm is a separate optional denominator. The update spectrum
    # remains defined if base coordinates are nonfinite.
    base_norm = Sum()
    for start in range(0, weight.size, chunk):
        data = weight.read(start, min(weight.size, start + chunk)).astype("float64")
        if not np.isfinite(data).all():
            info.update(relative_to_base_frobenius=None, base_norm_status="nonfinite")
            break
        scaled, e = _scaled(data)
        base_norm.add(float(np.sum(scaled**2)), 2 * e)
    else:
        m, e = base_norm.root()
        ratio = scaled_float(magnitude / m, exponent - e) if m else None
        info.update(
            relative_to_base_frobenius=ratio,
            base_norm_status="zero"
            if not m
            else "numerical_range"
            if ratio is None
            else "measured",
        )
    info["factor_elements"] = a.size + b.size
    info["core_shape"] = list(core.shape)
    return info, energy


def inspect_adapter(
    base_path: str | Path,
    adapter_dir: str | Path,
    *,
    module_contract: str,
    chunk_elements: int = 65536,
    factor_elements: int = MAX_ELEMENTS_FOR_SVD,
) -> dict:
    """Inspect the mathematical effective update (alpha/r) B A before merge rounding."""
    if (
        type(chunk_elements) is not int
        or chunk_elements < 1
        or type(factor_elements) is not int
        or not 1 <= factor_elements <= MAX_ELEMENTS_FOR_SVD
    ):
        raise ValueError(
            f"Positive chunk_elements and factor_elements in [1, {MAX_ELEMENTS_FOR_SVD}] required"
        )
    base = Checkpoint(base_path)
    directory = Path(adapter_dir)
    adapter = Checkpoint(directory / "adapter_model.safetensors")
    cfg = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    result: dict = {
        "schema_version": "mergelens.adapter.v1",
        "producer_version": __version__,
        "base": base.identity(chunk_elements),
        "adapter": adapter.identity(chunk_elements),
        "adapter_config": cfg,
        "settings": {
            "module_contract": module_contract,
            "chunk_elements": chunk_elements,
            "factor_elements": factor_elements,
            "method": "thin QR of B and A.T; SVD of R_B @ R_A.T in float64; pre-rounding update",
        },
        "modules": [],
    }
    try:
        if module_contract != "untied_torch_linear":
            raise ValueError(
                "Declare module_contract untied_torch_linear for dense, unshared nn.Linear weights"
            )
        _require_dense(base)
        targets, scale = _lora_targets(base, adapter, cfg)
    except ValueError as exc:
        result.update(status="unsupported", reason=str(exc))
        return result
    total = Sum()
    energies = []
    rows = []
    for name, (a, b) in sorted(targets.items()):
        weight = base.tensors[name]
        info, energy = _module(a, b, weight, scale, chunk_elements, factor_elements)
        rows.append({"name": name, "shape": list(weight.shape), "factor_rank": a.shape[0], **info})
        energies.append(energy)
        if energy is not None:
            total.add(*energy)
    complete = all(e is not None for e in energies)
    for row, energy in zip(rows, energies):
        row["module_energy_fraction"] = (
            scaled_float(energy[0] / total.m, energy[1] - total.e)
            if complete and energy is not None and total.m
            else None
        )
    norm, ex = total.root()
    result.update(
        status="complete" if complete else "partial",
        scale=scale,
        modules=rows,
        total_update_frobenius=scaled_float(norm, ex) if complete else None,
        contribution_status="partial_coverage"
        if not complete
        else "zero_update"
        if not total.m
        else "measured",
    )
    return result
