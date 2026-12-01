"""Ordered changes between local checkpoints in user-supplied order."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from mergelens.__about__ import __version__
from mergelens.compare.loader import transformer_block_name
from mergelens.precise import _compare_indexed
from mergelens.precise.measure import Sum
from mergelens.precise.storage import Checkpoint
from mergelens.series.spectrum import delta_spectrum, scaled_float
from mergelens.utils.tensor_ops import MAX_ELEMENTS_FOR_SVD


def _group(rows: list[dict]) -> dict:
    sums = {k: Sum() for k in ("baseline", "candidate", "delta")}
    floats = 0
    changed = 0
    compared = 0
    for row in rows:
        if row.get("numerically_equal") is not None:
            changed += row["changed_count"]
            compared += row["baseline"]["elements"]
        scaled = row.get("scaled_l2_norms")
        if scaled is not None:
            floats += row["baseline"]["elements"]
            for key, acc in sums.items():
                m, e = scaled[key]
                acc.add(m * m, e * 2)
    (am, ae), (bm, be), (dm, de) = (sums[k].root() for k in ("baseline", "candidate", "delta"))
    normalized = None
    distance = None
    if floats:
        distance = scaled_float(dm, de)
        if not am or not bm:
            normalized = 2.0 if am or bm else 0.0
        else:
            exponent = max(ae, be)
            denominator = math.ldexp(am, ae - exponent) + math.ldexp(bm, be - exponent)
            normalized = scaled_float(2 * dm / denominator, de - exponent)
    return {
        "union_tensors": len(rows),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "baseline_elements": sum(r["baseline"]["elements"] for r in rows if r["baseline"]),
        "candidate_elements": sum(r["candidate"]["elements"] for r in rows if r["candidate"]),
        "compared_elements": compared,
        "changed_count": changed if compared else None,
        "changed_fraction": changed / compared if compared else None,
        "displacement_elements": floats,
        "displacement_status": "unavailable"
        if not floats
        else "numerical_range"
        if normalized is None or distance is None
        else "measured",
        "delta_l2": distance,
        "normalized_l2": normalized,
    }


def analyze_series(
    paths: Sequence[str | Path],
    *,
    labels: Sequence[str] | None = None,
    chunk_elements: int = 65536,
    spectral_elements: int = 16384,
    spectral_keys: Sequence[str] | None = None,
) -> dict:
    """Compare each adjacent pair and each later snapshot to the first, once per edge."""
    if isinstance(paths, (str, bytes)) or len(paths) < 2:
        raise ValueError("Provide at least two checkpoint paths in the intended order")
    if labels is None:
        labels = [f"{i}: {Path(p).name}" for i, p in enumerate(paths)]
    if (
        isinstance(labels, str)
        or len(labels) != len(paths)
        or not all(isinstance(label, str) and label.strip() for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Provide one distinct, nonempty label per checkpoint")
    if type(chunk_elements) is not int or chunk_elements < 1:
        raise ValueError("chunk_elements must be a positive integer")
    if type(spectral_elements) is not int or not 0 <= spectral_elements <= MAX_ELEMENTS_FOR_SVD:
        raise ValueError(f"spectral_elements must be in [0, {MAX_ELEMENTS_FOR_SVD}]")
    if isinstance(spectral_keys, str):
        raise ValueError("Pass spectral_keys as a sequence of exact tensor names")
    keys = set(spectral_keys or [])
    cps = [Checkpoint(p) for p in paths]
    if keys and (missing := keys - set().union(*(c.tensors.keys() for c in cps))):
        raise ValueError("Unknown spectral keys: " + ", ".join(sorted(missing)))
    ids = [cp.identity(chunk_elements) for cp in cps]
    edges = []
    for end in range(1, len(paths)):
        for start in dict.fromkeys((end - 1, 0)):
            a, b = cps[start], cps[end]
            pair = _compare_indexed(a, b, chunk_elements, ids[start], ids[end], collect_norms=True)
            rows = pair["tensors"]
            groups: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                name = row["name"]
                layer = transformer_block_name(name)
                groups[layer or "(outside recognized blocks)"].append(row)
                if not spectral_elements or (keys and name not in keys):
                    row["spectrum"] = {"status": "not_requested"}
                elif "scaled_l2_norms" not in row:
                    row["spectrum"] = {"status": "unavailable", "reason": row["status"]}
                else:
                    row["spectrum"] = delta_spectrum(
                        a.tensors[name], b.tensors[name], spectral_elements
                    )
            roles = []
            if start == end - 1:
                roles.append("incremental")
            if start == 0:
                roles.append("cumulative")
            edges.append(
                {
                    "from_index": start,
                    "to_index": end,
                    "roles": roles,
                    "status": pair["status"],
                    "coverage": pair["coverage"],
                    "summary": _group(rows),
                    "spectral_status_counts": dict(Counter(r["spectrum"]["status"] for r in rows)),
                    "layers": {k: _group(v) for k, v in groups.items()},
                    "tensors": rows,
                }
            )
    return {
        "schema_version": "mergelens.series.v1",
        "producer_version": __version__,
        "checkpoints": [{**info, "index": i, "label": labels[i]} for i, info in enumerate(ids)],
        "settings": {
            "chunk_elements": chunk_elements,
            "spectral_elements": spectral_elements,
            "spectral_keys": sorted(keys),
            "order": "caller supplied",
        },
        "comparisons": edges,
    }
