"""Exact coordinate comparison and verification of a declared recipe."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from mergelens.__about__ import __version__
from mergelens.precise.measure import measure
from mergelens.precise.storage import DTYPES, FLOATS, Checkpoint


def compare_checkpoints(
    baseline: str | Path, candidate: str | Path, *, chunk_elements: int = 65536
) -> dict:
    """Compare two immutable dense local safetensors checkpoints on CPU."""
    if type(chunk_elements) is not int or chunk_elements < 1:
        raise ValueError("chunk_elements must be a positive integer")
    a, b = Checkpoint(baseline), Checkpoint(candidate)
    return _compare_indexed(
        a, b, chunk_elements, a.identity(chunk_elements), b.identity(chunk_elements)
    )


def _compare_indexed(
    a: Checkpoint,
    b: Checkpoint,
    chunk_elements: int,
    baseline_id: dict,
    candidate_id: dict,
    *,
    collect_norms: bool = False,
) -> dict:
    from mergelens.precise.recipe import _require_dense

    for checkpoint in (a, b):
        _require_dense(checkpoint)
    rows: list[dict] = []
    for name in sorted(a.tensors.keys() | b.tensors.keys()):
        left, right = a.tensors.get(name), b.tensors.get(name)
        row: dict = {
            "name": name,
            "baseline": left.info() if left else None,
            "candidate": right.info() if right else None,
        }
        if left is None or right is None:
            row["status"] = "missing_baseline" if left is None else "missing_candidate"
        elif left.shape != right.shape:
            row["status"] = "shape_mismatch"
        elif (
            left.dtype not in DTYPES
            or right.dtype not in DTYPES
            or (left.dtype in FLOATS) != (right.dtype in FLOATS)
        ):
            row["status"] = "unsupported_dtype"
        else:
            row.update(
                measure(
                    left.read,
                    right.read,
                    left.size,
                    chunk_elements,
                    floating=left.dtype in FLOATS,
                    collect_norms=collect_norms,
                )
            )
        rows.append(row)
    counts = dict(Counter(r["status"] for r in rows))
    complete = bool(rows) and all(r.get("numerically_equal") is not None for r in rows)
    return {
        "schema_version": "mergelens.precise.v1",
        "producer_version": __version__,
        "baseline": {"role": "baseline", **baseline_id},
        "candidate": {"role": "candidate", **candidate_id},
        "settings": {
            "chunk_elements": chunk_elements,
            "estimated_block_workspace_bytes": 192 * chunk_elements,
            "arithmetic": "IEEE binary64 floating reductions on CPU; integer/bool equality in integer coordinates",
        },
        "coverage": {
            "union_tensors": len(rows),
            "status_counts": counts,
            "compared_elements": sum(
                r["baseline"]["elements"] for r in rows if r.get("numerically_equal") is not None
            ),
            "baseline_elements": sum(t.size for t in a.tensors.values()),
            "candidate_elements": sum(t.size for t in b.tensors.values()),
        },
        "status": "complete" if complete else "incomplete",
        "numerically_equal": all(r["numerically_equal"] for r in rows) if complete else None,
        "tensors": rows,
    }
