"""Check a supplied floating-point conversion contract in bounded blocks."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mergelens.__about__ import __version__
from mergelens.compare.loader import transformer_block_name
from mergelens.precise.measure import measure
from mergelens.precise.recipe import _require_dense
from mergelens.precise.storage import Checkpoint
from mergelens.series import _group

PAIRS = {("F64", "F32"), ("F32", "F16"), ("F32", "BF16")}


def _rounded(values: np.ndarray, target: str) -> np.ndarray:
    """Round ties to even. BF16 is returned losslessly widened to binary32."""
    with np.errstate(over="ignore", invalid="ignore"):
        if target != "BF16":
            return values.astype("<f4" if target == "F32" else "<f2")
        bits = np.asarray(values, dtype="<f4").view("<u4")
        lsb = (bits >> 16) & 1
        rounded = ((bits + 0x7FFF + lsb) & np.uint32(0xFFFF0000)).view("<f4")
        return np.where(np.isfinite(values), rounded, values)


def verify_conversion(
    source: str | Path, candidate: str | Path, *, chunk_elements: int = 65536
) -> dict:
    """Compare a stored candidate to ordinary elementwise rounding of a source."""
    if type(chunk_elements) is not int or chunk_elements < 1:
        raise ValueError("chunk_elements must be a positive integer")
    a, b = Checkpoint(source), Checkpoint(candidate)
    for cp in (a, b):
        _require_dense(cp)
    rows = []
    layers = defaultdict(list)
    for key in sorted(a.tensors.keys() | b.tensors.keys()):
        x, y = a.tensors.get(key), b.tensors.get(key)
        row: dict = {
            "name": key,
            "baseline": x.info() if x else None,
            "candidate": y.info() if y else None,
        }
        if x is None or y is None:
            row["status"] = "missing_source" if x is None else "missing_candidate"
        elif x.shape != y.shape:
            row["status"] = "shape_mismatch"
        elif (x.dtype, y.dtype) not in PAIRS:
            row["status"] = "unsupported_conversion"
        else:
            reader, target = x.read, y.dtype

            def expected(start: int, stop: int, reader=reader, dtype=target) -> np.ndarray:
                return _rounded(reader(start, stop), dtype)

            row.update(
                measure(expected, y.read, x.size, chunk_elements, floating=True, collect_norms=True)
            )
            if row.get("numerically_equal") is not None:
                changed = 0
                # Both arrays carry the target dtype (BF16 is bit-exactly widened).
                for start in range(0, x.size, chunk_elements):
                    stop = min(x.size, start + chunk_elements)
                    e, actual = expected(start, stop), y.read(start, stop)
                    dtype = f"<u{actual.dtype.itemsize}"
                    changed += int(np.count_nonzero(e.view(dtype) != actual.view(dtype)))
                row["bit_mismatches"] = changed
        rows.append(row)
        layers[transformer_block_name(key) or "(outside recognized blocks)"].append(row)
    complete = bool(rows) and all("bit_mismatches" in r for r in rows)
    mismatch = any(r.get("bit_mismatches", 0) for r in rows)
    return {
        "schema_version": "mergelens.conversion.v1",
        "producer_version": __version__,
        "source": {"role": "source", **a.identity(chunk_elements)},
        "candidate": {"role": "candidate", **b.identity(chunk_elements)},
        "status": "incomplete" if not complete else "mismatch" if mismatch else "match",
        "message": "Residuals compare the candidate with round-to-nearest-even conversion of the supplied source. Nonfinite operands and results are outside scope.",
        "coverage": {
            "union_tensors": len(rows),
            "status_counts": dict(Counter(r["status"] for r in rows)),
        },
        "layers": {key: _group(value) for key, value in layers.items()},
        "tensors": rows,
    }
