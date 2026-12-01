"""Two-pass coordinate measurements with power-of-two scaled reductions."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

Read = Callable[[int, int], np.ndarray]


class Sum:
    """Sum of nonnegative block totals stored as mantissa times 2**exponent."""

    def __init__(self) -> None:
        self.m = 0.0
        self.e = 0
        self.correction = 0.0

    def add(self, value: float, exponent: int) -> None:
        if not value:
            return
        mantissa, adjust = math.frexp(value)
        exponent += adjust
        if exponent > self.e or not self.m:
            self.m = math.ldexp(self.m, self.e - exponent)
            self.correction = math.ldexp(self.correction, self.e - exponent)
            self.e = exponent
        increment = math.ldexp(mantissa, exponent - self.e) - self.correction
        total = self.m + increment
        self.correction = (total - self.m) - increment
        self.m = total

    def root(self) -> tuple[float, int]:
        return math.sqrt(math.ldexp(self.m, self.e % 2)), self.e // 2


def _scaled(values: np.ndarray) -> tuple[np.ndarray, int]:
    maximum = float(np.max(np.abs(values)))
    _, exponent = math.frexp(maximum)
    return np.ldexp(values, -exponent), exponent


def _deltas(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int]:
    # Preserve tiny residuals beside large equal coordinates. Only rescale the
    # operands first if subtraction itself overflows in binary64.
    with np.errstate(over="ignore"):
        delta = b - a
    if np.isfinite(delta).all():
        return _scaled(delta)
    delta, exponent = _scaled(b / 2 - a / 2)
    return delta, exponent + 1


def _exact_integer_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.dtype.kind == "i" and b.dtype.kind == "u":
        return np.asarray((a >= 0) & (a.astype("<u8") == b))
    if b.dtype.kind == "i" and a.dtype.kind == "u":
        return np.asarray((b >= 0) & (b.astype("<u8") == a))
    return np.asarray(a == b)


def measure(
    first: Read,
    second: Read,
    size: int,
    chunk: int,
    *,
    floating: bool,
    tolerance: tuple[float, float] | None = None,
    collect_norms: bool = False,
) -> dict:
    out: dict = {
        "status": "measured",
        "changed_count": 0,
        "changed_fraction": None,
        "numerically_equal": None,
        "max_abs": None,
        "delta_l1": None,
        "delta_l2": None,
        "normalized_l2": None,
        "cosine": None,
        "cosine_deficit": None,
        "angle_status": "unavailable",
        "range_fields": [],
    }
    if size == 0:
        out.update(status="empty", numerically_equal=True)
        return out
    norms = [Sum(), Sum()]
    squared, l1 = Sum(), Sum()
    max_delta = (0, 0.0)
    violations = 0
    nonfinite = 0
    for start in range(0, size, chunk):
        stop = min(start + chunk, size)
        a, b = first(start, stop), second(start, stop)
        if not floating:
            out["changed_count"] += int(np.count_nonzero(~_exact_integer_equal(a, b)))
            continue
        a, b = a.astype("float64", copy=False), b.astype("float64", copy=False)
        finite = np.isfinite(a) & np.isfinite(b)
        nonfinite += int(np.count_nonzero(~finite))
        if not finite.all():
            continue
        out["changed_count"] += int(np.count_nonzero(a != b))
        for acc, values in zip(norms, (a, b)):
            scaled, ex = _scaled(values)
            acc.add(float(np.sum(scaled * scaled)), 2 * ex)
        delta, ex = _deltas(a, b)
        maximum = float(np.max(np.abs(delta)))
        if maximum and (not max_delta[1] or (ex, maximum) > max_delta):
            max_delta = (ex, maximum)
        l1.add(float(np.sum(np.abs(delta))), ex)
        squared.add(float(np.sum(delta * delta)), 2 * ex)
        if tolerance is not None:
            atol, rtol = tolerance
            if atol == 0 and rtol == 0:
                violations += int(np.count_nonzero(a != b))
            else:
                # Per-coordinate power of two scaling, preserving relative
                # comparisons even when the tolerance or residual exceeds DBL_MAX.
                _, e = np.frexp(np.maximum(np.maximum(np.abs(a), np.abs(b)), atol))
                aa, bb = np.ldexp(a, -e), np.ldexp(b, -e)
                with np.errstate(over="ignore"):
                    allowed = np.ldexp(np.full_like(aa, atol), -e) + rtol * np.abs(aa)
                violations += int(np.count_nonzero(np.abs(aa - bb) > allowed))
    if nonfinite:
        out.update(status="nonfinite", changed_count=None, nonfinite_coordinates=nonfinite)
        return out
    out.update(
        numerically_equal=out["changed_count"] == 0, changed_fraction=out["changed_count"] / size
    )
    if not floating:
        out.update(status="exact_only", angle_status="unsupported_dtype")
        return out
    if tolerance is not None:
        out["outside_tolerance_count"] = violations

    def quantity(key: str, m: float, e: int) -> None:
        try:
            value = math.ldexp(m, e)
        except OverflowError:
            value = math.inf
        if not math.isfinite(value) or (m and value == 0):
            out["range_fields"].append(key)
            out["status"] = "numerical_range"
        else:
            out[key] = value

    quantity("max_abs", max_delta[1], max_delta[0])
    quantity("delta_l1", l1.m, l1.e)
    dm, de = squared.root()
    quantity("delta_l2", dm, de)
    (am, ae), (bm, be) = (acc.root() for acc in norms)
    if collect_norms:
        # Unrounded, base-two scaled L2 norms allow concatenating tensors even
        # when the individual norms cannot be represented directly in JSON.
        out["scaled_l2_norms"] = {"baseline": [am, ae], "candidate": [bm, be], "delta": [dm, de]}
    if not am or not bm:
        out["angle_status"] = "both_zero_norm" if not am and not bm else "one_zero_norm"
        out["normalized_l2"] = 0.0 if not am and not bm else 2.0
        return out
    common_exp = max(ae, be)
    denom = math.ldexp(am, ae - common_exp) + math.ldexp(bm, be - common_exp)
    quantity("normalized_l2", 2 * dm / denom, de - common_exp)
    angular = Sum()
    lost_coordinate = False
    for start in range(0, size, chunk):
        stop = min(start + chunk, size)
        a = first(start, stop).astype("float64", copy=False)
        b = second(start, stop).astype("float64", copy=False)
        au = np.ldexp(a, -ae) / am
        bu = np.ldexp(b, -be) / bm
        lost_coordinate |= bool(np.any((au == 0) & (a != 0)) or np.any((bu == 0) & (b != 0)))
        d, exp = _scaled(au - bu)
        angular.add(float(np.sum(d * d)), 2 * exp)
    if angular.m == 0 and lost_coordinate and out["changed_count"]:
        out["status"] = "numerical_range"
        out["angle_status"] = "numerical_range"
        out["range_fields"].append("cosine_deficit")
        return out
    quantity("cosine_deficit", angular.m, angular.e - 1)
    if out["cosine_deficit"] is not None:
        out["cosine_deficit"] = min(2.0, out["cosine_deficit"])
        out["cosine"] = 1 - out["cosine_deficit"]
        out["angle_status"] = "measured"
    else:
        out["angle_status"] = "numerical_range"
    return out
