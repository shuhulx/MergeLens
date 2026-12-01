"""Evaluate fixed rankings against separately measured nonnegative inspection yields."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np


def _load(path, schema):
    if Path(path).stat().st_size > 8_388_608:
        raise ValueError("Inspection inputs must fit within 8 MiB")
    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    if obj.get("schema_version") != schema:
        raise ValueError(f"Expected {schema}")
    return obj, hashlib.sha256(raw).hexdigest()


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("A finite numeric measurement is required")
    return value


def _index(rows):
    indexed = {}
    for row in rows:
        key = (row["condition"], row["id"])
        if not all(isinstance(v, str) and v for v in key) or key in indexed:
            raise ValueError("Missing or duplicate condition/module identity")
        indexed[key] = row
    return indexed


def _depth_order(rows):
    # Repeatedly split the largest remaining depth gap, starting at its midpoint.
    ordered = sorted(rows, key=lambda k: (rows[k]["depth"], k))
    queue = [ordered]
    result = []
    while queue:
        group = queue.pop(0)
        mid = (len(group) - 1) // 2
        result.append(group[mid])
        queue.extend(part for part in (group[:mid], group[mid + 1 :]) if part)
    return result


def _curve(order, values, costs, budgets):
    total = math.fsum(values.values())
    points = []
    for budget in budgets:
        used = 0
        inspected = []
        for key in order:
            if used + costs[key] <= budget:
                inspected.append(key)
                used += costs[key]
        captured = math.fsum(values[k] for k in inspected)
        points.append(
            dict(
                budget=budget,
                spent=used,
                inspected=inspected,
                captured=captured,
                fraction=captured / total if total else None,
            )
        )
    return points


def _rank_vector(scores, ids):
    # Average ranks for ties. Correlation is undefined for a constant ranking.
    vals = [scores[k] for k in ids]
    return np.array([sum(x > v for x in vals) + (sum(x == v for x in vals) + 1) / 2 for v in vals])


def _correlation(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_rankings(structural: str | Path, outcomes: str | Path) -> dict:
    """Compare prespecified descending scores on a common, complete inspection roster."""
    spec, source_hash = _load(structural, "mergelens.inspection-plan.v1")
    target, target_hash = _load(outcomes, "mergelens.inspection-outcomes.v1")
    if target.get("plan_sha256") != source_hash:
        raise ValueError("Outcome file does not bind this exact ranking plan")
    methods, budgets, seed = spec["metrics"], spec["budgets"], spec["seed"]
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(not isinstance(m, str) or not m for m in methods)
        or {"depth_uniform", "uniform_random"} & set(methods)
    ):
        raise ValueError("Declare unique metric names distinct from the supplied baselines")
    if (
        type(seed) is not int
        or not budgets
        or any(type(x) is not int or x <= 0 for x in budgets)
        or budgets != sorted(set(budgets))
    ):
        raise ValueError("Supply a seed and increasing positive integer budgets")
    rows, observations = _index(spec["rows"]), _index(target["rows"])
    if not rows or rows.keys() != observations.keys():
        raise ValueError("Provide exactly one independent outcome per planned condition and module")
    if not spec.get("unit") or not target.get("estimand"):
        raise ValueError("Declare inspection unit and independent outcome estimand")
    if len(rows) > 1024 or len(methods) > 12 or len(budgets) > 16:
        raise ValueError("At most 1024 rows, 12 metrics and 16 budgets are supported")
    conds = sorted({c for c, _ in rows})
    if set(spec["condition_roles"]) != set(conds):
        raise ValueError("Declare each condition role")
    result = {}
    vectors = {}
    for condition in conds:
        subset = {k: v for (c, k), v in rows.items() if c == condition}
        keys = sorted(subset)
        costs = {k: subset[k]["cost"] for k in keys}
        if any(type(v) is not int or v < 1 for v in costs.values()):
            raise ValueError("Inspection costs must be positive integers")
        scores = {m: {k: _number(subset[k]["scores"][m]) for k in keys} for m in methods}
        for k in keys:
            _number(subset[k]["depth"])
        values = {k: _number(observations[condition, k]["effect"]) for k in keys}
        if min(values.values()) < 0:
            raise ValueError("Yields must be nonnegative")
        orders = {m: sorted(keys, key=lambda k: (-scores[m][k], k)) for m in methods}
        orders["depth_uniform"] = _depth_order(subset)
        curves = {m: _curve(order, values, costs, budgets) for m, order in orders.items()}
        generator = random.Random(seed)
        draws = 256
        random_yields = np.zeros((draws, len(budgets)))
        nulls = {m: np.zeros_like(random_yields) for m in orders}
        groups: dict[str, list[str]] = {}
        for k in keys:
            groups.setdefault(subset[k]["permutation_group"], []).append(k)
        for trial in range(draws):
            order = generator.sample(keys, len(keys))
            random_yields[trial] = [v["captured"] for v in _curve(order, values, costs, budgets)]
            shuffled = values.copy()
            for group in groups.values():
                shuffled.update(
                    zip(
                        group,
                        generator.sample([values[k] for k in group], len(group)),
                        strict=True,
                    )
                )
            for m, order in orders.items():
                nulls[m][trial] = [v["captured"] for v in _curve(order, shuffled, costs, budgets)]
        ranks = {m: _rank_vector(scores[m], keys) for m in methods}
        vectors[condition] = (keys, ranks)
        total = math.fsum(values.values())
        equal_cost = len(set(costs.values())) == 1
        expectation = (
            np.array([min(len(keys), b // costs[keys[0]]) / len(keys) for b in budgets]) * total
            if equal_cost
            else random_yields.mean(axis=0)
        )
        result[condition] = {
            "uniform_random_method": "exact uniform permutation expectation"
            if equal_cost
            else "seeded uniform permutation average",
            "role": spec["condition_roles"][condition],
            "total_effect": total,
            "orders": orders,
            "curves": curves,
            "uniform_random_mean_captured": expectation.tolist(),
            "uniform_random_mean_fraction": (expectation / total).tolist()
            if total
            else [None] * len(budgets),
            "within_group_shuffled_mean_captured": {
                m: a.mean(axis=0).tolist() for m, a in nulls.items()
            },
            "within_condition_rank_correlations": {
                m: {n: _correlation(ranks[m], ranks[n]) for n in methods} for m in methods
            },
            "ties": {m: len(keys) - len(set(scores[m].values())) for m in methods},
        }
    stability = []
    for i, c in enumerate(conds):
        for other in conds[i + 1 :]:
            keys, rank = vectors[c]
            keys2, rank2 = vectors[other]
            if keys == keys2:
                stability.append(
                    {
                        "conditions": [c, other],
                        "spearman": {m: _correlation(rank[m], rank2[m]) for m in methods},
                    }
                )
    return {
        "schema_version": "mergelens.inspection-yield.v1",
        "plan_sha256": source_hash,
        "outcomes_sha256": target_hash,
        "independent_unit": spec["unit"],
        "estimand": target["estimand"],
        "budgets": budgets,
        "seed": seed,
        "draws": 256,
        "conditions": result,
        "cross_condition_stability": stability,
        "interpretation": "Finite-roster yield of recorded investigations. The random baseline is exact for uniform costs. Shuffled means use Monte Carlo draws within declared groups. Tied metric scores use lexical module ID. No population interval.",
    }
