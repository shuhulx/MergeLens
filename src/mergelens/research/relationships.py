"""Evaluate declared candidate-source retrieval rules against documented cases."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from mergelens.bundle import specification_digest
from mergelens.research.io import json_object, pinned_path, text_fields

DIRECTIONS = {
    "normalized_l2": "min",
    "changed_fraction": "min",
    "cosine": "max",
    "spectral_overlap": "max",
}
KINDS = {
    "copy",
    "documented_descendant",
    "shared_base_siblings",
    "independent_training",
    "linear_merge",
    "adapter",
    "conversion",
    "behavioural_distillation",
    "unknown",
    "documented_absence",
}


def evaluate_relationships(manifest: Path) -> dict:
    """Retrospective candidate retrieval, with explicit abstention and family strata."""
    path = Path(manifest)
    doc = json_object(path, "mergelens.relationship-study.v1")
    spec = doc["specification"]
    digest = specification_digest(spec)
    if digest != doc["specification_sha256"]:
        raise ValueError("Relationship specification digest mismatch")
    text_fields(spec, ("coordinate_scope", "independent_unit", "selection", "exclusions"))
    if spec["independent_unit"] != "model_family":
        raise ValueError("The supported independent unit is model_family")
    rules = spec["thresholds"]
    if not rules or not rules.keys() <= DIRECTIONS.keys():
        raise ValueError("Only declared simple coordinate or spectral baselines are supported")
    bounds = {
        "normalized_l2": (0, 2),
        "changed_fraction": (0, 1),
        "cosine": (-1, 1),
        "spectral_overlap": (0, 1),
    }

    def number(v, key):
        lo, hi = bounds[key]
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not lo <= v <= hi
        ):
            raise ValueError(f"Invalid {key} value")
        return v

    for metric, v in rules.items():
        number(v, metric)
    artifact = doc["observations"]
    if spec["observations_sha256"] != artifact["sha256"]:
        raise ValueError("Measurements differ from the pinned study specification")
    observations = json_object(
        pinned_path(path.parent, artifact), "mergelens.relationship-observations.v1"
    )["cases"]
    if not isinstance(spec["cases"], list) or not spec["cases"]:
        raise ValueError("No declared retrieval cases")
    by_id = {}
    partitions: dict[str, str] = {}
    predictions = []
    for case in spec["cases"]:
        text_fields(
            case, ("id", "family", "split", "kind", "evidence", "target", "selection_basis")
        )
        name = case["id"]
        if (
            name in by_id
            or case["split"] not in {"exploratory", "calibration", "heldout"}
            or case["kind"] not in KINDS
        ):
            raise ValueError("Duplicate case or unsupported split/relationship")
        by_id[name] = case
        candidates = case["candidates"]
        truth = case["source_ids"]
        if (
            not isinstance(candidates, list)
            or not candidates
            or len(candidates) != len(set(candidates))
            or not isinstance(truth, list)
            or len(truth) != len(set(truth))
        ):
            raise ValueError("Expected a distinct candidate set and documented source ID list")
        if case["kind"] == "unknown" and truth:
            raise ValueError("Unknown relationships cannot declare a verified source")
        if (
            case["kind"] not in {"unknown", "independent_training", "behavioural_distillation"}
            and not truth
        ):
            raise ValueError("This relationship requires documented source IDs")
        if case["kind"] == "documented_absence" and set(truth) & set(candidates):
            raise ValueError("A documented absent source cannot appear in the candidate set")
        for identity in [case["target"], *candidates, *truth]:
            if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
                raise ValueError("Weight artifact IDs must be lowercase SHA-256 strings")
        for unit in [case["family"], case["target"], *candidates, *truth]:
            if partitions.setdefault(unit, case["split"]) != case["split"]:
                raise ValueError("Shared model/family across study partitions")
        obs = observations[name]
        if set(obs) != set(candidates):
            raise ValueError("Incomplete or undeclared candidate evidence")
        for metric, threshold in rules.items():
            result = None
            reason = "incomplete_coverage"
            vals = {}
            for c in candidates:
                record = obs[c]
                if (
                    type(record["compared"]) is not int
                    or type(record["expected"]) is not int
                    or not 0 <= record["compared"] <= record["expected"]
                    or record["expected"] < 1
                ):
                    raise ValueError("Invalid coordinate coverage")
                if record["compared"] == record["expected"] and record.get(metric) is not None:
                    vals[c] = number(record[metric], metric)
            if len(vals) == len(candidates):
                minimize = DIRECTIONS[metric] == "min"
                best = (min if minimize else max)(vals.values())
                tied = [c for c, v in vals.items() if v == best]
                if len(tied) > 1:
                    reason = "tied_best"
                elif best > threshold if minimize else best < threshold:
                    reason = "outside_threshold"
                else:
                    result, reason = tied[0], "selected"
            if case["kind"] == "behavioural_distillation":
                # Teacher output attribution is outside weight-source retrieval.
                result, reason = None, "teacher_output_only"
            present = bool(set(candidates) & set(truth))
            predictions.append(
                {
                    "case": name,
                    "kind": case["kind"],
                    "split": case["split"],
                    "family": case["family"],
                    "metric": metric,
                    "selected": result,
                    "reason": reason,
                    "source_present": None
                    if case["kind"] in {"unknown", "behavioural_distillation"}
                    else present,
                    "outcome": "out_of_scope"
                    if reason == "teacher_output_only"
                    else "unknown_truth"
                    if case["kind"] == "unknown"
                    else "correct_retrieval"
                    if result in truth
                    else "wrong_retrieval"
                    if result is not None
                    else "missed_present"
                    if present
                    else "correct_abstention",
                }
            )
    if set(observations) != set(by_id):
        raise ValueError("Undeclared cases in observations")
    tables: dict = {}
    for split in sorted({r["split"] for r in predictions}):
        tables[split] = {}
        for metric in rules:
            rows = [
                r
                for r in predictions
                if r["split"] == split
                and r["metric"] == metric
                and r["outcome"] not in {"out_of_scope", "unknown_truth"}
            ]
            counts = Counter(r["outcome"] for r in rows)
            errors = counts["wrong_retrieval"] + counts["missed_present"]
            tables[split][metric] = {
                "counts": dict(counts),
                "cases": len(rows),
                "families": len({r["family"] for r in rows}),
                "descriptive_error_fraction": errors / len(rows) if rows else None,
            }
    return {
        "schema_version": "mergelens.relationship-result.v1",
        "specification_sha256": digest,
        "study": spec,
        "rules": rules,
        "retrievals": predictions,
        "confusion_by_split": tables,
        "uncertainty": "Descriptive finite-set results; family sampling mechanism and independent held-out populations are unverified.",
    }
