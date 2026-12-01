"""Reference controls for fixed-budget rankings and affine map order."""

import hashlib
import json

import numpy as np
import pytest
from typer.testing import CliRunner

from mergelens.inspection.cli import app
from mergelens.inspection.operators import analyze_operators
from mergelens.inspection.triage import evaluate_rankings


def _save(p, obj):
    p.write_text(json.dumps(obj))
    return p


def test_yield_controls_and_ties(tmp_path):
    plan = {
        "schema_version": "mergelens.inspection-plan.v1",
        "unit": "one module",
        "metrics": ["size", "inverse", "constant"],
        "condition_roles": {"one": "exploratory", "two": "held_out"},
        "budgets": [1, 2, 3],
        "seed": 19,
        "rows": [],
    }
    outcomes = []
    for c in plan["condition_roles"]:
        for i in range(3):
            plan["rows"].append(
                {
                    "id": str(i),
                    "condition": c,
                    "cost": 1,
                    "depth": i,
                    "permutation_group": str(i),
                    "scores": {"size": i, "inverse": -i, "constant": 1},
                }
            )
            outcomes.append({"id": str(i), "condition": c, "effect": 2**i})
    p = _save(tmp_path / "plan.json", plan)
    data = {
        "schema_version": "mergelens.inspection-outcomes.v1",
        "plan_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "estimand": "captured mass",
        "rows": outcomes[::-1],
    }
    o = _save(tmp_path / "outcomes.json", data)
    result = evaluate_rankings(p, o)
    c = result["conditions"]["two"]
    assert [v["captured"] for v in c["curves"]["size"]] == [4, 6, 7]
    assert c["within_group_shuffled_mean_captured"]["size"] == [4, 6, 7]
    np.testing.assert_allclose(c["uniform_random_mean_captured"], [7 / 3, 14 / 3, 7])
    np.testing.assert_allclose(c["uniform_random_mean_fraction"], [1 / 3, 2 / 3, 1])
    assert c["orders"]["constant"] == ["0", "1", "2"]
    assert c["within_condition_rank_correlations"]["size"]["inverse"] == pytest.approx(-1)
    assert result["cross_condition_stability"][0]["spearman"]["constant"] is None
    assert c["curves"]["depth_uniform"][0]["inspected"] == ["1"]
    assert (
        CliRunner()
        .invoke(
            app,
            [
                "rank",
                str(p),
                str(o),
                "--json",
                str(p),
                "--report",
                str(tmp_path / "report.html"),
            ],
        )
        .exit_code
        != 0
    )
    data["rows"].pop()
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_rankings(p, _save(o, data))
    plan["seed"] = 23
    with pytest.raises(ValueError, match="bind"):
        evaluate_rankings(_save(p, plan), o)


def test_projector_intersection_and_affine_order(tmp_path):
    p = tmp_path / "input.json"
    spec = {
        "schema_version": "mergelens.affine-study.v1",
        "model": "fixture",
        "hook": "2D",
        "interpretation": "geometry only",
        "sample_ids": ["x", "y"],
        "samples": np.eye(2).tolist(),
        "intervention": {"matrix": [[1, 0], [0, 0]], "offset": [0, 0]},
        "control": {"matrix": [[0.5, 0.5], [0.5, 0.5]], "offset": [0, 0]},
    }
    result = analyze_operators(_save(p, spec))
    existing = tmp_path / "report.html"
    existing.write_text("previous report")
    fresh = tmp_path / "new.json"
    run = CliRunner().invoke(
        app, ["affine", str(p), "--json", str(fresh), "--report", str(existing)]
    )
    assert run.exit_code != 0
    assert existing.read_text() == "previous report"
    assert not fresh.exists()
    assert result["joint_projection"]["intersection_dimension"] == 0
    np.testing.assert_allclose(result["order_difference_l2"], [0.5, 0.5])
    assert result["linear_commutator_norm"] == pytest.approx(0.5)
    spec["intervention"]["offset"] = [1, 0]
    result = analyze_operators(_save(p, spec))
    assert result["composition_offset_difference_l2"] == pytest.approx(2**-0.5)
    assert result["joint_projection"] is None
    spec["sample_ids"] = ["dup", "dup"]
    with pytest.raises(ValueError, match="unique"):
        analyze_operators(_save(p, spec))
