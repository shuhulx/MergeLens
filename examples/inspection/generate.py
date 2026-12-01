"""Create small analytic inspection-budget and matched-operator controls."""

import argparse
import hashlib
import json
from pathlib import Path


def generate(directory: Path):
    directory.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema_version": "mergelens.inspection-plan.v1",
        "unit": "one candidate",
        "condition_roles": {"fixture": "known answer"},
        "metrics": ["norm", "spectral"],
        "seed": 19,
        "budgets": [1, 2, 3],
        "rows": [
            {
                "condition": "fixture",
                "id": str(i),
                "depth": i,
                "cost": 1,
                "permutation_group": "block",
                "scores": {"norm": i, "spectral": 2 - i},
            }
            for i in range(3)
        ],
    }
    plan_path = directory / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    outcome = {
        "schema_version": "mergelens.inspection-outcomes.v1",
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "estimand": "constructed nonnegative yield",
        "rows": [{"condition": "fixture", "id": str(i), "effect": 2**i} for i in range(3)],
    }
    (directory / "outcomes.json").write_text(json.dumps(outcome, indent=2) + "\n")
    geometry = {
        "schema_version": "mergelens.affine-study.v1",
        "model": "analytic fixture",
        "hook": "two-dimensional space",
        "interpretation": "known projection control",
        "sample_ids": ["first", "second"],
        "samples": [[1, 0], [0, 1]],
        "control": {"matrix": [[0.5, 0.5], [0.5, 0.5]], "offset": [0, 0]},
        "intervention": {"matrix": [[1, 0], [0, 0]], "offset": [0, 0]},
    }
    (directory / "affine.json").write_text(json.dumps(geometry, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
