"""Generate tiny synthetic safetensors and recipe files in a new directory."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def create(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    for name, values in {
        "base": [1.0, 0.0],
        "candidate": [1.0, 1e-10],
        "other": [2.0, 4.0],
        "blend": [1.75, 3.0],
    }.items():
        save_file(
            {"proj.weight": np.array([values], dtype="<f8"), "unused.bias": np.zeros(1)},
            root / (name + ".safetensors"),
        )
    for label, coef in (("correct", 0.25), ("wrong", 0.75)):
        spec = {
            "schema_version": "mergelens.recipe.v1",
            "kind": "linear",
            "parents": [
                {"path": "base.safetensors", "coefficient": coef},
                {"path": "other.safetensors", "coefficient": 1 - coef},
            ],
            "output_dtype": "F64",
            "atol": 0,
            "rtol": 0,
        }
        (root / (label + ".json")).write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create(parser.parse_args().directory)
