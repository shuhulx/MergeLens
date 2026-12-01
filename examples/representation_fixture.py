"""Make two small aligned activation exports with a known orthogonal feature change."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def create(root: Path):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(892)
    x = rng.normal(size=(16, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    for role, values in (("a", x), ("b", x @ rotation)):
        weights = root / f"{role}.safetensors"
        save_file({"hook": np.ascontiguousarray(values)}, weights)
        doc = {
            "schema_version": "mergelens.activations.v1",
            "model": "synthetic linear activation source",
            "model_revision": role,
            "dataset": "synthetic",
            "dataset_revision": "seed-892",
            "tokenizer_revision": "integer input v1",
            "prompt_configuration": "one integer per observation",
            "pooling": "identity",
            "truncation": "none",
            "hook": "hook",
            "coordinate_space": "unregistered",
            "samples": [{"id": str(i), "token_ids": [i]} for i in range(len(x))],
            "activations": {
                "file": weights.name,
                "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                "key": "hook",
                "shape": list(x.shape),
                "dtype": "F64",
            },
        }
        (root / f"{role}.json").write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    create(p.parse_args().directory)
