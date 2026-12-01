"""Check a normalized MergeKit linear merge and its reversed-coefficient control."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from transformers import LlamaConfig, LlamaForCausalLM

from mergelens.precise.recipe import verify_recipe


def run(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(386)
    torch.set_num_threads(1)
    parents = ["parent-0", "parent-1"]
    for parent in parents:
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=16,
                num_hidden_layers=1,
                intermediate_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                tie_word_embeddings=False,
            )
        )
        with torch.no_grad():
            for weight in model.parameters():
                weight.copy_(torch.randint(-12, 13, weight.shape).float() / 16)
        model.save_pretrained(root / parent, safe_serialization=True)
    config = {
        "models": [
            {"model": name, "parameters": {"weight": w}} for name, w in zip(parents, [1.0, 3.0])
        ],
        "merge_method": "linear",
        "dtype": "float32",
        "parameters": {"normalize": True},
    }
    (root / "merge.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    subprocess.run(
        [
            str(Path(sys.executable).with_name("mergekit-yaml")),
            "merge.yml",
            "merged",
            "--no-copy-tokenizer",
            "--no-write-model-card",
            "--no-cuda",
        ],
        cwd=root,
        check=True,
    )
    for name, weights, status in (
        ("declared", [0.25, 0.75], "consistent"),
        ("reversed", [0.75, 0.25], "inconsistent"),
    ):
        recipe = {
            "schema_version": "mergelens.recipe.v1",
            "kind": "linear",
            "output_dtype": "F32",
            "atol": 0,
            "rtol": 0,
            "parents": [{"path": p, "coefficient": w} for p, w in zip(parents, weights)],
        }
        path = root / f"{name}.json"
        path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
        result = verify_recipe(path, root / "merged")
        (root / f"{name}-result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if result["status"] != status:
            raise RuntimeError(f"{name} expected {status}, got {result['status']}")
        print(name, result["status"], result["coverage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
