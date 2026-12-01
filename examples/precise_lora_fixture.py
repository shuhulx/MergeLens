"""Create an observed, locally merged PEFT test fixture. No checkpoint download."""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file


class TinyLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 3, bias=True)

    def forward(self, x):
        return self.proj(x)


def create(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(22)
    model = TinyLinear()
    save_file(model.state_dict(), str(root / "base.safetensors"))
    wrapped = get_peft_model(
        model, LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], bias="none")
    )
    with torch.no_grad():
        layer = wrapped.base_model.model.proj
        layer.lora_A.default.weight.copy_(torch.arange(8).reshape(2, 4) / 8)
        layer.lora_B.default.weight.copy_(torch.arange(6).reshape(3, 2) / 4)
    wrapped.save_pretrained(root / "adapter", safe_serialization=True, save_embedding_layers=False)
    merged = wrapped.merge_and_unload()
    save_file(merged.state_dict(), str(root / "merged.safetensors"))
    spec = {
        "schema_version": "mergelens.recipe.v1",
        "kind": "lora",
        "base": "base.safetensors",
        "adapter": "adapter",
        "module_contract": "untied_torch_linear",
        "output_dtype": "F32",
        "atol": 1e-6,
        "rtol": 1e-6,
    }
    (root / "recipe.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create(parser.parse_args().directory)
