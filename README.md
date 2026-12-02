# MergeLens

MergeLens is a Python toolkit for comparing model checkpoints, verifying linear merges and inspecting LoRA adapters. It measures changes in weights across training snapshots and writes JSON and standalone HTML reports.

[![CI](https://img.shields.io/github/actions/workflow/status/shuhulx/MergeLens/ci.yml?branch=main&style=flat&label=CI)](https://github.com/shuhulx/MergeLens/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mergelens?style=flat)](https://pypi.org/project/mergelens/)
[![Python](https://img.shields.io/pypi/pyversions/mergelens?style=flat)](https://pypi.org/project/mergelens/)
[![License](https://img.shields.io/pypi/l/mergelens?style=flat)](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/LICENSE)
[![Stable status](https://img.shields.io/pypi/status/mergelens?style=flat)](https://pypi.org/project/mergelens/)
[![PyPI downloads](https://static.pepy.tech/badge/mergelens)](https://pepy.tech/project/mergelens)

## Installation

```sh
python -m pip install "mergelens==3.0.0.post1"
```

Use Python 3.11 or 3.12 for the configurations covered by CI. For other tested environments and optional integrations, see the [compatibility guide](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/compatibility.md).

## Quick start

In an empty directory, create two small checkpoints and compare their weights. The example runs on CPU without downloading a model.

```sh
python - <<'PYTHON'
import numpy as np
from safetensors.numpy import save_file

save_file({"proj.weight": np.array([[1.0, 0.0]])}, "base.safetensors")
save_file({"proj.weight": np.array([[1.0, 1e-10]])}, "updated.safetensors")
PYTHON

mergelens compare base.safetensors updated.safetensors --precise --json diff.json --report diff.html
```

Open `diff.html`. One weight changed by `1e-10`, even though the displayed cosine similarity rounds to 1. To read the same measurements in Python, call the comparison function directly.

```python
from mergelens.precise import compare_checkpoints

result = compare_checkpoints("base.safetensors", "updated.safetensors")
for tensor in result["tensors"]:
    print(tensor["name"], tensor["status"], tensor.get("changed_count"))
# proj.weight measured 1
```

## Features

| Task | What to use |
| --- | --- |
| Compare two checkpoints | Use [precise comparison](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/precise.md) to count changed weights, measure distances and see which tensors are missing or incompatible. |
| Explore weight-space geometry | Compare tensor norms, directions and singular spectra. Supply a shared base to compare fine-tuning updates. The aggregate compatibility score is uncalibrated for predicting merge quality. [Metric limitations](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/LIMITATIONS.md) |
| Verify a merge or conversion | Check a candidate against [specified linear coefficients or a plain LoRA recipe](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/precise.md), or [test a floating-point conversion](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/reproducibility.md). |
| Inspect a LoRA adapter | Measure update size, numerical rank and singular values from [plain PEFT factors for untied dense linear layers](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/series.md#inspect-plain-lora-factors). |
| Follow training checkpoints | Compare successive snapshots with each other and with the first snapshot. Inspect the [spectra of selected weight changes](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/series.md). |

## Examples

With the quick-start files, track a weight change and its reversal.

```sh
mergelens series base.safetensors updated.safetensors base.safetensors \
  --label origin --label perturbation --label restored \
  --spectral-key proj.weight --report series.html
```

The adjacent steps each change one weight. The final checkpoint matches the first. The [checkpoint series guide](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/series.md) reproduces the report shown below. Use a new filename when saving another report.

![Checkpoint series report showing one change at each step and zero differences between the first and last checkpoints](https://raw.githubusercontent.com/shuhulx/MergeLens/v3.0.0.post1/docs/images/checkpoint-series.png)

To try merge verification, run these commands from the root of a [v3.0.0.post1 source checkout](https://github.com/shuhulx/MergeLens/tree/v3.0.0.post1). The script creates two tiny source checkpoints, a 25/75 blend and its recipe in a new directory.

```sh
python examples/precise_fixtures.py merge-demo
mergelens verify-recipe merge-demo/correct.json merge-demo/blend.safetensors
```

The verifier reports `consistent`. Using `merge-demo/wrong.json` instead reverses the coefficients and produces a mismatch.

### Research examples

- [Check a MergeKit merge](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/VALIDATION.md#reproduce-the-mergekit-positive-and-negative-controls). Merge two small Llama checkpoints, verify the resulting weights, then reverse the coefficients to see where the result disagrees.
- [Compare Pythia training steps](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/VALIDATION.md#precision-transformations-and-training-snapshots). See how far Pythia-70M moved between steps 1000, 2000 and 3000, both within individual blocks and across the checkpoint.

## Experimental features

The [research commands](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/research.md) compare saved representations on matched inputs using linear CKA and principal angles, inspect SAE decoder features, and test model-lineage hypotheses against known histories. On 11 examples, normalized L2 selected the documented source six times and the wrong source five times. Weight similarity alone cannot identify a parent checkpoint or a distillation teacher.

The [intervention examples](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/inspection.md) compare inspection rankings and measure how affine interventions change recorded vectors. In a held-out Pythia experiment with a budget of two MLP modules, spectral ranking recovered 26.55% of the measured effect, compared with 32.97% for normalized L2 and 33.33% in expectation for uniform selection.

<details>
<summary>View the ranking report for attention modules</summary>

![Inspection report comparing the effect recovered by different module rankings at each budget](https://raw.githubusercontent.com/shuhulx/MergeLens/v3.0.0.post1/docs/images/inspection-budget.png)

</details>

## Documentation

[Python API and CLI reference](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/docs/compatibility.md) · [Migration](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/MIGRATION.md) · [Changelog](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/CHANGELOG.md) · [Validation](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/VALIDATION.md)

For paired evaluations of model behaviour after fine-tuning, see [FineTuneCheck](https://github.com/shuhulx/FineTuneCheck).

## Contributing and citation

See the [contribution guide](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/CONTRIBUTING.md) to report a bug or propose a change. Cite the version you used with the [software citation](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/CITATION.cff). MergeLens is distributed under the [Apache 2.0 license](https://github.com/shuhulx/MergeLens/blob/v3.0.0.post1/LICENSE).
