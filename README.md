# MergeLens

[![CI](https://img.shields.io/github/actions/workflow/status/shuhulx/MergeLens/ci.yml?branch=main&style=flat&label=CI)](https://github.com/shuhulx/MergeLens/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mergelens?style=flat)](https://pypi.org/project/mergelens/)
[![Python](https://img.shields.io/pypi/pyversions/mergelens?style=flat)](https://pypi.org/project/mergelens/)
[![License](https://img.shields.io/pypi/l/mergelens?style=flat)](https://github.com/shuhulx/MergeLens/blob/v3.0.0/LICENSE)
[![Stable status](https://img.shields.io/pypi/status/mergelens?style=flat)](https://pypi.org/project/mergelens/)
[![PyPI downloads](https://static.pepy.tech/badge/mergelens)](https://pepy.tech/project/mergelens)

See exactly which weights changed between model checkpoints, verify a declared linear merge or supported LoRA update, and follow parameter changes across training snapshots. MergeLens runs on local safetensors and writes standalone HTML reports and JSON evidence.

[Run the demo](#quick-start) · [See report screenshots](#report-previews) · [Read the methods](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/precise.md) · [Review validation](https://github.com/shuhulx/MergeLens/blob/v3.0.0/VALIDATION.md)

## Quick start

Install on Python 3.11 or 3.12 and run this demo in an empty directory. It generates two tiny checkpoints locally.

```sh
python -m pip install mergelens
```

```sh
python - <<'PY'
import numpy as np
from safetensors.numpy import save_file

save_file({"proj.weight": np.array([1.0, 0.0])}, "base.safetensors")
save_file({"proj.weight": np.array([1.0, 1e-10])}, "candidate.safetensors")
PY
mergelens compare base.safetensors candidate.safetensors --precise --json diff.json --report diff.html
```

Open `diff.html` and inspect the tensor row. One of two coordinates changed. The L2 displacement is 1e−10. The displayed cosine rounds to 1, while the separately measured cosine deficit is 5e−21. The JSON retains the input identities, full tensor coverage and unavailable measurements. [Precision policy](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/precise.md)

## Stable checkpoint workflows

| Task | Command | Guide |
|---|---|---|
| Count changed coordinates and measure displacement | `mergelens compare BASE CANDIDATE --precise` | [Precision and coverage](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/precise.md) |
| Check a linear merge or supported plain LoRA update | `mergelens verify-recipe RECIPE.json CANDIDATE` | [Recipes and residuals](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/precise.md) |
| Measure LoRA update energy and rank | `mergelens inspect-adapter BASE ADAPTER --module-contract untied_torch_linear` | [Adapter spectra](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/series.md#inspect-plain-lora-factors) |
| Track adjacent and cumulative changes | `mergelens series FIRST MIDDLE LAST` | [Checkpoint series](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/series.md#follow-an-ordered-series) |
| Check expected float rounding, including signed zero | `mergelens verify-conversion SOURCE CANDIDATE` | [Conversions and bundles](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/reproducibility.md) |

The exact and recipe workflows stream bounded blocks on CPU. Dense SVDs and low-rank factor calculations have separate size limits. [Compatibility policy](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/compatibility.md)

## Report previews

The checkpoint series report follows a one-coordinate perturbation and its reversal. Each adjacent comparison detects one change, and the cumulative comparison returns to zero. [Reproduce this report](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/series.md#follow-an-ordered-series)

![Checkpoint series HTML report showing one changed coordinate on each adjacent comparison and zero changes from origin to restored](docs/images/checkpoint-series.png)

<details>
<summary>Experimental inspection budget report</summary>

The report compares the share of measured effect recovered by each ranking at a fixed module budget. [Reproduce the inspection study](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/inspection.md)

![Inspection budget HTML report listing recovered effect by ranking and module budget](docs/images/inspection-budget.png)

</details>

## What the checks establish

- **A real MergeKit invocation.** MergeKit 0.1.5 combined two small, locally generated Llama checkpoints using weights 1 and 3 with normalization enabled. The declared 0.25/0.75 recipe reproduced all 3,376 coordinates across 12 tensors at zero tolerance. Reversing the coefficients produced 3,243 violations. The dyadic input values make exact arithmetic possible in this fixture. [Reproduction instructions](https://github.com/shuhulx/MergeLens/blob/v3.0.0/VALIDATION.md)
- **Plain LoRA.** A 3 × 4 linear-weight fixture generated and merged with PEFT gave a pre-rounding update norm of 5.1028485 and numerical rank 2. The compact calculation works on the adapter factors. Optimized libraries can round the final stored weights differently. [Supported adapter contract](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/precise.md)
- **Pythia training snapshots.** Between steps 1000 and 3000 of Pythia-70M, 70,410,273 of 70,426,624 represented coordinates changed. Whole-checkpoint symmetric relative L2 was 0.844296. Direct NumPy calculations reproduced the per-block and whole-checkpoint values. These snapshots have a documented training history. Similarity measurements alone cannot establish descent, distinguish all shared-base models, or identify a distillation teacher. [Validation and limitations](https://github.com/shuhulx/MergeLens/blob/v3.0.0/VALIDATION.md)

## Experimental studies

The study commands and bundle verifier are experimental in 3.x. Pin the release when saving or reproducing study results. [Compatibility policy](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/compatibility.md)

| Question | Command | Interpretation |
|---|---|---|
| Can a structural rule retrieve a documented weight source from a declared pool? | `mergelens research relationships` | Compares selections and abstentions with known labels. Unknown histories stay unscored. |
| How do representations change on the same inputs? | `mergelens research representations` | Linear CKA and sample-space principal angles on aligned saved activations |
| How are selected SAE decoder rows oriented? | `mergelens research sae-decoder` | Row norms and within-dictionary cosine similarities |
| Which inspection order recovers more measured effect at a fixed cost? | `mergelens inspection rank` | Budgeted yields against uniform, depth and grouped shuffle controls |
| How do two declared affine interventions affect recorded vectors? | `mergelens inspection affine` | Operator spectra, order effects and projection geometry |

On an exploratory roster of 11 cases, normalized L2 retrieved a documented source six times and a wrong source five times. On a separate held-out Pythia MLP restoration condition, a spectral ranking recovered 26.55% of measured effect at a two-module budget. Normalized L2 recovered 32.97% and uniform selection had an expected yield of 33.33%. These finite experiments establish neither reliable ancestry attribution nor a ranking advantage. Operator geometry alone cannot establish behavioural mediation. [Methods, examples and API](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/research.md) · [Inspection controls](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/inspection.md)

## Existing comparison tools

`mergelens compare MODEL_A MODEL_B` offers weight, spectral and optional aligned-activation diagnostics. Add `--base SHARED_BASE` for task vectors. Its aggregate merge-compatibility heuristic has no established calibration against real merge outcomes. `mergelens diagnose merge.yaml` checks the supported MergeKit configuration subset. A generated configuration marked `schema_validated` passed the installed parser. [Interpretation limits](https://github.com/shuhulx/MergeLens/blob/v3.0.0/LIMITATIONS.md)

The 3.x policy covers documented core commands, Python entry points and result fields. Release validation covers CPU workloads on Python 3.11 and 3.12 with PyTorch 2.15.0. [Compatibility policy](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/compatibility.md)

Install `mergelens[report]` for the legacy Plotly report or `mergelens[mcp]` for the MCP server. Run `mergelens --help` to list commands and `mergelens serve` to start the MCP server.

## Project

[FineTuneCheck](https://github.com/shuhulx/FineTuneCheck) is the companion tool for investigating how fine-tuning changes model behavior.

Apache-2.0. For research use, cite the software version and retain the input weight identities alongside the results. [Citation](https://github.com/shuhulx/MergeLens/blob/v3.0.0/CITATION.cff) · [License](https://github.com/shuhulx/MergeLens/blob/v3.0.0/LICENSE) · [Migration](https://github.com/shuhulx/MergeLens/blob/v3.0.0/MIGRATION.md) · [Changelog](https://github.com/shuhulx/MergeLens/blob/v3.0.0/CHANGELOG.md) · [Contributing](https://github.com/shuhulx/MergeLens/blob/v3.0.0/CONTRIBUTING.md) · [Security reporting](https://github.com/shuhulx/MergeLens/blob/v3.0.0/SECURITY.md)
