# MergeLens 3.0.0

MergeLens 3.0 adds precision-aware checkpoint comparison, verification of supplied linear merges and supported plain LoRA updates, adapter spectra, ordered checkpoint trajectories and floating-point conversion checks. The local workflows emit machine-readable evidence and standalone HTML reports.

A normalized MergeKit 0.1.5 merge of two small Llama checkpoints matched the supplied recipe at all 3,376 coordinates. Reversing the coefficients produced 3,243 violations. On Pythia-70M steps 1000 and 3000, 70,410,273 of 70,426,624 represented coordinates changed. These results validate the tested calculations. Historical ancestry and behavioural effects require independent evidence.

The stable compatibility policy covers the documented core CLI, Python entry points and JSON results. Python 3.11 or later and PyTorch 2.15.0 or later are required, with CPU validation on Python 3.11 and 3.12. Existing comparison and MCP interfaces remain available. Extracted activation identities now include attended token IDs. Recreate old activation exports before comparing them with new ones. Precise and recipe reports require fresh output paths. The package uses the Production/Stable classifier. The research, inspection and bundle interfaces are experimental.

[Quick start](https://github.com/shuhulx/MergeLens/blob/v3.0.0/README.md) · [Validation and reproduction](https://github.com/shuhulx/MergeLens/blob/v3.0.0/VALIDATION.md) · [Migration](https://github.com/shuhulx/MergeLens/blob/v3.0.0/MIGRATION.md) · [Compatibility policy](https://github.com/shuhulx/MergeLens/blob/v3.0.0/docs/compatibility.md)

## Experimental studies

| Question | Command | Interpretation |
|---|---|---|
| Can a structural rule retrieve a documented weight source from a declared pool? | `mergelens research relationships` | Compares selections and abstentions with known labels. Unknown histories stay unscored. |
| How do representations change on the same inputs? | `mergelens research representations` | Linear CKA and sample-space principal angles on aligned saved activations |
| How are selected SAE decoder rows oriented? | `mergelens research sae-decoder` | Row norms and within-dictionary cosine similarities |
| Which inspection order recovers more measured effect at a fixed cost? | `mergelens inspection rank` | Budgeted yields against uniform, depth and grouped shuffle controls |
| How do two declared affine interventions affect recorded vectors? | `mergelens inspection affine` | Operator spectra, order effects and projection geometry |

An exploratory source-retrieval rule chose a wrong source in five of eleven cases. On held-out Pythia MLP restorations, the spectral ranking recovered 26.55% of measured effect at a two-module budget against 33.33% for uniform selection in expectation. Coordinate and geometry checks cannot establish ancestry or mechanistic causality. [Experimental results](docs/research.md) · [Inspection budgets](docs/inspection.md)
