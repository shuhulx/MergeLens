# MergeLens 3.0.0

MergeLens 3.0 adds precision-aware checkpoint comparison, verification of supplied linear merges and supported plain LoRA updates, adapter spectra, ordered checkpoint trajectories and floating-point conversion checks. The local workflows emit machine-readable evidence and standalone HTML reports.

A normalized MergeKit 0.1.5 merge of two small Llama checkpoints matched the supplied recipe at all 3,376 coordinates. Reversing the coefficients produced 3,243 violations. On Pythia-70M steps 1000 and 3000, 70,410,273 of 70,426,624 represented coordinates changed. These results validate the tested calculations. Historical ancestry and behavioural effects require independent evidence.

Python 3.11 or later is required, with Python 3.11 and 3.12 tested. Existing comparison and MCP interfaces remain available. Extracted activation identities now include attended token IDs. Recreate old activation exports before comparing them with new ones. Precise and recipe reports require fresh output paths. The package retains its Beta classifier.

[Quick start](https://github.com/shuhulx/MergeLens/blob/v3.0.0/README.md) · [Validation and reproduction](https://github.com/shuhulx/MergeLens/blob/v3.0.0/VALIDATION.md) · [Migration](https://github.com/shuhulx/MergeLens/blob/v3.0.0/MIGRATION.md)
