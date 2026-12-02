# MergeLens 3.x compatibility policy

The stable release covers checkpoint measurement, declared transformation verification, reporting and static MergeKit diagnostics within their documented input contracts. Scientific conclusions depend on the evidence and calibration described in the workflow documentation.

| Workflow | Supported command | Public Python entry point | JSON result schema |
|---|---|---|---|
| Coordinate comparison | `compare --precise` | `mergelens.precise.compare_checkpoints` | `mergelens.precise.v1` |
| Linear and plain LoRA recipe verification | `verify-recipe` | `mergelens.precise.recipe.verify_recipe` | `mergelens.verification.v1` |
| Dense floating-point conversion verification | `verify-conversion` | `mergelens.precise.conversion.verify_conversion` | `mergelens.conversion.v1` |
| Ordered checkpoint series | `series` | `mergelens.series.analyze_series` | `mergelens.series.v1` |
| Plain LoRA adapter inspection | `inspect-adapter` | `mergelens.series.adapter.inspect_adapter` | `mergelens.adapter.v1` |
| Offline Plotly comparison report (report extra) | `compare --report` | `mergelens.generate_report` | HTML output |
| Static comparison and MergeKit diagnostics | `compare`, `diagnose` | `mergelens.compare_models`, `mergelens.diagnose_config` | Existing result fields documented in the migration guide |

Within the 3.x series, consumers can rely on these command names, documented options, Python call signatures and result fields. Releases may add options, keyword arguments, result fields and status reasons. Consumers should tolerate unfamiliar fields and inspect coverage, status and reason fields before using a measurement. Numerical fixes may change a result within its documented measurement contract. Changes to that contract or incompatible changes to an existing versioned JSON format require a new schema identifier and migration notes. Pin the package version and input digests for numerical reproducibility.

Successful `compare`, `compare --precise`, `series` and `diagnose` runs can report incomplete or unsupported evidence in the result. Check the reported status and coverage. Recipe verification exits 0 for a consistent result, conversion verification for a complete match and adapter inspection for a complete result. A well-formed negative verification result exits 1 after writing requested evidence. CLI usage errors and input failures exit nonzero. The local evidence commands create new output files. Terminal and HTML presentation can change within 3.x.

The base package requires Python 3.11 or newer and PyTorch 2.15.0 or newer. The 3.0.0 classifiers and ongoing CPU CI cover Python 3.11 and 3.12. The installed 3.0.0 wheel also passed its CPU test suite on Python 3.13 on macOS and Debian ARM64. That release check does not extend the maintained CI matrix. Local evidence workflows require immutable safetensors and the documented dense coordinate or adapter contract. Legacy comparison supports Hugging Face snapshots and exposes an explicit Torch device option. The optional `report` and `mcp` integrations remain available. Report templates, MCP tool payloads, private Python modules and the experimental study interfaces can evolve independently of the core contract.

The `research` and `inspection` commands, their Python APIs and study schemas are experimental. Bundle verification consumes a study-specific manifest and belongs to that same experimental scope. Experimental formats and metrics may change within 3.x. Pin the version for scripted use. The static merge-compatibility heuristic remains uncalibrated for real merge outcomes. See [precision and recipes](precise.md), [training series and adapters](series.md), [experimental studies](research.md) and [validation](../VALIDATION.md).
