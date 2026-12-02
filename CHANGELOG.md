# Changelog

## 3.0.2

- Add offline figures to HTML reports for checkpoint comparisons, adapters, research studies and interventions. Preserve the underlying measurements and JSON formats.
- Replace the README report screenshots with a figure of Pythia-70M checkpoint and block distances. Include the plotted measurements, pinned checkpoint files and figure script.

## 3.0.0.post1

- Refresh the package description, report previews and examples for checkpoint comparison and merge verification.
- Clarify Python version coverage in the compatibility guide. Runtime behaviour and dependencies are unchanged from 3.0.0.

## 3.0.0

- Promote the documented core workflows to Production/Stable with a 3.x compatibility policy. Research, inspection and research-bundle interfaces are experimental.
- Handle malformed safetensors and MergeKit YAML as input errors. Report requests without the optional dependencies explain how to install the report extra.

- Add experimental studies of source retrieval, aligned activation drift, SAE decoder geometry, inspection budgets and affine controls.
- Report unavailable leading subspaces when a spectral cutoff splits a numerical tie, reject unsupported dense-checkpoint layouts and add optional expected/observed rounding profiles.

- Require Python 3.11+, PyTorch 2.15.0+, filelock 4.3.2+ and Pydantic 2.14.2+. Require Typer 0.16+ for current Click compatibility. The report extra requires Jinja 3.1.6+.
- Add floating conversion residuals, signed-zero checks, experiment bundle verification and a process-level benchmark.
- Bind extracted activation identities to actual attended tokens.

- Update the optional MCP dependency to 1.30 or newer within version 1 and check generated YAML against MergeKit 0.1.5 in release validation.
- Added ordered checkpoint-series reports with adjacent and first-to-current differences, per-block displacement, tensor coverage and bounded update spectra.
- Added compact QR-based spectra, rank, relative magnitude and module energy fractions for supported plain LoRA adapters.

- Added bounded local safetensors comparison with change counts, symmetric relative L2, precision-preserving angular deficits and resharding-independent weight-content identities.
- Added linear recipe and plain PEFT LoRA verification with per-tensor residuals, explicit coverage, JSON and offline HTML reports.

## 2.0.3

- Restored the test-count and monthly-download badges.
- Added GitHub-version and PyPI-status badges.
- Changed the PyPI workflow to manual runs.

There are no package API or runtime changes in this release.

## 2.0.2

- Polished the README, limitations, validation notes, and migration guide.

There are no API or behavior changes in this release.

## 2.0.1

- Changed the PyPI development status from Alpha to Beta.
- Simplified the package description and documentation.

There are no API or behavior changes in this release.

## 2.0.0 - Major fixes

### Comparison results

- Fixed tensor iteration, ordering, coverage, and model-pair attribution.
- Fixed NaN, infinity, zero-value, tiny-scale, rank, CKA, TSV, and SVD edge cases.
- Added dtype checks, complete-shard checks, and pinned Hugging Face revisions.
- Added status and reason fields for metrics that are skipped or unavailable.
- Separated pair metrics, candidate-set metrics, and activation metrics.
- Suppressed aggregate scores when a comparison is structurally unsupported.

### MergeKit and reports

- Fixed explicit-base handling and configuration weight parsing.
- Made unknown merge methods return an error.
- Validated generated configurations with the installed MergeKit parser.
- Fixed offline report escaping, CSV formula handling, and multi-model chart grouping.
- Updated MCP compatibility and release checks.

### Breaking changes

- Replaced `layer_metrics` with `tensor_metrics`.
- Replaced `conflict_zones` with `tensor_conflict_regions`.
- Replaced confidence fields with evidence coverage and a sensitivity band.
- Moved sign and TSV results to `candidate_set_metrics`.
- Moved CKA results to `activation_metrics`.
- Removed the unfinished audit command, audit extra, cache, and `--no-cache` option.
- Updated serialized result fields, CLI output, reports, and generated configuration metadata.

See `MIGRATION.md` for the complete field mapping.
