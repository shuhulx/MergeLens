# Validation status

## What the test suite covers

The automated tests cover:

- tensor matching, ordering, coverage, shape and dtype handling, and pinned remote revisions.
- implicit references, explicit bases, multi-model comparisons, and correct model-pair attribution.
- known-answer cases for cosine, L2, sign, TSV, task-vector energy, numerical rank, scale invariance, zero-rank tensors, scalar tensors, non-finite values, and SVD limits.
- separation of pair, candidate-set, and activation metrics.
- linear CKA against an independent NumPy implementation, including alignment checks, unequal feature widths, degenerate inputs, padding-aware pooling, and high-dimensional warnings.
- selective metric execution and clear reasons for skipped or unavailable results.
- aggregate-score suppression when the available evidence is not valid for scoring.
- MergeKit parsing, explicit-base handling, unknown methods, and the stated limits of configuration diagnosis.
- offline reports, HTML escaping, safe CSV output, and multi-model chart grouping.
- package building, wheel contents, clean installation, dependency checks, the CLI, and MCP server creation.

These tests show that the software behaves as expected for the covered cases and supported environments.

## What has not been validated

MergeLens has not yet been tested as a predictor of real merge outcomes. The synthetic example only checks deterministic software behavior.

- The aggregate weights, thresholds, risk tiers, and sensitivity bands have not been calibrated.
- The suggested MergeKit starting rules have not been calibrated.
- There is no held-out evaluation across model families, architectures, scales, or fine-tuning methods.
- False-positive and false-negative rates have not been measured on representative merges.
- There are no external user studies or independent replications yet.
- MergeLens does not predict capability, safety, or instruction-following retention.

For now, treat the raw measurements and coverage as the main output. The aggregate score and strategy suggestions remain labelled `heuristic_unvalidated` and should be checked against the finished model.

## Checkpoint provenance

A matching artifact hash verifies a copy under the chosen serialization. Coordinate similarity can help investigate a documented parent or merge recipe. Shared initialization, sibling fine-tunes and direct descent can all produce very similar weights. A linear blend can be checked against its stated sources and coefficients. A student trained on teacher outputs can have entirely different weight coordinates. Establishing training history requires independent records of the checkpoints, procedure and data.

## Precision, transformations and training snapshots

The exact comparison and recipe suites include float64 perturbations, negative controls for wrong coefficients and PEFT's merged-weight oracle. Independent dense NumPy calculations checked rank and energy against the compact LoRA decomposition. An ordered public Pythia-70M example (training steps 1000, 2000 and 3000) yielded whole-checkpoint symmetric relative L2 values 0.638421, 0.428873 and 0.844296 for adjacent pairs and endpoints. A separate float64 NumPy implementation reproduced all three values and block results; its largest absolute difference across the leading ten singular values of layer 0's attention output update was 2.45e-15 or less. These snapshots belong to one documented run. Coordinate resemblance alone cannot identify historical origin. [Pythia releases and training procedure](https://huggingface.co/EleutherAI/pythia-70m)

## Reproduce the MergeKit positive and negative controls

In a Python 3.12 environment, install the local MergeLens checkout and the optional upstream tools, then use a new output directory.

```sh
python -m pip install . 'mergekit==0.1.5' 'transformers>=5.20.2,<6' 'accelerate>=1.16,<2'
python examples/mergekit_linear_fixture.py mergekit-example
```

The script creates two one-layer Llama checkpoints and invokes the actual `mergekit-yaml` executable on CPU. MergeKit normalizes weights 1 and 3. MergeLens verifies the resulting safetensors with the declared coefficients and repeats the measurement with reversed coefficients. The reported fixture produced zero and 3,243 out-of-tolerance coordinates respectively over 3,376 coordinates in 12 tensors. Both checks use zero tolerance and dyadic input values. The recipe verifier has an explicitly specified accumulation and cast policy. This exercise does not validate other MergeKit methods or bitwise equivalence for arbitrary floating inputs. [Executable fixture](examples/mergekit_linear_fixture.py)

## Experimental studies

The source-retrieval roster contains 11 known-history cases, including numerically indistinguishable histories. An upstream implementation of the LLM Biometrics Eq. 8 comparison, restricted here to one component and layer, made four correct selections, five wrong selections and two misses. This adaptation is not a full evaluation of the paper’s method. Direct Gram-matrix and SciPy calculations checked the representation comparisons on 12 Pythia hooks. A NumPy Gram calculation checked selected GPT-2 SAE decoder rows. The measured Pythia restoration yields failed to support a spectral-ranking advantage at the tested inspection budget. [Comparator implementation](https://github.com/OPTML-Group/LLM-Biometrics/tree/b9ad23f3c34e745ac75a84cc4d62cc60d7601f74) · [Methods and limitations](docs/research.md) · [Inspection experiment](docs/inspection.md)
