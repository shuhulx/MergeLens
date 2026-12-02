# Checkpoint series and adapter spectra

## Follow an ordered series

Supply two or more immutable local safetensors checkpoints in observation order. A path can name a single file or a standard indexed checkpoint directory. Labels are optional and must be distinct. From the root of a v3.0.0 source checkout, run the example below to change one weight and then restore it.

```sh
python examples/precise_fixtures.py series-fixture
cd series-fixture
mergelens series base.safetensors candidate.safetensors base.safetensors \
  --label origin --label perturbation --label restored \
  --spectral-key proj.weight --json series.json --report series.html
```

From the repository root, `python examples/series_fixture.py series-api-demo` runs the same example through the Python API. Both adjacent comparisons change 1 of 3 coordinates, with symmetric relative L2 of approximately 1e-10. The first-to-last comparison has zero changed coordinates. Incremental and cumulative differences measure endpoint displacements. A cumulative difference does not sum the lengths of the intervening updates.

```python
from mergelens.series import analyze_series

result = analyze_series(
    ["base.safetensors", "candidate.safetensors", "base.safetensors"],
    labels=["origin", "perturbation", "restored"],
    spectral_keys=["proj.weight"],
)
for edge in result["comparisons"]:
    print(edge["from_index"], edge["to_index"], edge["coverage"], edge["summary"])
```

An ordered list of N snapshots produces 2N−3 comparisons. The first edge serves both roles. The `mergelens.series.v1` evidence records weight-content digests, labels, pair roles, union coverage and per-tensor results. Different paths can contain identical weights. User-supplied order and content hashes alone cannot establish a training history.

For a block, flatten and concatenate matching finite, real floating-point tensors from each side to obtain x and y. The reported displacement is ‖y−x‖₂, with symmetric relative value 2‖y−x‖₂/(‖x‖₂+‖y‖₂). Two zero vectors give zero. Whole-checkpoint displacement uses the same pooling rule across all blocks. Block keys use the full prefix through the first numbered layer, layers, block, blocks or h component. Unrecognized keys share a separate group. Exact changed-coordinate counts also include supported integer and Boolean pairs. Read `compared_elements`, `displacement_elements`, per-key statuses and both arms' counts before comparing results. Missing or incompatible tensors can change which coordinates contribute across edges.

On selected finite 2-D float tensors, a CPU float64 SVD of the scaled coordinate difference reports up to ten leading singular values and their shares of total squared singular value energy. Numerical rank counts values above σ₁ × max(rows, columns) × binary64 machine epsilon. A zero matrix has rank zero and undefined energy fractions. The default per-matrix limit is 16,384 elements. Use `--spectral-key` repeatedly to select exact names, `--spectral-elements 0` to disable spectra, or raise the limit to at most 2,000,000 elements. The smaller matrix dimension cannot exceed 2,048. Dense SVD needs matrix-sized working memory and its runtime depends on both dimensions. Scalar differences remain chunked. The series holds tensor metadata and comparison evidence in memory, so report size grows with the number of edges and keys.

## Inspect plain LoRA factors

For supported float32 adapters saved by PEFT 0.21.3 or 0.22.0 targeting explicitly declared untied dense linear weights, inspect the effective update before adding it to the base. Both producer versions were exercised against the local merge fixture. The fixture generator requires one of those PEFT versions. Inspection itself uses the core MergeLens dependencies. Start this example from the root of the source checkout.

```sh
python examples/precise_lora_fixture.py adapter-fixture
cd adapter-fixture
mergelens inspect-adapter base.safetensors adapter \
  --module-contract untied_torch_linear --json adapter.json --report adapter.html
```

```python
from mergelens.series.adapter import inspect_adapter

result = inspect_adapter("base.safetensors", "adapter", module_contract="untied_torch_linear")
print(result["status"], result["modules"])
```

On the generated 3 × 4 fixture, the 2 × 2 core gives singular values 5.1024074 and 0.0670912, numerical rank 2, Frobenius norm 5.1028485 and leading energy fraction 0.9998271.

For Δ=(α/r)BA, thin QR of B and Aᵀ yields triangular factors Rb and Ra. Orthogonal multiplication preserves singular values, so the small core Rb Raᵀ gives the nonzero spectrum of the original update after scaling. The calculation keeps the factors, triangular factors and a core of at most r² elements in memory. Base norms are read in chunks. Each input factor and r² must individually fit `--factor-elements` (default and hard maximum 2,000,000), and r cannot exceed 2,048.

The `mergelens.adapter.v1` output reports ‖Δ‖F, ‖Δ‖F/‖base‖F, numerical rank and leading modal energy fractions. A module contribution is ‖Δ_module‖F² divided by the summed squared update norms across all supported targets. A single nonzero module therefore contributes 1 regardless of its size. Fractional contributions are withheld for incomplete coverage or zero total energy. Near-cancelling factors can lose rank information. The conservative threshold is machine epsilon × max(output width, input width, r) × |α/r| × ‖A‖F × ‖B‖F. A product below this resolution with nonzero factors has indeterminate mode and module energy fractions. The unrounded mathematical update can differ from the stored change after a float32 merge.

These diagnostics describe parameter coordinates. A large update or concentrated energy does not establish behavioural influence. Coordinate alignment, documented provenance and independent evaluation records are separate requirements for interpreting observed relationships.
