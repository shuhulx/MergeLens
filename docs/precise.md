# Local checkpoint evidence

Precise comparison answers two questions about immutable, dense, unquantized safetensors snapshots. Which stored coordinates differ? Does a candidate match an explicitly supplied transformation within a specified tolerance? Both questions require a shared coordinate system. Names and shapes alone cannot establish alignment under neuron permutations. Neither workflow establishes ancestry or behavioural effects.

## Inspect coordinates

From a checkout with the package installed, generate the synthetic inputs once in an unused directory.

```sh
python examples/precise_fixtures.py mergelens-inputs
mergelens compare mergelens-inputs/base.safetensors mergelens-inputs/candidate.safetensors --precise --chunk-elements 65536 --json diff.json --report diff.html
```

A safetensors file, a directory of shards, or a local checkpoint directory with a safetensors index can be used for either input. For a directory, select the specific checkpoint snapshot. The loader checks the index against shard headers and rejects duplicate keys. Remote IDs, PyTorch pickle files and quantized or packed model semantics are outside this workflow. Integer buffers receive coordinate equality checks only.

The `mergelens.precise.v1` JSON includes every tensor in the union and metadata for each available side. Each row has a source name, original shape, element count, original dtype and status. Coverage reports counts for both arms and the number of elements whose equality could be assessed. The terminal and self-contained HTML show the largest relative changes; `--top N` controls display only. Numeric equality at every comparable coordinate is reported independently of raw content identity.

```python
from mergelens.precise import compare_checkpoints
from mergelens.precise.report import write_report
from pathlib import Path

root = Path("mergelens-inputs")
result = compare_checkpoints(root / "base.safetensors", root / "candidate.safetensors")
write_report(result, Path("api-diff.json"), Path("api-diff.html"))
```

### Measurement policy

- Float16, bfloat16, float32 and float64 values are represented exactly when promoted to binary64 for measurements. Cross-float comparison uses the represented values with no equality tolerance. Significantly different original dtypes can nevertheless compare numerically equal.
- Integer and boolean pairs use exact equality, including signed/unsigned integers above 2⁵³. Their numerical distances are unavailable. Integer/float mixtures and unknown dtype pairs receive `unsupported_dtype`.
- Signed zeros compare equally. A matching empty pair has exact equality, changed count zero and undefined fractions and distances. Any nonfinite coordinate withholds the tensor's equality and metrics and contributes to a count of affected coordinates. Missing names and shape mismatches remain separate rows. The file inputs must remain unchanged throughout the job.
- L1 is the sum of absolute coordinate differences. L2 is the Euclidean norm of the difference. The symmetric relative L2 is twice that distance divided by the sum of the input norms. It gives zero for two zero tensors and two for a zero tensor paired with a nonzero tensor. Angles are unavailable in either zero-norm case.
- Finite floating inputs use power-of-two scaling before squares and aggregation. An unrepresentable result gets a null value and a named `range_fields` entry. Relative quantities can remain available even when absolute norms exceed binary64 range. Angle calculations use a second pass to measure half the squared distance between unit vectors. The displayed cosine can round to one while its separately computed deficit remains positive. The synthetic fixture gives a deficit of approximately 5e−21. Rounding can still obscure changes below the precision of normalization.
- A `complete` precise comparison means equality coverage on the whole union. Inspect per-row angular and range statuses for metric availability. The report does not fill unavailable metrics with zeros.
- The `weight_content_sha256` identity covers sorted logical tensor names, original shapes and dtypes, and exact stored bytes. Its initial domain separator is ASCII `mergelens-weight-content-v1` followed by a zero byte. For each tensor sorted by Unicode name, hash the 8-byte unsigned big-endian metadata length, the ASCII compact Python JSON encoding of `[name,dtype,shape]` with `ensure_ascii=True`, the 8-byte unsigned big-endian payload length and the exact payload in file order. Reordering or resharding preserves this identity. A signed-zero bit or a dtype change can alter it even when all coordinates compare equal. This digest excludes file header metadata, model configuration, tokenizer, executable code and training history.

### Memory and runtime

The directory index uses safetensors header inspection. Arithmetic reads contiguous byte ranges directly, including chunks that split wide rows. No full-tensor call or model construction is needed. Fixed-width input blocks, binary64 work arrays and temporary masks scale with `--chunk-elements`. The reported working estimates of 192 bytes per element for comparison and 224 for recipe verification cover foreseeable block temporaries. Header metadata, one output row per tensor, allocator overhead, Python, the imported framework and filesystem caching add to process and system memory. Logical content hashing scans each file payload as a separate bounded pass. Small chunks increase the number of file operations.

## Verify a supplied linear recipe

```sh
mergelens verify-recipe mergelens-inputs/correct.json mergelens-inputs/blend.safetensors --json verified.json --report verified.html
mergelens verify-recipe mergelens-inputs/wrong.json mergelens-inputs/blend.safetensors --json mismatch.json --report mismatch.html
```

The second invocation exits with status 1 after writing the evidence. The JSON specification accepts local source paths relative to its own directory. Supply the parents in accumulation order.

```json
{
  "schema_version": "mergelens.recipe.v1",
  "kind": "linear",
  "parents": [
    {"path": "base.safetensors", "coefficient": 0.25},
    {"path": "other.safetensors", "coefficient": 0.75}
  ],
  "output_dtype": "F64",
  "atol": 0,
  "rtol": 0
}
```

The method accepts any finite signed coefficients and does not normalize them. For each coordinate, it accumulates weighted inputs in binary64, casts once to the declared F16/F32/F64 output dtype, and compares to the candidate stored in that dtype. Operations use the host NumPy rounding behaviour. A coordinate exceeds tolerance when `abs(candidate - expected) > atol + rtol * abs(expected)`. The defaults give exact equality in the declared output precision. Missing parents, incomplete coverage, unsupported values, nonfinite computations and output dtype mismatches prevent whole-checkpoint confirmation. An incomplete result still includes any measured violations. Different recipes can yield identical tensors, particularly with linearly dependent parents.

## Verify a plain LoRA adapter

```sh
python examples/precise_lora_fixture.py mergelens-lora
mergelens verify-recipe mergelens-lora/recipe.json mergelens-lora/merged.safetensors --json lora.json --report lora.html
```

The fixture generator uses PEFT 0.21.3 or 0.22.0 and its own `merge_and_unload` on a tiny synthetic PyTorch module with fixed weights. Install that optional reference package to generate the fixture. Verification itself reads only the safetensors files and adapter JSON.

```json
{
  "schema_version": "mergelens.recipe.v1",
  "kind": "lora",
  "base": "base.safetensors",
  "adapter": "adapter",
  "module_contract": "untied_torch_linear",
  "output_dtype": "F32",
  "atol": 1e-6,
  "rtol": 1e-6
}
```

This contract covers a single plain float32 adapter saved by PEFT 0.21.3 or 0.22.0 applied to ordinary, untied torch.nn.Linear targets. The caller declares that architecture assumption. In PEFT's saved naming convention, the factors for `proj.weight` are `base_model.model.proj.lora_A.weight` and `base_model.model.proj.lora_B.weight`. The checker requires explicit target-module names and validates every saved factor against a base target. It reads rank and alpha from the adapter configuration, checks dimensions, uses B (out × rank) times A (rank × in) scaled by alpha/r and adds the base. The reference calculation uses sequential float32 products/sums in rank order within bounded row/column segments. Optimized GEMM can round differently, so residuals and tolerances are included. Untargeted tensors must agree as well. The supplied base and its weight digest define the recipe input; a model-name hint in an adapter is not a verified parent identifier.

Unknown config fields or unsupported active variants produce an explicit unsupported result. Exclusions include fan-in/fan-out or Conv1D orientation, rsLoRA, DoRA, active bias updates, embeddings, trainable tokens, nonempty modules_to_save, rank/alpha patterns, quantized weights, parameter targeting, multiple adapters and initializations that transform the base. PEFT's general merging semantics extend beyond this contract. [PEFT LoRA reference](https://huggingface.co/docs/peft/en/package_reference/lora)

```python
from mergelens.precise.recipe import verify_recipe

evidence = verify_recipe("mergelens-lora/recipe.json", "mergelens-lora/merged.safetensors")
assert evidence["status"] == "consistent"
```

A complete pass means the candidate is consistent with the supplied recipe within the stated tolerances. It cannot pin down unique historical origin.
