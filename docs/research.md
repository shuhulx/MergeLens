# Experimental checkpoint and representation analysis

Run the examples from the root of a v3.0.0 source checkout with MergeLens installed. They read local files and write JSON or standalone HTML to new output paths.

## Comparing possible checkpoint sources

```sh
mergelens research relationships examples/relationships/manifest.json --json retrieval.json --report retrieval.html
```

The example supplies 11 exploratory cases from two public model families and two constructed control families. Each compares a 32 × 32 coordinate slice or synthetic matrix to an explicit candidate pool. Sources, coordinate scope, selection, exclusions, thresholds and evidence digest live in the specification. Each observation reports matched and expected coordinates. The examples include Pythia training steps, SmolLM2 instruction tuning, independent starts of a small linear regressor, a shared-base sibling, an adapter update, a cast, a missing source and distinct histories yielding identical arrays. [Pythia](https://huggingface.co/EleutherAI/pythia-70m) · [SmolLM2 instruction checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

For each requested metric the rule selects the unique best candidate passing the specified threshold. Ties and incomplete candidate coverage cause abstention. A correct retrieval selects one documented source present in the declared pool. Correct abstention requires independent evidence that every eligible source is absent. Unknown truth remains unscored. This procedure compares weight sources. It cannot identify a teacher whose outputs were used for distillation. Overlap of model identities or family identifiers across declared splits is rejected. The protocol relies on accurate family and source declarations. SHA-256 binds the evidence to those declarations without authenticating the history.

On this finite roster, normalized L2 selected a documented source in 6 cases and a wrong source in 5. Leading-left-subspace overlap selected 4 correctly, 5 incorrectly and abstained on 2 cases with a source present. The exactly equal dyadic copy and distinct-parent blend give the same observations and retrieval decision, with different historical answers. No independent family sample supports a population error interval. The additional structural measurements did not improve source retrieval on this roster.

Use `mergelens.research.relationships.evaluate_relationships(path)` with `mergelens.relationship-study.v1`. This protocol evaluates externally supplied structural measurements and labels. For trained provenance attribution methods, their training population, revisions and separate evaluation protocol are necessary for a fair comparison. [Model Provenance Kit](https://github.com/cisco-ai-defense/model-provenance-kit)

## Saved representation drift

```sh
python examples/representation_fixture.py saved-activations
mergelens research representations saved-activations/a.json saved-activations/b.json --rank 2 --json drift.json --report drift.html
```

The fixture rotates the feature axes while preserving sample geometry. Each manifest pins a safetensors matrix, key, dtype and shape. It declares model and revision, dataset and revision, ordered unique sample IDs, attended token sequences, tokenizer revision, prompt configuration, truncation, pooling and hook. These shared conditions must agree exactly. Width may differ. Per-sample symmetric L2 requires a caller-declared common coordinate system. Use `unregistered` if no such alignment is established.

The report gives biased linear CKA and the principal angles between leading **sample-space** left singular modes of the column-centered matrices. The cutoff must have adequate rank and a singular-value gap. A cyclic shift of one sample list gives a descriptive control. High CKA can persist under sample permutation, especially when width exceeds sample count. These are finite-cohort summaries. The artifact reader bounds matrix size at two million values, the smaller dimension at 2,048, sample count at 4,096 and each CKA Gram matrix at two million values. [Linear CKA](https://arxiv.org/abs/1905.00414)

For Pythia-70M steps 1000 and 3000 on 12 fixed benign prompts, final-token layer-0 attention-output CKA was 0.71334 and shifted-row CKA was 0.46061. The two principal angles were 0.277 and 0.959 radians. A separate centered-Gram calculation and SciPy principal-angle calculation checked all 12 attention and MLP hooks. The high-dimensional, small-sample cohort supports descriptive comparisons only.

## SAE Lens decoder files

```sh
mergelens research sae-decoder PATH_TO_SAE --feature 0 --feature 1 --feature 2 --json decoder.json
```

The reader accepts a standard SAE Lens `cfg.json` and `sae_weights.safetensors` with `W_dec` shaped [features, input width]. The historical GPT2-small residual-stream export also uses this layout. For selected rows, it reports Euclidean norms and within-dictionary pairwise cosines. A zero decoder row has undefined cosine. At most 256 requested features and width 16,384 are supported. All weight bytes are streamed for content identity. Encoder inference, crosscoder training, inter-dictionary correspondence and semantic labels are outside scope. Applications needing trained dictionary execution can use SAE Lens directly. [SAE Lens](https://github.com/decoderesearch/SAELens)

On the MIT-licensed GPT2-small layer-0 residual dictionary, the decoder shape was 24,576 × 768. Rows 0 and 1 had cosine 0.0202234. An independent NumPy Gram calculation verified the three selected row norms and pairwise cosines. [Pinned public dictionary](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted/tree/57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9/blocks.0.hook_resid_pre)

## Expected rounding profiles

Pass `--rounding-profile` to `verify-conversion` to measure both original-to-rounded and original-to-observed displacements by tensor and block. The main residual always compares the expected rounded values against the actual candidate. The two additional measurements cost extra bounded passes over the inputs. Supported casts and nonfinite policies are unchanged. Packed integer formats require format-specific scales, zero points and layout rules.

## Python API

`mergelens.research.representations.compare_representations(baseline, candidate, rank=2)` reads aligned manifests. `mergelens.research.sae.inspect_sae(directory, features=[0, 1])` reads selected decoder rows. Both return the same versioned dictionaries as the CLI.
