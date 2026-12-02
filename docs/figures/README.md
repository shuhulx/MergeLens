# Pythia-70M checkpoint distances

The [figure](checkpoint-distances.png) compares three checkpoints from the same Pythia-70M training run. Each bar compares two complete sets of model weights. Each point compares the weights in one transformer block between the indicated training steps. The top panel also includes weights outside the six numbered blocks, including embedding weights. Its values cannot be recovered by averaging the block distances.

For baseline weights *x* and candidate weights *y*, symmetric relative L2 is 2‖*y* − *x*‖₂ / (‖*x*‖₂ + ‖*y*‖₂). A value of zero means the weights are identical. The distance is dimensionless. These are distances between saved snapshots. The intermediate training path and changes in model behaviour are unmeasured.

The [data table](checkpoint-distances.csv) contains the full precision values for all three pairs, both for the whole checkpoint and for each tensor group. Each whole-checkpoint comparison covers 70,426,624 values across 76 tensors. A separate NumPy implementation checked the reported distances. [Validation](../../VALIDATION.md#precision-transformations-and-training-snapshots) · [Metric definition and grouping](../series.md#follow-an-ordered-series)

## Recreate the figure

From the project root, run the commands below with Python 3.11 or 3.12. Matplotlib is needed only to draw this figure. The script uses the included CSV by default.

```sh
python -m pip install 'matplotlib==3.10.8'
python docs/figures/plot_checkpoint_distances.py --output pythia-distances.png
```

## Recompute the measurements

Download each pinned `model.safetensors` file from [EleutherAI/pythia-70m](https://huggingface.co/EleutherAI/pythia-70m). Use the indicated local filenames. The three downloads total about 845 MB.

| Local filename | Snapshot | SHA-256 of file |
| --- | --- | --- |
| `step1000.safetensors` | [Step 1000](https://huggingface.co/EleutherAI/pythia-70m/resolve/0fa739a8417c3c7d2a98ed3b283cacec67fd61df/model.safetensors) | `09883f904c4a50de85c682cdfa0434aaf34e62392fe883e58410d12d39b1ee88` |
| `step2000.safetensors` | [Step 2000](https://huggingface.co/EleutherAI/pythia-70m/resolve/978373d6e469beb1131434e60a4c3cad051620a2/model.safetensors) | `2797aae83a6f65521e58345929853ff176890161743afee9db3d030b72f7bb90` |
| `step3000.safetensors` | [Step 3000](https://huggingface.co/EleutherAI/pythia-70m/resolve/58dcbb5909a770307c4e857ba0d74e2343cbf406/model.safetensors) | `da2767b663c1a80cecd89c33f182cbba924de43e6474c51f214d1b2e807e7b4a` |

With the files in your working directory and MergeLens installed, generate the comparison on CPU. The distances use the stored weight values and require no model inference or spectral decomposition.

```sh
mergelens series step1000.safetensors step2000.safetensors step3000.safetensors \
  --label step1000 --label step2000 --label step3000 \
  --spectral-elements 0 --json pythia-series.json
python docs/figures/plot_checkpoint_distances.py --series pythia-series.json --output pythia-distances.png
```
