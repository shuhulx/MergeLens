"""Verify a user's linear combination or plain torch.nn.Linear LoRA hypothesis."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from mergelens.__about__ import __version__
from mergelens.compare.loader import has_packed_weight_keys
from mergelens.precise.measure import Read, measure
from mergelens.precise.storage import DTYPES, FLOATS, Checkpoint, Tensor


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _linear_read(tensors: list[Tensor], weights: list[float], dtype: str) -> Read:
    def read(start: int, stop: int) -> np.ndarray:
        result = np.zeros(stop - start, dtype=np.float64)
        for tensor, weight in zip(tensors, weights):
            result += weight * tensor.read(start, stop).astype(np.float64, copy=False)
        return result.astype(DTYPES[dtype], copy=False)

    return read


def _lora_read(base: Tensor, a: Tensor, b: Tensor, scale: float) -> Read:
    rank, width = a.shape

    def read(start: int, stop: int) -> np.ndarray:
        out = base.read(start, stop).copy()
        pos = start
        while pos < stop:
            row, col = divmod(pos, width)
            count = min(width - col, stop - pos)
            update = np.zeros(count, dtype=np.float32)
            for k in range(rank):
                coeff = b.read(row * rank + k, row * rank + k + 1)[0]
                update += coeff * a.read(k * width + col, k * width + col + count)
            out[pos - start : pos - start + count] += np.float32(scale) * update
            pos += count
        return np.asarray(out)

    return read


# Saved config fields verified against PEFT 0.21.3 and 0.22.0.
_INACTIVE: dict = {
    "exclude_modules": None,
    "layers_to_transform": None,
    "layers_pattern": None,
    "bias": "none",
    "use_rslora": False,
    "use_dora": False,
    "lora_bias": False,
    "modules_to_save": None,
    "rank_pattern": {},
    "alpha_pattern": {},
    "fan_in_fan_out": False,
    "target_parameters": None,
    "layer_replication": None,
    "megatron_config": None,
    "trainable_token_indices": None,
    "loftq_config": {},
    "eva_config": None,
    "corda_config": None,
    "astra_config": None,
    "lora_ga_config": None,
    "velora_config": None,
    "alora_invocation_tokens": None,
    "use_qalora": False,
    "monteclora_config": None,
    "use_bdlora": None,
    "arrow_config": None,
    "kasa_config": None,
    "ensure_weight_tying": False,
}
_ALLOWED = {
    "peft_type",
    "task_type",
    "target_modules",
    "auto_mapping",
    "peft_version",
    "base_model_name_or_path",
    "revision",
    "inference_mode",
    "r",
    "lora_alpha",
    "lora_dropout",
    "init_lora_weights",
    "megatron_core",
    "qalora_group_size",
} | set(_INACTIVE)


def _lora_targets(
    base: Checkpoint, adapter: Checkpoint, conf: dict
) -> tuple[dict[str, tuple[Tensor, Tensor]], float]:
    if conf.get("peft_type") != "LORA":
        raise ValueError("Expected PEFT LORA adapter_config.json")
    if conf.get("peft_version") not in ("0.21.3", "0.22.0"):
        raise ValueError(
            "Supported adapter configuration must declare tested peft_version 0.21.3 or 0.22.0"
        )
    unknown = conf.keys() - _ALLOWED
    if unknown:
        raise ValueError("Unsupported PEFT fields: " + ", ".join(sorted(unknown)))
    for key, default in _INACTIVE.items():
        if conf.get(key, default) != default:
            raise ValueError(f"Unsupported active PEFT option {key}")
    if conf.get("init_lora_weights", True) not in (True, False, "gaussian"):
        raise ValueError("Unsupported nonstandard initialization/base transformation")
    modules = conf.get("target_modules")
    if (
        not isinstance(modules, list)
        or not modules
        or not all(isinstance(x, str) and x and x != "all-linear" for x in modules)
    ):
        raise ValueError("Expected a list of ordinary torch.nn.Linear target module names")
    rank = conf.get("r")
    if type(rank) is not int or rank < 1:
        raise ValueError("Expected positive integer adapter rank")
    scale = _number(conf.get("lora_alpha"), "lora_alpha") / rank
    targets: dict[str, tuple[Tensor, Tensor]] = {}
    used: set[str] = set()
    for name, tensor in base.tensors.items():
        if not name.endswith(".weight"):
            continue
        module = name[:-7]
        if not any(module == t or module.endswith("." + t) for t in modules):
            continue
        prefix = "base_model.model." + module
        akey, bkey = prefix + ".lora_A.weight", prefix + ".lora_B.weight"
        if akey not in adapter.tensors or bkey not in adapter.tensors:
            raise ValueError(f"Missing plain A/B factors for {module}")
        a, b = adapter.tensors[akey], adapter.tensors[bkey]
        if (
            len(tensor.shape) != 2
            or a.shape != (rank, tensor.shape[1])
            or b.shape != (tensor.shape[0], rank)
        ):
            raise ValueError(f"Incompatible rank/orientation/shapes for {module}")
        if {a.dtype, b.dtype, tensor.dtype} != {"F32"}:
            raise ValueError(f"Only float32 linear LoRA supported: {module}")
        targets[name] = (a, b)
        used.update((akey, bkey))
    if set(adapter.tensors) != used or not targets:
        raise ValueError(
            "Unmatched adapter entries or no linear targets. Check base, target names, embedding/bias and modules_to_save options."
        )
    return targets, scale


def _require_dense(cp: Checkpoint) -> None:
    config_path = (cp.path if cp.path.is_dir() else cp.path.parent) / "config.json"
    if (
        config_path.is_file()
        and json.loads(config_path.read_text()).get("quantization_config") is not None
    ):
        raise ValueError("Quantized model weights are unsupported")
    if has_packed_weight_keys(cp.tensors):
        raise ValueError("Recognized packed quantization buffers are unsupported")


def verify_recipe(
    recipe_path: str | Path, candidate: str | Path, *, chunk_elements: int = 65536
) -> dict:
    """Check candidate against local sources identified by a versioned JSON recipe."""
    if type(chunk_elements) is not int or chunk_elements < 1:
        raise ValueError("chunk_elements must be a positive integer")
    path = Path(recipe_path).resolve()
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("schema_version") != "mergelens.recipe.v1":
        raise ValueError("Expected a mergelens.recipe.v1 JSON object")
    mode = spec.get("kind")
    fields = {"schema_version", "kind", "atol", "rtol", "output_dtype"}
    allowed = fields | ({"parents"} if mode == "linear" else {"base", "adapter", "module_contract"})
    if spec.keys() - allowed:
        raise ValueError(f"Unknown recipe fields: {sorted(spec.keys() - allowed)}")
    atol, rtol = (_number(spec.get(k, 0), k) for k in ("atol", "rtol"))
    if min(atol, rtol) < 0:
        raise ValueError("Tolerances must be nonnegative")
    dtype = spec.get("output_dtype")
    if dtype not in {"F16", "F32", "F64"}:
        raise ValueError("Declare output_dtype as F16, F32 or F64")
    actual = Checkpoint(candidate)
    targets: dict[str, tuple[Tensor, Tensor]] = {}
    scale = 0.0
    weights = []
    sources = []
    unsupported = None
    conf = None
    if mode == "linear":
        entries = spec.get("parents")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Provide a nonempty parents list")
        for item in entries:
            if (
                not isinstance(item, dict)
                or set(item) != {"path", "coefficient"}
                or not isinstance(item["path"], str)
            ):
                raise ValueError("Each linear parent needs path and coefficient")
            sources.append(Checkpoint(path.parent / item["path"]))
            weights.append(_number(item["coefficient"], "coefficient"))
        try:
            for cp in (*sources, actual):
                _require_dense(cp)
        except ValueError as exc:
            unsupported = str(exc)
        parent_ids = [p.identity(chunk_elements) for p in sources]
        accumulation = "float64; sequential products and addition in listed order, then IEEE cast to output_dtype"
        adapter_id = None
    elif mode == "lora":
        if not all(isinstance(spec.get(k), str) for k in ("base", "adapter")):
            raise ValueError("Declare base and adapter paths")
        base = Checkpoint(path.parent / spec["base"])
        sources = [base]
        parent_ids = [base.identity(chunk_elements)]
        adapter_dir = path.parent / spec["adapter"]
        adapter = Checkpoint(adapter_dir / "adapter_model.safetensors")
        adapter_id = adapter.identity(chunk_elements)
        conf = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        accumulation = "float32 B @ A in rank order, scale by alpha/r, add base; library GEMM can round differently"
        try:
            if dtype != "F32" or spec.get("module_contract") != "untied_torch_linear":
                raise ValueError(
                    "LoRA requires output_dtype F32 and module_contract untied_torch_linear"
                )
            _require_dense(base)
            _require_dense(actual)
            targets, scale = _lora_targets(base, adapter, conf)
        except ValueError as exc:
            unsupported = str(exc)
    else:
        raise ValueError("Supported recipe kinds: linear, lora")
    rows = []
    names = set(actual.tensors).union(*(p.tensors for p in sources))
    for name in sorted(names):
        tensors = [p.tensors.get(name) for p in sources]
        right = actual.tensors.get(name)
        row: dict = {
            "name": name,
            "candidate": right.info() if right else None,
            "parents": [t.info() if t else None for t in tensors],
        }
        if unsupported:
            row.update(status="unsupported_recipe", reason=unsupported)
        elif right is None or any(t is None for t in tensors):
            row["status"] = "missing_candidate" if right is None else "missing_parent"
        else:
            present = [t for t in tensors if t is not None]
            if any(t.shape != right.shape for t in present):
                row["status"] = "shape_mismatch"
            elif (
                any(t.dtype not in FLOATS for t in present)
                or right.dtype != dtype
                or (mode == "lora" and present[0].dtype != "F32")
            ):
                row["status"] = "unsupported_dtype"
            else:
                if mode == "linear":
                    read = _linear_read(present, weights, dtype)
                elif name in targets:
                    read = _lora_read(present[0], *targets[name], scale)
                else:
                    read = present[0].read
                with np.errstate(over="ignore", invalid="ignore"):
                    row.update(
                        measure(
                            read,
                            right.read,
                            right.size,
                            chunk_elements,
                            floating=True,
                            tolerance=(atol, rtol),
                        )
                    )
        rows.append(row)
    complete = (
        bool(rows)
        and not unsupported
        and all("outside_tolerance_count" in r or r["status"] == "empty" for r in rows)
    )
    violations = sum(r.get("outside_tolerance_count", 0) for r in rows)
    status = (
        "unsupported"
        if unsupported
        else "incomplete"
        if not complete
        else "inconsistent"
        if violations
        else "consistent"
    )
    return {
        "schema_version": "mergelens.verification.v1",
        "producer_version": __version__,
        "recipe": spec,
        "parents": parent_ids,
        "adapter": adapter_id,
        "adapter_config": conf,
        "candidate": actual.identity(chunk_elements),
        "settings": {
            "atol": atol,
            "rtol": rtol,
            "accumulation": accumulation,
            "output_dtype": dtype,
            "chunk_elements": chunk_elements,
            "estimated_block_workspace_bytes": 224 * chunk_elements,
            "tolerance_rule": "abs(candidate - expected) <= atol + rtol * abs(expected)",
        },
        "coverage": {
            "union_tensors": len(rows),
            "status_counts": dict(Counter(r["status"] for r in rows)),
            "checked_elements": sum(
                r["candidate"]["elements"] for r in rows if "outside_tolerance_count" in r
            ),
            "outside_tolerance_count": violations,
        },
        "status": status,
        "message": unsupported
        or {
            "incomplete": "Incomplete check. Inspect per-tensor status and measured violations.",
            "consistent": "Consistent with the supplied recipe within the stated tolerances.",
            "inconsistent": "Candidate exceeds the supplied tolerances.",
        }.get(status, ""),
        "tensors": rows,
    }
