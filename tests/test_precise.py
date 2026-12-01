"""Independent controls for the exact coordinate contract."""

import hashlib
import json
from decimal import Decimal, localcontext

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from mergelens.cli import app
from mergelens.precise import compare_checkpoints
from mergelens.precise.recipe import verify_recipe


def test_delta_precision_norms_range_and_chunking(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    max_f = np.finfo(np.float64).max
    left = {
        "tiny": np.array([1.0, 0.0]),
        "ulp": np.array([1.0]),
        "overflow": np.array([-max_f, max_f]),
        "cancel": np.array([max_f, 0.0]),
        "zeros": np.array([0.0, -0.0]),
        "onezero": np.array([0.0]),
    }
    right = {
        "tiny": np.array([1.0, 1e-10]),
        "ulp": np.nextafter(left["ulp"], 2.0),
        "overflow": -left["overflow"],
        "cancel": np.array([max_f, 1.0]),
        "zeros": -left["zeros"],
        "onezero": np.array([1.0]),
    }
    save_file(left, a)
    save_file(right, b)
    with localcontext() as ctx:
        ctx.prec = 80
        expected = 1 - 1 / (1 + Decimal.from_float(1e-10) ** 2).sqrt()
    for chunk in [1, 2, 257]:
        result = compare_checkpoints(a, b, chunk_elements=chunk)
        rows = {r["name"]: r for r in result["tensors"]}
        tiny = rows["tiny"]
        assert tiny["cosine"] == 1
        assert tiny["changed_count"] == 1
        assert tiny["cosine_deficit"] == pytest.approx(float(expected), rel=1e-14, abs=1e-35)
        assert tiny["normalized_l2"] == pytest.approx(1e-10, rel=1e-14, abs=1e-30)
        assert rows["ulp"]["max_abs"] == np.spacing(1.0)
        assert rows["overflow"]["status"] == "numerical_range"
        assert rows["overflow"]["max_abs"] is None and rows["overflow"]["delta_l2"] is None
        assert rows["overflow"]["normalized_l2"] == pytest.approx(2.0)
        assert rows["cancel"]["delta_l1"] == 1.0
        assert (
            rows["zeros"]["numerically_equal"] and rows["zeros"]["angle_status"] == "both_zero_norm"
        )
        assert (
            rows["onezero"]["normalized_l2"] == 2.0
            and rows["onezero"]["angle_status"] == "one_zero_norm"
        )
        assert result["coverage"]["union_tensors"] == len(left)
        json.dumps(result, allow_nan=False)


def test_local_coverage_and_dtype_ledger(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    i = 2**63 - 1
    save_file(
        {
            "a": np.ones(3),
            "e": np.empty(0),
            "n": np.array([np.nan]),
            "i": np.array([i], dtype="<i8"),
            "unsupported": np.array([1]),
            "mixed_float": np.array([1], dtype="<f4"),
            "shape": np.ones(1),
        },
        a,
    )
    save_file(
        {
            "b": np.ones(3),
            "e": np.empty(0),
            "n": np.array([np.nan]),
            "i": np.array([i + 1], dtype="<u8"),
            "unsupported": np.array([1.0]),
            "mixed_float": np.array([1.0]),
            "shape": np.ones(2),
        },
        b,
    )
    result = compare_checkpoints(a, b, chunk_elements=1)
    rows = {r["name"]: r for r in result["tensors"]}
    assert result["status"] == "incomplete" and result["numerically_equal"] is None
    assert [rows[k]["status"] for k in ("a", "b", "e", "n", "i", "unsupported", "shape")] == [
        "missing_candidate",
        "missing_baseline",
        "empty",
        "nonfinite",
        "exact_only",
        "unsupported_dtype",
        "shape_mismatch",
    ]
    assert rows["i"]["changed_count"] == 1
    assert rows["n"]["changed_count"] is None
    assert rows["mixed_float"]["numerically_equal"]


def test_copy_resharded_and_report(tmp_path, monkeypatch):
    from mergelens.compare.loader import ModelHandle

    def forbid(*_):
        pytest.fail("precise diff materialized a full tensor")

    monkeypatch.setattr(ModelHandle, "get_tensor", forbid)
    a = tmp_path / "a.safetensors"
    b = tmp_path / "sharded"
    b.mkdir()
    values = {"s": np.array([1.0, 2.0]), "<t>": np.array([-0.0])}
    save_file(values, a)
    for i, (k, v) in enumerate(values.items()):
        save_file({k: v}, b / f"{i}.safetensors")
    assert (
        hashlib.sha256(a.read_bytes()).digest()
        != hashlib.sha256((b / "0.safetensors").read_bytes()).digest()
    )
    report = tmp_path / "result.html"
    out = tmp_path / "result.json"
    args = [
        "compare",
        str(a),
        str(b),
        "--precise",
        "--chunk-elements",
        "1",
        "--report",
        str(report),
        "--json",
        str(out),
    ]
    cli = CliRunner().invoke(app, args)
    assert cli.exit_code == 0, cli.output
    result = json.loads(out.read_text())
    assert (
        result["numerically_equal"]
        and result["baseline"]["weight_content_sha256"]
        == result["candidate"]["weight_content_sha256"]
    )
    assert "&lt;t&gt;" in report.read_text()


def test_linear_recipe_signed_unconstrained_coefficients(tmp_path):
    x = np.array([2.0, 4.0])
    y = np.array([2.0, 8.0])
    for name, v in (("a", x), ("b", y), ("c", 2 * x - y / 4)):
        save_file({"w": v}, tmp_path / (name + ".safetensors"))
    spec = {
        "schema_version": "mergelens.recipe.v1",
        "kind": "linear",
        "output_dtype": "F64",
        "parents": [
            {"path": "a.safetensors", "coefficient": 2},
            {"path": "b.safetensors", "coefficient": -0.25},
        ],
    }
    p = tmp_path / "recipe.json"

    def evaluate():
        p.write_text(json.dumps(spec))
        return verify_recipe(p, tmp_path / "c.safetensors", chunk_elements=1)

    assert evaluate()["status"] == "consistent"
    spec["parents"][1]["coefficient"] = 0.25
    diff = evaluate()
    assert diff["status"] == "inconsistent" and diff["coverage"]["outside_tolerance_count"] == 2
    save_file({"missing-key": x}, tmp_path / "c.safetensors")
    assert evaluate()["status"] == "incomplete"


def test_peft_merge_supported_wrong_scale_and_unsupported(tmp_path):
    # Local integration with the independent installed PEFT merge operation.
    from pathlib import Path
    from runpy import run_path

    pytest.importorskip("peft")
    root = tmp_path / "peft-merge"
    create = run_path(
        str(Path(__file__).resolve().parents[1] / "examples/precise_lora_fixture.py")
    )["create"]
    create(root)
    recipe = root / "recipe.json"
    actual = root / "merged.safetensors"
    for chunk in (1, 3, 6, 99):
        assert verify_recipe(recipe, actual, chunk_elements=chunk)["status"] == "consistent"
    config = root / "adapter" / "adapter_config.json"
    cfg = json.loads(config.read_text())
    cfg["lora_alpha"] *= 2
    config.write_text(json.dumps(cfg))
    result = verify_recipe(recipe, actual)
    assert result["status"] == "inconsistent" and result["coverage"]["outside_tolerance_count"] > 0
    saved_version = cfg["peft_version"]
    cfg["peft_version"] = "unknown"
    config.write_text(json.dumps(cfg))
    unsupported = verify_recipe(recipe, actual)
    assert unsupported["status"] == "unsupported" and "peft_version" in unsupported["message"]
    cfg["peft_version"] = saved_version
    cfg["use_rslora"] = True
    config.write_text(json.dumps(cfg))
    result = verify_recipe(recipe, actual)
    assert result["status"] == "unsupported" and "use_rslora" in result["message"]


def test_unrepresentably_small_angle_is_unavailable(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    save_file({"w": np.array([1e300, 0.0])}, a)
    save_file({"w": np.array([1e300, 1e-200])}, b)
    row = compare_checkpoints(a, b)["tensors"][0]
    assert row["changed_count"] == 1 and row["delta_l2"] == 1e-200
    assert row["cosine_deficit"] is None and row["angle_status"] == "numerical_range"


def test_mixed_precision_blocks_match_float64_reference(tmp_path):
    import torch
    from safetensors.torch import save_file as save_torch

    rng = np.random.default_rng(417)
    values = rng.uniform(-2, 2, size=257)
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    base = torch.tensor(values).to(torch.bfloat16)
    save_torch({"bf": base, "flag": torch.tensor([True, False])}, str(a))
    save_file({"bf": values, "flag": np.array([True, True])}, b)
    delta = values - base.double().numpy()
    expected = (np.abs(delta).sum(), np.linalg.norm(delta), np.abs(delta).max())
    for chunk in (1, 23, 4096):
        rows = {r["name"]: r for r in compare_checkpoints(a, b, chunk_elements=chunk)["tensors"]}
        np.testing.assert_allclose(
            [rows["bf"][key] for key in ("delta_l1", "delta_l2", "max_abs")],
            expected,
            rtol=5e-15,
            atol=1e-17,
        )
        assert rows["flag"]["status"] == "exact_only" and rows["flag"]["changed_count"] == 1
