"""Trajectory and compact-spectrum references on known checkpoint records."""

import json
import math

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from mergelens.cli import app
from mergelens.series import analyze_series
from mergelens.series.adapter import inspect_adapter


def test_ordered_edges_and_concatenated_norms(tmp_path):
    names = ["encoder.layers.0.a", "encoder.layers.0.b", "decoder.layers.0.a"]
    snapshots = [
        [np.diag([4.0, 3.0]), np.zeros(2), np.zeros(1)],
        [np.diag([1.0, 5.0]), np.array([2.0, 0.0]), np.ones(1)],
        [np.diag([2.0, 3.0]), np.array([1.0, 2.0]), np.ones(1)],
    ]
    paths = []
    for i, arrays in enumerate(snapshots):
        path = tmp_path / f"{i}.safetensors"
        save_file(dict(zip(names, arrays)), path)
        paths.append(path)
    result = analyze_series(paths, labels=["initial", "<early>", "late"], chunk_elements=1)
    edges = result["comparisons"]
    assert [(e["from_index"], e["to_index"], e["roles"]) for e in edges] == [
        (0, 1, ["incremental", "cumulative"]),
        (1, 2, ["incremental"]),
        (0, 2, ["cumulative"]),
    ]
    for edge in edges:
        start, end = (snapshots[edge[k]] for k in ("from_index", "to_index"))
        x, y = (np.concatenate([v.ravel() for v in arm[:2]]) for arm in (start, end))
        delta = np.linalg.norm(y - x)
        relative = 2 * delta / (np.linalg.norm(x) + np.linalg.norm(y))
        assert edge["layers"]["encoder.layers.0"]["normalized_l2"] == pytest.approx(relative)
        assert "decoder.layers.0" in edge["layers"]
        assert edge["coverage"]["compared_elements"] == 7
    matrix = next(r for r in edges[0]["tensors"] if r["name"] == names[0])
    assert matrix["spectrum"]["singular_values_top"] == pytest.approx([3.0, 2.0])
    assert matrix["spectrum"]["singular_energy_fractions_top"] == pytest.approx([9 / 13, 4 / 13])
    html = tmp_path / "series.html"
    out = tmp_path / "series.json"
    ret = CliRunner().invoke(
        app,
        [
            "series",
            *map(str, paths),
            "--label",
            "initial",
            "--label",
            "<early>",
            "--label",
            "late",
            "--json",
            str(out),
            "--report",
            str(html),
        ],
    )
    assert ret.exit_code == 0, ret.output
    assert json.loads(out.read_text())["schema_version"] == "mergelens.series.v1"
    figure = html.read_text().split("<figure>", 1)[1].split("</figure>", 1)[0]
    assert "initial → &lt;early&gt;" in figure and "<early>" not in figure
    for edge in edges:
        assert f"{edge['summary']['normalized_l2']:.5g}" in figure


def test_partial_and_overflow_are_visible(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    maximum = np.finfo(np.float64).max
    save_file({"w": np.full((2, 2), maximum), "a": np.ones(2), "buffer": np.array([1])}, a)
    save_file({"w": np.full((2, 2), -maximum), "b": np.ones(2), "buffer": np.array([2])}, b)
    result = analyze_series([a, b], spectral_elements=3)
    edge = result["comparisons"][0]
    assert edge["status"] == "incomplete"
    assert edge["spectral_status_counts"]["resource_limit"] == 1
    assert edge["summary"]["changed_count"] == 5
    assert edge["summary"]["displacement_elements"] == 4
    assert edge["summary"]["delta_l2"] is None
    assert edge["summary"]["normalized_l2"] == pytest.approx(2.0)
    measured = analyze_series([a, b], spectral_keys=["w"])["comparisons"][0]
    spectrum = next(r["spectrum"] for r in measured["tensors"] if r["name"] == "w")
    assert spectrum["status"] == "numerical_range" and spectrum["singular_values_top"][0] is None
    assert spectrum["singular_energy_fractions_top"][0] == pytest.approx(1.0)
    save_file({"w": np.zeros((2, 2))}, a)
    save_file({"w": np.diag([1e300, 1e-200])}, b)
    extreme = analyze_series([a, b])["comparisons"][0]["tensors"][0]["spectrum"]
    assert extreme["status"] == "numerical_range" and "vanished" in extreme["reason"]
    with pytest.raises(ValueError, match="Unknown spectral keys"):
        analyze_series([a, b], spectral_keys=["absent"])


def _make_adapter(root, zero=False):
    rng = np.random.default_rng(136)
    path = root / "adapter"
    path.mkdir()
    cfg = {
        "peft_type": "LORA",
        "peft_version": "0.22.0",
        "r": 2,
        "lora_alpha": 3,
        "target_modules": ["first", "second"],
    }
    (path / "adapter_config.json").write_text(json.dumps(cfg))
    base, adapter, oracle = {}, {}, {}
    for name, n, m in (("first", 33, 21), ("second", 17, 28)):
        w = rng.normal(size=(n, m)).astype(np.float32)
        a = rng.normal(size=(2, m)).astype(np.float32)
        b = rng.normal(size=(n, 2)).astype(np.float32)
        if zero:
            b[:] = 0.0
        base[name + ".weight"] = w
        adapter[f"base_model.model.{name}.lora_A.weight"] = a
        adapter[f"base_model.model.{name}.lora_B.weight"] = b
        oracle[name + ".weight"] = ((b.astype(float) @ a.astype(float)) * 1.5, w)
    save_file(base, root / "base.safetensors")
    save_file(adapter, path / "adapter_model.safetensors")
    return root / "base.safetensors", path, oracle


def test_compact_adapter_matches_dense_reference_and_core_size(tmp_path, monkeypatch):
    from mergelens.series import adapter as module

    base, path, expected = _make_adapter(tmp_path)
    original = module.bounded_singular_values

    def core_only(matrix):
        assert matrix.shape == (2, 2)
        return original(matrix)

    monkeypatch.setattr(module, "bounded_singular_values", core_only)
    result = inspect_adapter(base, path, module_contract="untied_torch_linear", chunk_elements=17)
    total_sq = sum(np.sum(d**2) for d, _ in expected.values())
    assert result["status"] == "complete"
    assert result["total_update_frobenius"] == pytest.approx(math.sqrt(total_sq), rel=1e-13)
    for row in result["modules"]:
        delta, w = expected[row["name"]]
        sv = np.linalg.svd(delta, compute_uv=False)[:2]
        assert row["numerical_rank"] == 2
        np.testing.assert_allclose(row["singular_values_top"], sv, rtol=1e-13)
        np.testing.assert_allclose(
            row["singular_energy_fractions_top"], sv**2 / (sv @ sv), rtol=1e-13
        )
        assert row["module_energy_fraction"] == pytest.approx(
            np.sum(delta**2) / total_sq, rel=1e-13
        )
        assert row["relative_to_base_frobenius"] == pytest.approx(
            np.linalg.norm(delta) / np.linalg.norm(w.astype(float)), rel=1e-13
        )
    limited = inspect_adapter(base, path, module_contract="untied_torch_linear", factor_elements=60)
    assert limited["status"] == "partial" and limited["total_update_frobenius"] is None
    assert all(r["module_energy_fraction"] is None for r in limited["modules"])


def test_zero_and_unsupported_adapter(tmp_path):
    base, path, _ = _make_adapter(tmp_path, zero=True)
    result = inspect_adapter(base, path, module_contract="untied_torch_linear")
    assert result["total_update_frobenius"] == 0
    assert result["contribution_status"] == "zero_update"
    assert all(
        r["numerical_rank"] == 0 and r["module_energy_fraction"] is None for r in result["modules"]
    )
    cfg = path / "adapter_config.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "use_dora": True}))
    result = inspect_adapter(base, path, module_contract="untied_torch_linear")
    assert result["status"] == "unsupported" and "use_dora" in result["reason"]


def test_adapter_reciprocal_factor_scaling_and_exact_cancellation(tmp_path):
    from safetensors.numpy import load_file

    base, directory, _ = _make_adapter(tmp_path)
    weights = directory / "adapter_model.safetensors"
    originals = load_file(weights)
    kw = {"module_contract": "untied_torch_linear"}
    before = inspect_adapter(base, directory, **kw)
    rescaled = {
        key: np.ldexp(value, 20 if "lora_A" in key else -20) for key, value in originals.items()
    }
    save_file(rescaled, weights)
    after = inspect_adapter(base, directory, **kw)
    for x, y in zip(before["modules"], after["modules"]):
        assert x["numerical_rank"] == y["numerical_rank"]
        np.testing.assert_allclose(x["singular_values_top"], y["singular_values_top"], rtol=1e-14)
        assert x["module_energy_fraction"] == pytest.approx(y["module_energy_fraction"])

    # Two opposite outer products cancel exactly in real arithmetic. A QR
    # residual at machine precision must not become a full-energy direction.
    for key, v in originals.items():
        if "lora_A" in key:
            v[1] = v[0]
        else:
            v[:, 1] = -v[:, 0]
    save_file(originals, weights)
    cancelled = inspect_adapter(base, directory, **kw)
    assert cancelled["status"] == "partial"
    for row in cancelled["modules"]:
        assert row["status"] == "below_factor_resolution"
        assert row["numerical_rank"] == 0
        assert row["module_energy_fraction"] is None
        assert row["singular_energy_fractions_top"] is None
