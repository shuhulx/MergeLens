import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from mergelens.precise.conversion import verify_conversion


def test_dense_conversion_oracle_and_signed_zero(tmp_path):
    source = tmp_path / "a.safetensors"
    candidate = tmp_path / "b.safetensors"
    for src, target, tie in [
        (torch.float64, torch.float32, 2.0**-24),
        (torch.float32, torch.float16, 2.0**-11),
        (torch.float32, torch.bfloat16, 2.0**-8),
    ]:
        x = torch.tensor([1 + tie, 1 + 3 * tie, -0.0, 0.0, -1 - tie, 0.03], dtype=src)
        save_file({"weight": x}, source)
        y = x.to(target)
        save_file({"weight": y}, candidate)
        out = verify_conversion(source, candidate, chunk_elements=2)
        assert out["status"] == "match" and out["tensors"][0]["bit_mismatches"] == 0
        y[2] = 0.0
        save_file({"weight": y}, candidate)
        out = verify_conversion(source, candidate, chunk_elements=1)
        assert out["status"] == "mismatch"
        assert out["tensors"][0]["numerically_equal"] and out["tensors"][0]["bit_mismatches"] == 1
    save_file({"weight": torch.tensor([1e30])}, source)
    save_file({"weight": torch.tensor([float("inf")], dtype=torch.float16)}, candidate)
    assert verify_conversion(source, candidate)["status"] == "incomplete"
    (tmp_path / "config.json").write_text('{"quantization_config":{"method":"packed"}}')
    with pytest.raises(ValueError, match="Quantized"):
        verify_conversion(source, candidate)


def test_rounding_profile_separates_expected_and_observed_update(tmp_path):
    source = tmp_path / "a.safetensors"
    observed = tmp_path / "b.safetensors"
    x = torch.tensor([1.1, -1.2, 0.0, -0.0], dtype=torch.float32)
    exact = x.half()
    y = exact.clone()
    y[2] = 0.25
    name = "model.layers.0.weight"
    save_file({name: x}, source)
    save_file({name: y}, observed)
    r = verify_conversion(source, observed, chunk_elements=1, rounding_profile=True)
    layer = r["rounding_profile"]["model.layers.0"]
    assert layer["expected"]["delta_l2"] == pytest.approx(
        torch.linalg.norm(exact.double() - x.double()).item()
    )
    assert layer["observed"]["delta_l2"] == pytest.approx(
        torch.linalg.norm(y.double() - x.double()).item()
    )
    assert r["layers"]["model.layers.0"]["delta_l2"] == pytest.approx(0.25)


def test_report_paths_cannot_replace_source_or_partially_publish(tmp_path):
    import os

    from mergelens.precise.report import write_report

    source = tmp_path / "source.safetensors"
    candidate = tmp_path / "candidate.safetensors"
    save_file({"w": torch.tensor([0.5], dtype=torch.float64)}, source)
    save_file({"w": torch.tensor([0.5], dtype=torch.float32)}, candidate)
    expected = source.read_bytes()
    alias = tmp_path / "alias.html"
    os.link(source, alias)
    result = verify_conversion(source, candidate)
    with pytest.raises(FileExistsError):
        write_report(result, tmp_path / "new.json", alias)
    assert source.read_bytes() == expected
    assert not (tmp_path / "new.json").exists()
