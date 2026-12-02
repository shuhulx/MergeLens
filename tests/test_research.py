import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from mergelens.bundle import specification_digest
from mergelens.research.relationships import evaluate_relationships
from mergelens.research.representations import compare_representations
from mergelens.research.sae import inspect_sae


def _artifact(root, name, x, coordinate="unregistered"):
    p = root / (name + ".safetensors")
    save_file({"h": x}, p)
    doc = {
        "schema_version": "mergelens.activations.v1",
        "model": "model",
        "model_revision": name,
        "dataset": "d",
        "dataset_revision": "v",
        "tokenizer_revision": "t",
        "prompt_configuration": "plain",
        "hook": "h",
        "pooling": "identity",
        "truncation": "none",
        "coordinate_space": coordinate,
        "samples": [{"id": str(i), "token_ids": [i]} for i in range(len(x))],
        "activations": {
            "file": p.name,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "key": "h",
            "shape": list(x.shape),
            "dtype": "F64",
        },
    }
    path = root / (name + ".json")
    path.write_text(json.dumps(doc))
    return path


def test_representation_alignment_principal_angle_oracle_and_controls(tmp_path):
    u = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    a = _artifact(tmp_path, "a", u)
    b = _artifact(tmp_path, "b", np.column_stack([u[:, 1], -u[:, 0], np.zeros(4)]))
    result = compare_representations(a, b, rank=1)
    assert result["cka"] == pytest.approx(1)
    assert result["principal_angles_radians"] == pytest.approx([0], abs=4e-8)
    assert result["coordinate_changes"] is None
    doc = json.loads(b.read_text())
    doc["samples"][0]["token_ids"] = [9]
    b.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="alignment mismatch"):
        compare_representations(a, b)
    doc["samples"][0] = doc["samples"][1]
    b.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Duplicate"):
        compare_representations(a, b)
    identity = _artifact(tmp_path, "eye", np.eye(6))
    equiv = compare_representations(identity, identity, rank=2)
    assert equiv["control"]["cka"] == pytest.approx(1) and equiv["principal_angles_radians"] is None
    constant = _artifact(tmp_path, "ones", np.ones((6, 3)))
    missing = compare_representations(constant, constant)
    assert missing["cka"] is None

    from mergelens.research.cli import _emit

    output, report = tmp_path / "result.json", tmp_path / "report.html"
    _emit(missing, output, report)
    assert json.loads(output.read_text()) == missing
    figure = report.read_text().split("<figure>", 1)[1].split("</figure>", 1)[0]
    assert figure.count("Unavailable") == 2
    assert 'class="bar-track"' not in figure


def test_sae_zero_row_and_scope(tmp_path):
    save_file(
        {"W_dec": np.array([[1, 2], [2, 4], [0, 0]], dtype="<f4")},
        tmp_path / "sae_weights.safetensors",
    )
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"architecture":"standard","d_in":2,"d_sae":3}')
    result = inspect_sae(tmp_path, features=[0, 1, 2])
    pairs = result["within_dictionary_pairs"]
    assert pairs[0]["cosine"] == pytest.approx(1) and pairs[-1]["cosine"] is None
    cfg.write_text('{"architecture":"crosscoder","d_in":2,"d_sae":3}')
    with pytest.raises(ValueError, match="Only SAE Lens"):
        inspect_sae(tmp_path, features=[0])


def test_relationship_ambiguity_family_leakage_and_pinned_inputs(tmp_path):
    import shutil

    example = Path(__file__).resolve().parents[1] / "examples" / "relationships"
    folder = tmp_path / "cases"
    shutil.copytree(example, folder)
    path = folder / "manifest.json"
    doc = json.loads(path.read_text())
    evidence = evaluate_relationships(path)
    choices = [
        r
        for r in evidence["retrievals"]
        if r["metric"] == "normalized_l2" and r["case"] in ("copy", "two-distinct-parents")
    ]
    assert {r["outcome"] for r in choices} == {"correct_retrieval", "wrong_retrieval"} and len(
        {r["selected"] for r in choices}
    ) == 1
    doc["specification"]["cases"][-1]["split"] = "heldout"
    doc["specification_sha256"] = specification_digest(doc["specification"])
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="across study partitions"):
        evaluate_relationships(path)
    p = folder / "observations.json"
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_relationships(path)


def test_unknown_history_retains_decisions_without_scoring_them(tmp_path):
    import shutil

    source = Path(__file__).resolve().parents[1] / "examples" / "relationships"
    shutil.copytree(source, tmp_path / "cases")
    path = tmp_path / "cases/manifest.json"
    doc = json.loads(path.read_text())
    for case in doc["specification"]["cases"]:
        case.update(kind="unknown", source_ids=[])
    doc["specification_sha256"] = specification_digest(doc["specification"])
    path.write_text(json.dumps(doc))
    result = evaluate_relationships(path)
    assert any(r["selected"] for r in result["retrievals"])
    assert any(r["selected"] is None for r in result["retrievals"])
    assert all(
        r["outcome"] == "unknown_truth" and r["source_present"] is None
        for r in result["retrievals"]
    )
    assert all(t["cases"] == 0 for t in result["confusion_by_split"]["exploratory"].values())


def test_research_output_refuses_input_paths(tmp_path):
    from typer.testing import CliRunner

    from mergelens.cli import app

    x = np.arange(16, dtype=float).reshape(4, 4)
    path = _artifact(tmp_path, "a", x)
    original = path.read_bytes()
    result = CliRunner().invoke(
        app, ["research", "representations", str(path), str(path), "--json", str(path)]
    )
    assert result.exit_code != 0 and path.read_bytes() == original
