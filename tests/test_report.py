"""Tests for offline reports and explicit multi-model grouping."""

import json
import re

from mergelens.compare.analyzer import compare_models
from mergelens.report.generator import (
    _build_similarity_heatmap,
    _build_spectral_chart,
    _build_tensor_metrics_chart,
    generate_report,
)
from tests.conftest import _create_tiny_model


def _four_models(tmp_path):
    paths = []
    for index, seed in enumerate([21, 22, 23, 24]):
        path = tmp_path / f"checkpoint_{index}"
        path.mkdir()
        _create_tiny_model(path, seed=seed, hidden=8, layers=1)
        paths.append(str(path))
    return paths


def test_heatmap_groups_interleaved_rows_by_comparison(tmp_path):
    base, *candidates = _four_models(tmp_path)
    result = compare_models(
        candidates, base_model=base, show_progress=False, metrics=["cosine_similarity"]
    )
    result.tensor_metrics = result.tensor_metrics[::2] + result.tensor_metrics[1::2]
    chart = _build_similarity_heatmap(result)
    assert len(chart["data"][0]["z"]) == 3
    assert set(chart["data"][0]["y"]) == {f"{base} vs {candidate}" for candidate in candidates}


def test_line_charts_keep_pair_identity(tmp_path):
    base, *candidates = _four_models(tmp_path)
    result = compare_models(
        candidates,
        base_model=base,
        show_progress=False,
        metrics=["l2_distance", "spectral_overlap"],
    )
    spectral = _build_spectral_chart(result)
    tensor = _build_tensor_metrics_chart(result)
    names = [trace["name"] for trace in spectral["data"] + tensor["data"]]
    for candidate in candidates:
        pair = next(
            row.comparison_id for row in result.coverage if row.candidate_model == candidate
        )
        assert any(name.startswith(pair + " · ") for name in names)
    assert all(trace.get("connectgaps") is False for trace in spectral["data"] + tensor["data"])


def test_report_for_three_models_plus_explicit_base_is_offline_and_attributable(tmp_path):
    base, *candidates = _four_models(tmp_path)
    result = compare_models(candidates, base_model=base, show_progress=False)
    path = tmp_path / "report.html"
    generate_report(compare_result=result, output_path=str(path))
    content = path.read_text()
    assert "<script src=" not in content
    assert "plotly.js" in content.lower()
    assert "Pairwise comparison coverage" in content
    assert "Metric availability" in content
    assert "heuristic_unvalidated" in content
    assert "statistical confidence" not in content.lower()
    assert "tensor_metrics-chart" in content
    assert "<details><summary>Tensor measurements" in content
    for candidate in candidates:
        assert candidate in content
    for chart_id in ("heatmap", "spectral", "tensor_metrics"):
        match = re.search(rf"const spec_{chart_id}=(.*?);\n", content)
        assert match, f"missing embedded {chart_id} chart specification"
        assert isinstance(json.loads(match.group(1)), dict)


def test_report_escapes_user_supplied_title(tmp_models, tmp_path):
    result = compare_models(list(tmp_models), show_progress=False, metrics=["cosine_similarity"])
    path = tmp_path / "escaped.html"
    generate_report(compare_result=result, output_path=str(path), title="<script>alert(1)</script>")
    content = path.read_text()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in content


def test_report_json_escapes_checkpoint_controlled_script_breakout(tmp_models, tmp_path):
    result = compare_models(list(tmp_models), show_progress=False, metrics=["cosine_similarity"])
    payload = "</script><script>globalThis.MERGELENS_XSS=1</script>"
    result.tensor_metrics[0].tensor_name = payload
    path = tmp_path / "nested" / "safe.html"
    generate_report(compare_result=result, output_path=str(path))
    content = path.read_text()
    assert payload not in content
    assert "globalThis.MERGELENS_XSS=1" in content
    assert "\\u003c/script\\u003e" in content


def test_inspection_regions_use_short_labels_and_keep_tensor_names_in_details(tmp_models, tmp_path):
    from mergelens.models import TensorConflictRegion

    result = compare_models(list(tmp_models), show_progress=False, metrics=["cosine_similarity"])
    tensor = "layers.123.attention.<projection>.weight"
    result.tensor_conflict_regions = [
        TensorConflictRegion(
            comparison_id="pair-a",
            start_tensor_position=i,
            end_tensor_position=i,
            tensor_names=[tensor],
            severity="high",
            avg_cosine_similarity=-0.125,
            heuristic_inspection_note="Review the tensor.",
        )
        for i in range(12)
    ]
    path = tmp_path / "comparison.html"
    generate_report(result, output_path=str(path))
    content = path.read_text()
    chart = json.loads(re.search(r"const spec_conflicts=(.*?);\n", content).group(1))
    trace = chart["data"][0]
    assert trace["x"] == [f"R{i}" for i in range(1, 13)]
    assert trace["y"] == [-0.125] * 12
    assert len(chart["layout"]["xaxis"]["tickvals"]) <= 5
    assert trace["textposition"] == "none" and "text" not in trace
    assert tensor not in json.dumps(chart)
    heading = content.index("<h2>Checkpoint measurements</h2>")
    limitations = content.index("<h2>Heuristics and limitations</h2>")
    assert heading < content.index("same-shape tensors") < limitations
    assert heading < content.index('id="heatmap-chart"') < limitations
    assert content.index("Risk tier", limitations) < content.index('id="conflicts-chart"')
    details = content[content.index("<summary>Region IDs and tensor names") :].split("</details>")[
        0
    ]
    assert "R12" in details and "pair-a" in details and "&lt;projection&gt;" in details
