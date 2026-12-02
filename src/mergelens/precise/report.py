"""Offline reports for checkpoint differences and recipe residuals."""

from __future__ import annotations

import html
import json
from pathlib import Path

from mergelens.utils.artifacts import write_artifacts
from mergelens.utils.report_html import bars, page


def _value(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.7g}"
    return str(value)


def _top_rows(result: dict, top: int) -> list:
    return sorted(result["tensors"], key=lambda row: -(row.get("normalized_l2") or 0.0))[:top]


def summary(result: dict, top: int = 20) -> str:
    lines = [
        result["schema_version"],
        f"Status: {result['status']}",
        json.dumps(result["coverage"], sort_keys=True),
    ]
    if result.get("message"):
        lines.append(result["message"])
    for row in _top_rows(result, top):
        lines.append(
            f"{row['name']}  {row['status']}  changed={_value(row.get('changed_count'))}"
            f"  rel.L2={_value(row.get('normalized_l2'))}  max.abs={_value(row.get('max_abs'))}"
            f"  cosine={_value(row.get('cosine'))}  cosine deficit={_value(row.get('cosine_deficit'))}"
        )
    return "\n".join(lines)


def write_report(
    result: dict, output_json: Path | None, report: Path | None, top: int = 20
) -> None:
    if top < 1:
        raise ValueError("top must be positive")
    if output_json and report and output_json.resolve() == report.resolve():
        raise ValueError("Use distinct paths for JSON and HTML")
    outputs: list[tuple[Path, str]] = []
    if output_json:
        outputs.append(
            (output_json, json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n")
        )
    if not report:
        write_artifacts(outputs)
        return
    heading = "Recipe residuals" if "recipe" in result else "Checkpoint differences"
    if result["schema_version"] == "mergelens.conversion.v1":
        heading = "Floating-point conversion residuals"
    coverage = result["coverage"]
    metadata = html.escape(
        json.dumps({k: v for k, v in result.items() if k != "tensors"}, indent=2, ensure_ascii=True)
    )
    columns = {
        "name": "Tensor",
        "status": "Status",
        "changed_count": "Changed values",
        "delta_l1": "Delta L1",
        "delta_l2": "Delta L2",
        "max_abs": "Maximum |delta|",
        "normalized_l2": "Relative L2",
        "cosine": "Cosine",
        "cosine_deficit": "Cosine deficit",
    }
    if "recipe" in result:
        columns["outside_tolerance_count"] = "Outside tolerance"
    if result["schema_version"] == "mergelens.conversion.v1":
        columns["bit_mismatches"] = "Target bit mismatches"
    headers = "".join(f"<th>{label}</th>" for label in columns.values())
    rows = []
    for row in _top_rows(result, top):
        cells = "".join(f"<td>{html.escape(_value(row.get(key)))}</td>" for key in columns)
        rows.append(f"<tr>{cells}</tr>")
    statuses = ", ".join(f"{v} {k}" for k, v in coverage["status_counts"].items())
    message = html.escape(result.get("message", ""))
    figure = bars(
        "Symmetric relative L2 by tensor",
        ((row["name"], row.get("normalized_l2")) for row in _top_rows(result, top)),
    )
    introduction = (
        f"{result['status']} · {coverage['union_tensors']} tensors in the union · {statuses}"
    )
    body = f"""<p>{message}</p>{figure}
<h2>Tensor measurements</h2><p>Showing {len(rows)} tensors ordered by symmetric relative L2.
Measurements assume aligned coordinates.</p><div class="table-scroll" tabindex="0" role="region" aria-label="Measurement table"><table><thead><tr>{headers}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div><details><summary>Sources, settings and full coverage</summary>
<pre>{metadata}</pre></details>"""
    outputs.append((report, page(heading, introduction, body)))
    write_artifacts(outputs)
