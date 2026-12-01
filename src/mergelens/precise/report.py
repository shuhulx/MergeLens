"""Offline reports for checkpoint differences and recipe residuals."""

from __future__ import annotations

import html
import json
from pathlib import Path

from mergelens.utils.artifacts import write_artifacts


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
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{heading}</title><style>
body{{font:16px system-ui;max-width:84em;margin:3em auto;padding:0 1em;color:#18232e}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.55em;text-align:right;border-bottom:1px solid #cbd5df}}
th:first-child,td:first-child{{text-align:left}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
section{{overflow:auto}} details{{margin:2em 0}} h1{{margin-bottom:.35em}}
</style></head><body><main><h1>{heading}</h1><p><b>{html.escape(result["status"])}</b> ·
{coverage["union_tensors"]} tensors in the union · {html.escape(statuses)}</p><p>{message}</p>
<section><h2>Largest relative changes</h2><p>Showing {len(rows)} tensors ordered by symmetric relative L2.
Measurements assume aligned coordinates.</p><table><thead><tr>{headers}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></section><details><summary>Sources, settings and full coverage</summary>
<pre>{metadata}</pre></details></main></body></html>
"""
    outputs.append((report, page))
    write_artifacts(outputs)
