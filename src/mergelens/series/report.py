"""Standalone longitudinal and low-rank reports."""

from __future__ import annotations

import html
import json
from collections.abc import Iterable
from pathlib import Path

from mergelens.precise.report import _value
from mergelens.utils.artifacts import write_artifacts
from mergelens.utils.report_html import bars, page


def summary(evidence: dict) -> str:
    if "comparisons" in evidence:
        points = evidence["checkpoints"]
        lines = ["Comparison | Role | Changed / compared | Relative L2 | Coverage"]
        for pair in evidence["comparisons"]:
            values = pair["summary"]
            lines.append(
                f"{points[pair['from_index']]['label']} → {points[pair['to_index']]['label']} | {', '.join(pair['roles'])} | {_value(values['changed_count'])}/{values['compared_elements']} | {_value(values['normalized_l2'])} | {pair['status']}"
            )
        return "\n".join(lines)
    lines = [f"Update energy coverage: {evidence['status']}"]
    if "reason" in evidence:
        lines.append(evidence["reason"])
    for row in evidence["modules"]:
        lines.append(
            f"{row['name']} | {row['status']} | Frobenius {_value(row.get('frobenius_norm'))} | numerical rank {_value(row.get('numerical_rank'))} | energy fraction {_value(row.get('module_energy_fraction'))}"
        )
    return "\n".join(lines)


def _table(headers: tuple[str, ...], rows: Iterable[tuple]) -> str:
    headings = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join("<td>" + html.escape(_value(cell)) + "</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<div class='scroll' tabindex='0' role='region' aria-label='Measurement table'><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>"


def write_report(evidence: dict, output_json: Path | None, report: Path | None) -> None:
    if output_json and report and output_json.resolve() == report.resolve():
        raise ValueError("Use different paths for JSON and HTML")
    outputs: list[tuple[Path, str]] = []
    if output_json:
        outputs.append(
            (output_json, json.dumps(evidence, indent=2, ensure_ascii=True, allow_nan=False) + "\n")
        )
    if not report:
        write_artifacts(outputs)
        return
    sections = []
    if "comparisons" in evidence:
        title = "Checkpoint series"
        overview = "Incremental changes compare adjacent snapshots. Cumulative changes compare each snapshot with the first."
        points = evidence["checkpoints"]
        sections.append(
            bars(
                "Symmetric relative L2 between checkpoints",
                (
                    (
                        f"{points[edge['from_index']]['label']} → {points[edge['to_index']]['label']}",
                        edge["summary"]["normalized_l2"],
                    )
                    for edge in evidence["comparisons"]
                ),
            )
        )
        for edge in evidence["comparisons"]:
            heading = f"{points[edge['from_index']]['label']} → {points[edge['to_index']]['label']}"
            s = edge["summary"]
            sections.append(
                f"<h2>{html.escape(heading)}</h2><p>{html.escape(', '.join(edge['roles']))} · {html.escape(edge['status'])} · "
                f"{_value(s['changed_count'])} changed / {s['compared_elements']} compared elements · symmetric relative L2 {_value(s['normalized_l2'])}.</p>"
            )
            sections.append(
                _table(
                    (
                        "Block",
                        "Changed",
                        "Compared",
                        "Float displacement elements",
                        "Relative L2",
                        "Delta L2",
                    ),
                    (
                        (
                            layer,
                            r["changed_count"],
                            r["compared_elements"],
                            r["displacement_elements"],
                            r["normalized_l2"],
                            r["delta_l2"],
                        )
                        for layer, r in edge["layers"].items()
                    ),
                )
            )
            counts = ", ".join(f"{n} {k}" for k, n in edge["spectral_status_counts"].items())
            sections.append(
                "<details><summary>Update spectra · " + html.escape(counts) + "</summary>"
            )
            sections.append(
                _table(
                    (
                        "Tensor",
                        "Status",
                        "Delta rank",
                        "Largest singular value",
                        "Leading energy fraction",
                    ),
                    (
                        (
                            r["name"],
                            v["status"],
                            v.get("numerical_rank"),
                            (v.get("singular_values_top") or [None])[0],
                            (v.get("singular_energy_fractions_top") or [None])[0],
                        )
                        for r in edge["tensors"]
                        if (v := r["spectrum"])["status"] not in {"not_requested", "not_matrix"}
                    ),
                )
            )
            sections.append("</details>")
    else:
        title = "LoRA update spectrum"
        overview = "Update size and numerical rank for the stored low-rank factors."
        sections.append(
            bars(
                "Update Frobenius norm by target",
                ((row["name"], row.get("frobenius_norm")) for row in evidence["modules"]),
            )
        )
        sections.append(
            f"<p>{html.escape(evidence['status'])} · {html.escape(evidence.get('reason', 'Float64 product of the stored factors before merge rounding.'))}</p>"
        )
        sections.append(
            _table(
                (
                    "Target",
                    "Status",
                    "Frobenius norm",
                    "Relative to base",
                    "Numerical rank",
                    "Module energy fraction",
                    "Leading mode fraction",
                ),
                (
                    (
                        r["name"],
                        r["status"],
                        r.get("frobenius_norm"),
                        r.get("relative_to_base_frobenius"),
                        r.get("numerical_rank"),
                        r["module_energy_fraction"],
                        (r.get("singular_energy_fractions_top") or [None])[0],
                    )
                    for r in evidence["modules"]
                ),
            )
        )
    metadata = {
        key: value for key, value in evidence.items() if key not in {"comparisons", "modules"}
    }
    sections.append(
        "<details><summary>Sources and settings</summary><pre>"
        + html.escape(json.dumps(metadata, indent=2))
        + "</pre></details>"
    )
    outputs.append((report, page(title, overview, "".join(sections))))
    write_artifacts(outputs)
