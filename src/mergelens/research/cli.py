"""File-based experimental research commands."""

import html
import json
from pathlib import Path

import typer

from mergelens.utils.artifacts import write_artifacts
from mergelens.utils.report_html import bars, page

app = typer.Typer(no_args_is_help=True)


def _emit(result, output, report):
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output and report and output.resolve() == report.resolve():
        raise ValueError("Use different JSON and HTML paths")
    if "retrievals" in result:
        rows = [["Split", "Rule", "Cases", "Family count", "Error fraction"]]
        for split, data_by_metric in result["confusion_by_split"].items():
            rows.extend(
                [split, key, v["cases"], v["families"], v["descriptive_error_fraction"]]
                for key, v in data_by_metric.items()
            )
    elif "principal_angles_radians" in result:
        rows = [
            ["Aligned samples", "CKA", "Shifted-row CKA", "Principal angles (rad)"],
            [
                result["sample_count"],
                result["cka"],
                result["control"]["cka"],
                result["principal_angles_radians"],
            ],
        ]
    else:
        rows = [["Decoder feature", "L2 norm"], *[[r["feature"], r["l2"]] for r in result["rows"]]]
    outputs = []
    if report:

        def cells(row, tag):
            return (
                "<tr>"
                + "".join(f"<{tag}>{html.escape(str(value))}</{tag}>" for value in row)
                + "</tr>"
            )

        if "retrievals" in result:
            title = "Checkpoint source comparison"
            overview = "Selection errors for the supplied candidates and labelled cases. These are descriptive rates."
            figure = bars(
                "Error fraction by split and rule",
                ((f"{r[0]} · {r[1]}", r[4]) for r in rows[1:]),
                upper=1,
            )
        elif "principal_angles_radians" in result:
            title = "Representation similarity"
            overview = "Linear CKA on aligned samples and on the shifted-row control."
            figure = bars(
                "Linear CKA",
                [("Aligned samples", result["cka"]), ("Shifted rows", result["control"]["cka"])],
                upper=1,
            )
        else:
            title = "SAE decoder features"
            overview = "Row norms for the selected features in one decoder dictionary."
            figure = bars(
                "Decoder row L2 norm", ((str(r["feature"]), r["l2"]) for r in result["rows"])
            )
        table = cells(rows[0], "th") + "".join(cells(row, "td") for row in rows[1:])
        body = f'{figure}<h2>Measurements</h2><div class="table-scroll" tabindex="0" role="region" aria-label="Measurement table"><table>{table}</table></div><details><summary>Full measurement record</summary><pre>{html.escape(data)}</pre></details>'
        outputs.append((report, page(title, overview, body)))
    if output:
        outputs.append((output, data))
    write_artifacts(outputs)
    if output:
        for row in rows:
            typer.echo(" | ".join(map(str, row)))
    else:
        typer.echo(data)


@app.command("relationships")
def relationships(
    manifest: Path,
    output: Path | None = typer.Option(None, "--json"),
    report: Path | None = typer.Option(None, "--report"),
):
    """Evaluate declared candidate retrieval baselines on a pinned case manifest."""
    from mergelens.research.relationships import evaluate_relationships

    try:
        _emit(evaluate_relationships(manifest), output, report)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("representations")
def representations(
    baseline: Path,
    candidate: Path,
    rank: int = typer.Option(2),
    output: Path | None = typer.Option(None, "--json"),
    report: Path | None = typer.Option(None, "--report"),
):
    """Measure drift between strictly aligned saved activation matrices."""
    from mergelens.research.representations import compare_representations

    try:
        _emit(compare_representations(baseline, candidate, rank=rank), output, report)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("sae-decoder")
def sae(
    directory: Path,
    feature: list[int] = typer.Option(..., "--feature"),
    output: Path | None = typer.Option(None, "--json"),
    report: Path | None = typer.Option(None, "--report"),
):
    """Measure selected within-dictionary SAE Lens decoder rows."""
    from mergelens.research.sae import inspect_sae

    try:
        _emit(inspect_sae(directory, features=feature), output, report)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
