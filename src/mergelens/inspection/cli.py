"""Local research reports for inspection budgets and matched affine maps."""

import html
import json
from pathlib import Path

import typer

from mergelens.utils.artifacts import write_artifacts
from mergelens.utils.report_html import bars, page

from .operators import analyze_operators
from .triage import evaluate_rankings

app = typer.Typer(help="Evaluate prespecified inspection rankings and matched affine controls.")


def _report(result, inputs, output, report):
    paths = [Path(p).resolve() for p in inputs] + [output.resolve(), report.resolve()]
    if len(set(paths)) != len(paths) or any(
        a.exists() and b.exists() and a.samefile(b)
        for i, a in enumerate(paths)
        for b in paths[i + 1 :]
    ):
        raise ValueError("Use distinct input, JSON and HTML paths")
    payload = json.dumps(result, indent=2, allow_nan=False)
    rows = []
    if "conditions" in result:
        title = "Inspection budget and recovered effect"
        headers = ["Condition", "Ranking", "Budget", "Recovered share"]
        for condition, data in result["conditions"].items():
            for method, curve in data["curves"].items():
                for p in curve:
                    rows.append([condition, method, p["budget"], p["fraction"]])
            for budget, v in zip(
                result["budgets"], data["uniform_random_mean_fraction"], strict=True
            ):
                rows.append([condition, "uniform random (mean)", budget, v])
        note = result["interpretation"]
    else:
        title = "Matched affine geometry"
        headers = [
            "Sample",
            "Intervention displacement",
            "Control displacement",
            "Difference between orders",
        ]
        rows = list(
            zip(
                result["sample_ids"],
                result["intervention"]["sample_displacement"],
                result["control"]["sample_displacement"],
                result["order_difference_l2"],
                strict=True,
            )
        )
        note = result["scope"]

    def cell(v):
        return html.escape(
            "unavailable" if v is None else f"{v:.6g}" if isinstance(v, float) else str(v)
        )

    content = "".join(
        "<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in rows
    )
    if "conditions" in result and rows:
        condition, _, budget, _ = rows[0]
        figure = bars(
            f"Effect recovered · {condition} · budget {budget}",
            (
                (method, share)
                for group, method, cost, share in rows
                if group == condition and cost == budget
            ),
            upper=1,
        )
    else:
        figure = bars(
            "Difference between intervention orders (L2)", ((str(row[0]), row[3]) for row in rows)
        )
    content = (
        figure
        + '<h2>Measurements</h2><div class="table-scroll" tabindex="0" role="region" aria-label="Measurement table"><table><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + content
        + "</tbody></table></div><details><summary>Full measurement record</summary><pre>"
        + html.escape(payload)
        + "</pre></details>"
    )
    body = page(title, note, content)
    write_artifacts([(output, payload + "\n"), (report, body)])


@app.command("rank")
def rank(
    plan: Path,
    outcomes: Path,
    output: Path = typer.Option(..., "--json"),
    report: Path = typer.Option(..., "--report"),
):
    """Evaluate budget/yield using independent outcomes bound to a ranking plan."""
    try:
        _report(evaluate_rankings(plan, outcomes), [plan, outcomes], output, report)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(str(report))


@app.command("affine")
def affine(
    spec: Path,
    output: Path = typer.Option(..., "--json"),
    report: Path = typer.Option(..., "--report"),
):
    """Measure operator geometry, sample displacement and composition order."""
    try:
        _report(analyze_operators(spec), [spec], output, report)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(str(report))
