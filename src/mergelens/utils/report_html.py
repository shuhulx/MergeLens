"""Dependency-free HTML pages for local checkpoint measurements and research studies."""

import html
import math
from collections.abc import Iterable
from itertools import islice

_STYLE = """
* {box-sizing:border-box}
body {margin:0;background:white;color:#243447;font:16px/1.55 system-ui,sans-serif}
main {max-width:72rem;margin:auto;padding:2.5rem clamp(1rem,4vw,3rem);overflow-wrap:anywhere}
header {border-bottom:2px solid #243447;padding-bottom:1rem;margin-bottom:1.25rem}
header p {margin:.4rem 0 0;color:#475967}
h1,h2,h3 {line-height:1.2} h1 {font-size:clamp(1.7rem,4vw,2.45rem);margin:0}
h2 {margin:1.7rem 0 .6rem;font-size:1.35rem}
figure {max-width:47rem;border:1px solid #ced9dc;padding:1rem;margin:1.25rem 0}
figcaption {font-weight:650;font-size:1.1rem}
.figure-note {color:#475967;font-size:.86rem;margin:.3rem 0 .8rem}
.bar-row {display:grid;grid-template-columns:minmax(7rem,2fr) 3fr minmax(5rem,1fr);
          gap:.8rem;align-items:center;margin:.45rem 0;font-size:.92rem}
.bar-track {height:.65rem;background:#edf1f2;display:block;border-left:1px solid #82959a}
.bar {display:block;background:#167565;height:100%}
.number {grid-column:3}.number,td {font-variant-numeric:tabular-nums}
.table-scroll,.scroll {max-width:100%;overflow:auto;margin:.6rem 0 1rem}
table {border-collapse:collapse;width:100%;font-size:.92rem}
th,td {padding:.5rem .65rem;text-align:left;border-bottom:1px solid #d3dddf;vertical-align:top}
th,td {overflow-wrap:normal}
th {background:#eef3f3;white-space:nowrap}
details {border-top:1px solid #c8d2d5;margin-top:1rem;padding:.7rem 0}
summary {font-weight:600;cursor:pointer}
pre {font: .84rem/1.5 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:36rem){
  main {padding:1.1rem .8rem}
  .bar-row {grid-template-columns:minmax(0,1fr) 5rem;gap:.15rem .4rem;margin:.7rem 0}
  .bar-track {grid-column:1/-1;grid-row:2}
  .number {grid-column:2;grid-row:1;text-align:right}
}
@media print {figure {break-inside:avoid}.bar,.bar-track {print-color-adjust:exact}}
"""


def page(title: str, description: str, body: str) -> str:
    heading = html.escape(title)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{heading} · MergeLens</title><style>{_STYLE}</style></head>
<body><main><header><h1>{heading}</h1><p>{html.escape(description)}</p></header>
{body}</main></body></html>
"""


def bars(
    title: str,
    values: Iterable[tuple[str, float | None]],
    *,
    upper: float | None = None,
    limit: int = 8,
) -> str:
    """Plot nonnegative measurements and retain missing entries as explicit text."""
    items = list(islice(values, limit + 1))
    if not items:
        return ""
    shown = items[:limit]
    measured = [v for _, v in shown if v is not None and math.isfinite(v) and v >= 0]
    bound = upper if upper is not None else max(measured, default=0.0)
    note = f"Linear scale from 0 to {bound:.5g}." if bound > 0 else "No positive values to scale."
    if len(items) > limit:
        note += f" Showing the first {limit} entries."
    rows = []
    for label, value in shown:
        if value is None or not math.isfinite(value) or value < 0:
            text = "Unavailable"
            track = ""
        else:
            text = f"{value:.5g}"
            width = min(100.0, 100 * (value / bound)) if bound > 0 else 0
            track = f'<span class="bar-track" aria-hidden="true"><span class="bar" style="width:{width:.8g}%"></span></span>'
        rows.append(
            f'<div class="bar-row"><span>{html.escape(str(label))}</span>{track}<span class="number">{text}</span></div>'
        )
    return f'<figure><figcaption>{html.escape(title)}</figcaption><p class="figure-note">{note}</p>{"".join(rows)}</figure>'
