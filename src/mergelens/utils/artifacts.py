"""Publish complete scientific reports to new local files."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_artifacts(outputs: list[tuple[Path, str]]) -> None:
    """Leave existing files untouched, including aliases of the inputs."""
    staged: list[tuple[Path, Path]] = []
    published: list[tuple[Path, Path]] = []
    try:
        for path, contents in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
                temp = Path(f.name)
                staged.append((temp, path))
                f.write(contents)
        for temp, path in staged:
            os.link(temp, path)
            published.append((temp, path))
    except OSError:
        for temp, path in published:
            if path.exists() and path.samefile(temp):
                path.unlink()
        raise
    finally:
        for temp, _ in staged:
            temp.unlink(missing_ok=True)


# Use a scrollable region for wide measurements and allow digest strings to wrap.
REPORT_STYLE = """
body { font: 16px/1.5 system-ui; max-width: 78rem; margin: 2rem auto; padding: 0 1rem;
       color: #18232e; overflow-wrap: anywhere }
.table-scroll { max-width: 100%; overflow-x: auto }
table { border-collapse: collapse; font-variant-numeric: tabular-nums }
th, td { padding: .4rem .8rem; text-align: left; border-bottom: 1px solid #ccc }
pre { white-space: pre-wrap; overflow-wrap: anywhere }
"""
