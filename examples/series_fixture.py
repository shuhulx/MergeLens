"""Create a controlled change-and-restore series, its data and offline report."""

import argparse
from pathlib import Path

from precise_fixtures import create

from mergelens.series import analyze_series
from mergelens.series.report import summary, write_report


def run(directory: Path) -> None:
    create(directory)
    base = directory / "base.safetensors"
    evidence = analyze_series(
        [base, directory / "candidate.safetensors", base],
        labels=["origin", "perturbation", "restored"],
        spectral_keys=["proj.weight"],
    )
    # Fixture inputs travel beside the report. Their content digests identify the weights.
    for snapshot in evidence["checkpoints"]:
        snapshot["path"] = str(Path(snapshot["path"]).relative_to(directory.resolve()))
    write_report(evidence, directory / "series.json", directory / "series.html")
    print(summary(evidence))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
