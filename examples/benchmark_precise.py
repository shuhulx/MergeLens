"""Measure one local precise comparison per fresh process; stdout is JSON."""

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

from mergelens.precise import compare_checkpoints


def main():
    import resource

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--chunk-elements", type=int, default=65536)
    args = p.parse_args()
    start = time.perf_counter()
    result = compare_checkpoints(args.baseline, args.candidate, chunk_elements=args.chunk_elements)
    elapsed = time.perf_counter() - start

    def size(path):
        files = list(path.glob("*.safetensors")) if path.is_dir() else [path]
        return sum(f.stat().st_size for f in files)

    print(
        json.dumps(
            {
                "schema_version": "mergelens.benchmark.v1",
                "system": platform.platform(),
                "architecture": platform.machine(),
                "python": platform.python_version(),
                "packages": {
                    name: importlib.metadata.version(name)
                    for name in ["mergelens", "numpy", "torch", "safetensors"]
                },
                "metric_elapsed_seconds": elapsed,
                "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
                "rss_scope": "process lifetime including imports; fresh process required; Unix only",
                "baseline_safetensors_bytes": size(args.baseline),
                "candidate_safetensors_bytes": size(args.candidate),
                "baseline": result["baseline"],
                "candidate": result["candidate"],
                "settings": result["settings"],
                "coverage": result["coverage"],
                "status": result["status"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
