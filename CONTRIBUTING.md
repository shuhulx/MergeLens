# Contributing to MergeLens

Use Python 3.11 or 3.12. From the repository root, install the development and optional runtime dependencies in an isolated environment.

```sh
python -m pip install -e '.[dev,all]'
make ci
```

`make ci` runs Ruff, mypy, pytest and the distribution build. PEFT and MergeKit oracle tests require their optional libraries. Before proposing a new metric or changing its meaning, include its mathematical definition, a known-answer example, supported input types and behavior for empty, nonfinite or incompatible inputs. For bug reports, include the package version and a minimal non-sensitive example. See [security reporting](SECURITY.md) for vulnerabilities.
