# ADR-0001: Tooling and structure

- **Status:** accepted
- **Date:** 2026-12-26

## Context

The project must show that each algorithm is understood, not just called from a library.
It must also be reproducible from a clean clone.

## Decision

- NumPy is the only runtime dependency. scikit-learn and SciPy are development
  dependencies, used in tests as trusted references.
- Each project has its own conda environment, which provides Python. `uv` installs the
  packages into it from a committed lock file. CI uses `uv` alone, with the same lock file.
- `ruff`, strict `mypy` and `pytest` run locally and in CI.
- MkDocs with MathJax renders the derivations.
- One subpackage per algorithm family, under `src/mlscratch`.
- Docker, model serving and configuration files are left out, because this is a library
  with no service to deploy.

## Consequences

- Library code cannot fall back on scikit-learn or SciPy.
- Pure NumPy code runs on the CPU and is slower than optimised libraries.
- The docs site loads MathJax from a CDN, so equations need an internet connection.
