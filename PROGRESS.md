# Progress

Newest entries go at the top.

| Date | Milestone / step | What changed | Verified | Next step |
|---|---|---|---|---|
| 2026-12-27 | M6 / code review and clean clone | Training rejects empty, NaN and infinite data; gradient check rejects different shapes; README followed in a new clone from GitHub, including MNIST training | 287 tests pass, 100% coverage; lint, types and docs build pass; clone gives identical MNIST results | Final review |
| 2026-12-27 | M6 / README and GitHub | New README with main result, demo GIF and Responsible AI section; maths converted so it shows on GitHub; results on every derivation page | 281 tests pass, 100% coverage; lint, types and docs build pass; README steps work in a fresh copy | Fixes from the M5 code review |
| 2026-12-27 | M5 / report and model card | MNIST report with learning curves, error analysis, calibration and robustness; model card; README results | 281 tests pass, 100% coverage; lint, types and docs build pass; notebook runs from start to end | M6: documentation and results |
| 2026-12-27 | M5 / MNIST training | Mini-batch training loop, MNIST config, training script and results; 98.37% mean test accuracy over 3 seeds | 281 tests pass, 100% coverage; lint, types and docs build pass; results reproduced in a second run | MNIST report and model card |
| 2026-12-27 | M5 / network and backpropagation | Multilayer perceptron with ReLU or sigmoid, backpropagation, gradient checking, derivation page and demo | 274 tests pass, 100% coverage; lint, types and docs build pass | Training on MNIST |
| 2026-12-27 | M4 / code review | K-means no longer overflows on `uint8` data; clearer errors for too many centres and failed mixture fits; regularisation limit documented | 238 tests pass, 100% coverage; lint, types and docs build pass | M5: neural network |
| 2026-12-27 | M4 / Gaussian mixture model | EM with full covariances, derivation page, demo over 10 seeds, README results | 226 tests pass, 100% coverage; lint, types and docs build pass | M5: neural network |
| 2026-12-27 | M4 / k-means | K-means with Lloyd's algorithm, k-means++ and restarts, derivation page and demo | 204 tests pass, 100% coverage; lint, types and docs build pass | Gaussian mixture model |
| 2026-12-27 | M4 / PCA | PCA by eigendecomposition and SVD, derivation page, Iris and Digits demo, Iris data card | 182 tests pass, 100% coverage; lint, types and docs build pass | K-means |
| 2026-12-27 | M2 and M3 / code review | Models reject empty, NaN and infinite training data; clearer errors for constant features and invalid schedules; tests added for three gaps found by mutation testing | 133 tests pass, 100% coverage; lint, types and docs build pass | M4: PCA |
| 2026-12-26 | M3 / optimisers | SGD, momentum, RMSProp, Adam, schedules, mini-batches, derivation page and comparison notebook | 103 tests pass, 100% coverage; lint, types and docs build pass | M4: PCA and clustering |
| 2026-12-26 | M3 / softmax regression | Softmax regression, shared training loop, derivation page and Digits demo | 83 tests pass, 100% coverage; lint, types and docs build pass | Optimisers |
| 2026-12-26 | M3 / logistic regression | Logistic regression with L2 penalty, derivation page and Breast Cancer demo | 64 tests pass, 100% coverage; lint, types and docs build pass | Softmax regression |
| 2026-12-26 | M2 / report | California Housing notebook report, data card, README results | 48 tests, lint, types and docs build pass; notebook runs from start to end | M3: classification and optimisers |
| 2026-12-26 | M2 / lasso regression | Coordinate descent lasso, derivation page and demo script | 48 tests pass, 100% coverage; lint, types and docs build pass | California Housing report |
| 2026-12-26 | M2 / ridge regression | Closed-form ridge, shared `LinearModel` base class, derivation page and demo script | 31 tests pass, 100% coverage; lint, types and docs build pass | Lasso regression |
| 2026-12-26 | M2 / linear regression | Normal equation, gradient descent, derivation page and demo script | 20 tests pass, 100% coverage; lint, types and docs build pass | Ridge regression |
| 2026-12-26 | M1 / environment | Conda environment for Python, with packages from `uv.lock`; ADR-0001 accepted | Lint, types, 7 smoke tests and docs build pass in the new environment | Plan M2 (linear models) |
| 2026-12-26 | M1 / scaffold | Package layout, tooling, CI workflow, docs skeleton, ADR-0001, MIT license | Lint, types, 7 smoke tests and docs build pass locally; CI has not run yet | Confirm CI passes, then accept M1 |
