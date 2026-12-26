# ML from Scratch

Core machine learning algorithms implemented in NumPy, with mathematical derivations and
tests against scikit-learn and SciPy.

**Status:** project scaffold only. No algorithms are implemented yet, so there are no
results to report.

## Plan

| Milestone | Content | Status |
|---|---|---|
| M1 | Package scaffold, CI, docs skeleton | In progress |
| M2 | Linear, ridge and lasso regression | Planned |
| M3 | Logistic and softmax regression, optimisers | Planned |
| M4 | PCA, k-means, Gaussian mixture models | Planned |
| M5 | Multilayer perceptron with backpropagation, gradient checks | Planned |
| M6 | Documentation and results | Planned |

## How to run

Requires [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make setup
make lint test
make docs-serve
```

## License

Released under the [MIT License](LICENSE).
