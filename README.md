# ML from Scratch

Core machine learning algorithms implemented in NumPy, with mathematical derivations and
tests against scikit-learn and SciPy.

**Status:** in progress. Linear, ridge and lasso regression are implemented and match
scikit-learn within 1e-6 in the tests.

## Plan

| Milestone | Content | Status |
|---|---|---|
| M1 | Package scaffold, CI, docs skeleton | Done |
| M2 | Linear, ridge and lasso regression | In progress: models done, report next |
| M3 | Logistic and softmax regression, optimisers | Planned |
| M4 | PCA, k-means, Gaussian mixture models | Planned |
| M5 | Multilayer perceptron with backpropagation, gradient checks | Planned |
| M6 | Documentation and results | Planned |

## How to run

Requires [conda](https://conda-forge.org/download/), [uv](https://docs.astral.sh/uv/) and
`make`. Conda provides Python, and uv installs the exact package versions from `uv.lock`.

```bash
make env
conda activate ml-from-scratch
make setup
make lint test
make docs-serve
```

## License

Released under the [MIT License](LICENSE).
