# ML from Scratch

Core machine learning algorithms implemented in NumPy, with mathematical derivations and
tests against scikit-learn and SciPy.

**Status:** in progress. The linear models match scikit-learn within 1e-6 in the tests,
and logistic and softmax regression within 1e-5.

## Plan

| Milestone | Content | Status |
|---|---|---|
| M1 | Package scaffold, CI, docs skeleton | Done |
| M2 | Linear, ridge and lasso regression | Done |
| M3 | Logistic and softmax regression, optimisers | Done |
| M4 | PCA, k-means, Gaussian mixture models | Done |
| M5 | Multilayer perceptron with backpropagation, gradient checks | In progress |
| M6 | Documentation and results | Planned |

## Results

### Linear models

Linear models on California Housing (12,384 training and 4,128 test rows). The target is
the median house value in units of $100,000.

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Baseline (training mean) | 1.145 | 0.905 | 0.000 |
| Least squares | 0.750 | 0.533 | 0.571 |
| Ridge (alpha = 31.6) | 0.748 | 0.533 | 0.573 |
| Lasso (alpha = 0.00464) | 0.745 | 0.533 | 0.576 |

The three models are practically equal. The small advantage of lasso comes from a single
test row with extreme values. Without it, all three have an RMSE of 0.730.

![Predicted against actual prices for least squares](docs/images/housing_predictions.png)

The [report](notebooks/01_linear_models_california_housing.ipynb) contains the experiment
rules, error analysis and limitations. The dataset is described in the
[data card](docs/data_card.md).

### Classification

Accuracy on held-out data, using the same split for each pair of models.

| Dataset | Most common class | Our model | scikit-learn |
|---|---|---|---|
| Breast Cancer (171 test rows), logistic regression | 62.6% | 98.2% | 98.2% |
| Digits (540 test images), softmax regression | 10.2% | 96.7% | 96.5% |

The logistic model misses 3 of the 64 malignant tumours. The difference on digits is one
image.

### Optimisers

SGD, momentum, RMSProp and Adam get the same grid of learning rates on three problems.
Momentum and Adam are far better on badly scaled and non-convex functions. On digits,
tuned SGD is just as good, and lowering the learning rate over time matters more.

![Gap to the minimum for each optimiser on digits](docs/images/optimisers_digits.png)

Details are in the [optimiser report](notebooks/02_optimisers.ipynb).

### Compression and clustering

PCA keeps 88.9% of the variance of unseen digit images with 20 numbers instead of 64. Its
components and variances match scikit-learn within 1e-8.

Clusters were compared with true labels that the models never saw. The adjusted Rand index
is 1 for perfect agreement and about 0 for random clusters. Values are averages over 10
seeds.

| Data | K-means | Our Gaussian mixture | scikit-learn Gaussian mixture |
|---|---|---|---|
| Iris | 0.730 | 0.904 | 0.904 |
| Digits, 20 PCA components | 0.669 | 0.751 | 0.739 |

On Digits, scikit-learn ranges from 0.649 to 0.847 depending on the seed, so the small
difference is not an advantage. From the same start, both give the same result.

The pages on [PCA](docs/derivations/pca.md), [k-means](docs/derivations/k-means.md) and
[Gaussian mixtures](docs/derivations/gaussian-mixture.md) contain the maths, more results
and limitations.

## How to run

Requires [conda](https://conda-forge.org/download/), [uv](https://docs.astral.sh/uv/) and
`make`. Conda provides Python, and uv installs the exact package versions from `uv.lock`.

```bash
make env
conda activate ml-from-scratch
make setup
make lint test
make docs-serve
make report  # re-run the notebook report
```

## License

Released under the [MIT License](LICENSE).
