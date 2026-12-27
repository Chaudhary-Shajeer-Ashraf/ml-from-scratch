# ML from Scratch

[![CI](https://github.com/Chaudhary-Shajeer-Ashraf/ml-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/Chaudhary-Shajeer-Ashraf/ml-from-scratch/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Core machine learning algorithms written in NumPy, each with a mathematical derivation and
tests against scikit-learn, SciPy or numerical gradients.

**Main result:** a neural network trained with this repository's own backpropagation and
Adam reaches **98.37%** test accuracy on MNIST (mean of 3 seeds). Softmax regression
reaches 92.80%.

![Three optimisers, a Gaussian mixture model and a neural network while they learn](docs/images/demo.gif)

*Left: three optimisers in a narrow valley. Middle: EM fitting a Gaussian mixture. Right: a
neural network learning two spirals. Every step is computed by the code in this repository.*

## Why this project

Libraries hide the mathematics of machine learning. This project works it out: each
algorithm is derived step by step, implemented with NumPy only, and compared with a trusted
reference. scikit-learn and SciPy are used in tests and experiments, but never inside the
library.

## Algorithms

| Algorithm | Maths | Code | How it is checked |
|---|---|---|---|
| Linear regression | [derivation](docs/derivations/linear-regression.md) | [code](src/mlscratch/linear_models/linear_regression.py) | Weights match scikit-learn within 1e-6 |
| Ridge regression | [derivation](docs/derivations/ridge-regression.md) | [code](src/mlscratch/linear_models/ridge_regression.py) | Weights match scikit-learn within 1e-6 |
| Lasso regression | [derivation](docs/derivations/lasso-regression.md) | [code](src/mlscratch/linear_models/lasso_regression.py) | Weights match scikit-learn within 1e-6 |
| Logistic regression | [derivation](docs/derivations/logistic-regression.md) | [code](src/mlscratch/classification/logistic_regression.py) | Weights match scikit-learn within 1e-5 |
| Softmax regression | [derivation](docs/derivations/softmax-regression.md) | [code](src/mlscratch/classification/softmax_regression.py) | Weights match scikit-learn within 1e-5 |
| SGD, momentum, RMSProp, Adam | [derivation](docs/derivations/optimisers.md) | [code](src/mlscratch/optimisation/optimisers.py) | Momentum and Adam follow the same path as scikit-learn |
| PCA (eigenvectors and SVD) | [derivation](docs/derivations/pca.md) | [code](src/mlscratch/decomposition/pca.py) | Components match scikit-learn within 1e-8 |
| K-means with k-means++ | [derivation](docs/derivations/k-means.md) | [code](src/mlscratch/clustering/k_means.py) | Same clusters as scikit-learn from the same start |
| Gaussian mixture model (EM) | [derivation](docs/derivations/gaussian-mixture.md) | [code](src/mlscratch/clustering/gaussian_mixture.py) | Matches scikit-learn; the likelihood never decreases |
| Neural network | [derivation](docs/derivations/backpropagation.md) | [code](src/mlscratch/neural_networks/mlp.py) | Relative error to numerical gradients below 1e-6 |

## Quick start

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`. uv
installs Python and the exact package versions from `uv.lock`.

```bash
git clone https://github.com/Chaudhary-Shajeer-Ashraf/ml-from-scratch.git
cd ml-from-scratch
uv sync
make test
make train
```

`make train` downloads MNIST (15 MB) and reproduces the main result in about 4 minutes on a
laptop CPU. Each algorithm also has a short demo, for example:

```bash
uv run python scripts/demo_gaussian_mixture.py
```

Using the library:

```python
import numpy as np

from mlscratch.linear_models import RidgeRegression

x = np.array([[1.0], [2.0], [3.0]])
y = np.array([2.0, 4.0, 6.0])
model = RidgeRegression(alpha=0.1).fit(x, y)
print(model.coef_, model.predict(x))
```

## Results

### Neural network on MNIST

One hidden layer with 256 ReLU units. Accuracy on the 10,000 official test images:

| Model | Test accuracy | Lowest and highest of 3 seeds |
|---|---|---|
| Most common class | 11.35% | |
| Softmax regression | 92.80% | 92.77% to 92.83% |
| **Neural network** | **98.37%** | 98.31% to 98.50% |

The [rules](configs/mnist.toml) were fixed before the first run. Settings were chosen on
10,000 held-out training images, and only the final networks saw the test images. Every run
is in [mnist.json](results/mnist.json).

![The 12 most confident mistakes](docs/images/mnist_mistakes.png)

The [report](notebooks/03_neural_network_mnist.ipynb) shows two important limits. The
network is overconfident, and accuracy falls from 98.5% to 85.6% when the digits move by 2
pixels.

### Linear models on California Housing

12,384 training and 4,128 test rows. The target is the median house value in units of
100,000 US dollars.

| Model | Test RMSE | Test MAE | Test R² |
|---|---|---|---|
| Baseline (training mean) | 1.145 | 0.905 | 0.000 |
| Least squares | 0.750 | 0.533 | 0.571 |
| Ridge (alpha = 31.6) | 0.748 | 0.533 | 0.573 |
| Lasso (alpha = 0.00464) | 0.745 | 0.533 | 0.576 |

The three models are practically equal. The small advantage of lasso comes from a single
test row with extreme values. Without it, all three have an RMSE of 0.730. The
[report](notebooks/01_linear_models_california_housing.ipynb) contains the error analysis.

### Classification

| Dataset | Most common class | This project | scikit-learn |
|---|---|---|---|
| Breast Cancer (171 test rows), logistic regression | 62.6% | 98.2% | 98.2% |
| Digits (540 test images), softmax regression | 10.2% | 96.7% | 96.5% |

The logistic model misses 3 of the 64 malignant tumours. The difference on digits is one
image.

### Optimisers

SGD, momentum, RMSProp and Adam get the same grid of learning rates on three problems.
Momentum and Adam are far better on badly scaled and non-convex functions. On digits, tuned
SGD is just as good, and lowering the learning rate over time matters more. Details are in
the [report](notebooks/02_optimisers.ipynb).

### Compression and clustering

PCA keeps 88.9% of the variance of unseen digit images with 20 numbers instead of 64.

Clusters were compared with true labels that the models never saw. The adjusted Rand index
is 1 for perfect agreement and about 0 for random clusters. Values are averages over 10
seeds.

| Data | K-means | Gaussian mixture | scikit-learn Gaussian mixture |
|---|---|---|---|
| Iris | 0.730 | 0.904 | 0.904 |
| Digits, 20 PCA components | 0.669 | 0.751 | 0.739 |

On Digits, scikit-learn ranges from 0.649 to 0.847 depending on the seed, so the small
difference is not an advantage. From the same start, both give the same result.

## Project structure

```
configs/     settings of the MNIST experiment
docs/        derivations, data card, model card and decision records
notebooks/   three reports with experiments and error analysis
results/     metrics of every MNIST run
scripts/     demos and the training script
src/         the library, with NumPy as its only dependency
tests/       unit tests and property-based tests
```

## Development

| Command | Purpose |
|---|---|
| `make setup` | Install packages and git hooks |
| `make lint` | Check formatting, lint rules and types |
| `make test` | Run the tests with coverage |
| `make docs-serve` | Read the derivations at http://127.0.0.1:8000 |
| `make train` | Train the network on MNIST |
| `make report` | Run the notebooks again (needs `make train` first) |

GitHub Actions runs the lint, type, test and documentation checks on every push. The tests
cover every line and branch of the library.
[ADR-0001](docs/adr/0001-tooling-and-structure.md) explains the choice of tools. To use a
conda environment instead of `.venv`, run `make env`, activate it and then run `make setup`.

## Limitations

- The code is written to be read. It runs on the CPU and is slower than optimised libraries.
- The datasets are small, public benchmarks. The results do not show how the models would
  work on real tasks.
- The neural network has fully connected layers only. It has no convolutions and no
  regularisation.

## Responsible AI

- **Intended use:** learning, teaching and comparing algorithms.
- **Out of scope:** medical decisions, property valuation, reading real documents, or any
  decision about a person.
- **EU AI Act:** likely minimal risk, because these are teaching examples that make no
  decisions about people. This is the author's own reading and not legal advice.
- **Data:** public datasets without names or contact details. The project collects no
  personal data.
- **Known biases and limits:** in the [model card](docs/model_card.md) and the
  [data cards](docs/data_card.md). Sources and licenses are in
  [DATA_LICENSES.md](DATA_LICENSES.md).

## License

The code is released under the [MIT License](LICENSE). The datasets have their own terms.
