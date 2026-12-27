# Data cards

## California Housing

- **Used in:** `notebooks/01_linear_models_california_housing.ipynb`
- **Source:** StatLib, loaded with `sklearn.datasets.fetch_california_housing`
- **Reference:** R. K. Pace and R. Barry, "Sparse Spatial Autoregressions", *Statistics and
  Probability Letters*, 33 (1997), 291–297

### Content

20,640 rows, one per census block group from the 1990 US census, with 8 numeric features
and no missing values. The target is the median house value in units of $100,000. Rows
describe areas, not individual people.

### Known problems

- About 4.8% of the target values sit at the upper cap of 5.0, so higher prices are
  unknown.
- Averages per household can be extreme, for example 141.9 rooms, in areas with few
  households and many empty houses.
- Latitude and longitude are strongly correlated (-0.92).
- Prices are from 1990 and say nothing about current values.

### Use in this project

- Random split with seed 42: 12,384 training, 4,128 validation and 4,128 test rows.
- Features are standardised with training statistics. No rows are removed.
- Nearby areas can fall in different splits, so the test error may be lower than the error
  for a new region.
- The dataset is for comparing algorithms. It should not be used to value property.

## Breast Cancer Wisconsin (Diagnostic)

- **Used in:** `scripts/demo_logistic_regression.py` and the logistic regression tests
- **Source:** bundled with scikit-learn, `sklearn.datasets.load_breast_cancer`
- **Content:** 569 tumours with 30 numeric features measured from cell images, and no
  missing values. 212 are malignant and 357 are benign.
- **Known problems:** the dataset is small, comes from one hospital, and many features are
  strongly correlated.
- **Use in this project:** comparing algorithms only. The model must not be used for
  medical decisions.

## Optical Recognition of Handwritten Digits

- **Used in:** `scripts/demo_softmax_regression.py`, `scripts/demo_pca.py`,
  `scripts/demo_k_means.py`, `scripts/demo_gaussian_mixture.py`,
  `notebooks/02_optimisers.ipynb`, and the softmax regression, PCA and k-means tests
- **Source:** bundled with scikit-learn, `sklearn.datasets.load_digits`
- **Content:** 1,797 images of 8×8 pixels with values from 0 to 16, no missing values, and
  174 to 183 images per digit.
- **Known problems:** the images come from only 13 writers. A random split puts the same
  writers in the training and test sets, so accuracy for new writers may be lower.
- **Use in this project:** comparing algorithms only.

## Iris

- **Used in:** `scripts/demo_pca.py`, `scripts/demo_k_means.py`,
  `scripts/demo_gaussian_mixture.py`, and the PCA and clustering tests
- **Source:** bundled with scikit-learn, `sklearn.datasets.load_iris`
- **Content:** 150 flowers, 50 from each of three species, with 4 measurements in
  centimetres and no missing values.
- **Known problems:** the dataset is very small and contains one duplicate row. Petal
  length and petal width are strongly correlated (0.96).
- **Use in this project:** comparing algorithms only.

## MNIST

- **Used in:** `scripts/train_mnist.py` and `notebooks/03_neural_network_mnist.ipynb`
- **Source:** OpenML dataset 554, loaded with `sklearn.datasets.fetch_openml`. The script
  checks the content against the SHA-256 checksum in `configs/mnist.toml`.
- **Reference:** Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-Based Learning
  Applied to Document Recognition", *Proceedings of the IEEE*, 86 (1998), 2278–2324

### Content

70,000 images of 28×28 pixels with values from 0 to 255, no missing values and no exact
duplicates. There are 6,313 to 7,877 images per digit. Half of the images come from US
Census Bureau employees and half from high-school students. The files contain no names or
other details about the writers.

### Known problems

- The digits are centred, scaled and cleaned, so accuracy on photos or scanned forms would
  be lower.
- The writers are from one country. Other ways of writing digits may be rare. For example,
  several of the worst mistakes of the network are sevens with a crossbar.
- The test set has been used in research since 1998, so published results are partly tuned
  to it.

### Use in this project

- The official split is used: the first 60,000 images for training and the last 10,000 for
  testing. The original authors kept the writers of the two sets apart.
- 10,000 random training images (seed 0) are held out to choose the settings. They can
  share writers with the other training images, so validation accuracy may be too high.
- Pixels are divided by 255.
