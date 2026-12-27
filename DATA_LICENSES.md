# Data licenses

Data files are not stored in this repository. They come with scikit-learn or are
downloaded when needed.

| Dataset | Source | License | Attribution |
|---|---|---|---|
| California Housing | StatLib, via `sklearn.datasets.fetch_california_housing` | No explicit license is stated in the scikit-learn dataset description. Derived from the 1990 US census. | R. K. Pace and R. Barry, "Sparse Spatial Autoregressions", *Statistics and Probability Letters*, 33 (1997), 291–297 |
| Breast Cancer Wisconsin (Diagnostic) | Bundled with scikit-learn, `sklearn.datasets.load_breast_cancer` | CC BY 4.0 on the UCI Machine Learning Repository | W. Wolberg, O. Mangasarian, N. Street and W. Street (1993), UCI Machine Learning Repository, https://doi.org/10.24432/C5DW2B |
| Optical Recognition of Handwritten Digits | Bundled with scikit-learn, `sklearn.datasets.load_digits` | CC BY 4.0 on the UCI Machine Learning Repository | E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, https://doi.org/10.24432/C50P49 |
| Iris | Bundled with scikit-learn, `sklearn.datasets.load_iris` | CC BY 4.0 on the UCI Machine Learning Repository | R. A. Fisher (1936), UCI Machine Learning Repository, https://doi.org/10.24432/C56C76 |
| MNIST | OpenML dataset 554, via `sklearn.datasets.fetch_openml` | Sources differ. The original page states no license, OpenML says "Public", and the Keras documentation says CC BY-SA 3.0. This project follows the strictest of these, CC BY-SA 3.0, and does not redistribute the dataset. The MNIST report and its images show 12 digits from the test set as examples. | Y. LeCun, C. Cortes and C. J. C. Burges, The MNIST database of handwritten digits, http://yann.lecun.com/exdb/mnist/ |
