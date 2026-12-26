# Principal component analysis

## Intuition

Features often repeat each other. In the Iris data, petal length and petal width have a
correlation of 0.96, so one number can describe most of both. Principal component analysis
(PCA) rotates the axes so that the first one follows the direction in which the data
varies most, the second follows the most remaining variation, and so on. Dropping the last
axes compresses the data and loses as little variation as possible.

## Objective

Let \(X\) be centred, so every column has mean zero. The covariance matrix is

\[
S = \frac{1}{n-1} X^T X
\]

The coordinates of the data along a unit vector \(v\) are \(Xv\), and their variance is
\(v^T S v\). The first component solves

\[
\max_v \; v^T S v \quad \text{subject to} \quad v^T v = 1
\]

Without the constraint, a longer \(v\) would always give a larger value.

## Solution with eigenvectors

The Lagrangian is \(v^T S v - \lambda (v^T v - 1)\). Setting its gradient to zero gives

\[
2 S v - 2 \lambda v = 0 \quad\Longrightarrow\quad S v = \lambda v
\]

So \(v\) is an eigenvector of \(S\). Its variance is \(v^T S v = \lambda v^T v = \lambda\),
so the best choice is the eigenvector with the largest eigenvalue. \(S\) is symmetric, so
it has \(d\) orthogonal eigenvectors. The next components are the eigenvectors with the
next largest eigenvalues.

The total variance is the trace of \(S\), which equals the sum of all eigenvalues. The
**explained variance ratio** of component \(i\) is therefore

\[
\frac{\lambda_i}{\sum_j \lambda_j}
\]

## Solution with the SVD

Write \(X = U \Sigma V^T\), where \(U\) and \(V\) have orthonormal columns and \(\Sigma\)
holds the singular values \(\sigma_i\). Then

\[
S = \frac{1}{n-1} V \Sigma U^T U \Sigma V^T
  = V \, \frac{\Sigma^2}{n-1} \, V^T
\]

This is an eigendecomposition of \(S\). The columns of \(V\) are the components, and

\[
\lambda_i = \frac{\sigma_i^2}{n-1}
\]

## Why the SVD is more accurate

Computing \(X^T X\) squares the singular values, and with them the condition number. A
64-bit number holds about 16 significant digits. If two standard deviations differ by a
factor of \(10^9\), the variances differ by \(10^{18}\), and the smaller one is lost to
rounding before the eigenvectors are computed.

One of the tests uses such a matrix, with \(\sigma_2^2 = 10^{-18}\). The SVD recovers this
value with a relative error of about \(10^{-8}\), and the covariance matrix returns zero.
For ordinary data, such as Iris and Digits, both methods agree.

## Compression and reconstruction

Let the rows of \(W\) be the first \(k\) components. Compressing and restoring are

\[
Z = X W^T \qquad \hat{X} = Z W
\]

The squared error is exactly the variance that was left out:

\[
\frac{1}{n-1} \lVert X - \hat{X} \rVert_F^2 = \sum_{i > k} \lambda_i
\]

Keeping the most variance and losing the least squared error are therefore the same goal.

## Signs

If \(v\) is an eigenvector, so is \(-v\). The code makes the largest entry of each
component positive, as scikit-learn does, so results are repeatable.

## Results

From `scripts/demo_pca.py`. PCA was fitted on 1,257 Digits images and measured on 540
others.

| Numbers kept per image (of 64) | Variance kept, training | Variance kept, test |
|---|---|---|
| 2 | 28.5% | 28.3% |
| 10 | 73.8% | 73.6% |
| 20 | 89.5% | 88.9% |
| 40 | 98.8% | 98.7% |

On Iris, the first of the four components holds 92.5% of the variance.

## Code and tests

The implementation is in `src/mlscratch/decomposition/pca.py`. The tests check that:

- variances and components match scikit-learn within \(10^{-8}\) on Iris and Digits
- components are orthonormal, and the new features are uncorrelated
- none of 20 random directions has more variance than the first component
- the reconstruction error equals the variance left out
- the SVD keeps a small variance that the covariance matrix loses

## Limitations

- PCA finds only straight directions. It cannot unfold curved structure.
- The result depends on feature scale. Features in different units should be standardised.
- Large variance does not mean useful. PCA ignores labels, so a direction that separates
  classes well may be dropped.
- Squared errors make it sensitive to outliers.
