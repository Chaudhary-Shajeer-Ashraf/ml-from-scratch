# Gaussian mixture model

## Intuition

[K-means](k-means.md) gives each point to exactly one cluster and only looks at distance.
A Gaussian mixture model assumes that the data comes from \(k\) bell-shaped groups, each
with its own centre, size and shape. It then gives each point a probability for every
group, so a point between two groups can be, for example, 60% in one and 40% in the other.

## Model

Each point is created in two steps: pick component \(j\) with probability \(\pi_j\), then
draw the point from a Gaussian with mean \(\mu_j\) and covariance \(\Sigma_j\):

\[
p(x) = \sum_{j=1}^{k} \pi_j \, \mathcal{N}(x \mid \mu_j, \Sigma_j),
\qquad \sum_j \pi_j = 1
\]

The log-likelihood of the data is

\[
\ell(\theta) = \sum_{i=1}^{n} \log \sum_{j=1}^{k}
\pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)
\]

The sum inside the logarithm couples all parameters, so there is no closed-form solution.
If we knew which component created each point, the solution would be simple averages. The
expectation-maximisation (EM) algorithm uses this fact.

## E-step

With the parameters fixed, Bayes' rule gives the probability that component \(j\) created
point \(i\), also called the **responsibility**:

\[
r_{ij} = \frac{\pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}
{\sum_l \pi_l \, \mathcal{N}(x_i \mid \mu_l, \Sigma_l)}
\]

## M-step

With the responsibilities fixed, maximise
\(\sum_{i,j} r_{ij} \log \left( \pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j) \right)\).
Let \(N_j = \sum_i r_{ij}\) be the number of points in component \(j\), counting shares of
points. Setting the gradients to zero, with a Lagrange multiplier for
\(\sum_j \pi_j = 1\), gives

\[
\pi_j = \frac{N_j}{n}
\qquad
\mu_j = \frac{1}{N_j} \sum_i r_{ij} \, x_i
\qquad
\Sigma_j = \frac{1}{N_j} \sum_i r_{ij} \, (x_i - \mu_j)(x_i - \mu_j)^T
\]

These are the usual share, mean and covariance, with each point weighted by its
responsibility.

## Why the likelihood never decreases

For any probabilities \(q_{ij}\) that sum to one over \(j\), Jensen's inequality gives a
lower bound, because the logarithm is concave:

\[
\ell(\theta) = \sum_i \log \sum_j q_{ij} \frac{p(x_i, j \mid \theta)}{q_{ij}}
\;\ge\; \sum_{i,j} q_{ij} \log \frac{p(x_i, j \mid \theta)}{q_{ij}} = L(q, \theta)
\]

The two sides are equal when \(q_{ij} = r_{ij}\). One round of EM therefore does this:

1. The E-step sets \(q = r\), so the bound touches the likelihood:
   \(L(q, \theta_{\text{old}}) = \ell(\theta_{\text{old}})\).
2. The M-step maximises the bound over \(\theta\), so it cannot fall:
   \(L(q, \theta_{\text{new}}) \ge L(q, \theta_{\text{old}})\).
3. The likelihood is at least the bound:
   \(\ell(\theta_{\text{new}}) \ge L(q, \theta_{\text{new}}) \ge \ell(\theta_{\text{old}})\).

EM still finds only a local optimum, so the result depends on the start. The code starts
from the best of 10 k-means runs.

## Numerical details

**Log space.** In many dimensions the densities are too small for a 64-bit number. The code
works with logarithms and uses the log-sum-exp trick, with \(m = \max_j a_j\):

\[
\log \sum_j e^{a_j} = m + \log \sum_j e^{a_j - m}
\]

**Cholesky instead of an inverse.** With \(\Sigma = L L^T\), the exponent of the Gaussian
is \(\lVert L^{-1}(x - \mu) \rVert_2^2\), and
\(\log \det \Sigma = 2 \sum_i \log L_{ii}\).

**Regularisation.** If a component shrinks onto a single point, its variance goes to zero
and the likelihood grows without limit. Adding a small value (\(10^{-6}\) by default) to
the diagonal of every \(\Sigma_j\) prevents this. The proof above holds exactly without
this value, so the test for it sets the value to zero.

## Connection to k-means

Fix \(\Sigma_j = \sigma^2 I\) and equal weights, and let \(\sigma \to 0\). The
responsibilities become 0 or 1, the E-step becomes the nearest-centre rule and the M-step
becomes the mean. K-means is this limit of EM.

## Results

From `scripts/demo_gaussian_mixture.py`. The table shows the adjusted Rand index against
true labels that the models never saw (1 is perfect, about 0 is random), as the average
over 10 seeds with the lowest and highest value.

| Data | K-means | Our mixture model | scikit-learn mixture model |
|---|---|---|---|
| Three long, thin groups (synthetic) | 0.005 (0.003 to 0.005) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| Iris, 3 components | 0.730 (0.730 to 0.730) | 0.904 (0.904 to 0.904) | 0.904 (0.904 to 0.904) |
| Digits, 20 PCA components | 0.669 (0.662 to 0.673) | 0.751 (0.751 to 0.753) | 0.739 (0.649 to 0.847) |

- The synthetic groups were built to be hard for k-means, which cuts long groups into
  pieces.
- On Iris, 5 of 150 flowers land in the wrong group. All five are versicolor grouped with
  virginica.
- On Digits, scikit-learn varies more because it starts from a single k-means run. From
  the same start, both implementations give the same result.

## Code and tests

The implementation is in `src/mlscratch/clustering/gaussian_mixture.py`. The tests check
that:

- the log-likelihood never decreases, for 50 random datasets
- from the same start, all parameters match scikit-learn after 30 steps
- the log density matches SciPy
- the numerical gradient for the means is zero at the solution
- the true parameters are recovered from 5,000 generated points

## Limitations

- The number of components must be chosen in advance.
- Each covariance matrix has \(d(d+1)/2\) values, which is 2,080 for the 64 pixels of a
  digit. This needs a lot of data, so the digits are compressed with
  [PCA](pca.md) first.
- The regularisation has a fixed size. If the variance of the data is not much larger
  than \(10^{-6}\), it hides the real shape of the groups, so rescale the data or choose a
  smaller value.
- Groups that are not bell-shaped are described badly.
- EM finds a local optimum, and different starts can give different results.
