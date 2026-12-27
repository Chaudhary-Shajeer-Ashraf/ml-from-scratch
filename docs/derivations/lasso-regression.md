# Lasso regression

## Intuition

Often only a few features matter. Lasso regression charges a fixed price per unit of
weight. If a feature does not reduce the error by more than that price, its weight is set
to exactly zero, so lasso also selects features.

## Objective

For centred data and a penalty strength $\alpha \gt 0$:

$$
J(w) = \frac{1}{2n} \lVert y - Xw \rVert_2^2 + \alpha \lVert w \rVert_1,
\qquad \lVert w \rVert_1 = \sum_j |w_j|
$$

This is the scikit-learn convention. It scales the error by $\frac{1}{2n}$, which the
[ridge](ridge-regression.md) objective does not, so the two $\alpha$ values are not
comparable.

## Why there is no closed form

$|w_j|$ has no derivative at zero, so the gradient cannot simply be set to zero.
The objective is still convex, and we can use a subgradient. The subgradient of $|w_j|$
is $\mathrm{sign}(w_j)$ when $w_j \ne 0$, and any value in $[-1, 1]$ when
$w_j = 0$.

## One weight at a time

Fix every weight except $w_j$. Let $r^{(j)} = y - \sum_{k \ne j} x_k w_k$ be the
residual that ignores feature $j$, and define

$$
\rho_j = \frac{1}{n} x_j^T r^{(j)}, \qquad z_j = \frac{1}{n} \lVert x_j \rVert_2^2
$$

The optimality condition for $w_j$ is

$$
0 \in -\rho_j + z_j w_j + \alpha \partial |w_j|
$$

There are three cases:

- If $w_j \gt 0$, then $w_j = (\rho_j - \alpha) / z_j$, which requires
  $\rho_j \gt \alpha$.
- If $w_j \lt 0$, then $w_j = (\rho_j + \alpha) / z_j$, which requires
  $\rho_j \lt -\alpha$.
- If $w_j = 0$, then $|\rho_j| \le \alpha$.

Together they give the soft-thresholding update:

$$
w_j = \frac{S(\rho_j, \alpha)}{z_j},
\qquad S(\rho, \alpha) = \mathrm{sign}(\rho) \max(|\rho| - \alpha, 0)
$$

The third case is why weights become exactly zero: a whole range of $\rho_j$ maps to
zero. With ridge, the update is $\rho_j$ divided by a larger number, which is zero only
when $\rho_j$ is zero.

## Coordinate descent

Repeat the update for $j = 1, \dots, d$ until no weight changes by more than a small
tolerance. Each update minimises $J$ exactly along one coordinate, so $J$ never
increases. The method reaches the global minimum because the squared error is smooth and
the penalty is a sum of separate terms, one per weight.

The code keeps the residual $y - Xw$ up to date, so each update costs $O(n)$.

## The largest useful penalty

At $w = 0$, every $\rho_j$ equals $\frac{1}{n} x_j^T y$. All weights are zero exactly
when

$$
\alpha \ge \alpha_{\max} = \frac{1}{n} \max_j |x_j^T y|
$$

## Results

In `scripts/demo_lasso_regression.py`, only three of six features matter:

| | $w_1$ | $w_2$ | $w_3$ | $w_4$ | $w_5$ | $w_6$ |
|---|---|---|---|---|---|---|
| True values | 3 | 0 | -2 | 0 | 0 | 1 |
| Least squares | 2.98 | -0.07 | -2.01 | 0.00 | -0.08 | 1.10 |
| Ridge | 2.84 | -0.04 | -1.90 | -0.03 | -0.06 | 1.02 |
| Lasso | 2.78 | 0 | -1.77 | 0 | 0 | 0.83 |

Only lasso sets the three irrelevant weights to exactly zero. The price is that it also
shrinks the useful ones. On California Housing the test RMSE is 0.745, against 0.750 for
least squares, and this difference comes from a single extreme row.

## Code and tests

The implementation is in `src/mlscratch/linear_models/lasso_regression.py`. The tests
check that:

- the weights match scikit-learn within $10^{-6}$ for three values of $\alpha$
- the solution satisfies the optimality conditions for random data and penalties
- irrelevant features get a weight of exactly zero
- all weights are zero just above $\alpha_{\max}$, but not just below it
- the objective never increases

## Limitations

- The remaining weights are pulled towards zero, so they are biased.
- When features are strongly correlated, lasso tends to keep one and drop the others. The
  choice can change with small changes in the data.
- The penalty depends on feature scale, so features should usually be standardised.
