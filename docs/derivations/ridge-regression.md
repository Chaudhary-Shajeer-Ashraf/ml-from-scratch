# Ridge regression

## Intuition

When two features are almost identical, least squares cannot tell which one deserves the
weight. It may give one a large positive weight and the other a large negative weight, and
small changes in the data can swap them. Ridge regression adds a cost for large weights,
which makes the solution stable.

## Objective

For centred data and a penalty strength $\alpha \gt 0$:

$$
J(w) = \lVert y - Xw \rVert_2^2 + \alpha \lVert w \rVert_2^2
$$

This is the scikit-learn convention, without the factor $\frac{1}{2n}$ used on the
[linear regression](linear-regression.md) page. The intercept is not penalised, because
shifting every target by a constant should only shift the predictions.

## Solution

$$
\nabla J(w) = -2 X^T (y - Xw) + 2 \alpha w = 0
\quad\Longrightarrow\quad
(X^T X + \alpha I) w = X^T y
$$

For any $v \ne 0$,
$v^T (X^T X + \alpha I) v = \lVert Xv \rVert_2^2 + \alpha \lVert v \rVert_2^2 \gt 0$.
The matrix is positive definite, so there is always exactly one solution, even when
features are linearly dependent.

## Why it is stable

Write the singular value decomposition $X = U \Sigma V^T$, with singular values
$\sigma_i$. Then

$$
w_{\text{OLS}} = \sum_i \frac{1}{\sigma_i} (u_i^T y) v_i
\qquad
w_{\text{ridge}} = \sum_i \frac{\sigma_i}{\sigma_i^2 + \alpha} (u_i^T y) v_i
$$

Strongly correlated features produce a very small $\sigma_i$. Least squares divides by
it, which magnifies the noise in $y$. In ridge, the same term goes to zero as
$\sigma_i \to 0$. Directions with $\sigma_i^2 \gg \alpha$ hardly change.

The condition number of the system also improves, from
$\sigma_{\max}^2 / \sigma_{\min}^2$ to
$(\sigma_{\max}^2 + \alpha) / (\sigma_{\min}^2 + \alpha)$.

## Bias and variance

The penalty pulls the weights towards zero, so they are biased. In return, their variance
is lower. A good $\alpha$ reduces variance by more than it adds bias. It should be chosen
on validation data, never on the test set.

## Results

In `scripts/demo_ridge_regression.py`, two features are almost identical and both true
weights are 1. Only the noise in $y$ changes between trials:

| Trial | Least squares | Ridge |
|---|---|---|
| 1 | -0.434 and 2.423 | 0.980 and 0.995 |
| 2 | 14.994 and -12.878 | 1.105 and 0.976 |
| 3 | 9.817 and -7.923 | 0.975 and 0.893 |

Least squares changes completely, and ridge stays close to the true weights. On California
Housing the penalty hardly matters: the test RMSE is 0.748, against 0.750 for least squares.

## Code and tests

The implementation is in `src/mlscratch/linear_models/ridge_regression.py`. The tests
check that:

- the weights match scikit-learn within $10^{-6}$ for three values of $\alpha$
- the numerical gradient is zero at the solution
- a larger $\alpha$ gives smaller weights
- duplicate features share the weight equally
- weights vary less than least squares when features are correlated

## Limitations

- The penalty depends on feature scale, so features should usually be standardised.
- Weights get small but are not set to exactly zero, so ridge does not select features.
