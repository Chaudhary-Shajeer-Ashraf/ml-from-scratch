# Linear regression

## Intuition

We want the line (or plane) that is closest to the data. "Closest" means the smallest
average squared vertical distance between the predictions and the targets.

## Loss

For $X \in \mathbb{R}^{n \times d}$, $y \in \mathbb{R}^n$ and weights
$w \in \mathbb{R}^d$:

$$
J(w) = \frac{1}{2n} \lVert Xw - y \rVert_2^2
     = \frac{1}{2n} \left( w^T X^T X w - 2 w^T X^T y + y^T y \right)
$$

The factor $\tfrac{1}{2}$ only makes the derivative tidier. It does not move the minimum.

## Gradient

Two rules of matrix calculus are enough: $\nabla_w (w^T A w) = 2Aw$ for symmetric
$A$, and $\nabla_w (w^T b) = b$. With $A = X^T X$ and $b = X^T y$:

$$
\nabla J(w) = \frac{1}{n} X^T (Xw - y)
$$

## Why the minimum is global

The Hessian is $H = \frac{1}{n} X^T X$. For any vector $v$,
$v^T H v = \frac{1}{n} \lVert Xv \rVert_2^2 \ge 0$, so $J$ is convex and every
stationary point is a global minimum. If the columns of $X$ are linearly independent,
$H$ is positive definite and the minimum is unique.

## Method 1: normal equation

Setting the gradient to zero gives

$$
X^T X w = X^T y
$$

This says that $X^T (y - Xw) = 0$: the residuals are orthogonal to every feature. The
prediction $Xw$ is the projection of $y$ onto the column space of $X$.

The code solves this linear system and does not compute an inverse, because solving is
faster and more accurate. Forming $X^T X$ squares the condition number of $X$, so the
method loses accuracy when features are strongly correlated.

## Method 2: gradient descent

Start at $w_0 = 0$ and repeat $w_{k+1} = w_k - \eta \nabla J(w_k)$.

Let $w^{\ast}$ be the minimum. Because $\nabla J(w) = H(w - w^{\ast})$, the error follows

$$
w_{k+1} - w^{\ast} = (I - \eta H)(w_k - w^{\ast})
$$

Along an eigenvector of $H$ with eigenvalue $\lambda$, the error is multiplied by
$1 - \eta\lambda$ at each step. It shrinks in every direction only when
$0 \lt \eta \lt 2 / \lambda_{\max}$. The code uses $\eta = 1 / \lambda_{\max}$ by default.
The slowest direction then shrinks by $1 - \lambda_{\min} / \lambda_{\max}$ per step, so
badly conditioned features make gradient descent slow.

## Intercept

With an intercept $b$, setting $\partial J / \partial b = 0$ gives
$b = \bar{y} - \bar{x}^T w$. Substituting this back leaves the same problem on centred
data, $X - \bar{x}$ and $y - \bar{y}$. The code therefore centres the data, solves for
$w$, and then computes $b$.

## Results

On generated data (`scripts/demo_linear_regression.py`), both methods give the same weights
as scikit-learn, and gradient descent needs 13 steps:

| | $w_1$ | $w_2$ | $w_3$ | Intercept |
|---|---|---|---|---|
| True values | 3.00000 | -2.00000 | 0.50000 | 4.00000 |
| Normal equation | 2.97343 | -1.99331 | 0.51171 | 3.95301 |
| Gradient descent | 2.97343 | -1.99331 | 0.51171 | 3.95301 |
| scikit-learn | 2.97343 | -1.99331 | 0.51171 | 3.95301 |

On California Housing, the test RMSE is 0.750, against 1.145 for always predicting the mean.
The experiment is in `notebooks/01_linear_models_california_housing.ipynb`.

## Code and tests

The implementation is in `src/mlscratch/linear_models/linear_regression.py`. The tests
check that:

- both methods match scikit-learn within $10^{-6}$
- the gradient matches finite differences
- the residuals are orthogonal to the features
- the gradient descent loss never increases with the default step size

## Limitations

- Squared error gives outliers a large influence.
- The normal equation is rejected when features are linearly dependent.
  [Ridge regression](ridge-regression.md) handles that case.
