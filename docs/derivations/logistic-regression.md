# Logistic regression

## Intuition

We want the probability that a sample belongs to class 1. A linear score
$z = w^T x + b$ can be any number, so we squash it into the range 0 to 1. Training
chooses the weights that make the observed labels as likely as possible.

## Model

$$
P(y = 1 \mid x) = \sigma(z), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Rearranging gives $z = \log \frac{p}{1 - p}$: the score is the log-odds of class 1.
Increasing a feature by one unit adds its weight to the log-odds.

## Loss from maximum likelihood

With $p_i = \sigma(z_i)$, a label $y_i \in \lbrace 0, 1 \rbrace$ has probability
$p_i^{y_i} (1 - p_i)^{1 - y_i}$. Taking the negative logarithm and averaging over
independent samples gives the log loss, also called binary cross-entropy:

$$
J = -\frac{1}{n} \sum_{i=1}^n \left[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \right]
$$

Substituting $\log p_i = z_i - \log(1 + e^{z_i})$ and
$\log(1 - p_i) = -\log(1 + e^{z_i})$ gives a simpler form:

$$
J = \frac{1}{n} \sum_{i=1}^n \left[ \log(1 + e^{z_i}) - y_i z_i \right]
$$

## Gradient

The derivative of $\log(1 + e^z)$ is $\sigma(z)$, so
$\partial J / \partial z_i = (p_i - y_i) / n$. With $z = Xw$, the chain rule gives

$$
\nabla J(w) = \frac{1}{n} X^T (p - y)
$$

This has the same form as the [linear regression](linear-regression.md) gradient:
features times prediction errors. The code adds a column of ones to $X$, so the
intercept is learned as one more weight.

## Convexity and step size

Because $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, the Hessian is

$$
H = \frac{1}{n} X^T S X, \qquad S = \mathrm{diag}\big(p_i (1 - p_i)\big)
$$

All entries of $S$ are positive, so $v^T H v \ge 0$ and the loss is convex. Every
minimum is global. Setting the gradient to zero has no closed-form solution, because
$p$ depends on $w$ through $\sigma$, so we use gradient descent.

Also, $p(1 - p) \le \frac{1}{4}$. The curvature is therefore at most
$L = \frac{1}{4} \lambda_{\max}(X^T X / n) + \alpha$, including the penalty below. The
code uses the step $1 / L$, which guarantees that the objective never increases.

The code first subtracts the mean of each feature. The intercept absorbs this shift, so the
solution is the same, but $\lambda_{\max}$ is smaller when the means are far from zero.
That allows larger steps and faster training.

## Why a penalty is needed

If a line separates the two classes perfectly, multiplying $w$ by a larger number always
lowers the loss, so there is no minimum. The code minimises

$$
J(w) + \frac{\alpha}{2} \lVert w \rVert_2^2
$$

With $\alpha \gt 0$ there is a unique minimum. The intercept is not penalised.
scikit-learn sums the loss over the rows instead of averaging it, so its `alpha` equals
$n$ times ours.

## Numerical stability

- For large negative $z$, $e^{-z}$ overflows. The code uses
  $\sigma(z) = e^z / (1 + e^z)$ when $z \lt 0$.
- When $p$ rounds to exactly 0 or 1, $\log p$ or $\log(1 - p)$ is infinite. The code
  computes the loss from the scores with `logaddexp(0, z)`, which stays finite.

## Results

`scripts/demo_logistic_regression.py` trains on 398 tumours from the Breast Cancer dataset
and tests on 171 others:

| Model | Accuracy |
|---|---|
| Always "benign" | 62.6% |
| This implementation | 98.2% |
| scikit-learn | 98.2% |

The model finds 61 of the 64 malignant tumours and misjudges none of the 107 benign ones. The
three missed tumours are the serious mistakes, and accuracy alone would hide them.

## Code and tests

The implementation is in `src/mlscratch/classification/logistic_regression.py`. The tests
check that:

- the gradient matches finite differences
- the weights match scikit-learn within $10^{-5}$ for two values of $\alpha$
- accuracy on held-out Breast Cancer data is within 1% of scikit-learn
- the loss stays finite for extreme scores
- the objective never increases

## Limitations

- The boundary between the classes is a straight line or flat plane.
- Accuracy can mislead when one class is rare or when errors have different costs.
- Gradient descent is slow when features are strongly correlated.
