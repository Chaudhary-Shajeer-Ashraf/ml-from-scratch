# Softmax regression

## Intuition

Softmax regression extends [logistic regression](logistic-regression.md) to more than two
classes. Every class gets its own score. Softmax turns the scores into probabilities that
sum to one, and the class with the highest probability is the prediction.

## Model

With $k$ classes and one weight vector $w_c$ per class, the scores are
$z_c = w_c^T x + b_c$ and

$$
p_c = \frac{e^{z_c}}{\sum_{j=1}^k e^{z_j}}
$$

Adding the same constant to every score multiplies the numerator and the denominator by
the same factor, so the probabilities do not change. Only differences between scores
matter.

## Loss from maximum likelihood

Write the label of sample $i$ as a one-hot vector: $t_{ic} = 1$ for the correct class
and 0 otherwise. The mean negative log-likelihood is the cross-entropy:

$$
J = -\frac{1}{n} \sum_{i=1}^n \sum_{c=1}^k t_{ic} \log p_{ic}
$$

## Gradient

For one sample, $\log p_c = z_c - \log \sum_j e^{z_j}$, so

$$
\frac{\partial \log p_c}{\partial z_m} = \delta_{cm} - p_m
$$

where $\delta_{cm}$ is 1 if $c = m$ and 0 otherwise. Because $\sum_c t_c = 1$:

$$
\frac{\partial}{\partial z_m} \left( -\sum_c t_c \log p_c \right)
= -\sum_c t_c (\delta_{cm} - p_m) = p_m - t_m
$$

With $Z = XW$, where column $c$ of $W$ is $w_c$, the chain rule gives

$$
\nabla J(W) = \frac{1}{n} X^T (P - T)
$$

This is features times prediction errors, as in linear and logistic regression.

## Convexity and step size

For one sample, the Hessian with respect to the scores is
$S = \mathrm{diag}(p) - p p^T$. For any vector $v$, $v^T S v$ is the variance
of $v_c$ when class $c$ is drawn with probability $p_c$. A variance is never
negative, so the loss is convex.

The variance of values between $a$ and $b$ is at most $(b - a)^2 / 4$, and
$(b - a)^2 \le 2 \lVert v \rVert_2^2$. The eigenvalues of $S$ are therefore at most
$\frac{1}{2}$, and the curvature of the penalised objective is at most

$$
L = \frac{1}{2} \lambda_{\max} \left( \frac{X^T X}{n} \right) + \alpha
$$

The code uses the step $1 / L$, so the objective never increases. As in logistic
regression, it centres the features first, which makes $L$ smaller. For the digit images,
$\lambda_{\max}$ falls from 11.4 to 1.0.

## Penalty

The code adds $\frac{\alpha}{2} \sum_c \lVert w_c \rVert_2^2$. Without it, the same
constant vector could be added to every $w_c$ without changing the predictions, so the
best weights would not be unique. Intercepts are not penalised.

## Two classes

With $k = 2$, dividing by $e^{z_1}$ gives

$$
p_1 = \frac{e^{z_1}}{e^{z_0} + e^{z_1}} = \sigma(z_1 - z_0)
$$

so softmax regression is logistic regression with $w = w_1 - w_0$. The penalised
solution has $w_1 = -w_0 = w / 2$, and its penalty is
$\frac{\alpha}{2} \cdot 2 \lVert w / 2 \rVert_2^2 = \frac{\alpha}{4} \lVert w \rVert_2^2$.
Softmax regression with $\alpha$ therefore equals logistic regression with
$\alpha / 2$, which the tests confirm.

## Numerical stability

A score of 1000 would overflow $e^z$. The code subtracts the largest score in each row
first, so every exponent is zero or negative. The loss uses the logarithm of softmax
directly and never takes the logarithm of a probability that has rounded to zero.

## Results

`scripts/demo_softmax_regression.py` trains on 1,257 Digits images and tests on 540 others:

| Model | Accuracy |
|---|---|
| Most common class | 10.2% |
| This implementation | 96.7% |
| scikit-learn | 96.5% |

The difference from scikit-learn is one image. The digit 8 is the hardest, with 88.5%
recognised. The average confidence is 89.9% for right answers and 52.3% for wrong ones.

## Code and tests

The implementation is in `src/mlscratch/classification/softmax_regression.py`. The tests
check that:

- the gradient matches finite differences
- the weights match scikit-learn within $10^{-5}$ for two values of $\alpha$
- the two-class case matches our logistic regression
- accuracy on held-out digits is within 1% of scikit-learn
- extreme scores do not overflow
- the objective never increases

## Limitations

- The boundaries between classes are straight lines or flat planes.
- For images, each pixel has a fixed weight, so moving or rotating a digit can change the
  prediction.
