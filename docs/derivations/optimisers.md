# Optimisers

All methods here use only the gradient $g_t = \nabla J(w_t)$. They differ in how they
turn it into a step.

## Gradient descent and SGD

$$
w_{t+1} = w_t - \eta g_t
$$

Near $w_t$, the loss changes by about $g_t^T (w_{t+1} - w_t)$. For a step of fixed
length, this is most negative in the direction $-g_t$.

**Stochastic** gradient descent uses the average gradient of a small random batch $B$:

$$
\hat g_t = \frac{1}{|B|} \sum_{i \in B} \nabla J_i(w_t), \qquad
\mathbb{E}[\hat g_t] = g_t
$$

The estimate is correct on average and much cheaper than the full gradient. It is also
noisy, so with a constant learning rate SGD ends up moving around near the minimum
instead of settling on it.

## Why narrow valleys are slow

For $J(w) = \frac{1}{2} w^T H w$, the error along an eigenvector of $H$ with eigenvalue
$\lambda$ is multiplied by $1 - \eta\lambda$ at each step. The steepest direction
requires $\eta \lt 2 / \lambda_{\max}$, which makes progress slow along the flattest one.
With the best constant $\eta$, the error shrinks per step by

$$
\frac{\kappa - 1}{\kappa + 1}, \qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}
$$

For $\kappa = 100$ this is 0.980.

## Momentum

$$
v_t = \beta v_{t-1} + g_t, \qquad w_{t+1} = w_t - \eta v_t
$$

The velocity is a weighted sum of earlier gradients. Components that keep changing sign
cancel out, while components that agree add up. If the gradient is constant, the velocity
approaches $g / (1 - \beta)$, which is 10 times the gradient for $\beta = 0.9$.

On a quadratic with the best $\eta$ and $\beta$, the error shrinks in the long run by
$(\sqrt\kappa - 1) / (\sqrt\kappa + 1)$ per step (Polyak, 1964). For
$\kappa = 100$ this is 0.818 instead of 0.980.

## RMSProp

$$
s_t = \beta s_{t-1} + (1 - \beta) g_t^2, \qquad
w_{t+1} = w_t - \eta \frac{g_t}{\sqrt{s_t} + \varepsilon}
$$

All operations are per weight. Dividing by the recent size of the gradient gives every
weight steps of a similar size, however steep its direction is. The step does not shrink
as the gradient shrinks, so RMSProp needs a decreasing learning rate to settle.

## Adam

Adam keeps a running average of the gradient and of its square:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad
s_t = \beta_2 s_{t-1} + (1 - \beta_2) g_t^2
$$

**Bias correction.** Both start at zero, so early values are too small. Unrolling the
first one gives $m_t = (1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i} g_i$. If the gradients
have a constant mean $\mathbb{E}[g]$, then

$$
\mathbb{E}[m_t] = \mathbb{E}[g] (1 - \beta_1) \sum_{i=1}^t \beta_1^{t-i}
= \mathbb{E}[g] (1 - \beta_1^t)
$$

Dividing by $1 - \beta_1^t$ removes the bias, and the same holds for $s_t$:

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad
\hat s_t = \frac{s_t}{1 - \beta_2^t}, \qquad
w_{t+1} = w_t - \eta \frac{\hat m_t}{\sqrt{\hat s_t} + \varepsilon}
$$

At the first step, $\hat m_1 = g_1$ and $\hat s_1 = g_1^2$, so every weight moves by
almost exactly $\eta$, whatever the size of its gradient.

## Learning-rate schedules

A large learning rate makes fast early progress, and a small one reduces the noise at the
end. The code has two schedules:

- step decay: $\eta_t = \eta_0 \gamma^{\lfloor t / k \rfloor}$
- cosine decay: $\eta_t = \frac{\eta_0}{2} \left( 1 + \cos \frac{\pi t}{T} \right)$

## Results

From `notebooks/02_optimisers.ipynb`, where every optimiser gets the same grid of learning
rates. The first two columns show the distance to the minimum. The last two show the gap to
the lowest training objective on Digits, as the average of five seeds:

| Optimiser | Narrow valley, 200 steps | Rosenbrock, 5,000 steps | Digits, constant rate | Digits, cosine schedule |
|---|---|---|---|---|
| SGD | 0.11 | 0.027 | 0.00065 | 0.00005 |
| Momentum | 0.000024 | below 0.000001 | 0.00044 | 0.00004 |
| RMSProp | 0.016 | 0.0091 | 0.00181 | 0.00093 |
| Adam | 0.000046 | below 0.000001 | 0.00090 | 0.00005 |

Momentum and Adam are far better on the two difficult shapes. On Digits, tuned SGD is just as
good, and the schedule matters more than the optimiser.

## Code and tests

The implementation is in `src/mlscratch/optimisation/`. The tests check that:

- the first steps match hand calculations
- Adam and momentum follow the same path as the scikit-learn versions for 100 steps
- all four optimisers reach the minimum of a quadratic, and Adam that of a non-convex
  function
- mini-batches use every row once, and their gradients average to the full gradient

The comparison is in `notebooks/02_optimisers.ipynb`.

## Limitations

- Only the learning rate was tuned. RMSProp and Adam might improve with other settings.
- These problems have few weights, so the ranking can differ for deep networks.

## References

- B. T. Polyak (1964), "Some methods of speeding up the convergence of iteration methods"
- T. Tieleman and G. Hinton (2012), "Lecture 6.5: RMSProp", COURSERA: Neural Networks for
  Machine Learning
- D. P. Kingma and J. Ba (2015), "Adam: A Method for Stochastic Optimization", ICLR
