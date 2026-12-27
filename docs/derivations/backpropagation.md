# Neural network and backpropagation

## Intuition

[Softmax regression](softmax-regression.md) can only separate classes with straight lines.
A neural network first transforms the features with one or more **hidden layers**, and then
applies softmax regression to the result. The network learns the transformation and the
classifier together.

Training needs the gradient of the loss for every weight. **Backpropagation** computes all
of them in one backward pass. It starts from the error at the output and passes it back,
layer by layer, with the chain rule.

## Forward pass

Let \(A_0 = X\) be the features, with one row per sample. Layer \(l\) has weights \(W_l\)
and biases \(b_l\):

\[
Z_l = A_{l-1} W_l + b_l
\qquad
A_l = \phi(Z_l) \quad \text{for } l < L
\]

The last scores \(Z_L\) go through softmax, \(P = \text{softmax}(Z_L)\), and the loss is
the mean cross-entropy with one-hot targets \(T\):

\[
J = -\frac{1}{n} \sum_{i,c} T_{ic} \log P_{ic}
\]

The activation \(\phi\) must not be linear. Otherwise the layers would combine into one
matrix, and the network would be softmax regression again.

| Activation | \(\phi(z)\) | \(\phi'(z)\), written with the output \(a = \phi(z)\) |
|---|---|---|
| ReLU | \(\max(0, z)\) | 1 if \(a > 0\), otherwise 0 |
| Sigmoid | \(1 / (1 + e^{-z})\) | \(a (1 - a)\) |

ReLU has no derivative at exactly zero. The code uses 0 there.

## Backward pass

Define \(\Delta_l = \partial J / \partial Z_l\), the effect of each score on the loss.

**Output layer.** The softmax page shows that

\[
\Delta_L = \frac{1}{n} (P - T)
\]

**Weights and biases.** One entry of the scores is
\(Z_{l,ic} = \sum_m A_{l-1,im} W_{l,mc} + b_{l,c}\), so the chain rule gives

\[
\frac{\partial J}{\partial W_{l,mc}} = \sum_i A_{l-1,im} \, \Delta_{l,ic}
\quad\Longrightarrow\quad
\frac{\partial J}{\partial W_l} = A_{l-1}^T \Delta_l
\qquad
\frac{\partial J}{\partial b_l} = \sum_i \Delta_{l,i}
\]

**Previous layer.** \(Z_{l-1}\) affects the loss only through
\(Z_l = \phi(Z_{l-1}) W_l + b_l\):

\[
\Delta_{l-1} = \left( \Delta_l W_l^T \right) \odot \phi'(Z_{l-1})
\]

where \(\odot\) multiplies entry by entry. Repeating this from the last layer to the first
gives every gradient.

## Why backward and not forward

The backward pass costs about as much as a forward pass, no matter how many weights there
are. Changing one weight at a time would need at least one forward pass per weight. For
100,000 weights, that is about 100,000 times more work.

## Gradient checking

To check the code, compare its gradient \(g\) with central differences \(\hat{g}\), which
use only the loss:

\[
\hat{g}_k = \frac{J(\theta + h e_k) - J(\theta - h e_k)}{2h}
\qquad
\text{relative error} = \frac{\lVert g - \hat{g} \rVert}{\lVert g \rVert + \lVert \hat{g} \rVert}
\]

Two errors work against each other. The Taylor expansion leaves an error proportional to
\(h^2\), so \(h\) should be small. But the two losses are then almost equal, and
subtracting them loses digits, with an error proportional to \(1/h\). The demo shows both:

| Step size \(h\) | Relative error, ReLU | Relative error, sigmoid |
|---|---|---|
| \(10^{-2}\) | 4.3e-03 | 4.3e-06 |
| \(10^{-3}\) | 1.1e-07 | 4.3e-08 |
| \(10^{-5}\) | 4.9e-11 | 1.4e-10 |
| \(10^{-8}\) | 5.0e-08 | 1.2e-07 |
| \(10^{-12}\) | 5.0e-04 | 1.2e-03 |

A step of \(10^{-5}\) works best here. ReLU is much worse at \(10^{-2}\), because large
steps push some units across the corner at zero.

## Vanishing gradients

Each step back multiplies \(\Delta\) by \(\phi'\). For sigmoid, \(a(1-a)\) is at most
\(0.25\), so the gradient shrinks in every layer. For ReLU, the slope is exactly 1 for
active units. The demo measures the length of the weight gradients in a network with eight
hidden layers, before training:

| Layer | ReLU | Sigmoid |
|---|---|---|
| 1 (first) | 0.85 | 0.0000031 |
| 5 | 3.9 | 0.0070 |
| 9 (last) | 6.3 | 1.1 |

With sigmoid, the first layer gets a gradient about 350,000 times smaller than the last
one, so it hardly learns.

## Starting weights

If all weights start equal, all units in a layer get the same gradient and stay equal
forever. Random weights break this symmetry. Their size matters too: if it is wrong, the
signals grow or shrink in every layer. The code uses variance

- \(2 / n_{\text{in}}\) for ReLU (He initialisation). The factor 2 makes up for the half of
  the units that ReLU sets to zero.
- \(2 / (n_{\text{in}} + n_{\text{out}})\) for sigmoid (Glorot initialisation).

## Result on a non-linear problem

In the XOR problem, opposite corners of a square share a class, so no straight line
separates them. Accuracy on 400 noisy test points, from
`scripts/demo_backpropagation.py`:

| Model | Accuracy |
|---|---|
| Most common class | 51.5% |
| Softmax regression | 47.8% |
| Network with 16 hidden units, ReLU | 100.0% |
| Network with 16 hidden units, sigmoid | 99.0% |

## Result on MNIST

`scripts/train_mnist.py` follows rules that were fixed in `configs/mnist.toml` before the
first run. Each combination was trained for 15 epochs with Adam, batches of 128 images and
a cosine learning-rate schedule. Accuracy on 10,000 held-out training images:

| Hidden units | Learning rate 0.0003 | 0.001 | 0.003 |
|---|---|---|---|
| none (softmax regression) | 90.79% | 91.84% | 92.06% |
| 128 | 95.84% | 97.30% | 97.90% |
| 256 | 96.66% | 97.64% | 97.99% |

The best network and the best softmax regression were trained again on all 60,000 images
with three new seeds, and only then measured on the 10,000 test images. The network reaches
**98.37%** on average (98.31% to 98.50%), and softmax regression 92.80%.

- The best learning rate is the largest one in the grid, so a larger one might be better.
  The grid was not extended, because the rules were fixed before the experiment.
- The final training loss is about 0.001, so the network fits the training images almost
  perfectly. More data or regularisation would probably help more than more training.

The error analysis is in `notebooks/03_neural_network_mnist.ipynb`, and the
[model card](../model_card.md) lists the limitations.

## Code and tests

The code is in `src/mlscratch/neural_networks/`: the network in `mlp.py`, gradient checking
in `gradient_check.py` and mini-batch training in `training.py`. The tests check that:

- the relative gradient error is below \(10^{-6}\) for networks with zero, one and two
  hidden layers, and for each layer separately
- probabilities and gradients match scikit-learn for the same weights
- without hidden layers, the result equals softmax regression
- the network learns XOR

## Limitations

- The loss is not convex, so training can stop at different solutions for different starts.
- ReLU units that are zero for every sample get no gradient and stop learning.

## References

- K. He, X. Zhang, S. Ren and J. Sun, "Delving Deep into Rectifiers", *ICCV* (2015)
- X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward
  neural networks", *AISTATS* (2010)
