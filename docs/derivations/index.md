# Derivations

Pages are added with each milestone.

| Milestone | Topics |
|---|---|
| M2 | [Linear regression](linear-regression.md), [ridge](ridge-regression.md), [lasso](lasso-regression.md) |
| M3 | [Logistic](logistic-regression.md) and [softmax regression](softmax-regression.md), [optimisers](optimisers.md) |
| M4 | [PCA](pca.md), [k-means](k-means.md), [Gaussian mixture models](gaussian-mixture.md) |
| M5 | [Neural network, backpropagation and gradient checking](backpropagation.md) |

Notation: \(X \in \mathbb{R}^{n \times d}\) is the data matrix with \(n\) samples and
\(d\) features, \(y \in \mathbb{R}^n\) is the target and \(w \in \mathbb{R}^d\) holds the
weights. For example, the least-squares objective is

\[
J(w) = \frac{1}{2n} \lVert Xw - y \rVert_2^2 .
\]
