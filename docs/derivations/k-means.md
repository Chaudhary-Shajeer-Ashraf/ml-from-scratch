# K-means clustering

## Intuition

K-means splits points into \(k\) groups without using any labels. It repeats two steps:
give each point to its nearest centre, then move each centre to the middle of its points.
When no point changes group, it stops.

## Objective

For points \(x_1, \dots, x_n\), centres \(\mu_1, \dots, \mu_k\) and a cluster \(c_i\) for
each point, k-means minimises the **inertia**:

\[
J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c_i} \rVert_2^2
\]

Finding the best solution is NP-hard in general, so we use a method that improves \(J\)
step by step.

## Lloyd's algorithm

**Assignment.** With the centres fixed, each point contributes its own term, so the best
choice is the nearest centre:

\[
c_i = \arg\min_j \lVert x_i - \mu_j \rVert_2^2
\]

**Update.** With the clusters fixed, set the gradient for each centre to zero. Let \(C_j\)
be the points of cluster \(j\):

\[
\frac{\partial J}{\partial \mu_j} = -2 \sum_{i \in C_j} (x_i - \mu_j) = 0
\quad\Longrightarrow\quad
\mu_j = \frac{1}{|C_j|} \sum_{i \in C_j} x_i
\]

So the best centre is the mean, which gives the method its name.

## Why it always stops

Neither step can increase \(J\). There are finitely many ways to split \(n\) points into
\(k\) groups, and the algorithm only moves on when \(J\) falls or stays the same, so with
consistent handling of ties it ends. The result is a **local** minimum. Another start may
give a better one, so the code runs several times and keeps the lowest inertia.

## Empty clusters

A centre can end up with no points, and then it has no mean. The code moves it to the point
that is farthest from its own centre. The empty centre added nothing to \(J\), so moving it
cannot increase \(J\).

## K-means++ starting centres

If two starting centres fall in the same group, another group is left without one, and
Lloyd's algorithm often cannot repair this. K-means++ spreads the centres out:

1. Pick the first centre at random from the points.
2. Let \(D(x)\) be the distance from \(x\) to the nearest centre chosen so far. Pick the
   next centre from the points with probability \(D(x)^2 / \sum_{x'} D(x')^2\).
3. Repeat step 2 until there are \(k\) centres.

Always taking the farthest point would pick outliers. Random choice weighted by distance
usually avoids them. Arthur and Vassilvitskii proved that the expected inertia is at most
\(8(\ln k + 2)\) times the best possible value.

## Results

From `scripts/demo_k_means.py`. Each start was run with 50 seeds, without restarts.

| Data | Start | Best inertia | Average | Worst |
|---|---|---|---|---|
| 25 separate groups (synthetic) | random | 1,869.7 | 4,286.5 | 6,719.1 |
| 25 separate groups (synthetic) | k-means++ | 915.7 | 2,221.2 | 3,861.6 |
| Iris, 3 clusters | random | 78.9 | 86.6 | 145.5 |
| Iris, 3 clusters | k-means++ | 78.9 | 85.2 | 142.8 |
| Digits, 10 clusters | random | 1,165,160 | 1,188,208 | 1,270,355 |
| Digits, 10 clusters | k-means++ | 1,165,372 | 1,187,874 | 1,267,702 |

K-means++ halves the average inertia when there are many separate groups. On Iris and
Digits it makes almost no difference.

With 10 restarts, the clusters were compared with the true labels, which k-means never saw.
The adjusted Rand index is 1 for perfect agreement and about 0 for random clusters.

| Data | Our inertia | scikit-learn inertia | Our index | scikit-learn index |
|---|---|---|---|---|
| Iris | 78.9 | 78.9 | 0.730 | 0.730 |
| Digits | 1,165,463 | 1,165,189 | 0.663 | 0.666 |

The small difference on Digits comes from different random starts. From the same start,
both give the same clusters.

## Choosing the number of clusters

Inertia usually falls as \(k\) grows, and reaches zero when every point is its own cluster,
so the lowest value is not a useful rule. On Iris it is 681, 152, 79, 57, 46 and 39 for
\(k = 1, \dots, 6\). The gain is large up to 2 or 3 and small after that. This "elbow" is a
hint, not a proof.

## Code and tests

The implementation is in `src/mlscratch/clustering/k_means.py`. The tests check that:

- from the same start, centres and clusters match scikit-learn on Iris and Digits
- the inertia never increases, even when clusters start empty
- each centre is the mean of its points, and each point belongs to its nearest centre
- k-means++ picks points with the correct probabilities

## Limitations

- The number of clusters must be chosen in advance.
- It works best for round groups of similar size, because it uses plain distance to a
  centre.
- Every point belongs fully to one cluster, even halfway between two. Gaussian mixture
  models remove this limit.
- Squared distances make it sensitive to outliers and to feature scale.

## Reference

D. Arthur and S. Vassilvitskii, "k-means++: The Advantages of Careful Seeding",
*Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms* (2007),
1027–1035.
