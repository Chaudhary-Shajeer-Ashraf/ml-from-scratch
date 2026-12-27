"""Draw an animation of three algorithms while they learn, for the README."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.patches import Ellipse

from mlscratch.clustering import gaussian_log_density, m_step
from mlscratch.neural_networks import MLP
from mlscratch.optimisation import SGD, Adam, Momentum, optimise

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "demo.gif"
FRAMES = 45
COLOURS = ("#0072B2", "#D55E00", "#007A5A")
MARKERS = ("o", "s", "^")


def descend() -> dict[str, np.ndarray]:
    """Return the path of three optimisers in a narrow valley."""

    def gradient(w: np.ndarray) -> np.ndarray:
        return np.array([1.0, 25.0]) * w

    start = np.array([-4.0, 1.4])
    return {
        "SGD": optimise(gradient, start, SGD(0.03), FRAMES),
        "Momentum": optimise(gradient, start, Momentum(0.01), FRAMES),
        "Adam": optimise(gradient, start, Adam(0.3), FRAMES),
    }


def run_em() -> tuple[np.ndarray, list[tuple[np.ndarray, ...]]]:
    """Return points from three groups, and the mixture after each EM step."""
    rng = np.random.default_rng(3)
    shapes = np.array([[[1.0, 0.8], [0.0, 0.4]], [[0.4, 0.0], [0.0, 1.1]], np.eye(2)])
    centres = np.array([[-3.0, 0.0], [1.0, 2.5], [3.0, -2.0]])
    group = np.repeat(np.arange(3), 100)
    x = centres[group] + np.einsum(
        "ni,nij->nj", rng.normal(size=(300, 2)), shapes[group]
    )
    # A poor start, with all groups close together, makes the progress visible.
    weights = np.full(3, 1 / 3)
    means = np.array([[-0.5, 0.0], [0.0, 0.5], [0.5, 0.0]])
    covariances = np.array([np.eye(2)] * 3)
    steps = [(weights, means, covariances)]
    for _ in range(FRAMES):
        log_joint = np.log(weights) + gaussian_log_density(x, means, covariances)
        joint = np.exp(log_joint - log_joint.max(axis=1, keepdims=True))
        weights, means, covariances = m_step(
            x, joint / joint.sum(axis=1, keepdims=True), 1e-6
        )
        steps.append((weights, means, covariances))
    return x, steps


def train_network() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Return two spirals, their labels, a grid axis and the class 1 surfaces."""
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 120)
    radius = np.tile(np.linspace(0.3, 3.0, 120), 2)
    angle = 1.6 * radius + np.pi * labels
    x = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    x += rng.normal(scale=0.12, size=x.shape)

    axis = np.linspace(-3.6, 3.6, 70)
    grid = np.column_stack([values.ravel() for values in np.meshgrid(axis, axis)])
    network, optimiser = MLP([2, 32, 32, 2]), Adam(0.01)
    surfaces = [network.predict_proba(grid)[:, 1].reshape(70, 70)]
    for _ in range(FRAMES):
        for _ in range(8):
            gradient = network.loss_and_gradient(x, np.eye(2)[labels])[1]
            network.parameters = optimiser.step(network.parameters, gradient)
        surfaces.append(network.predict_proba(grid)[:, 1].reshape(70, 70))
    return x, labels, axis, surfaces


def draw_mixture(ax: Axes, mixture: tuple[np.ndarray, ...]) -> None:
    """Draw each Gaussian as an ellipse at two standard deviations."""
    for mean, covariance, colour in zip(*mixture[1:], COLOURS, strict=True):
        variances, directions = np.linalg.eigh(covariance)
        angle = np.degrees(np.arctan2(directions[1, 1], directions[0, 1]))
        height, width = 4 * np.sqrt(variances)
        style = {"angle": angle, "fill": False, "edgecolor": colour, "linewidth": 2.5}
        ax.add_patch(Ellipse(mean, width, height, **style))


def main() -> None:
    """Compute every step first, then draw the frames."""
    paths = descend()
    points, mixtures = run_em()
    spirals, labels, axis, surfaces = train_network()
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), dpi=80, layout="constrained")
    a, b = np.meshgrid(np.linspace(-4.5, 2.0, 100), np.linspace(-2.0, 2.0, 100))

    def draw(frame: int) -> None:
        for ax in axes:
            ax.clear()
            ax.set(xticks=[], yticks=[])
        axes[0].set_title(f"Optimisers: step {frame}")
        axes[0].contour(a, b, a**2 + 25 * b**2, levels=9, colors="0.8", linewidths=1)
        for (name, path), colour, marker in zip(
            paths.items(), COLOURS, MARKERS, strict=True
        ):
            axes[0].plot(*path[: frame + 1].T, color=colour, linewidth=1.5)
            axes[0].plot(*path[frame], marker, color=colour, markersize=8, label=name)
        axes[0].plot(0, 0, "k*", markersize=10)
        axes[0].legend(loc="lower right", fontsize=9)
        axes[0].set(xlim=(-4.5, 2.0), ylim=(-2.0, 2.0))

        axes[1].set_title(f"Gaussian mixture: EM step {frame}")
        axes[1].plot(*points.T, "o", color="0.65", markersize=3)
        draw_mixture(axes[1], mixtures[frame])
        axes[1].set(xlim=(-6.5, 6.5), ylim=(-5.5, 6.0))

        axes[2].set_title(f"Neural network: step {8 * frame}")
        axes[2].contourf(
            axis,
            axis,
            surfaces[frame],
            levels=np.linspace(0, 1, 7),
            cmap="PuOr",
            alpha=0.6,
        )
        for label in (0, 1):
            chosen = spirals[labels == label]
            colour, marker = ("#7F3B08", "#2D004B")[label], MARKERS[label]
            axes[2].plot(*chosen.T, marker, color=colour, markersize=3)

    # The last frame is repeated, so the result stays visible before the loop restarts.
    frames = [*range(FRAMES + 1), *[FRAMES] * 12]
    FuncAnimation(figure, draw, frames=frames).save(OUTPUT, PillowWriter(fps=8))
    print(f"Saved {OUTPUT.name}: {OUTPUT.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
