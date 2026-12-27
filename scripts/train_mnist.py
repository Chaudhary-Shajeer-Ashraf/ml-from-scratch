"""Train the neural network on MNIST. The rules are in ``configs/mnist.toml``."""

import hashlib
import json
import multiprocessing
import platform
import time
import tomllib
from multiprocessing.pool import Pool
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import fetch_openml

from mlscratch.neural_networks import MLP, train
from mlscratch.optimisation import Adam, cosine_decay

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / "configs" / "mnist.toml").read_text())
DATA_FILE = ROOT / "data" / "mnist.npz"
NETWORK_FILE = ROOT / "data" / "mnist_network.npz"
RESULTS_FILE = ROOT / "results" / "mnist.json"
WORKERS = 4


def load_mnist() -> tuple[np.ndarray, np.ndarray]:
    """Return the images as values from 0 to 1, and the labels.

    The first call downloads about 15 MB. The checksum makes sure that every run uses
    exactly the same data.
    """
    if not DATA_FILE.exists():
        raw = fetch_openml(
            "mnist_784",
            version=1,
            data_home=ROOT / "data",
            as_frame=False,
            parser="liac-arff",
        )
        np.savez_compressed(
            DATA_FILE, x=raw.data.astype(np.uint8), y=raw.target.astype(np.uint8)
        )
    with np.load(DATA_FILE) as data:
        x, y = data["x"], data["y"]
    if (
        hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
        != CONFIG["data"]["sha256"]
    ):
        raise ValueError(f"{DATA_FILE} does not have the expected content")
    return x / 255.0, y.astype(np.int64)


def run(job: dict[str, Any]) -> dict[str, Any]:
    """Train one network and measure its accuracy on held-out images."""
    train_rows, held_out_rows = SPLITS[job["split"]]
    x, y, x_held_out, y_held_out = (
        X[train_rows],
        Y[train_rows],
        X[held_out_rows],
        Y[held_out_rows],
    )
    epochs, batch_size = CONFIG["training"]["epochs"], CONFIG["training"]["batch_size"]
    steps = epochs * int(np.ceil(len(x) / batch_size))
    network = MLP([x.shape[1], *job["hidden"], 10], seed=job["seed"])
    accuracy: list[float] = []

    def measure() -> None:
        accuracy.append(float(np.mean(network.predict(x_held_out) == y_held_out)))

    start = time.perf_counter()
    loss = train(
        network,
        x,
        np.eye(10)[y],
        Adam(cosine_decay(job["learning_rate"], steps)),
        epochs,
        batch_size,
        np.random.default_rng(job["seed"]),
        # The test images are measured once, after training.
        after_epoch=measure if job["split"] == "validation" else None,
    )
    seconds = time.perf_counter() - start
    if job["split"] == "test":
        measure()
    return {
        **job,
        "training_loss": loss,
        "accuracy": accuracy,
        "seconds": round(seconds, 1),
        "parameters": network.parameters,
    }


def search_settings(pool: Pool) -> list[dict[str, Any]]:
    """Train every combination and print its validation accuracy."""
    search = CONFIG["search"]
    jobs = [
        {
            "split": "validation",
            "hidden": hidden,
            "learning_rate": rate,
            "seed": search["seed"],
        }
        for hidden in search["hidden_layers"]
        for rate in search["learning_rates"]
    ]
    print(f"{'Hidden layers':15}{'Learning rate':>14}{'Validation accuracy':>21}")
    results = []
    for result in pool.imap(run, jobs):
        results.append(result)
        print(f"{result['hidden']!s:15}{result['learning_rate']:14}", end="")
        print(f"{result['accuracy'][-1]:21.2%}", flush=True)
    return results


def train_final(pool: Pool, chosen: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """Train the chosen settings on all training images and print the test accuracy."""
    jobs = [
        {
            "split": "test",
            "hidden": chosen["hidden"],
            "learning_rate": chosen["learning_rate"],
            "seed": seed,
        }
        for seed in CONFIG["final"]["seeds"]
    ]
    results = pool.map(run, jobs)
    scores = [result["accuracy"][-1] for result in results]
    print(f"  {name:20}{np.mean(scores):.2%} on average", end="")
    print(
        f" ({min(scores):.2%} to {max(scores):.2%}), hidden {chosen['hidden']}", end=""
    )
    print(f", learning rate {chosen['learning_rate']}", flush=True)
    return results


def main() -> None:
    """Choose settings on validation images, then measure the test accuracy."""
    start = time.perf_counter()
    # Forked workers share the images instead of copying them.
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        search = search_settings(pool)
        softmax, network = (
            max(
                (result for result in search if bool(result["hidden"]) is has_hidden),
                key=lambda result: result["accuracy"][-1],
            )
            for has_hidden in (False, True)
        )
        test_labels = Y[CONFIG["data"]["training_images"] :]
        training_labels = Y[: CONFIG["data"]["training_images"]]
        most_common = np.bincount(training_labels).argmax()
        baseline = float(np.mean(test_labels == most_common))
        print(f"\nTest accuracy on {len(test_labels)} images")
        print(f"  {'Always ' + str(most_common):20}{baseline:.2%}")
        final_softmax = train_final(pool, softmax, "Softmax regression")
        final_network = train_final(pool, network, "Neural network")

    np.savez_compressed(
        NETWORK_FILE,
        parameters=final_network[0]["parameters"],
        layer_sizes=[X.shape[1], *network["hidden"], 10],
    )
    for result in [*search, *final_softmax, *final_network]:
        del result["parameters"]
    results = {
        "baseline_accuracy": baseline,
        "search": search,
        "softmax_regression": final_softmax,
        "neural_network": final_network,
        "wall_seconds": round(time.perf_counter() - start, 1),
        "workers": WORKERS,
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nFinished in {results['wall_seconds']:.0f} seconds")
    print(f"Results saved to {RESULTS_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    X, Y = load_mnist()
    training_images = CONFIG["data"]["training_images"]
    order = np.random.default_rng(CONFIG["data"]["split_seed"]).permutation(
        training_images
    )
    held_out = CONFIG["data"]["validation_images"]
    SPLITS = {
        "validation": (order[held_out:], order[:held_out]),
        "test": (
            np.arange(training_images),
            np.arange(training_images, len(X)),
        ),
    }
    main()
