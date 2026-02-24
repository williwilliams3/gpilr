from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt


def plot_calibration_from_calibration_test(
    *,
    conf: np.ndarray,
    accu: np.ndarray,
    bin_sizes: np.ndarray,
    ece: float,
    outpath: str,
    dpi: int = 200,
) -> None:
    conf = np.asarray(conf, dtype=np.float64)
    accu = np.asarray(accu, dtype=np.float64)
    bin_sizes = np.asarray(bin_sizes)

    mask = (bin_sizes > 0) & np.isfinite(accu)

    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle=":", color="black", linewidth=2.0)
    ax.plot(conf[mask], accu[mask], marker="o", linestyle="-", color="tab:blue")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Confidence (bin center)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Calibration curve (ECE={ece:.3f})")
    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


def plot_confidence_frequency_from_calibration_test(
    *,
    conf: np.ndarray,
    bin_sizes: np.ndarray,
    outpath: str,
    dpi: int = 200,
) -> None:
    conf = np.asarray(conf, dtype=np.float64)
    bin_sizes = np.asarray(bin_sizes, dtype=np.int64)
    total = int(np.sum(bin_sizes))
    freq = bin_sizes / float(total) if total > 0 else np.zeros_like(conf)

    # Assume uniform bins.
    nbins = conf.shape[0]
    width = 1.0 / float(nbins)

    fig, ax = plt.subplots()
    ax.bar(conf, freq, width=width, align="center", edgecolor="black", alpha=0.9)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, max(0.05, float(np.max(freq)) * 1.1) if total > 0 else 1.0)
    ax.set_xlabel("Confidence (bin center)")
    ax.set_ylabel("Frequency")
    ax.set_title("Confidence histogram (top-1)")
    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


def plot_elbo(
    *,
    histories: list[list[float]] | list[np.ndarray],
    outpath: str,
    title: str = "VI objective trace",
    ylabel: str = "Objective (=-ELBO)",
    dpi: int = 200,
    show_mean: bool = True,
) -> None:
    """Plot one or more VI objective/ELBO histories.

    In this codebase, sparse VI uses `objective = -collapsed_elbo`, so the
    returned training history is typically the *objective* (lower is better).
    """
    if histories is None or len(histories) == 0:
        raise ValueError("histories must be a non-empty list")

    histories = np.array(histories)
    max_len = len(histories)

    fig, ax = plt.subplots()
    ax.plot(
        np.asarray(np.arange(max_len)),
        np.asarray(histories),
        color="black",
        linewidth=2.5,
        alpha=0.9,
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    # ax.grid(False, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


def plot_decision_boundary_2d_classification(
    *,
    x: jnp.ndarray,
    c: jnp.ndarray,
    preds: jnp.ndarray,
    outpath: str,
    dpi: int = 200,
) -> None:
    """Plot 2D test data colored by predicted class to visualize decision boundary.

    Args:
        x: Test data with shape (n_test, 2)
        c: True class labels with shape (n_test,)
        preds: Predicted class labels with shape (n_test,)
        outpath: Path to save the figure
        dpi: Resolution for saving
    """
    x = jnp.asarray(x)
    c = jnp.asarray(c)
    preds = jnp.asarray(preds)

    if x.shape[1] != 2:
        raise ValueError(f"Expected 2D data, got shape {x.shape}")
    if x.shape[0] != c.shape[0] or x.shape[0] != preds.shape[0]:
        raise ValueError("Mismatched shapes for x, c, and preds")

    # Get unique classes for coloring
    unique_classes = np.unique(np.asarray(preds))
    n_classes = len(unique_classes)

    # Create colormap
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_classes, 3)))

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot points colored by predicted class
    for class_idx, class_label in enumerate(unique_classes):
        mask = preds == class_label
        ax.scatter(
            x[mask, 0],
            x[mask, 1],
            c=[colors[class_idx]],
            label=f"Class {int(class_label)}",
            s=30,
            alpha=0.9,
            edgecolors="black",
            linewidth=0.5,
        )

    ax.set_xlabel("x₀")
    ax.set_ylabel("x₁")
    ax.set_title("Decision Boundary ")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
