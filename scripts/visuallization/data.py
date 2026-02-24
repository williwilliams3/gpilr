import os
import sys
import argparse

import numpy as np
import matplotlib.pyplot as plt
import torch
import mpltern  # noqa: F401

from matplotlib import rc
from matplotlib.patches import Patch

rc("text", usetex=True)
rc(
    "text.latex",
    preamble=r"\usepackage{amsmath}\usepackage{amsfonts}\usepackage{amssymb}",
)
rc("font", family="serif")
rc("mathtext", fontset="cm")


GREEN = "green"
BLUE = "blue"
RED = "red"
colors = [BLUE, GREEN, RED]


def pi_piecewise(x: torch.Tensor) -> torch.Tensor:
    """Piecewise class probabilities over x in [-1, 1].

    Returns:
        pi: (N, 3) probabilities.
    """
    x = x.reshape(-1)
    n = int(x.numel())
    pi = torch.zeros((n, 3), dtype=x.dtype, device=x.device)
    first = x < -2 / 3
    second = (x >= -2 / 3) & (x < -1 / 3)
    third = (x >= -1 / 3) & (x < 1 / 3)
    fourth = (x >= 1 / 3) & (x < 2 / 3)
    fifth = x >= 2 / 3
    pi[first, :] = torch.tensor([1.0, 0.0, 0.0], dtype=x.dtype, device=x.device)
    pi[second, :] = torch.tensor([0.5, 0.5, 0.0], dtype=x.dtype, device=x.device)
    pi[third, :] = torch.tensor(
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=x.dtype, device=x.device
    )
    pi[fourth, :] = torch.tensor([0.0, 0.5, 0.5], dtype=x.dtype, device=x.device)
    pi[fifth, :] = torch.tensor([0.0, 0.0, 1.0], dtype=x.dtype, device=x.device)
    return pi


def plot_data_panel(
    out_dir: str,
    filename: str = "data.png",
    x_points: tuple[float, float, float] = (-5 / 6, 0.0, 1 / 2),
    n_grid: int = 2001,
    dpi: int = 200,
) -> str:
    os.makedirs(out_dir, exist_ok=True)

    x_grid = torch.linspace(-1.0, 1.0, int(n_grid), dtype=torch.float64)
    with torch.no_grad():
        pi = pi_piecewise(x_grid).cpu().numpy()  # (N, 3)
    x = x_grid.cpu().numpy()

    labels = [r"$\pi_1(x)$", r"$\pi_2(x)$", r"$\pi_3(x)$"]

    fig, ax = plt.subplots(figsize=(6.5, 1.5), constrained_layout=True)

    ax.stackplot(
        x,
        pi[:, 0],
        pi[:, 1],
        pi[:, 2],
        colors=colors,
        alpha=0.6,
        linewidth=0.0,
    )

    # Reference lines at y = 1/3 and y = 2/3.
    for y_ref in (1.0 / 3.0, 2.0 / 3.0):
        ax.axhline(
            y=y_ref,
            color="gray",
            linestyle="--",
            linewidth=1.0,
            zorder=3,
            alpha=0.7,
        )

    # Legend (color mapping for pi_1, pi_2, pi_3).
    handles = [
        Patch(facecolor=colors[0], edgecolor="none", alpha=0.7, label=labels[0]),
        Patch(facecolor=colors[1], edgecolor="none", alpha=0.7, label=labels[1]),
        Patch(facecolor=colors[2], edgecolor="none", alpha=0.7, label=labels[2]),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.6),
        ncol=3,
        frameon=False,
        # handlelength=1.2,
        # columnspacing=1.2,
        fontsize=20,
    )

    # Mark x_1, x_2, x_3 on the x-axis.
    xs = np.asarray(x_points, dtype=float)
    x_text = [r"$x_{*}^{(1)}$", r"$x_{*}^{(2)}$", r"$x_{*}^{(3)}$"]
    for k, xk in enumerate(xs):
        ax.scatter(
            [xk],
            [0.0],
            s=140,
            color="black",
            zorder=5,
            marker="*",
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
        ax.text(
            xk + 0.04,
            -0.05,
            x_text[k],
            ha="center",
            va="top",
            fontsize=20,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    # ax.set_xlabel(r"$x$")
    # ax.set_ylabel(r"$\pi_c(x)$")

    ax.set_xticks([-1.0, -2 / 3, -1 / 3, 1 / 3, 2 / 3, 1.0])
    ax.set_xticklabels(
        [
            r"$-1$",
            r"$-\tfrac{2}{3}$",
            r"$-\tfrac{1}{3}$",
            # r"$0$",
            r"$\tfrac{1}{3}$",
            r"$\tfrac{2}{3}$",
            r"$1$",
        ]
    )
    ax.set_yticks([0.0, 1 / 3, 2 / 3, 1.0])
    ax.set_yticklabels([r"$0$", r"$\tfrac{1}{3}$", r"$\tfrac{2}{3}$", r"$1$"])

    out_path = os.path.join(out_dir, filename)
    fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_path


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Create 1D data-panel plot for the visual abstract.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="figs/visual_abstract",
        help="Output directory.",
    )
    p.add_argument(
        "--filename",
        type=str,
        default="data.png",
        help="Output filename.",
    )
    p.add_argument("--dpi", type=int, default=200)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    out_path = plot_data_panel(
        out_dir=args.out_dir, filename=args.filename, dpi=args.dpi
    )
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
