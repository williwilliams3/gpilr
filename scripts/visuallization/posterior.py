import os
import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

import torch
from matplotlib import rc
import gpytorch
import mpltern  # noqa: F401


rc("text", usetex=True)
rc(
    "text.latex",
    preamble=r"\usepackage{amsmath}\usepackage{amsfonts}\usepackage{amssymb}",
)
rc("font", family="serif")
rc("mathtext", fontset="cm")


THIS_DIR = os.path.dirname(__file__)
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src import train as tr


GREEN = "green"
BLUE = "blue"
RED = "red"


TEXT_HALO = [pe.withStroke(linewidth=3.5, foreground="white")]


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


def fit_latent_ilr_gp(
    *,
    x_train_1d: torch.Tensor,
    y_train: torch.Tensor,
    lam: float,
    error_tolerance: float,
    seed: int = 42,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    model, likelihood, _ = tr.fit_ilr_gp(
        x=x_train_1d,
        y=y_train,
        lam=float(lam),
        error_tolerance=float(error_tolerance),
        stochastic_interpolation=False,
        num_iters=300,
        learning_rate=0.01,
        optimizer="adam",
        seed=int(seed),
        log_every=50,
    )
    model.eval()
    likelihood.eval()
    return model, likelihood


def plot_latent_gps(
    *,
    out_dir: str | os.PathLike = "figs/visual_abstract",
    n_grid: int = 400,
    n_train: int = 100,
    lam: float = 0.9,
    error_tolerance: float = 0.4,
    seed: int = 42,
) -> tuple[Path, Path, torch.nn.Module, torch.nn.Module]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(int(seed))
    dtype = torch.get_default_dtype()

    x = torch.linspace(-1.0, 1.0, n_grid, dtype=dtype)
    pi = pi_piecewise(x)
    y = torch.distributions.Categorical(probs=pi).sample()

    perm = torch.randperm(int(x.numel()))
    train_idx = perm[: int(n_train)]
    x_train = x[train_idx].unsqueeze(-1)  # (N, 1)
    y_train = y[train_idx]  # (N,)

    model, likelihood = fit_latent_ilr_gp(
        x_train_1d=x_train,
        y_train=y_train,
        lam=float(lam),
        error_tolerance=float(error_tolerance),
        seed=int(seed),
    )

    # Latent training targets (D, N)
    z_train = likelihood.transformed_targets.detach().cpu().numpy()
    x_train_np = x_train.squeeze(-1).detach().cpu().numpy()
    y_train_np = y_train.detach().cpu().numpy()
    class_colors = np.array([GREEN, BLUE, RED], dtype=object)
    train_colors = class_colors[y_train_np]

    x_plot = torch.linspace(-1.0, 1.0, 600, dtype=dtype).unsqueeze(-1)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = model(x_plot)
        mean = pred.mean.detach().cpu().numpy()  # (D, M)
        std = pred.variance.sqrt().detach().cpu().numpy()  # (D, M)

    x_plot_np = x_plot.squeeze(-1).detach().cpu().numpy()

    paths: list[Path] = []
    for d in range(2):
        # Match the Data panel (visual_abstract_3.py): same width/height.
        fig, ax = plt.subplots(figsize=(6.5, 1.9), dpi=200)
        # Fix the axes box geometry so removing ticks on the first panel doesn't
        # change the visual y-scaling compared to the second panel.
        fig.subplots_adjust(left=0.12, right=0.995, top=0.98, bottom=0.28)
        ax.plot(x_plot_np, mean[d], color="black", lw=1.8)
        ax.fill_between(
            x_plot_np,
            mean[d] - 2.0 * std[d],
            mean[d] + 2.0 * std[d],
            color="#7f7f7f",
            alpha=0.25,
            linewidth=0,
        )
        ax.scatter(
            x_train_np,
            z_train[d],
            s=18,
            c=train_colors,
            alpha=0.8,
            linewidths=0,
            zorder=10,
        )
        ax.set_xlim(-1.0, 1.0)

        # Only show x ticks/labels on the second panel; layout stays consistent
        # because the axes box is fixed via subplots_adjust above.
        if d == 1:
            ax.set_xticks([-1.0, -2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3, 1.0])
            ax.set_xticklabels(
                [
                    r"$-1$",
                    r"$-\tfrac{2}{3}$",
                    r"$-\tfrac{1}{3}$",
                    r"$0$",
                    r"$\tfrac{1}{3}$",
                    r"$\tfrac{2}{3}$",
                    r"$1$",
                ],
                fontsize=16,
            )
            # ax.set_xlabel(r"$x$", fontsize=16)
        else:
            ax.set_xticks([])
            ax.set_xticklabels([])
            ax.set_xlabel("")
        ax.set_ylabel(rf"$f_{{*}}^{{({d+1})}}$", fontsize=26)
        # ax.grid(True, alpha=0.25, linewidth=0.7)

        savepath = out_dir / f"latent_gp_{d + 1}.png"
        fig.savefig(savepath, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        paths.append(savepath)

    return paths[0], paths[1], model, likelihood


def _plot_simplex_scatter(
    *,
    simplex_samples: np.ndarray,
    title: str,
    savepath: Path,
) -> None:
    """Scatter of simplex samples (S, 3) on a ternary plot."""
    fig = plt.figure(figsize=(4.8, 4.2), dpi=220)
    ax = plt.axes((0.08, 0.08, 0.84, 0.84), projection="ternary")

    # Color each sample by argmax component.
    # Mapping: 0 -> BLUE, 1 -> GREEN, 2 -> RED.
    argmax = np.asarray(np.argmax(simplex_samples, axis=1), dtype=int)
    class_colors = np.asarray([BLUE, GREEN, RED], dtype=object)
    point_colors = class_colors[argmax]

    ax.scatter(
        simplex_samples[:, 0],
        simplex_samples[:, 1],
        simplex_samples[:, 2],
        s=35,
        c=point_colors,
        alpha=0.4,
        edgecolors="none",
        zorder=10,
    )

    mu = simplex_samples.mean(axis=0)
    mu_color = class_colors[int(np.argmax(mu))]
    ax.scatter(
        [mu[0]],
        [mu[1]],
        [mu[2]],
        s=150,
        c=mu_color,
        alpha=1.0,
        marker="D",
        edgecolors="white",
        linewidths=1.2,
        zorder=20,
    )
    ax.text(
        mu[0],
        mu[1],
        mu[2] + 0.04,
        title,
        fontsize=45,
        path_effects=TEXT_HALO,
        zorder=30,
    )

    # Corner bullets (consistent with the other simplex plots)
    # ax.text(
    #     1,
    #     0,
    #     0,
    #     r"$\bullet$",
    #     color=BLUE,
    #     fontsize=30,
    #     zorder=50,
    #     ha="center",
    #     va="center",
    # )
    # ax.text(
    #     0,
    #     1,
    #     0,
    #     r"$\bullet$",
    #     color=GREEN,
    #     fontsize=30,
    #     zorder=50,
    #     ha="center",
    #     va="center",
    # )
    # ax.text(
    #     0,
    #     0,
    #     1,
    #     r"$\bullet$",
    #     color=RED,
    #     fontsize=30,
    #     zorder=50,
    #     ha="center",
    #     va="center",
    # )

    ax.set_tlabel(r"$\pi_1$", size=30)
    ax.set_llabel(r"$\pi_2$", size=30)
    ax.set_rlabel(r"$\pi_3$", size=30)
    ax.taxis.set_label_position("tick1")
    ax.laxis.set_label_position("tick1")
    ax.raxis.set_label_position("tick1")
    for axis in (ax.taxis, ax.laxis, ax.raxis):
        axis.set_ticks([])

    fig.savefig(savepath, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_predictive_simplex_at_points(
    *,
    model: torch.nn.Module,
    likelihood: torch.nn.Module,
    out_dir: str | os.PathLike = "figs/visual_abstract",
    n_samples: int = 128,
) -> tuple[Path, Path, Path]:
    """Sample posterior predictive latents at x1/x2/x3 and scatter on the simplex."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Choose three representative covariates in [-1, 1]
    x_query = torch.tensor([[-5 / 6], [0.0], [0.4]], dtype=torch.get_default_dtype())
    model.eval()
    # likelihood is ILRClassificationLikelihood, which stores the ILR instance.
    ilr = likelihood.ilr  # type: ignore[attr-defined]

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        latent_dist = model(x_query)
        # latent_dist = likelihood(model(x_query))
        # Samples: (S, D, N) -> (S, N, D)
        samples = latent_dist.sample(torch.Size((int(n_samples),))).transpose(-1, -2)
        simplex = ilr.inverse_transform(samples)  # (S, N, 3)
        simplex_np = simplex.detach().cpu().numpy()

    p1 = out_dir / "simplex_pred_x1.png"
    p2 = out_dir / "simplex_pred_x2.png"
    p3 = out_dir / "simplex_pred_x3.png"

    _plot_simplex_scatter(
        simplex_samples=simplex_np[:, 0, :],
        title=r"$\bar{\pi}_{*}^{(1)}$",
        savepath=p1,
    )
    _plot_simplex_scatter(
        simplex_samples=simplex_np[:, 1, :],
        title=r"$\bar{\pi}_{*}^{(2)}$",
        savepath=p2,
    )
    _plot_simplex_scatter(
        simplex_samples=simplex_np[:, 2, :],
        title=r"$\bar{\pi}_{*}^{(3)}$",
        savepath=p3,
    )

    return p1, p2, p3


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visual abstract: latent GP plots")
    p.add_argument(
        "--out-dir",
        type=str,
        default="figs/visual_abstract",
        help="Output directory (default: figs/visual_abstract)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--error-tolerance", type=float, default=0.4)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    p1, p2, model, likelihood = plot_latent_gps(
        out_dir=args.out_dir,
        n_train=int(args.n_train),
        lam=float(args.lam),
        error_tolerance=float(args.error_tolerance),
        seed=int(args.seed),
    )
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")

    s1, s2, s3 = plot_predictive_simplex_at_points(
        model=model,
        likelihood=likelihood,
        out_dir=args.out_dir,
        n_samples=100,
    )
    print(f"Saved: {s1}")
    print(f"Saved: {s2}")
    print(f"Saved: {s3}")


if __name__ == "__main__":
    main()
