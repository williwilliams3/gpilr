import os
import sys
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import torch
import mpltern  # noqa: F401
from matplotlib import rc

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

from src.train.ilr import ILR


GREEN = "green"
BLUE = "blue"
RED = "red"


TEXT_HALO = [pe.withStroke(linewidth=3.5, foreground="white")]

# Mean marker styling (match simplex + Euclidean).
MEAN_MARKER = "D"  # diamond


def _gaussian_contours_2d(
    *,
    mean: torch.Tensor,
    sigma: float,
    radii_in_sigmas: list[float],
    n_points: int = 360,
) -> list[torch.Tensor]:
    """Return circle contours for N(mean, sigma^2 I) in R^2.

    Each contour is (n_points, 2).
    """
    if mean.shape[-1] != 2:
        raise ValueError("mean must be 2D")
    theta = torch.linspace(
        0.0, 2.0 * float(np.pi), n_points, device=mean.device, dtype=mean.dtype
    )
    unit = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)  # (n_points, 2)
    contours: list[torch.Tensor] = []
    for r in radii_in_sigmas:
        rad = float(r) * float(sigma)
        contours.append(mean.reshape(1, 2) + rad * unit)
    return contours


def _smoothed_onehot(
    *, k: int, idx: int, lam: float, dtype: torch.dtype
) -> torch.Tensor:
    u = torch.full((k,), 1.0 / float(k), dtype=dtype)
    e = torch.zeros((k,), dtype=dtype)
    e[int(idx)] = 1.0
    return float(lam) * e + (1.0 - float(lam)) * u


def _shared_euclidean_limits(
    *,
    ilr: ILR,
    sigma: float,
    radii_in_sigmas: list[float],
    lam: float,
    pad: float = 0.25,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Shared x/y limits for all Euclidean plots so scales match."""
    dtype = torch.get_default_dtype()
    means = []
    for idx in range(3):
        mu = _smoothed_onehot(k=3, idx=idx, lam=lam, dtype=dtype)
        means.append(ilr.transform(mu))
    means_t = torch.stack(means, dim=0)  # (3, 2)
    max_r = float(max(radii_in_sigmas)) * float(sigma)
    mins = means_t.min(dim=0).values - max_r - float(pad)
    maxs = means_t.max(dim=0).values + max_r + float(pad)
    lo = float(torch.min(mins))
    hi = float(torch.max(maxs))
    return (lo, hi), (lo, hi)


def plot_simplex_xi(
    *, i: int, out_dir: str | os.PathLike = "figs/visual_abstract"
) -> tuple[Path, Path]:
    """Plot simplex+Euclidean likelihood panels for x_i.

    This function consolidates the shared plotting structure for i in {1,2,3}.
    """
    if int(i) not in (1, 2, 3):
        raise ValueError("i must be one of {1,2,3}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    savepath_simplex = out_dir / f"simplex_x{i}.png"
    savepath_euc = out_dir / f"euc_x{i}.png"

    ilr = ILR(n_parts=3)
    lam = 0.9
    sigma = 0.70
    # Fewer, thicker contours for small paper figures.
    radii_in_sigmas = [0.9, 1.7, 2.5, 3.3]
    contour_alphas = np.linspace(0.85, 0.35, num=len(radii_in_sigmas))
    xlim, ylim = _shared_euclidean_limits(
        ilr=ilr, sigma=float(sigma), radii_in_sigmas=radii_in_sigmas, lam=float(lam)
    )

    dtype = torch.get_default_dtype()

    # Configuration per panel.
    # Each component is: class index for smoothed one-hot, simplex/euc contour colors.
    text_fs = 45
    if int(i) == 1:
        components = [
            {
                "idx": 0,
                "simplex_color": BLUE,
                "euc_color": BLUE,
                "mu_label": r"$\boldsymbol{\mu}^{(1)}$",
                "mu_fs": text_fs,
            }
        ]
        mean_markers = [
            {
                "idx": 0,
                "color": BLUE,
                "text": r"$m^{(1)}$",
                "text_dx": 0.04,
                "text_dy": 0.04,
                "text_fs": text_fs,
            }
        ]
    elif int(i) == 2:
        components = [
            {
                "idx": 0,
                "simplex_color": BLUE,
                "euc_color": BLUE,
                "mu_label": r"$\boldsymbol{\mu}^{(1)}$",
                "mu_fs": text_fs,
            },
            {
                "idx": 1,
                "simplex_color": GREEN,
                "euc_color": GREEN,
                "mu_label": r"$\boldsymbol{\mu}^{(2)}$",
                "mu_fs": text_fs,
            },
            {
                "idx": 2,
                "simplex_color": RED,
                "euc_color": RED,
                "mu_label": r"$\boldsymbol{\mu}^{(3)}$",
                "mu_fs": text_fs,
            },
        ]
        mean_markers = [
            {
                "idx": 0,
                "color": BLUE,
                "text": r"$m^{(1)}$",
                "text_dx": 0.04,
                "text_dy": 0.04,
                "text_fs": text_fs,
            },
            {
                "idx": 1,
                "color": GREEN,
                "text": r"$m^{(2)}$",
                "text_dx": 0.04,
                "text_dy": -0.06,
                "text_fs": text_fs,
            },
            {
                "idx": 2,
                "color": RED,
                "text": r"$m^{(3)}$",
                "text_dx": 0.04,
                "text_dy": 0.04,
                "text_fs": text_fs,
            },
        ]
    else:
        # x3: contours for classes 2 and 3.
        components = [
            {
                "idx": 1,
                "simplex_color": GREEN,
                "euc_color": GREEN,
                "mu_label": r"$\boldsymbol{\mu}^{(2)}$",
                "mu_fs": text_fs,
            },
            {
                "idx": 2,
                "simplex_color": RED,
                "euc_color": RED,
                "mu_label": r"$\boldsymbol{\mu}^{(3)}$",
                "mu_fs": text_fs,
            },
        ]
        mean_markers = [
            {
                "idx": 1,
                "color": GREEN,
                "text": r"$m^{(2)}$",
                "text_dx": 0.04,
                "text_dy": 0.04,
                "text_fs": text_fs,
            },
            {
                "idx": 2,
                "color": RED,
                "text": r"$m^{(3)}$",
                "text_dx": 0.04,
                "text_dy": 0.04,
                "text_fs": text_fs,
            },
        ]

    # Precompute smoothed simplex means + Euclidean means.
    mus = {}
    means_euc = {}
    for comp in components:
        idx = int(comp["idx"])
        mu = _smoothed_onehot(k=3, idx=idx, lam=float(lam), dtype=dtype)
        mus[idx] = mu
        means_euc[idx] = ilr.transform(mu)

    # Precompute contours (Euclidean and pushed-forward simplex).
    contours_euc = {}
    contours_simplex = {}
    for comp in components:
        idx = int(comp["idx"])
        ce = _gaussian_contours_2d(
            mean=means_euc[idx],
            sigma=float(sigma),
            radii_in_sigmas=radii_in_sigmas,
            n_points=420,
        )
        contours_euc[idx] = ce
        contours_simplex[idx] = [
            ilr.inverse_transform(c).detach().cpu().numpy() for c in ce
        ]

    # --- Simplex plot
    fig = plt.figure(figsize=(4.8, 4.2), dpi=220)
    ax = plt.axes((0.08, 0.08, 0.84, 0.84), projection="ternary")

    for comp in components:
        idx = int(comp["idx"])
        for j, c in enumerate(contours_simplex[idx]):
            ax.plot(
                c[:, 0],
                c[:, 1],
                c[:, 2],
                color=str(comp["simplex_color"]),
                lw=2.4 if j == 2 else 1.8,
                alpha=float(contour_alphas[j]),
                zorder=10,
            )

    for comp in components:
        idx = int(comp["idx"])
        mu_np = mus[idx].detach().cpu().numpy()
        ax.scatter(
            [mu_np[0]],
            [mu_np[1]],
            [mu_np[2]],
            s=85,
            c=str(comp["simplex_color"]),
            alpha=1.0,
            marker=MEAN_MARKER,
            edgecolors="white",
            linewidths=1.2,
            zorder=30,
        )

        # Label placement: keep mu^(1), mu^(2) as-is; move mu^(3) inward.
        if int(idx) == 2:
            mu_label_pos = (mu_np[0], mu_np[1] + 0.08, mu_np[2] - 0.6)
        elif int(idx) == 0:
            mu_label_pos = (mu_np[0], mu_np[1] + 0.3, mu_np[2])
        else:
            mu_label_pos = (mu_np[0], mu_np[1], mu_np[2] + 0.04)
        ax.text(
            mu_label_pos[0],
            mu_label_pos[1],
            mu_label_pos[2],
            str(comp["mu_label"]),
            fontsize=int(comp["mu_fs"]),
            path_effects=TEXT_HALO,
            zorder=40,
        )

    # _add_simplex_vertex_bullets(ax)

    ax.set_tlabel(r"$\pi_1$", size=30)
    ax.set_llabel(r"$\pi_2$", size=30)
    ax.set_rlabel(r"$\pi_3$", size=30)
    ax.taxis.set_label_position("tick1")
    ax.laxis.set_label_position("tick1")
    ax.raxis.set_label_position("tick1")
    for axis in (ax.taxis, ax.laxis, ax.raxis):
        axis.set_ticks([])

    fig.savefig(savepath_simplex, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    # --- Euclidean plot
    fig2 = plt.figure(figsize=(4.6, 4.2), dpi=220)
    ax2 = plt.axes((0.12, 0.12, 0.80, 0.80))
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(*xlim)
    ax2.set_ylim(*ylim)

    for comp in components:
        idx = int(comp["idx"])
        for j, c in enumerate(contours_euc[idx]):
            c_np = c.detach().cpu().numpy()
            ax2.plot(
                c_np[:, 0],
                c_np[:, 1],
                lw=2.4 if j == 2 else 1.8,
                alpha=float(contour_alphas[j]),
                color=str(comp["euc_color"]),
            )

    for mm in mean_markers:
        idx = int(mm["idx"])
        m_np = means_euc[idx].detach().cpu().numpy()
        ax2.scatter(
            [m_np[0]],
            [m_np[1]],
            s=95,
            c=mm["color"],
            alpha=1.0,
            marker=MEAN_MARKER,
            edgecolors="white",
            linewidths=1.2,
            zorder=10,
        )
        ax2.text(
            m_np[0] + float(mm["text_dx"]),
            m_np[1] + float(mm["text_dy"]),
            str(mm["text"]),
            fontsize=int(mm["text_fs"]),
            color="black",
            path_effects=TEXT_HALO,
            zorder=20,
        )

    ax2.set_xlabel(r"$z_1$", fontsize=30)
    if int(i) == 1:
        ax2.set_ylabel(r"$z_2$", fontsize=30)
    # Remove numeric tick labels on the Euclidean axes.
    ax2.set_xticks([])
    ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_linewidth(1.0)

    fig2.savefig(savepath_euc, bbox_inches="tight")
    plt.close(fig2)

    return savepath_simplex, savepath_euc


def plot_simplex_x1(
    *, out_dir: str | os.PathLike = "figs/visual_abstract"
) -> tuple[Path, Path]:
    return plot_simplex_xi(i=1, out_dir=out_dir)


def plot_simplex_x2(
    *, out_dir: str | os.PathLike = "figs/visual_abstract"
) -> tuple[Path, Path]:
    return plot_simplex_xi(i=2, out_dir=out_dir)


def plot_simplex_x3(
    *, out_dir: str | os.PathLike = "figs/visual_abstract"
) -> tuple[Path, Path]:
    return plot_simplex_xi(i=3, out_dir=out_dir)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visual abstract figures")
    p.add_argument(
        "--out-dir",
        type=str,
        default="figs/visual_abstract",
        help="Output directory (default: figs/visual_abstract)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    p1, p1e = plot_simplex_x1(out_dir=args.out_dir)
    p2, p2e = plot_simplex_x2(out_dir=args.out_dir)
    p3, p3e = plot_simplex_x3(out_dir=args.out_dir)
    print(f"Saved: {p1}")
    print(f"Saved: {p1e}")
    print(f"Saved: {p2}")
    print(f"Saved: {p2e}")
    print(f"Saved: {p3}")
    print(f"Saved: {p3e}")
    return


if __name__ == "__main__":
    main()
