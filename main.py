from __future__ import annotations

import argparse

from jax import config

config.update("jax_enable_x64", True)

from src.experiments import toy, uci, scaling


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run GP-Cat experiments")
    all_experiments = sorted(list(toy.SUPPORTED | uci.SUPPORTED | scaling.SUPPORTED))
    parser.add_argument(
        "--experiment",
        type=str,
        choices=all_experiments,
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--sigma-error-tol",
        type=float,
        default=0.0001,
        help="Error tolerance in choosing sigma",
    )
    parser.add_argument(
        "--lam", type=float, default=0.999, help="Interpolation parameter"
    )
    parser.add_argument(
        "--calib-bins",
        type=int,
        default=10,
        help="Number of bins to use for calibration metrics.",
    )
    parser.add_argument(
        "--prob-mc-samples",
        type=int,
        default=128,
        help="Number of MC samples to use when estimating predictive probabilities for calibration metrics.",
    )
    parser.add_argument(
        "--prob-mc-batch",
        type=int,
        default=1024,
        help="Batch size to use when estimating predictive probabilities for calibration metrics.",
    )
    parser.add_argument("--log-root", type=str, default="logs")

    # Model selection
    parser.add_argument(
        "--model",
        type=str,
        choices=[
            "gpd",
            "sgpd",
            "gpc",
            "ilr",
            "silr",
            "gpc_ilr",
        ],
        default="ilr",
        help=("Which model to run."),
    )
    parser.add_argument(
        "--alpha-eps",
        dest="alpha_eps",
        type=float,
        default=0.01,
        help="Dirichlet-based GP alpha_epsilon (used by dgp/sdgp).",
    )

    parser.add_argument(
        "--mixing-weights",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=("For multi-class GPC models, whether to use mixing weights."),
    )

    # Toy experiment parameters
    parser.add_argument("--dataset-sigma", type=float, default=0.5)
    parser.add_argument(
        "--dataset-num-classes",
        dest="dataset_num_classes",
        type=int,
        default=3,
        help="Number of classes for the scaling experiment.",
    )
    parser.add_argument(
        "--noise-free",
        dest="noise_free",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=("Setting --no-noise-free will include likelihood noise in predictions."),
    )

    # UCI experiment parameters
    parser.add_argument("--num-inducing", type=int, default=200)
    parser.add_argument(
        "--predict-batch-size",
        type=int,
        default=1_000,
        help=(
            "Batch size used for diagonal-covariance GP predictions in UCI "
            "experiments (passed to predict_f(batch_size=...)). Set <= 0 to disable."
        ),
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=2048,
        help=(
            "Mini-batch size used during optimisation for torch/GPyTorch models "
            "(e.g. gpc/ilr_gpc on UCI). Set <= 0 to disable minibatching."
        ),
    )
    parser.add_argument(
        "--use-kmeans-inducing",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            "Select inducing inputs using kmeans++ when feasible; use "
            "--no-use-kmeans-inducing to force random selection."
        ),
    )
    parser.add_argument("--num-train-iters", type=int, default=1000)
    parser.add_argument(
        "--learning-rate",
        "--vi-learning-rate",
        dest="learning_rate",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--normalization",
        type=str,
        choices=["one_minus", "one_variance"],
        default="one_minus",
    )

    args = parser.parse_args(argv)

    if args.experiment in toy.SUPPORTED:
        toy.run(args)
        return
    if args.experiment in scaling.SUPPORTED:
        scaling.run(args)
        return
    if args.experiment in uci.SUPPORTED:
        uci.run(args)
        return
    raise ValueError(f"Unknown experiment: {args.experiment}")


if __name__ == "__main__":
    main()
