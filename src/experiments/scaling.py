from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import torch

from src import evaluation as ev
from src import plotting as pl
from src import train as tr
from src.datasets.scaling import load_scaling


SUPPORTED = {"scaling"}

_TOY_2D_NUM_TRAIN = 1000
_TOY_2D_NUM_TEST = 1000


def run(args) -> None:

    if args.experiment == "scaling":

        log_root = Path(args.log_root)
        _run_scaling(args, num_classes=int(args.dataset_num_classes), out_dir=log_root)
    else:
        raise ValueError(f"Unsupported toy experiment: {args.experiment}")


def _run_scaling(args, *, num_classes: int, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    key1 = jr.key(args.seed)
    key_inducing = jr.fold_in(key1, 1)
    dataset = load_scaling(
        key=key1,
        n_train=_TOY_2D_NUM_TRAIN,
        n_test=_TOY_2D_NUM_TEST,
        sigma=None,
        num_classes=num_classes,
    )
    x, c, xtest, ctest = dataset.x, dataset.c, dataset.xtest, dataset.ctest

    model = args.model

    num_inducing = int(getattr(args, "num_inducing", 0))
    if num_inducing <= 0:
        num_inducing = min(200, int(x.shape[0]))

    use_kmeans_inducing = bool(getattr(args, "use_kmeans_inducing", True))

    # Used only by a subset of models (for logging/metrics).
    sigma_interpolation = None

    if model == "gpd":
        # Dirichlet GP classifier (GPyTorch). Fits directly to class labels.

        print("Fitting Dirichlet GP (GPyTorch)")
        # Convert JAX arrays -> numpy -> torch.
        x_np = np.array(x, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)

        gpd_model, gpd_likelihood, _ = tr.fit_gpd(
            x=x_np,
            y=c_np,
            alpha_eps=float(getattr(args, "alpha_eps", 0.01)),
            num_iters=int(getattr(args, "num_train_iters", 50)),
            learning_rate=float(getattr(args, "learning_rate", 0.1)),
            optimizer="adam",
            seed=int(args.seed),
            log_every=10,
        )

        probs_train_t, _ = tr.predict_gpd(
            model=gpd_model,
            likelihood=gpd_likelihood,
            xnew=x_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 1,
        )
        probs_test_t, _ = tr.predict_gpd(
            model=gpd_model,
            likelihood=gpd_likelihood,
            xnew=xtest_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 2,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())
        sigma_interpolation = None

    elif model == "ilr":
        # ILR-target GP classifier (GPyTorch). Fits in ILR space with shared kernel hyperparameters.

        print("Fitting ILR-target GP (GPyTorch)")
        x_np = np.array(x, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)

        ilr_model, ilr_likelihood, _ = tr.fit_ilr_gp(
            x=x_np,
            y=c_np,
            lam=float(args.lam),
            error_tolerance=float(args.sigma_error_tol),
            num_iters=int(getattr(args, "num_train_iters", 200)),
            learning_rate=float(getattr(args, "learning_rate", 0.05)),
            optimizer="adam",
            seed=int(args.seed),
            log_every=10,
        )

        probs_train_t, _ = tr.predict_ilr_gp(
            model=ilr_model,
            likelihood=ilr_likelihood,
            xnew=x_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 1,
        )
        probs_test_t, _ = tr.predict_ilr_gp(
            model=ilr_model,
            likelihood=ilr_likelihood,
            xnew=xtest_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 2,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())

        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

        # For logging/metrics.
        sigma_interpolation = float(ilr_likelihood.sigma)

    elif model == "gpc":
        # SVGP classifier (Hensman 2014, GPyTorch) with inducing points and minibatching.
        print("Fitting Softmax SVGP classifier (GPyTorch)")
        x_np = np.array(x, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)
        train_bs = _TOY_2D_NUM_TRAIN

        inducing_inputs = tr.select_inducing_inputs(
            x=x,
            num_inducing=num_inducing,
            use_kmeans=use_kmeans_inducing,
            key=key_inducing,
        )
        if inducing_inputs is None:
            raise ValueError("scaling gpc requires inducing inputs")
        inducing_np = np.array(inducing_inputs, copy=True)

        gpc_model, gpc_likelihood, _, _ = tr.fit_gpc(
            x=x_np,
            y=c_np,
            inducing_inputs=inducing_np,
            num_classes=num_classes,
            num_iters=args.num_train_iters,
            learning_rate=args.learning_rate,
            optimizer="adam",
            seed=args.seed,
            log_every=10,
            num_likelihood_samples=16,
            batch_size=train_bs,
            mixing_weights=bool(args.mixing_weights),
        )

        probs_train_t, _ = tr.predict_gpc(
            model=gpc_model,
            likelihood=gpc_likelihood,
            xnew=x_np,
            batch_size=_TOY_2D_NUM_TRAIN,
            num_samples=int(args.prob_mc_samples),
            seed=args.seed + 1,
        )
        probs_test_t, _ = tr.predict_gpc(
            model=gpc_model,
            likelihood=gpc_likelihood,
            xnew=xtest_np,
            batch_size=_TOY_2D_NUM_TEST,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 3,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

        sigma_interpolation = None
    elif model == "gpc_ilr":
        print("Fitting ILR-link SVGP classifier (GPyTorch)")
        x_np = np.array(x, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)
        train_bs = _TOY_2D_NUM_TRAIN

        inducing_inputs = tr.select_inducing_inputs(
            x=x,
            num_inducing=num_inducing,
            use_kmeans=use_kmeans_inducing,
            key=key_inducing,
        )
        if inducing_inputs is None:
            raise ValueError("scaling gpc_ilr requires inducing inputs")
        inducing_np = np.array(inducing_inputs, copy=True)

        gpc_model, gpc_likelihood, _, _ = tr.fit_gpc_ilr(
            x=x_np,
            y=c_np,
            inducing_inputs=inducing_np,
            num_classes=num_classes,
            num_iters=args.num_train_iters,
            learning_rate=args.learning_rate,
            optimizer="adam",
            seed=args.seed,
            log_every=10,
            num_likelihood_samples=16,
            batch_size=train_bs,
            mixing_weights=bool(args.mixing_weights),
        )

        probs_train_t, _ = tr.predict_gpc_ilr(
            model=gpc_model,
            likelihood=gpc_likelihood,
            xnew=x_np,
            batch_size=_TOY_2D_NUM_TRAIN,
            num_samples=int(args.prob_mc_samples),
            seed=args.seed + 1,
        )
        probs_test_t, _ = tr.predict_gpc_ilr(
            model=gpc_model,
            likelihood=gpc_likelihood,
            xnew=xtest_np,
            batch_size=_TOY_2D_NUM_TEST,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 3,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

        sigma_interpolation = None

    else:
        raise ValueError(f"Unknown model: {model}")

    # Compute metrics
    acc_train = jnp.mean((pred_train == c))
    acc_test = jnp.mean((pred_test == ctest))
    ece_train, _, _, _ = ev.calibration_test(beta_train, c, nbins=args.calib_bins)
    ece_test, conf_test, acc_bins, bin_sizes = ev.calibration_test(
        beta_test, ctest, nbins=args.calib_bins
    )
    nll_train = ev.nll_from_probs(probs=beta_train, labels=c)
    nll_test = ev.nll_from_probs(probs=beta_test, labels=ctest)

    print(f"train acc: {float(acc_train):.4f}")
    print(f"train nll:   {float(nll_train):.4f}")
    print(f"ece train:   {float(ece_train):.4f}")

    print(f"test acc:  {float(acc_test):.4f}")
    print(f"test nll:    {float(nll_test):.4f}")
    print(f"ece test:    {float(ece_test):.4f}")

    # Plots
    pl.plot_calibration_from_calibration_test(
        conf=conf_test,
        accu=acc_bins,
        bin_sizes=bin_sizes,
        ece=ece_test,
        outpath=str(out_dir / "calibration_curve.png"),
    )
    pl.plot_confidence_frequency_from_calibration_test(
        conf=conf_test,
        bin_sizes=bin_sizes,
        outpath=str(out_dir / "confidence_histogram.png"),
    )
    pl.plot_decision_boundary_2d_classification(
        x=xtest,
        c=ctest,
        preds=pred_test,
        outpath=str(out_dir / "decision_boundary.png"),
    )

    metrics = {
        "experiment": f"scaling_{num_classes}",
        "model": str(args.model),
        "seed": int(args.seed),
        "lam": float(args.lam),
        "alpha_eps": (
            float(getattr(args, "alpha_eps", 0.01))
            if str(args.model) == "gpd"
            else None
        ),
        "obs_stddev": (
            float(sigma_interpolation) if sigma_interpolation is not None else None
        ),
        "error_tolerance": (
            float(args.sigma_error_tol) if sigma_interpolation is not None else None
        ),
        "mixing_weights": (
            bool(args.mixing_weights) if model in {"gpc", "gpc_ilr"} else None
        ),
        "n_train": int(x.shape[0]),
        "n_test": int(xtest.shape[0]),
        "num_classes": int(num_classes),
        "acc_train": float(acc_train),
        "acc_test": float(acc_test),
        "nll_train": float(nll_train),
        "nll_test": float(nll_test),
        "nll_train_mean": float(nll_train),
        "nll_test_mean": float(nll_test),
        "ece_train": float(ece_train),
        "ece_test": float(ece_test),
        "artifacts": {
            "calibration_curve": str((out_dir / "calibration_curve.png").as_posix()),
            "confidence_histogram": str(
                (out_dir / "confidence_histogram.png").as_posix()
            ),
        },
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
        f.write("\n")

    return metrics
