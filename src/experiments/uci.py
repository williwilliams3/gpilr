from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr

import numpy as np
import torch

from src import evaluation as ev
from src import train as tr
from src import plotting as pl
from src.datasets.uci import load_uci


UCI_EXPERIMENTS = {
    "uci_eeg": {
        "id": 264,
        "n_train": 10_980,
        "n_test": 4_000,
        "label": "eeg",
    },
    "uci_htru2": {
        "id": 372,
        "n_train": None,
        "n_test": 5_000,
        "label": "htru2",
    },
    "uci_magic": {
        "id": 159,
        "n_train": None,
        "n_test": 5_000,
        "label": "magic",
    },
    "uci_miniboo": {
        "id": 199,
        "n_train": None,
        "n_test": 10_000,
        "label": "miniboo",
    },
    "uci_susy": {
        "id": 279,
        "n_train": 4_000_000,
        "n_test": 1_000_000,
        "label": "susy",
    },
    "uci_letter": {
        "id": 59,
        "n_train": 15_000,
        "n_test": 5_000,
        "label": "letter",
    },
    "uci_drive": {
        "id": 325,
        "n_train": 48509,
        "n_test": 10_000,
        "label": "drive",
    },
    "uci_mocap": {
        "id": 391,
        "n_train": 68095,
        "n_test": 10_000,
        "label": "mocap",
    },
    "uci_wine": {
        "id": 109,
        "n_train": None,
        "n_test": 50,
        "label": "wine",
    },
    "uci_glass": {
        "id": 42,
        "n_train": None,
        "n_test": 50,
        "label": "glass",
    },
    "uci_thyroid": {
        "id": 102,
        "n_train": None,
        "n_test": 50,
        "label": "thyroid",
    },
}

SUPPORTED = set(UCI_EXPERIMENTS.keys())

_DEFAULT_NUM_INDUCING = 200
_DEFAULT_VI_ITERS = 1000
_DEFAULT_VI_LR = 1e-2


def run(args) -> None:
    if args.experiment not in SUPPORTED:
        raise ValueError(f"Unsupported UCI experiment: {args.experiment}")

    # Ensure the user-provided log root exists early (used for checkpointing).
    Path(args.log_root).mkdir(parents=True, exist_ok=True)

    cfg = UCI_EXPERIMENTS[args.experiment]

    normalization = getattr(args, "normalization", "one_minus")
    normalize_method = "oneminusone"
    if normalization == "one_variance":
        normalize_method = "unitvar"

    dataset = load_uci(
        id=cfg["id"],
        key=jr.key(args.seed),
        n_train=cfg["n_train"],
        n_test=cfg["n_test"],
        normalize_method=normalize_method,
    )

    _run_uci_dataset(
        args=args,
        dataset_name=cfg["label"],
        x=dataset.x,
        c=dataset.c,
        xval=dataset.xval,
        cval=dataset.cval,
        xtest=dataset.xtest,  # For debugging
        ctest=dataset.ctest,  # For debugging
        num_classes=int(dataset.num_classes),
        num_inducing=args.num_inducing,
        key=dataset.key,
    )


def _run_uci_dataset(
    *,
    args,
    dataset_name: str,
    x: jnp.ndarray,
    c: jnp.ndarray,
    xval: jnp.ndarray | None,
    cval: jnp.ndarray | None,
    xtest: jnp.ndarray,
    ctest: jnp.ndarray | None,
    num_classes: int,
    num_inducing: int = 200,
    key: jr.KeyArray,
) -> None:
    key1, key3 = jr.split(key, 2)
    if num_inducing is None or num_inducing <= 0:
        num_inducing = min(_DEFAULT_NUM_INDUCING, int(x.shape[0]))
        print(f"defaulting to {num_inducing}")

    vi_num_iters = int(getattr(args, "num_train_iters", _DEFAULT_VI_ITERS))
    vi_learning_rate = float(getattr(args, "learning_rate", _DEFAULT_VI_LR))

    model_name = str(getattr(args, "model", "silr"))
    if model_name not in {
        "sgpd",
        "silr",
        "gpd",
        "ilr",
        "gpc",
        "gpc_ilr",
    }:
        raise NotImplementedError(
            "Unsupported UCI model: "
            f"{model_name}. Supported: sgpd, silr, gpd, ilr, gpc, gpc_ilr"
        )

    sigma_interpolation = None

    predict_batch_size = getattr(args, "predict_batch_size", 10_000)

    use_kmeans_inducing = bool(getattr(args, "use_kmeans_inducing", True))
    # Paper setting: for SUSY, choose inducing inputs at random.
    if getattr(args, "experiment", None) == "uci_susy":
        use_kmeans_inducing = False

    if model_name in {"sgpd", "silr", "gpc", "gpc_ilr"}:
        inducing_inputs = tr.select_inducing_inputs(
            x=x,
            num_inducing=num_inducing,
            use_kmeans=use_kmeans_inducing,
            key=key1,
        )
    else:
        inducing_inputs = None

    if model_name == "sgpd":
        # Sparse Dirichlet GP classifier (GPyTorch) using inducing points.

        print("Fitting sparse Dirichlet GP (GPyTorch)")

        if xval is None or cval is None:
            raise ValueError("UCI sgpd requires validation data (xval/cval)")

        # Use the same subsampling convention as other paths for train metrics.
        indices = jr.choice(
            key3, a=x.shape[0], shape=(min(10_000, x.shape[0]),), replace=False
        )
        x_subsample = x[indices]
        c_subsample = c[indices]

        x_np = np.array(x, copy=True)
        xval_np = np.array(xval, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)
        inducing_np = np.array(inducing_inputs, copy=True)

        sgpd_model, sgpd_likelihood, _train, elbo_histories = tr.fit_sparse_gpd(
            x=x_np,
            y=c_np,
            inducing_inputs=inducing_np,
            alpha_eps=float(getattr(args, "alpha_eps", 0.01)),
            num_iters=vi_num_iters,
            learning_rate=vi_learning_rate,
            optimizer="adam",
            seed=int(args.seed),
            log_every=10,
        )

        # Predict probabilities directly (no ILR transform needed).
        probs_train_t, _ = tr.predict_sparse_gpd(
            model=sgpd_model,
            likelihood=sgpd_likelihood,
            xnew=np.array(x_subsample, copy=True),
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 1,
        )
        probs_val_t, _ = tr.predict_sparse_gpd(
            model=sgpd_model,
            likelihood=sgpd_likelihood,
            xnew=xval_np,
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 2,
        )
        probs_test_t, _ = tr.predict_sparse_gpd(
            model=sgpd_model,
            likelihood=sgpd_likelihood,
            xnew=xtest_np,
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 3,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_val = jnp.asarray(probs_val_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_val = jnp.asarray(torch.argmax(probs_val_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

    elif model_name == "silr":
        # Sparse ILR-target GP classifier (GPyTorch) using inducing points.

        print("Fitting sparse ILR-target GP (GPyTorch)")

        if xval is None or cval is None:
            raise ValueError("UCI silr requires validation data (xval/cval)")

        # Use the same subsampling convention as other paths for train metrics.
        indices = jr.choice(
            key3, a=x.shape[0], shape=(min(10_000, x.shape[0]),), replace=False
        )
        x_subsample = x[indices]
        c_subsample = c[indices]

        x_np = np.array(x, copy=True)
        xval_np = np.array(xval, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)
        inducing_np = np.array(inducing_inputs, copy=True)

        silr_model, silr_likelihood, _, elbo_histories = tr.fit_sparse_ilr(
            x=x_np,
            y=c_np,
            inducing_inputs=inducing_np,
            lam=float(args.lam),
            error_tolerance=float(args.sigma_error_tol),
            num_iters=vi_num_iters,
            learning_rate=vi_learning_rate,
            optimizer="adam",
            seed=int(args.seed),
            log_every=10,
        )
        sigma_interpolation = float(silr_likelihood.sigma)

        probs_train_t, _ = tr.predict_sparse_ilr(
            model=silr_model,
            likelihood=silr_likelihood,
            xnew=np.array(x_subsample, copy=True),
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 1,
        )
        probs_val_t, _ = tr.predict_sparse_ilr(
            model=silr_model,
            likelihood=silr_likelihood,
            xnew=xval_np,
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 2,
        )
        probs_test_t, _ = tr.predict_sparse_ilr(
            model=silr_model,
            likelihood=silr_likelihood,
            xnew=xtest_np,
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 3,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_val = jnp.asarray(probs_val_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_val = jnp.asarray(torch.argmax(probs_val_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

        # `fit_sparse_ilr` returns the per-iteration objective history.

    elif model_name == "gpd":
        print("Fitting Dirichlet GP (GPyTorch)")
        # Convert JAX arrays -> numpy -> torch.
        x_np = np.array(x, copy=True)
        xval_np = np.array(xval, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)
        c_subsample = c
        elbo_histories = None

        gpd_model, gpd_likelihood, _train = tr.fit_gpd(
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
        probs_val_t, _ = tr.predict_gpd(
            model=gpd_model,
            likelihood=gpd_likelihood,
            xnew=xval_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 2,
        )
        probs_test_t, _ = tr.predict_gpd(
            model=gpd_model,
            likelihood=gpd_likelihood,
            xnew=xtest_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 3,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        beta_val = jnp.asarray(probs_val_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_val = jnp.asarray(torch.argmax(probs_val_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

    elif model_name == "ilr":
        print("Fitting ILR-target GP (GPyTorch)")
        x_np = np.array(x, copy=True)
        xval_np = np.array(xval, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)
        c_subsample = c
        elbo_histories = None

        ilr_model, ilr_likelihood, _ = tr.fit_ilr_gp(
            x=x_np,
            y=c_np,
            lam=float(args.lam),
            error_tolerance=float(args.sigma_error_tol),
            num_iters=vi_num_iters,
            learning_rate=vi_learning_rate,
            optimizer="adam",
            seed=int(args.seed),
            log_every=10,
        )
        sigma_interpolation = float(ilr_likelihood.sigma)

        probs_train_t, _ = tr.predict_ilr_gp(
            model=ilr_model,
            likelihood=ilr_likelihood,
            xnew=x_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 1,
        )
        probs_val_t, _ = tr.predict_ilr_gp(
            model=ilr_model,
            likelihood=ilr_likelihood,
            xnew=xval_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 2,
        )
        probs_test_t, _ = tr.predict_ilr_gp(
            model=ilr_model,
            likelihood=ilr_likelihood,
            xnew=xtest_np,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 3,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_val = jnp.asarray(probs_val_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_val = jnp.asarray(torch.argmax(probs_val_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

    elif model_name == "gpc":
        # SVGP classifier (Hensman 2014, GPyTorch) with inducing points and minibatching.

        print("Fitting SVGP classifier (GPyTorch)")
        if xval is None or cval is None or ctest is None:
            raise ValueError("UCI gpc requires xval/cval/ctest")
        if inducing_inputs is None:
            raise ValueError("UCI gpc requires inducing inputs")

        # Use the same subsampling convention as other paths for train metrics.
        indices = jr.choice(
            key3, a=x.shape[0], shape=(min(10_000, x.shape[0]),), replace=False
        )
        x_subsample = x[indices]
        c_subsample = c[indices]

        x_np = np.array(x, copy=True)
        x_sub_np = np.array(x_subsample, copy=True)
        xval_np = np.array(xval, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)
        inducing_np = np.array(inducing_inputs, copy=True)

        train_bs = int(getattr(args, "train_batch_size", 2048))
        if train_bs <= 0:
            train_bs = None  # type: ignore[assignment]

        gpc_model, gpc_likelihood, _, elbo_histories = tr.fit_gpc(
            x=x_np,
            y=c_np,
            inducing_inputs=inducing_np,
            num_classes=int(num_classes),
            num_iters=vi_num_iters,
            learning_rate=vi_learning_rate,
            optimizer="adam",
            seed=int(args.seed),
            log_every=10,
            num_likelihood_samples=16,
            batch_size=train_bs,
            mixing_weights=bool(args.mixing_weights),
        )

        probs_train_t, _ = tr.predict_gpc(
            model=gpc_model,
            likelihood=gpc_likelihood,
            xnew=x_sub_np,
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 1,
        )
        probs_val_t, _ = tr.predict_gpc(
            model=gpc_model,
            likelihood=gpc_likelihood,
            xnew=xval_np,
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 2,
        )
        probs_test_t, _ = tr.predict_gpc(
            model=gpc_model,
            likelihood=gpc_likelihood,
            xnew=xtest_np,
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 3,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_val = jnp.asarray(probs_val_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_val = jnp.asarray(torch.argmax(probs_val_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

    elif model_name == "gpc_ilr":
        # SVGP classifier with ILR-link likelihood (GPyTorch) with inducing points and minibatching.

        print("Fitting ILR-link SVGP classifier (GPyTorch)")
        if xval is None or cval is None or ctest is None:
            raise ValueError("UCI gpc_ilr requires xval/cval/ctest")
        if inducing_inputs is None:
            raise ValueError("UCI gpc_ilr requires inducing inputs")

        indices = jr.choice(
            key3, a=x.shape[0], shape=(min(10_000, x.shape[0]),), replace=False
        )
        x_subsample = x[indices]
        c_subsample = c[indices]

        x_np = np.array(x, copy=True)
        x_sub_np = np.array(x_subsample, copy=True)
        xval_np = np.array(xval, copy=True)
        xtest_np = np.array(xtest, copy=True)
        c_np = np.array(c, copy=True)
        inducing_np = np.array(inducing_inputs, copy=True)

        train_bs = int(getattr(args, "train_batch_size", 2048))
        if train_bs <= 0:
            train_bs = None  # type: ignore[assignment]

        ilr_model, ilr_likelihood, _, elbo_histories = tr.fit_gpc_ilr(
            x=torch.as_tensor(x_np),
            y=torch.as_tensor(c_np),
            inducing_inputs=torch.as_tensor(inducing_np),
            num_classes=int(num_classes),
            num_iters=vi_num_iters,
            learning_rate=vi_learning_rate,
            optimizer="adam",
            seed=int(args.seed),
            log_every=10,
            num_likelihood_samples=16,
            mixing_weights=bool(args.mixing_weights),
            batch_size=train_bs,
        )

        probs_train_t, _ = tr.predict_gpc_ilr(
            model=ilr_model,
            likelihood=ilr_likelihood,
            xnew=torch.as_tensor(x_sub_np),
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 1,
        )
        probs_val_t, _ = tr.predict_gpc_ilr(
            model=ilr_model,
            likelihood=ilr_likelihood,
            xnew=torch.as_tensor(xval_np),
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 2,
        )
        probs_test_t, _ = tr.predict_gpc_ilr(
            model=ilr_model,
            likelihood=ilr_likelihood,
            xnew=torch.as_tensor(xtest_np),
            batch_size=predict_batch_size,
            num_samples=int(args.prob_mc_samples),
            seed=int(args.seed) + 3,
        )

        beta_train = jnp.asarray(probs_train_t.cpu().numpy())
        beta_val = jnp.asarray(probs_val_t.cpu().numpy())
        beta_test = jnp.asarray(probs_test_t.cpu().numpy())
        pred_train = jnp.asarray(torch.argmax(probs_train_t, dim=-1).cpu().numpy())
        pred_val = jnp.asarray(torch.argmax(probs_val_t, dim=-1).cpu().numpy())
        pred_test = jnp.asarray(torch.argmax(probs_test_t, dim=-1).cpu().numpy())

    else:
        raise NotImplementedError(f"Unsupported model type: {model_name}")

    # Compute metrics

    acc_train = jnp.mean((pred_train == c_subsample))
    acc_val = jnp.mean((pred_val == cval))
    acc_test = jnp.mean((pred_test == ctest))
    ece_train, _, _, _ = ev.calibration_test(
        beta_train, c_subsample, nbins=args.calib_bins
    )
    ece_val, _, _, _ = ev.calibration_test(beta_val, cval, nbins=args.calib_bins)
    ece_test, conf_test, acc_bins, bin_sizes = ev.calibration_test(
        beta_test, ctest, nbins=args.calib_bins
    )
    nll_train = ev.nll_from_probs(probs=beta_train, labels=c_subsample)
    nll_val = ev.nll_from_probs(probs=beta_val, labels=cval)
    nll_test = ev.nll_from_probs(probs=beta_test, labels=ctest)

    print(f"train acc: {float(acc_train):.4f}")
    print(f"train nll:   {float(nll_train):.4f}")
    print(f"ece train:   {float(ece_train):.4f}")

    print(f"val acc:  {float(acc_val):.4f}")
    print(f"val nll:    {float(nll_val):.4f}")
    print(f"ece val:    {float(ece_val):.4f}")

    print(f"test acc:  {float(acc_test):.4f}")
    print(f"test nll:    {float(nll_test):.4f}")
    print(f"ece test:    {float(ece_test):.4f}")

    log_root = Path(args.log_root)
    default_dir_name = f"uci_{dataset_name}"
    # Treat --log-root as the final output directory when it already includes
    # the experiment name anywhere in its path (e.g. logs/uci/uci_egg/.../seed_1).
    # This avoids creating a redundant .../seed_i/uci_egg/ subfolder.
    out_dir = (
        log_root
        if default_dir_name in log_root.parts
        else (log_root / default_dir_name)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    elbo_final = None
    if elbo_histories is not None:
        try:
            elbo_final = float(elbo_histories[-1])
        except Exception:
            # Handle cases where elbo_histories is a list/array of sequences.
            elbo_final = float(np.asarray(elbo_histories).reshape(-1)[-1])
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
    if elbo_histories is not None:
        histories_for_plot = elbo_histories
        # plot_elbo expects a list of histories; wrap 1D histories.
        try:
            if (
                isinstance(histories_for_plot, list)
                and histories_for_plot
                and isinstance(histories_for_plot[0], (float, int))
            ):
                histories_for_plot = [np.asarray(histories_for_plot, dtype=float)]
            elif (
                isinstance(histories_for_plot, np.ndarray)
                and histories_for_plot.ndim == 1
            ):
                histories_for_plot = [histories_for_plot.astype(float)]
        except Exception:
            pass

        pl.plot_elbo(
            histories=histories_for_plot,
            outpath=str(out_dir / "elbo.png"),
            title=(
                f"UCI {dataset_name}: sparse objective (=-mll)"
                if model_name in {"sgpd", "silr"}
                else f"UCI {dataset_name}: VI objective (=-ELBO)"
            ),
            ylabel=(
                "Objective (=-mll)"
                if model_name in {"sgpd", "silr"}
                else "Objective (=-collapsed ELBO)"
            ),
        )

    metrics = {
        "experiment": "uci_" + dataset_name,
        "model": model_name,
        "seed": int(args.seed),
        "n_train": int(x.shape[0]),
        "n_test": int(xtest.shape[0]),
        "mixing_weights": (
            bool(args.mixing_weights) if model_name in {"gpc", "gpc_ilr"} else None
        ),
        "alpha_eps": (
            float(getattr(args, "alpha_eps", 0.01))
            if model_name in ["sgpd", "gpd"]
            else None
        ),
        "obs_stddev": (
            float(sigma_interpolation) if sigma_interpolation is not None else None
        ),
        "error_tolerance": (
            float(args.sigma_error_tol) if sigma_interpolation is not None else None
        ),
        "normalization": str(getattr(args, "normalization", "one_minus")),
        "lam": float(args.lam),
        "vi_num_iters": vi_num_iters,
        "vi_learning_rate": vi_learning_rate,
        "num_inducing": num_inducing,
        "acc_train": float(acc_train),
        "acc_val": float(acc_val),
        "acc_test": float(acc_test),
        "nll_train": float(nll_train),
        "nll_val": float(nll_val),
        "nll_test": float(nll_test),
        "nll_train_mean": float(nll_train),
        "nll_val_mean": float(nll_val),
        "nll_test_mean": float(nll_test),
        "ece_train": float(ece_train),
        "ece_val": float(ece_val),
        "ece_test": float(ece_test),
        "elbo_final": float(elbo_final) if elbo_final is not None else None,
        "z_elbo_histories": (
            elbo_histories.tolist()
            if hasattr(elbo_histories, "tolist")
            else (list(elbo_histories) if elbo_histories is not None else None)
        ),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
        f.write("\n")
