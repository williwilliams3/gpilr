from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import gpytorch
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from torch.utils.data import DataLoader, TensorDataset
from .gpd import _ensure_2d_features, _ensure_class_labels, _ensure_2d_inducing_points


class SVGPClassificationModel(ApproximateGP):
    """Sparse variational GP classifier (Hensman et al., 2014).

    Uses a whitened variational strategy with fixed inducing points.
    """

    def __init__(self, inducing_points: torch.Tensor, num_classes: int):
        if int(num_classes) < 2:
            raise ValueError("num_classes must be >= 2")

        if int(num_classes) == 2:
            batch_shape = torch.Size()
            inducing_batched = inducing_points
        else:
            batch_shape = torch.Size((int(num_classes),))
            inducing_batched = (
                inducing_points.unsqueeze(0)
                .expand(int(num_classes), -1, -1)
                .contiguous()
            )

        variational_distribution = CholeskyVariationalDistribution(
            inducing_batched.size(-2),
            batch_shape=batch_shape,
        )
        variational_strategy = VariationalStrategy(
            self,
            inducing_batched,
            variational_distribution,
            learn_inducing_locations=False,
        )
        super().__init__(variational_strategy)

        self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch_shape)
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(batch_shape=batch_shape),
            batch_shape=batch_shape,
        )

        try:
            self.variational_strategy.inducing_points.requires_grad_(False)
        except Exception:
            pass

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def fit_gpc(
    *,
    x: torch.Tensor | np.ndarray,
    y: torch.Tensor | np.ndarray,
    inducing_inputs: torch.Tensor | np.ndarray,
    num_classes: int,
    num_iters: int = 50,
    learning_rate: float = 0.1,
    optimizer: str = "adam",
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    log_every: int = 100,
    num_likelihood_samples: int = 16,
    mixing_weights: bool = True,
    batch_size: int | None = None,
    shuffle: bool = True,
) -> tuple[
    SVGPClassificationModel,
    gpytorch.likelihoods.Likelihood,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    list[float],
]:
    """Fit a sparse variational GP classifier with fixed inducing points."""

    if seed is not None:
        torch.manual_seed(int(seed))

    train_x = _ensure_2d_features(x).to(device=device, dtype=dtype)
    train_y = _ensure_class_labels(y).to(device=device)
    inducing_x = _ensure_2d_inducing_points(inducing_inputs).to(
        device=device, dtype=dtype
    )

    if int(num_classes) == 2:
        likelihood: gpytorch.likelihoods.Likelihood = (
            gpytorch.likelihoods.BernoulliLikelihood()
        )
    else:
        likelihood = gpytorch.likelihoods.SoftmaxLikelihood(
            num_features=int(num_classes),
            num_classes=int(num_classes),
            mixing_weights=mixing_weights,
        )

    model = SVGPClassificationModel(inducing_x, num_classes=int(num_classes)).to(
        device=device, dtype=dtype
    )
    likelihood = likelihood.to(device=device)

    model.train()
    likelihood.train()

    if optimizer != "adam":
        raise ValueError(f"Unknown optimizer: {optimizer}")

    params = list(model.parameters()) + list(likelihood.parameters())
    optim = torch.optim.Adam(params, lr=float(learning_rate))

    num_data = int(train_y.numel())
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data)

    if batch_size is not None and int(batch_size) <= 0:
        batch_size = None

    loader: Optional[DataLoader]
    if batch_size is None or int(batch_size) >= int(train_x.shape[0]):
        loader = None
    else:
        dataset = TensorDataset(train_x, train_y)
        loader = DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=bool(shuffle),
            drop_last=False,
        )
        loader_iter = iter(loader)

    history: list[float] = []
    for i in range(int(num_iters)):
        optim.zero_grad(set_to_none=True)
        if loader is None:
            batch_x = train_x
            batch_y = train_y
        else:
            try:
                batch_x, batch_y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                batch_x, batch_y = next(loader_iter)
        with gpytorch.settings.num_likelihood_samples(int(num_likelihood_samples)):
            output = model(batch_x)
            loss = -mll(output, batch_y)
        loss_scalar = loss.sum() if torch.is_tensor(loss) and loss.ndim > 0 else loss
        history.append(float(loss_scalar.item()))
        loss_scalar.backward()
        optim.step()

        if log_every and (i % int(log_every) == 0):
            lengthscale = model.covar_module.base_kernel.lengthscale.mean().item()
            print(
                f"Iter {i + 1}/{num_iters} - Loss: {float(loss_scalar.item()):.3f} "
                f"lengthscale: {lengthscale:.3f}"
            )

    return model, likelihood, (train_x, train_y, inducing_x), history


@torch.no_grad()
def predict_gpc(
    *,
    model: SVGPClassificationModel,
    likelihood: Optional[gpytorch.likelihoods.Likelihood] = None,
    xnew: torch.Tensor | np.ndarray,
    batch_size: int | None = None,
    num_samples: int = 256,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict class probabilities with a fitted SVGP classifier.

    Returns:
        probs: (n, C) predictive class probabilities.
        latent_loc: (n, C_or_1) latent GP mean(s).
    """

    if likelihood is None:
        if hasattr(model, "likelihood"):
            likelihood = model.likelihood  # type: ignore[assignment]
        else:
            raise ValueError("likelihood must be provided")

    model.eval()
    likelihood.eval()

    if seed is not None:
        torch.manual_seed(int(seed))

    x_t = _ensure_2d_features(xnew).to(device=device, dtype=dtype)

    if batch_size is not None and int(batch_size) <= 0:
        batch_size = None

    def _predict_chunk(x_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with gpytorch.settings.num_likelihood_samples(int(num_samples)):
            latent_dist = model(x_chunk)
            pred_dist = likelihood(latent_dist)

        if isinstance(likelihood, gpytorch.likelihoods.BernoulliLikelihood):
            probs_1 = pred_dist.probs
            if probs_1.ndim == 2:
                # (S, N) -> average over likelihood samples
                probs_1 = probs_1.mean(dim=0)
            probs = torch.stack([1.0 - probs_1, probs_1], dim=-1)
            latent_loc = latent_dist.mean.unsqueeze(-1)
            return probs, latent_loc

        probs = pred_dist.probs
        if probs.ndim == 3:
            # (S, N, K) -> average over likelihood samples
            probs = probs.mean(dim=0)
        latent_loc_cn = latent_dist.mean
        latent_loc = latent_loc_cn.transpose(-1, -2).contiguous()
        return probs, latent_loc

    n = int(x_t.shape[0])
    if batch_size is None or n <= int(batch_size):
        return _predict_chunk(x_t)

    probs_chunks: list[torch.Tensor] = []
    loc_chunks: list[torch.Tensor] = []
    bs = int(batch_size)
    for start in range(0, n, bs):
        stop = min(n, start + bs)
        probs_chunk, loc_chunk = _predict_chunk(x_t[start:stop])
        probs_chunks.append(probs_chunk)
        loc_chunks.append(loc_chunk)

    probs = torch.cat(probs_chunks, dim=0)
    latent_loc = torch.cat(loc_chunks, dim=0)
    return probs, latent_loc
