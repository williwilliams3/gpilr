from __future__ import annotations

from typing import Optional, Any

import numpy as np
import torch
from torch import Tensor
import gpytorch
from gpytorch.distributions import MultivariateNormal, Distribution

from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.means import ConstantMean
from gpytorch.models import ExactGP
from gpytorch.kernels import InducingPointKernel
from gpytorch.likelihoods.noise_models import FixedGaussianNoise
from gpytorch.likelihoods.gaussian_likelihood import FixedNoiseGaussianLikelihood

from copy import deepcopy


def _ensure_2d_features(x: torch.Tensor | np.ndarray) -> torch.Tensor:
    x_t = torch.as_tensor(x)
    if x_t.ndim == 1:
        return x_t[:, None]
    if x_t.ndim != 2:
        raise ValueError("x must have shape (n,) or (n, p)")
    return x_t


def _ensure_class_labels(y: torch.Tensor | np.ndarray) -> torch.Tensor:
    y_t = torch.as_tensor(y)
    if y_t.ndim == 2 and y_t.shape[1] == 1:
        y_t = y_t[:, 0]
    if y_t.ndim != 1:
        raise ValueError("y must have shape (n,) or (n, 1)")
    if not torch.is_floating_point(y_t):
        return y_t.long()
    # Allow float inputs if they represent integer class ids.
    if torch.allclose(y_t, y_t.round()):
        return y_t.round().long()
    raise ValueError("y must contain integer class labels")


def _ensure_2d_inducing_points(z: torch.Tensor | np.ndarray) -> torch.Tensor:
    z_t = torch.as_tensor(z)
    if z_t.ndim == 1:
        return z_t[:, None]
    if z_t.ndim != 2:
        raise ValueError("inducing_inputs must have shape (m,) or (m, p)")
    return z_t


class DirichletClassificationLikelihood(FixedNoiseGaussianLikelihood):
    r"""
    A classification likelihood that treats the labels as regression targets with fixed heteroscedastic noise.
    From Milios et al, NeurIPS, 2018 [https://arxiv.org/abs/1805.10915].

    .. note::
        This likelihood can be used for exact or approximate inference.

    :param targets: (... x N) Classification labels.
    :param alpha_epsilon: Tuning parameter for the scaling of the likeihood targets. We'd suggest 0.01 or setting
        via cross-validation.
    :param learn_additional_noise: Set to true if you additionally want to
        learn added diagonal noise, similar to GaussianLikelihood.
    :param batch_shape: The batch shape of the learned noise parameter (default
        []) if :obj:`learn_additional_noise=True`.

    :ivar torch.Tensor noise: :math:`\sigma^2` parameter (noise)

    .. note::
        DirichletClassificationLikelihood has an analytic marginal distribution.

    Example:
        >>> train_x = torch.randn(55, 1)
        >>> labels = torch.round(train_x).long()
        >>> likelihood = DirichletClassificationLikelihood(targets=labels, learn_additional_noise=True)
        >>> pred_y = likelihood(gp_model(train_x))
        >>>
        >>> test_x = torch.randn(21, 1)
        >>> test_labels = torch.round(test_x).long()
        >>> pred_y = likelihood(gp_model(test_x), targets=labels)
    """

    def _prepare_targets(
        self,
        targets: Tensor,
        alpha_epsilon: float = 0.01,
        dtype: torch.dtype = torch.float,
    ) -> tuple[Tensor, Tensor, int]:
        num_classes = int(targets.max() + 1)
        # set alpha = \alpha_\epsilon
        alpha = alpha_epsilon * torch.ones(
            targets.shape[-1], num_classes, device=targets.device, dtype=dtype
        )

        # alpha[class_labels] = 1 + \alpha_\epsilon
        alpha[torch.arange(len(targets)), targets] = (
            alpha[torch.arange(len(targets)), targets] + 1.0
        )

        # sigma^2 = log(1 / alpha + 1)
        sigma2_i = torch.log(alpha.reciprocal() + 1.0)

        # y = log(alpha) - 0.5 * sigma^2
        transformed_targets = alpha.log() - 0.5 * sigma2_i

        return (
            sigma2_i.transpose(-2, -1).type(dtype),
            transformed_targets.type(dtype),
            num_classes,
        )

    def __init__(
        self,
        targets: Tensor,
        alpha_epsilon: float = 0.01,
        learn_additional_noise: bool | None = True,
        batch_shape: torch.Size = torch.Size(),
        dtype: torch.dtype = torch.float,
        **kwargs: Any,
    ) -> None:
        sigma2_labels, transformed_targets, num_classes = self._prepare_targets(
            targets,
            alpha_epsilon=alpha_epsilon,
            dtype=dtype,
        )
        super().__init__(
            noise=sigma2_labels,
            learn_additional_noise=learn_additional_noise,
            batch_shape=torch.Size((num_classes,)),
            **kwargs,
        )
        self.transformed_targets: Tensor = transformed_targets.transpose(-2, -1)
        self.num_classes: int = num_classes
        self.targets: Tensor = targets
        self.alpha_epsilon: float = alpha_epsilon

    def get_fantasy_likelihood(
        self, **kwargs: Any
    ) -> DirichletClassificationLikelihood:
        # we assume that the number of classes does not change.

        if "targets" not in kwargs:
            raise RuntimeError(
                "FixedNoiseGaussianLikelihood.fantasize requires a `targets` kwarg"
            )

        old_noise_covar = self.noise_covar
        self.noise_covar = None  # pyre-fixme[8]
        fantasy_liklihood = deepcopy(self)
        self.noise_covar = old_noise_covar

        old_noise = old_noise_covar.noise
        new_targets = kwargs.get("noise")
        new_noise, new_targets, _ = fantasy_liklihood._prepare_targets(
            new_targets, self.alpha_epsilon
        )
        fantasy_liklihood.targets = torch.cat(
            [fantasy_liklihood.targets, new_targets], -1
        )

        if old_noise.dim() != new_noise.dim():
            old_noise = old_noise.expand(*new_noise.shape[:-1], old_noise.shape[-1])

        fantasy_liklihood.noise_covar = FixedGaussianNoise(
            noise=torch.cat([old_noise, new_noise], -1)
        )
        return fantasy_liklihood

    def marginal(
        self, function_dist: MultivariateNormal, *args: Any, **kwargs: Any
    ) -> MultivariateNormal:
        r"""
        :return: Analytic marginal :math:`p(\mathbf y)`.
        """
        return super().marginal(function_dist, *args, **kwargs)

    def __call__(
        self, input: Tensor | MultivariateNormal, *args: Any, **kwargs: Any
    ) -> Distribution:
        if "targets" in kwargs:
            targets = kwargs.pop("targets")
            dtype = self.transformed_targets.dtype
            new_noise, _, _ = self._prepare_targets(
                targets,
                dtype=dtype,
                alpha_epsilon=self.alpha_epsilon,
            )
            kwargs["noise"] = new_noise
        return super().__call__(input, *args, **kwargs)


class DirichletGPModel(ExactGP):
    """Exact GP model used with `DirichletClassificationLikelihood`.

    The model uses a per-class batch shape so each class has its own latent GP.
    """

    def __init__(
        self, train_x: torch.Tensor, train_y: torch.Tensor, likelihood, num_classes: int
    ):
        super().__init__(train_x, train_y, likelihood)
        batch_shape = torch.Size((num_classes,))
        self.mean_module = ConstantMean(batch_shape=batch_shape)
        self.covar_module = ScaleKernel(
            RBFKernel(batch_shape=batch_shape),
            batch_shape=batch_shape,
        )

    def forward(self, x: torch.Tensor):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


class DirichletSGPModel(gpytorch.models.ExactGP):
    def __init__(
        self,
        train_x,
        train_y,
        likelihood,
        num_classes: int,
        inducing_points: torch.Tensor,
    ):
        super(DirichletSGPModel, self).__init__(train_x, train_y, likelihood)

        batch_shape = torch.Size((int(num_classes),))
        self.mean_module = ConstantMean(batch_shape=batch_shape)
        self.base_covar_module = ScaleKernel(RBFKernel(batch_shape=batch_shape))
        self.covar_module = InducingPointKernel(
            self.base_covar_module,
            inducing_points=inducing_points.clone(),
            likelihood=likelihood,
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


def fit_gpd(
    *,
    x: torch.Tensor | np.ndarray,
    y: torch.Tensor | np.ndarray,
    alpha_eps: float,
    num_iters: int = 50,
    learning_rate: float = 0.1,
    optimizer: str = "adam",
    learn_additional_noise: bool = True,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    log_every: int = 100,
) -> tuple[
    DirichletGPModel,
    DirichletClassificationLikelihood,
    tuple[torch.Tensor, torch.Tensor],
]:
    """Fit a Dirichlet GP classifier (GPyTorch).

    Mirrors the structure of `fit_scalar_gp` in [gpcat/src/train/gpr.py](gpcat/src/train/gpr.py):
    build model + likelihood, train, and return the fitted objects plus train data.

    Args:
        x: Features, shape (n, p) or (n,).
        y: Integer class labels, shape (n,) or (n, 1).
        alpha_eps: DirichletClassificationLikelihood `alpha_epsilon` (must be tuned).
        num_iters: Training iterations.
        learning_rate: Optimizer learning rate.
        optimizer: Currently supports "adam".
        learn_additional_noise: Passed to DirichletClassificationLikelihood.
        seed: Optional torch RNG seed.
        device: Optional torch device.
        dtype: Torch dtype for x.
        log_every: Print training diagnostics every N steps (0 disables).
    """

    if seed is not None:
        torch.manual_seed(int(seed))

    train_x = _ensure_2d_features(x).to(device=device, dtype=dtype)
    train_y = _ensure_class_labels(y).to(device=device)

    # Let the likelihood derive transformed regression targets.
    likelihood = DirichletClassificationLikelihood(
        train_y,
        learn_additional_noise=learn_additional_noise,
        alpha_epsilon=float(alpha_eps),
    )
    model = DirichletGPModel(
        train_x,
        likelihood.transformed_targets,
        likelihood,
        num_classes=likelihood.num_classes,
    ).to(device=device, dtype=dtype)

    model.train()
    likelihood.train()

    if optimizer != "adam":
        raise ValueError(f"Unknown optimizer: {optimizer}")
    optim = torch.optim.Adam(model.parameters(), lr=float(learning_rate))

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    for i in range(int(num_iters)):
        optim.zero_grad(set_to_none=True)
        output = model(train_x)
        loss = -mll(output, likelihood.transformed_targets).sum()
        loss.backward()
        optim.step()

        if log_every and (i % int(log_every) == 0):
            lengthscale = model.covar_module.base_kernel.lengthscale.mean().item()
            # When learn_additional_noise=True, likelihood exposes second_noise_covar.
            noise = (
                model.likelihood.second_noise_covar.noise.mean().item()
                if hasattr(model.likelihood, "second_noise_covar")
                else float("nan")
            )
            print(
                f"Iter {i + 1}/{num_iters} - Loss: {loss.item():.3f} "
                f"lengthscale: {lengthscale:.3f} noise: {noise:.3f}"
            )

    return model, likelihood, (train_x, train_y)


def fit_sparse_gpd(
    *,
    x: torch.Tensor | np.ndarray,
    y: torch.Tensor | np.ndarray,
    inducing_inputs: torch.Tensor | np.ndarray,
    alpha_eps: float,
    num_iters: int = 50,
    learning_rate: float = 0.1,
    optimizer: str = "adam",
    learn_additional_noise: bool = True,
    learn_inducing_locations: bool = True,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    log_every: int = 100,
) -> tuple[
    DirichletSGPModel,
    DirichletClassificationLikelihood,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    list[float],
]:
    """Fit a sparse (inducing-point) Dirichlet GP classifier (GPyTorch).

    Uses `DirichletSGPModel`, which is an `ExactGP` with an `InducingPointKernel`
    (SGPR/FITC-style approximation). This keeps the training loop very similar
    to `fit_gpd`, but replaces the full kernel with an inducing-point kernel.

    Notes on heteroskedasticity:
      - The model is batched over classes (`batch_shape=(C,)` in the kernel), so
        each class has its own latent GP and class-dependent predictive variance.
    """

    if inducing_inputs is None:
        raise ValueError("Sparse gpd requires inducing_inputs")

    if seed is not None:
        torch.manual_seed(int(seed))

    train_x = _ensure_2d_features(x).to(device=device, dtype=dtype)
    train_y = _ensure_class_labels(y).to(device=device)
    inducing_x = _ensure_2d_inducing_points(inducing_inputs).to(
        device=device, dtype=dtype
    )

    likelihood = DirichletClassificationLikelihood(
        train_y,
        learn_additional_noise=bool(learn_additional_noise),
        alpha_epsilon=float(alpha_eps),
    )

    # InducingPointKernel doesn't automatically repeat inducing points across
    # the class batch dimension, so do it here to match the batched kernel.
    num_classes = int(likelihood.num_classes)
    inducing_x_batched = (
        inducing_x.unsqueeze(0).expand(num_classes, -1, -1).contiguous()
    )

    model = DirichletSGPModel(
        train_x,
        likelihood.transformed_targets,
        likelihood,
        num_classes=num_classes,
        inducing_points=inducing_x_batched,
    ).to(device=device, dtype=dtype)

    # Optionally learn inducing locations.
    try:
        model.covar_module.inducing_points.requires_grad_(
            bool(learn_inducing_locations)
        )
    except Exception:
        # Best-effort: if gpytorch changes internal storage, don't fail.
        pass

    model.train()
    likelihood.train()

    if optimizer != "adam":
        raise ValueError(f"Unknown optimizer: {optimizer}")

    # ExactGP registers the likelihood as a submodule, so `model.parameters()`
    # already includes likelihood parameters (avoid duplicates).
    optim = torch.optim.Adam(model.parameters(), lr=float(learning_rate))

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    targets = likelihood.transformed_targets

    history: list[float] = []
    for i in range(int(num_iters)):
        optim.zero_grad(set_to_none=True)
        output = model(train_x)
        loss = -mll(output, targets)
        loss_scalar = loss.sum() if torch.is_tensor(loss) and loss.ndim > 0 else loss
        history.append(float(loss_scalar.item()))
        loss_scalar.backward()
        optim.step()

        if log_every and (i % int(log_every) == 0):
            # For InducingPointKernel, the underlying kernel lives on
            # `model.base_covar_module`.
            lengthscale = model.base_covar_module.base_kernel.lengthscale.mean().item()
            # When learn_additional_noise=True, likelihood exposes second_noise_covar.
            noise = (
                likelihood.second_noise_covar.noise.mean().item()
                if hasattr(likelihood, "second_noise_covar")
                else float("nan")
            )
            print(
                f"Iter {i + 1}/{num_iters} - Loss: {float(loss_scalar.item()):.3f} "
                f"lengthscale: {lengthscale:.3f} noise: {noise:.3f}"
            )

    # Return the original (unbatched) inducing inputs for logging/debugging.
    return model, likelihood, (train_x, train_y, inducing_x), history


@torch.no_grad()
def predict_gpd(
    *,
    model: DirichletGPModel,
    likelihood: Optional[DirichletClassificationLikelihood] = None,
    xnew: torch.Tensor | np.ndarray,
    num_samples: int = 256,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    noise_free: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict class probabilities with a fitted Dirichlet GP.

    Returns:
        probs: (n, C) Monte-Carlo estimate of predictive class probabilities.
        latent_loc: (n, C) mean of the latent GP outputs (useful for debugging).
    """

    if likelihood is None:
        # ExactGP stores likelihood on the model.
        likelihood = model.likelihood

    model.eval()
    likelihood.eval()

    if seed is not None:
        torch.manual_seed(int(seed))

    x_t = _ensure_2d_features(xnew).to(device=device, dtype=dtype)

    if noise_free:
        print("Noise-free prediction.")
        with gpytorch.settings.fast_pred_var():
            latent_dist = model(x_t)
    else:
        print("Noisey-prediction.")
        with gpytorch.settings.fast_pred_var():
            latent_dist = likelihood(model(x_t))

    # latent_dist has shape: batch=(C,), event=(n,)
    # Samples: (S, C, n) -> exp -> normalize across classes (dim=-2)
    samples = latent_dist.sample(torch.Size((int(num_samples),))).exp()
    probs_cn = (samples / samples.sum(dim=-2, keepdim=True)).mean(dim=0)  # (C, n)
    probs = probs_cn.transpose(-1, -2).contiguous()  # (n, C)

    latent_loc_cn = latent_dist.loc  # (C, n)
    latent_loc = latent_loc_cn.transpose(-1, -2).contiguous()  # (n, C)

    return probs, latent_loc


@torch.no_grad()
def predict_sparse_gpd(
    *,
    model: DirichletSGPModel,
    likelihood: Optional[DirichletClassificationLikelihood] = None,
    xnew: torch.Tensor | np.ndarray,
    batch_size: int | None = None,
    num_samples: int = 256,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict class probabilities with a fitted sparse Dirichlet GP.

    Returns:
        probs: (n, C) Monte-Carlo estimate of predictive class probabilities.
        latent_loc: (n, C) mean of the latent GP outputs.

    Heteroskedasticity note:
        The returned probabilities integrate over the class-specific latent
        predictive distributions (batch_shape=(C,)), so each class variance is
        taken into account during Monte Carlo estimation.
    """

    if likelihood is None:
        likelihood = model.likelihood

    model.eval()
    likelihood.eval()

    if seed is not None:
        torch.manual_seed(int(seed))

    x_t = _ensure_2d_features(xnew).to(device=device, dtype=dtype)

    if batch_size is not None and int(batch_size) <= 0:
        batch_size = None

    n = int(x_t.shape[0])
    if batch_size is None or n <= int(batch_size):
        with gpytorch.settings.fast_pred_var():
            latent_dist = model(x_t)

        samples = latent_dist.sample(torch.Size((int(num_samples),))).exp()
        probs_cn = (samples / samples.sum(dim=-2, keepdim=True)).mean(dim=0)  # (C, n)
        probs = probs_cn.transpose(-1, -2).contiguous()  # (n, C)

        latent_loc_cn = latent_dist.loc  # (C, n)
        latent_loc = latent_loc_cn.transpose(-1, -2).contiguous()  # (n, C)
        return probs, latent_loc

    probs_chunks: list[torch.Tensor] = []
    loc_chunks: list[torch.Tensor] = []
    bs = int(batch_size)
    for start in range(0, n, bs):
        stop = min(n, start + bs)
        x_chunk = x_t[start:stop]

        with gpytorch.settings.fast_pred_var():
            latent_dist = model(x_chunk)

        samples = latent_dist.sample(torch.Size((int(num_samples),))).exp()
        probs_cn = (samples / samples.sum(dim=-2, keepdim=True)).mean(dim=0)  # (C, b)
        probs_chunks.append(probs_cn.transpose(-1, -2).contiguous())  # (b, C)

        latent_loc_cn = latent_dist.loc  # (C, b)
        loc_chunks.append(latent_loc_cn.transpose(-1, -2).contiguous())  # (b, C)

    probs = torch.cat(probs_chunks, dim=0)
    latent_loc = torch.cat(loc_chunks, dim=0)
    return probs, latent_loc
