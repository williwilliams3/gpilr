from __future__ import annotations

import warnings
from typing import Any, Optional, Union

import torch
from torch import Tensor
from torch.distributions import Categorical, Distribution
from torch.utils.data import DataLoader, TensorDataset

import gpytorch

from gpytorch.distributions import base_distributions, MultitaskMultivariateNormal
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from gpytorch.priors import Prior
from gpytorch.likelihoods import Likelihood

from .ilr import ILR
from .gpd import _ensure_2d_features, _ensure_2d_inducing_points, _ensure_class_labels


class ILRLikelihood(Likelihood):
    r"""
    Implements an ILR-link multiclass likelihood for GP classification.

    .. math::
        p(\mathbf y \mid \mathbf f) = \text{ILR}^{-1} \left( \mathbf W \mathbf f \right)

    :math:`\mathbf W` is a set of linear mixing weights applied to the latent functions :math:`\mathbf f` to produce
    a vector in $\mathbb{R}^{K-1}$, which is then mapped to the simplex via the ILR inverse transform.

    :param num_features: Dimensionality of latent function :math:`\mathbf f`.
    :param num_classes: Number of classes.
    :param mixing_weights: (Default: `True`) Whether to learn a linear mixing weight :math:`\mathbf W` applied to
        the latent function :math:`\mathbf f`. If `False`, then :math:`\mathbf W = \mathbf I`.
    :param mixing_weights_prior: Prior to use over the mixing weights :math:`\mathbf W`.

    :ivar torch.Tensor mixing_weights: (Optional) mixing weights.
    """

    def __init__(
        self,
        num_features: Optional[int] = None,
        num_classes: int = None,  # pyre-fixme[9]
        mixing_weights: bool = True,
        mixing_weights_prior: Optional[Prior] = None,
    ) -> None:
        super().__init__()
        if num_classes is None:
            raise ValueError("num_classes is required")
        self.num_classes = num_classes
        self.ilr = ILR(n_parts=int(num_classes))
        if mixing_weights:
            if num_features is None:
                raise ValueError("num_features is required with mixing weights")
            self.num_features: int = num_features
            self.register_parameter(
                name="mixing_weights",
                parameter=torch.nn.Parameter(
                    torch.randn(num_classes - 1, num_features).div_(num_features)
                ),
            )
            if mixing_weights_prior is not None:
                self.register_prior(
                    "mixing_weights_prior", mixing_weights_prior, "mixing_weights"
                )
        else:
            self.num_features = num_classes - 1
            self.mixing_weights: Optional[torch.nn.Parameter] = None

    def forward(
        self, function_samples: Tensor, *params: Any, **kwargs: Any
    ) -> Categorical:
        num_data, num_features = function_samples.shape[-2:]

        # Catch legacy mode
        if num_data == self.num_features:
            warnings.warn(
                "The input to SoftmaxLikelihood should be a MultitaskMultivariateNormal (num_data x num_tasks). "
                "Batch MultivariateNormal inputs (num_tasks x num_data) will be deprectated.",
                DeprecationWarning,
            )
            function_samples = function_samples.transpose(-1, -2)
            num_data, num_features = function_samples.shape[-2:]

        if num_features != self.num_features:
            raise RuntimeError("There should be %d features" % self.num_features)

        if self.mixing_weights is not None:
            mixed_fs = function_samples @ self.mixing_weights.t()
        else:
            mixed_fs = function_samples
        probs = self.ilr.inverse_transform(mixed_fs)
        res = base_distributions.Categorical(probs=probs)
        return res

    def __call__(
        self,
        input: Union[Tensor, MultitaskMultivariateNormal],
        *args: Any,
        **kwargs: Any,
    ) -> Distribution:
        if isinstance(input, Distribution) and not isinstance(
            input, MultitaskMultivariateNormal
        ):
            warnings.warn(
                "The input to ILRLikelihood should be a MultitaskMultivariateNormal (num_data x num_tasks). "
                "Batch MultivariateNormal inputs (num_tasks x num_data) will be deprectated.",
                DeprecationWarning,
            )
            input = MultitaskMultivariateNormal.from_batch_mvn(input)
        return super().__call__(input, *args, **kwargs)


class SVGPILRClassificationModel(ApproximateGP):
    """SVGP model for ILR-link multiclass classification.

    The latent function has D = K-1 outputs (ILR coordinates). We model these
    outputs as an independent batch of GPs with shared hyperparameters.

    Inducing points are fixed (learn_inducing_locations=False).
    """

    def __init__(self, inducing_points: torch.Tensor, num_classes: int):
        k = int(num_classes)
        if k < 2:
            raise ValueError("num_classes must be >= 2")

        d = k - 1
        batch_shape = torch.Size((int(d),))

        inducing_batched = (
            inducing_points.unsqueeze(0).expand(int(d), -1, -1).contiguous()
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


def fit_gpc_ilr(
    *,
    x: torch.Tensor | Any,
    y: torch.Tensor | Any,
    inducing_inputs: torch.Tensor | Any,
    num_classes: int,
    num_iters: int = 50,
    learning_rate: float = 0.1,
    optimizer: str = "adam",
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    log_every: int = 100,
    num_likelihood_samples: int = 16,
    mixing_weights: bool = False,
    batch_size: int | None = None,
    shuffle: bool = True,
) -> tuple[
    SVGPILRClassificationModel,
    ILRLikelihood,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    list[float],
]:
    """Fit an SVGP classifier with an ILR-link likelihood.

    Args:
        x: (N, P) features.
        y: (N,) integer class labels.
        inducing_inputs: (M, P) inducing points (kept fixed).
        num_classes: K.
        mixing_weights: If True, learns a linear map W from latent features to
            ILR coordinates. If False (default), the latent outputs are directly
            the ILR coordinates (D=K-1).
    """

    if seed is not None:
        torch.manual_seed(int(seed))

    train_x = _ensure_2d_features(x).to(device=device, dtype=dtype)
    train_y = _ensure_class_labels(y).to(device=device)
    inducing_x = _ensure_2d_inducing_points(inducing_inputs).to(
        device=device, dtype=dtype
    )

    model = SVGPILRClassificationModel(inducing_x, num_classes=int(num_classes)).to(
        device=device, dtype=dtype
    )
    likelihood = ILRLikelihood(
        num_features=(int(num_classes) - 1),
        num_classes=int(num_classes),
        mixing_weights=bool(mixing_weights),
    ).to(device=device)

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
def predict_gpc_ilr(
    *,
    model: SVGPILRClassificationModel,
    likelihood: Optional[ILRLikelihood] = None,
    xnew: torch.Tensor,
    batch_size: int | None = None,
    num_samples: int = 256,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict class probabilities for an ILR-link SVGP classifier.

    Returns:
        probs: (N, K) predictive probabilities.
        latent_loc: (N, K-1) latent mean in ILR coordinates.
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

        probs = pred_dist.probs
        if probs.ndim == 3:
            probs = probs.mean(dim=0)

        latent_loc_dn = latent_dist.mean  # (D, N)
        latent_loc = latent_loc_dn.transpose(-1, -2).contiguous()  # (N, D)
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
