from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import gpytorch
from scipy.linalg import helmert
from scipy.stats import norm

from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import InducingPointKernel, RBFKernel, ScaleKernel
from gpytorch.likelihoods.gaussian_likelihood import FixedNoiseGaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.models import ExactGP

from .gpd import _ensure_2d_features, _ensure_2d_inducing_points, _ensure_class_labels


class ILR:
    """
    Inverse log ratio transform between the probability simplex and R^{K-1}.

    Forward (simplex -> Euclidean):
        z = H log x

    Inverse (Euclidean -> simplex):
        x = softmax(H^T z)
    """

    def __init__(
        self,
        n_parts: int,
        eps: float = 1e-12,
        device=None,
        dtype=None,
        fast_transform=False,
    ):
        """
        n_parts: number of parts on the simplex (i.e., dimension K)
        """
        assert n_parts >= 2
        H = helmert(n_parts, full=False)  # (K-1, K)
        # Store H; cast to input dtype/device at call time to avoid dtype mismatches
        self.H = torch.as_tensor(H, dtype=dtype, device=device)
        self.logdetH = -0.5 * np.log(n_parts)  # log|det H| = -K/2 log K
        self.eps = eps
        self.dtype = dtype
        self.device = device
        self.eps_logdet = 1e-6
        # Flag to enable the O(K) fast transform implementation.
        # Use a different name to avoid colliding with the method `fast_transform`.
        self.use_fast_transform = fast_transform

    def _H_typed(self, ref: torch.Tensor) -> torch.Tensor:
        """Return Helmert sub-matrix cast to ref tensor's dtype/device."""
        return self.H.to(dtype=ref.dtype, device=ref.device)

    def _logabsdet_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute log |det d(z)/d(x)| where z = H log x (restricted to tangent)."""
        logdetH = self.logdetH
        x = torch.clamp(x, self.eps_logdet, 1.0)
        return logdetH - torch.log(x).sum(dim=-1)

    def fast_transform(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute z = H log x in O(K) time without forming H explicitly.

        Given v = log x and the Helmert structure, for i=1..K-1
            z_i = (S_i - i * v_{i+1}) / sqrt(i(i+1)),
        where S_i = sum_{j=1}^i v_j. We use 0-based indexing internally.
        """
        v = torch.log(x)

        K = v.shape[-1]
        if K < 2:
            # Nothing to transform, return empty last-dim
            return v.new_empty(v.shape[:-1] + (0,))

        # cumulative sums S_k = sum_{j=0}^k v_j (0-based). For i=1..K-1 we need S_i = S_{i-1}
        S = torch.cumsum(v, dim=-1)

        # S_i for i=1..K-1 corresponds to S[..., 0:(K-1)]
        S_i = S[..., : K - 1]
        # v_{i+1} corresponds to v[..., 1:]
        v_ip1 = v[..., 1:]

        # i runs 1..K-1
        idx = torch.arange(1, K, device=v.device, dtype=v.dtype)
        # reshape for broadcasting over batch dims
        idx_shape = (1,) * (v.dim() - 1) + (K - 1,)
        idx = idx.view(idx_shape)

        numerator = S_i - idx * v_ip1
        denom = torch.sqrt(idx * (idx + 1.0))
        z = numerator / denom
        return z

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., K) on simplex -> z: (..., K-1) in R^{K-1}"""
        x = torch.clamp(x, self.eps, 1.0)
        x = x / x.sum(dim=-1, keepdim=True)
        logx = torch.log(x)
        Ht = self._H_typed(x).T
        if self.use_fast_transform:
            z = self.fast_transform(x)
        else:
            z = logx @ Ht
        return z

    def inverse_transform(
        self,
        z: torch.Tensor,
        *,
        temperature: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        """z: (..., K-1) in R^{K-1} -> x: (..., K) on simplex.

        Temperature scaling is applied on the logits (softmax input):
            x = softmax((H^T z) / T)
        where T > 0. The default T=1.0 recovers the standard ILR inverse.
        """
        H = self._H_typed(z)
        u = z @ H

        if torch.is_tensor(temperature):
            T = temperature.to(device=u.device, dtype=u.dtype)
        else:
            T = torch.as_tensor(float(temperature), device=u.device, dtype=u.dtype)
        T = torch.clamp(T, min=1e-6)

        x = torch.softmax(u / T, dim=-1)
        return x

    def logdet(self, x: torch.Tensor) -> torch.Tensor:
        """Compute log |det d(z)/d(x)| at x."""
        return self._logabsdet_forward(x)


def _bound_sigma(*, error_tolerance: float, lam: float, num_classes: int) -> float:
    """Match `estimate_probs.bound_sigma` (JAX path) for sigma selection."""
    K = int(num_classes)
    if K < 2:
        raise ValueError("num_classes must be >= 2")
    if not (0.0 < float(lam) < 1.0):
        raise ValueError("lam must be in (0, 1)")
    tol = float(error_tolerance)
    if not (0.0 < tol < 1.0):
        raise ValueError("error_tolerance must be in (0, 1)")

    delta = np.sqrt(2.0) * np.log(1.0 + K * float(lam) / (1.0 - float(lam)))
    z = norm.ppf(1.0 - tol / (K - 1))
    return float(delta / (2.0 * z))


def _one_hot(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    labels = labels.reshape(-1).long()
    return torch.nn.functional.one_hot(labels, num_classes=num_classes).to(
        dtype=torch.get_default_dtype()
    )


class ILRClassificationLikelihood(FixedNoiseGaussianLikelihood):
    """ILR-target Gaussian likelihood for classification.

    Mirrors the old JAX pipeline used in [gpcat/src/experiments/toy.py](gpcat/src/experiments/toy.py):
    1) label smoothing on the simplex via `lam`
    2) map the smoothed simplex point into $\\mathbb{R}^{K-1}$ via ILR
    3) use homoscedastic Gaussian noise with stddev derived from `error_tolerance`

        This likelihood:
            - stores `transformed_targets` in the batched ExactGP format (D, N) where D=K-1
            - uses a fixed diagonal noise matrix of shape (D, N) (here constant sigma^2)
            - optionally learns an additive per-dimension noise term (shape (D, 1))
                via `second_noise_covar` when `learn_additional_noise=True`
    """

    def __init__(
        self,
        targets: torch.Tensor,
        *,
        lam: float,
        error_tolerance: float,
        learn_additional_noise: bool = True,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device | str] = None,
        fast_transform: bool = False,
    ) -> None:
        class_labels = _ensure_class_labels(targets).to(device=device)
        num_classes = int(class_labels.max().item()) + 1
        if num_classes < 2:
            raise ValueError("Need at least 2 classes")

        sigma = _bound_sigma(
            error_tolerance=float(error_tolerance),
            lam=float(lam),
            num_classes=num_classes,
        )
        # sigma = 0.1
        sigma2 = float(sigma * sigma)
        print(f"Using sigma={sigma:.4f} for label smoothing")

        c_onehot = _one_hot(class_labels, num_classes=num_classes).to(
            device=device, dtype=dtype
        )
        mean_simplex = float(lam) * c_onehot + (1.0 - float(lam)) / float(num_classes)

        ilr = ILR(
            n_parts=num_classes,
            device=device,
            dtype=dtype,
            fast_transform=bool(fast_transform),
        )
        transformed_targets_nD = ilr.transform(mean_simplex)  # (N, D)
        num_outputs = int(num_classes - 1)

        # Match DirichletClassificationLikelihood style:
        # fixed per-output, per-datapoint noise (here homoscedastic) + optional learned
        # per-output additional noise via `second_noise_covar`.
        n = int(transformed_targets_nD.shape[0])
        fixed_noise = torch.full(
            (num_outputs, n),
            fill_value=sigma2,
            device=device,
            dtype=dtype,
        )
        super().__init__(
            noise=fixed_noise,
            learn_additional_noise=bool(learn_additional_noise),
            batch_shape=torch.Size((num_outputs,)),
        )

        self.targets = class_labels
        self.num_classes = num_classes
        self.num_outputs = num_outputs
        self.lam = float(lam)
        self.error_tolerance = float(error_tolerance)
        self.sigma = float(sigma)
        self.ilr = ilr

        # ExactGP convention for batched outputs: (D, N)
        self.transformed_targets = transformed_targets_nD.transpose(-2, -1).contiguous()


class ILRGPModel(ExactGP):
    """Exact batched GP in ILR space (D = K-1 latent dimensions).

    This mirrors the structure in dgp.py: we use a batch shape of (D,) so each
    latent dimension is a separate GP, trained jointly in one loop.
    """

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: FixedNoiseGaussianLikelihood,
        num_outputs: int,
    ):
        super().__init__(train_x, train_y, likelihood)
        batch_shape = torch.Size((int(num_outputs),))
        self.mean_module = ConstantMean(batch_shape=batch_shape)
        self.covar_module = ScaleKernel(
            RBFKernel(batch_shape=batch_shape),
            batch_shape=batch_shape,
        )

    def forward(self, x: torch.Tensor):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


class ILRSGPModel(gpytorch.models.ExactGP):
    """Sparse (inducing-point) batched GP in ILR space.

    Mirrors `DirichletSGPModel` in dgp.py but with D=K-1 latent dimensions.
    """

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: FixedNoiseGaussianLikelihood,
        num_outputs: int,
        inducing_points: torch.Tensor,
    ):
        super().__init__(train_x, train_y, likelihood)

        batch_shape = torch.Size((int(num_outputs),))
        self.mean_module = ConstantMean(batch_shape=batch_shape)
        self.base_covar_module = ScaleKernel(RBFKernel(batch_shape=batch_shape))
        self.covar_module = InducingPointKernel(
            self.base_covar_module,
            inducing_points=inducing_points.clone(),
            likelihood=likelihood,
        )

    def forward(self, x: torch.Tensor):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


def fit_ilr_gp(
    *,
    x: torch.Tensor | np.ndarray,
    y: torch.Tensor | np.ndarray,
    lam: float,
    error_tolerance: float,
    num_iters: int = 200,
    learning_rate: float = 0.05,
    optimizer: str = "adam",
    learn_additional_noise: bool = True,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    log_every: int = 50,
) -> tuple[
    ILRGPModel,
    ILRClassificationLikelihood,
    tuple[torch.Tensor, torch.Tensor],
]:
    """Fit an ILR-target GP classifier (GPyTorch).

    This follows the old GP-Cat idea, but in a single GPyTorch ExactGP:
      - targets are the ILR transform of smoothed one-hot labels
            - observation noise has a fixed base level from `error_tolerance` and may
                optionally include a learned per-latent-dimension additive noise term
                (like DirichletClassificationLikelihood's `second_noise_covar`).
    """

    if seed is not None:
        torch.manual_seed(int(seed))

    train_x = _ensure_2d_features(x).to(device=device, dtype=dtype)
    train_labels = _ensure_class_labels(y).to(device=device)

    likelihood = ILRClassificationLikelihood(
        train_labels,
        lam=float(lam),
        error_tolerance=float(error_tolerance),
        learn_additional_noise=bool(learn_additional_noise),
        dtype=dtype,
        device=device,
    )
    model = ILRGPModel(
        train_x=train_x,
        train_y=likelihood.transformed_targets,
        likelihood=likelihood,
        num_outputs=likelihood.num_outputs,
    ).to(device=device, dtype=dtype)

    model.train()
    likelihood.train()

    if optimizer != "adam":
        raise ValueError(f"Unknown optimizer: {optimizer}")

    optim = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    y_latent = likelihood.transformed_targets
    for i in range(int(num_iters)):
        optim.zero_grad(set_to_none=True)
        output = model(train_x)
        loss = -mll(output, y_latent).sum()
        loss.backward()
        optim.step()

        if log_every and (i % int(log_every) == 0):
            lengthscale = model.covar_module.base_kernel.lengthscale.mean().item()
            outscale = model.covar_module.outputscale.mean().item()
            noise_fixed = likelihood.noise_covar.noise.mean().item()
            noise_learned = (
                likelihood.second_noise_covar.noise.mean().item()
                if hasattr(likelihood, "second_noise_covar")
                else float("nan")
            )
            print(
                f"Iter {i + 1}/{num_iters} - Loss: {loss.item():.3f} "
                f"lengthscale: {lengthscale:.3f} outputscale: {outscale:.3f} "
                f"noise_fixed: {noise_fixed:.6f} noise_learned: {noise_learned:.6f}"
            )

    return model, likelihood, (train_x, train_labels)


def fit_sparse_ilr(
    *,
    x: torch.Tensor | np.ndarray,
    y: torch.Tensor | np.ndarray,
    inducing_inputs: torch.Tensor | np.ndarray,
    lam: float,
    error_tolerance: float,
    num_iters: int = 200,
    learning_rate: float = 0.05,
    optimizer: str = "adam",
    learn_additional_noise: bool = True,
    learn_inducing_locations: bool = True,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    log_every: int = 50,
) -> tuple[
    ILRSGPModel,
    ILRClassificationLikelihood,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    list[float],
]:
    """Fit a sparse (inducing-point) ILR-target GP classifier (GPyTorch).

    This mirrors `fit_sparse_dgp` but uses ILR-transformed smoothed labels as
    regression targets.
    """

    if inducing_inputs is None:
        raise ValueError("Sparse ILR GP requires inducing_inputs")

    if seed is not None:
        torch.manual_seed(int(seed))

    train_x = _ensure_2d_features(x).to(device=device, dtype=dtype)
    train_labels = _ensure_class_labels(y).to(device=device)
    inducing_x = _ensure_2d_inducing_points(inducing_inputs).to(
        device=device, dtype=dtype
    )

    likelihood = ILRClassificationLikelihood(
        train_labels,
        lam=float(lam),
        error_tolerance=float(error_tolerance),
        learn_additional_noise=bool(learn_additional_noise),
        dtype=dtype,
        device=device,
    )

    num_outputs = int(likelihood.num_outputs)

    # InducingPointKernel doesn't automatically repeat inducing points across the
    # batch dimension.
    inducing_x_batched = (
        inducing_x.unsqueeze(0).expand(num_outputs, -1, -1).contiguous()
    )

    model = ILRSGPModel(
        train_x=train_x,
        train_y=likelihood.transformed_targets,
        likelihood=likelihood,
        num_outputs=num_outputs,
        inducing_points=inducing_x_batched,
    ).to(device=device, dtype=dtype)

    # Optionally learn inducing locations.
    try:
        model.covar_module.inducing_points.requires_grad_(
            bool(learn_inducing_locations)
        )
    except Exception:
        pass

    model.train()
    likelihood.train()

    if optimizer != "adam":
        raise ValueError(f"Unknown optimizer: {optimizer}")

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
            lengthscale = model.base_covar_module.base_kernel.lengthscale.mean().item()
            outscale = model.base_covar_module.outputscale.mean().item()
            noise_fixed = likelihood.noise_covar.noise.mean().item()
            noise_learned = (
                likelihood.second_noise_covar.noise.mean().item()
                if hasattr(likelihood, "second_noise_covar")
                else float("nan")
            )
            print(
                f"Iter {i + 1}/{num_iters} - Loss: {float(loss_scalar.item()):.3f} "
                f"lengthscale: {lengthscale:.3f} outputscale: {outscale:.3f} "
                f"noise_fixed: {noise_fixed:.6f} noise_learned: {noise_learned:.6f}"
            )

    return model, likelihood, (train_x, train_labels, inducing_x), history


@torch.no_grad()
def predict_ilr_gp(
    *,
    model: ILRGPModel,
    likelihood: Optional[ILRClassificationLikelihood] = None,
    xnew: torch.Tensor | np.ndarray,
    num_samples: int = 512,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
    noise_free: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict class probabilities via Monte Carlo through ILR inverse.

    Returns:
        probs: (N, K) MC estimate of E[softmax(z H)] under latent predictive.
        latent_loc: (N, K-1) latent predictive mean.
    """

    if likelihood is None:
        likelihood = model.likelihood  # type: ignore[assignment]

    model.eval()
    likelihood.eval()

    if seed is not None:
        torch.manual_seed(int(seed))

    x_t = _ensure_2d_features(xnew).to(device=device, dtype=dtype)

    with gpytorch.settings.fast_pred_var():
        if noise_free:
            latent_dist = model(x_t)
        else:
            latent_dist = likelihood(model(x_t))

    # Samples: (S, D, N) -> (S, N, D)
    samples = latent_dist.sample(torch.Size((int(num_samples),))).transpose(-1, -2)
    H = likelihood.ilr._H_typed(samples)  # (D, K)
    logits = samples @ H  # (S, N, K)
    probs = torch.softmax(logits, dim=-1).mean(dim=0)  # (N, K)

    # Estimate pi by monte carlo (counts over argmax regions)
    K = logits.size(-1)
    pi_hat = (
        torch.nn.functional.one_hot(torch.argmax(logits, dim=-1), num_classes=K)
        .float()
        .mean(dim=0)
    )  # (N, K)

    return probs, pi_hat


@torch.no_grad()
def predict_sparse_ilr(
    *,
    model: ILRSGPModel,
    likelihood: Optional[ILRClassificationLikelihood] = None,
    xnew: torch.Tensor | np.ndarray,
    batch_size: int | None = None,
    num_samples: int = 512,
    seed: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict class probabilities with a fitted sparse ILR GP.

    Returns:
        probs: (N, K) MC estimate of predictive class probabilities.
        latent_loc: (N, K-1) latent mean.
    """

    if likelihood is None:
        likelihood = model.likelihood  # type: ignore[assignment]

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

        latent_loc = latent_dist.loc.transpose(-1, -2).contiguous()  # (N, D)
        samples = latent_dist.sample(torch.Size((int(num_samples),))).transpose(-1, -2)
        H = likelihood.ilr._H_typed(samples)
        logits = samples @ H
        probs = torch.softmax(logits, dim=-1).mean(dim=0)
        return probs, latent_loc

    probs_chunks: list[torch.Tensor] = []
    loc_chunks: list[torch.Tensor] = []
    bs = int(batch_size)
    for start in range(0, n, bs):
        stop = min(n, start + bs)
        x_chunk = x_t[start:stop]

        with gpytorch.settings.fast_pred_var():
            latent_dist = model(x_chunk)

        loc_chunks.append(latent_dist.loc.transpose(-1, -2).contiguous())  # (b, D)
        samples = latent_dist.sample(torch.Size((int(num_samples),))).transpose(-1, -2)
        H = likelihood.ilr._H_typed(samples)
        logits = samples @ H
        probs_chunks.append(torch.softmax(logits, dim=-1).mean(dim=0))

    probs = torch.cat(probs_chunks, dim=0)
    latent_loc = torch.cat(loc_chunks, dim=0)
    return probs, latent_loc
