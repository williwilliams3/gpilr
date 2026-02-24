__all__: list[str] = []


# Optional JAX/GPJax training utilities. Keep imports soft so users can still
# import torch-based training code in minimal environments.


from .kmeans import select_inducing_inputs

__all__.append("select_inducing_inputs")

# Torch/GPyTorch utilities (no JAX dependency).
from .gpd import fit_gpd, fit_sparse_gpd, predict_gpd, predict_sparse_gpd

# Torch/GPyTorch ILR-target classifier utilities.
from .ilr import (
    fit_ilr_gp,
    predict_ilr_gp,
    fit_sparse_ilr,
    predict_sparse_ilr,
)

from .gpc import fit_gpc, predict_gpc
from .gpc_ilr import fit_gpc_ilr, predict_gpc_ilr

__all__ += [
    "fit_gpd",
    "predict_gpd",
    "fit_sparse_gpd",
    "predict_sparse_gpd",
]

__all__ += [
    "fit_ilr_gp",
    "predict_ilr_gp",
    "fit_sparse_ilr",
    "predict_sparse_ilr",
]

__all__ += [
    "fit_gpc",
    "predict_gpc",
    "fit_gpc_ilr",
    "predict_gpc_ilr",
]
