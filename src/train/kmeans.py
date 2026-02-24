from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr

from ott.tools import k_means


_KMEANS_SKIP_THRESHOLD = 500_000


def select_inducing_inputs(
    *,
    x: jnp.ndarray,
    num_inducing: int | None,
    use_kmeans: bool = True,
    kmeans_skip_threshold: int = _KMEANS_SKIP_THRESHOLD,
    key: jax.Array,
) -> jnp.ndarray | None:
    """Choose inducing inputs via k-means++ or shuffled subset."""
    if num_inducing is None or num_inducing <= 0:
        return None

    n = int(x.shape[0])
    if n == 0:
        raise ValueError("Cannot select inducing points from empty dataset")
    num = min(num_inducing, n)

    if use_kmeans and n <= kmeans_skip_threshold:
        method = "k-means++"
        result = k_means.k_means(
            x,
            k=num,
            init="k-means++",
            rng=key,
        )
        z = result.centroids
    else:
        method = "random"
        idx = jr.permutation(key, n)[:num]
        z = x[idx]

    print(f"Selected {num} inducing points via {method}")
    return jnp.asarray(z)
