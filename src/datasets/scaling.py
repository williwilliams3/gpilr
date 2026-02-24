from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import jax.numpy as jnp
import jax.random as jr

from .dataset import Dataset


def _class_colors(num_classes: int) -> list[str]:
    # Prefer matplotlib’s default color cycle if it’s long enough.
    base = list(plt.rcParams["axes.prop_cycle"].by_key().get("color", []))
    if len(base) >= num_classes:
        return base[:num_classes]

    # Otherwise generate distinct-ish colors.
    cmap = plt.get_cmap("tab20") if num_classes <= 20 else plt.get_cmap("hsv")
    return [to_hex(cmap(i / max(1, num_classes))) for i in range(num_classes)]


def _sigma_for_k(k: int, *, factor: float = 0.25) -> float:
    """Pick sigma based on nearest-neighbor distance on the unit circle.

    Adjacent mean chord length is 2*sin(pi/k). We set sigma as a fraction of
    that distance so overlap stays visually reasonable as k increases.
    """
    k = int(k)
    if k < 2:
        raise ValueError("k must be >= 2")
    chord = float(2.0 * jnp.sin(jnp.pi / float(k)))
    return float(factor * chord)


def load_scaling(
    *,
    key: jr.KeyArray,
    n_train: int,
    n_test: int,
    sigma: float = None,
    num_classes: int = 3,
) -> Dataset:
    """2D K-class Gaussian mixture dataset with means on a circle.

    - Class means are placed uniformly on a unit circle in R^2.
    - Each class is an isotropic Gaussian with stddev `sigma`.
    - Increasing `sigma` increases overlap between classes.
    """
    if int(num_classes) < 2:
        raise ValueError("num_classes must be >= 2")
    if int(n_train) <= 0 or int(n_test) <= 0:
        raise ValueError("n_train and n_test must be positive")
    if sigma is None:
        sigma = _sigma_for_k(int(num_classes), factor=0.4)
    if float(sigma) < 0.0:
        raise ValueError("sigma must be >= 0")

    K = int(num_classes)
    cols = _class_colors(K)

    # Means on the unit circle. Offset chosen to match the old 3-class version’s first mean
    # ([1,1]/sqrt(2)) when K=3.
    angle_offset = jnp.pi / 4.0
    angles = angle_offset + 2.0 * jnp.pi * (jnp.arange(K) / K)  # (K,)
    means = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)  # (K, 2)

    key, train_class_key, train_noise_key, test_class_key, test_noise_key = jr.split(
        key, 5
    )

    labels_train = jr.randint(train_class_key, shape=(n_train,), minval=0, maxval=K)
    noise_train = jr.normal(train_noise_key, shape=(n_train, 2)) * float(sigma)
    x = means[labels_train] + noise_train
    c = labels_train.astype(jnp.int32)

    labels_test = jr.randint(test_class_key, shape=(n_test,), minval=0, maxval=K)
    noise_test = jr.normal(test_noise_key, shape=(n_test, 2)) * float(sigma)
    xtest = means[labels_test] + noise_test
    ctest = labels_test.astype(jnp.int32)

    return Dataset(
        name="scaling",
        x=x,
        c=c,
        xtest=xtest,
        ctest=ctest,
        num_classes=K,
        cols=list(cols),
        key=key,
    )
