from __future__ import annotations


import matplotlib.pyplot as plt
import jax.numpy as jnp
import jax.random as jr

from .dataset import Dataset


def _rotation_matrix(theta: float) -> jnp.ndarray:
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([[c, -s], [s, c]])


def load_toy(
    *,
    key: jr.KeyArray,
    n_train: int,
    n_test: int,
    sigma: float = 0.5,
    rotated_modes: bool = False,
) -> Dataset:
    """2D 3-class Gaussian mixture toy dataset.

    - Class means are: [1, 1] and its rotations by 2π/3 and 4π/3.
    - Each class is an isotropic Gaussian with stddev `sigma`.

    This is intended to support "7 datasets" experiments by varying `sigma`
    (e.g. spanning 0 → 1), while keeping the rest fixed.
    """
    if sigma < 0.0:
        raise ValueError("sigma must be >= 0")

    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    if rotated_modes:
        mu0 = jnp.array([1.0, 1.0]) / jnp.sqrt(2.0)
        R1 = _rotation_matrix(2.0 * jnp.pi / 3.0)
        R2 = _rotation_matrix(4.0 * jnp.pi / 3.0)
        means = jnp.stack([mu0, R1 @ mu0, R2 @ mu0], axis=0)  # (3, 2)
    else:
        a = (1.0 + jnp.sqrt(3.0)) / 2.0
        means = jnp.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [a, a],
            ],
            dtype=jnp.float32,
        ) / jnp.sqrt(2.0)

    key, train_class_key, train_noise_key, test_class_key, test_noise_key = jr.split(
        key, 5
    )

    labels_train = jr.randint(train_class_key, shape=(n_train,), minval=0, maxval=3)
    noise_train = jr.normal(train_noise_key, shape=(n_train, 2)) * sigma
    x = means[labels_train] + noise_train
    c = labels_train.astype(jnp.int32)

    labels_test = jr.randint(test_class_key, shape=(n_test,), minval=0, maxval=3)
    noise_test = jr.normal(test_noise_key, shape=(n_test, 2)) * sigma
    xtest = means[labels_test] + noise_test
    ctest = labels_test.astype(jnp.int32)

    return Dataset(
        name="toy_2d_gmm_3class",
        x=x,
        c=c,
        xtest=xtest,
        ctest=ctest,
        num_classes=3,
        cols=list(cols),
        key=key,
    )
