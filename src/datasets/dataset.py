from dataclasses import dataclass
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Dataset:
    name: str
    x: jnp.ndarray
    c: jnp.ndarray
    xtest: jnp.ndarray
    ctest: jnp.ndarray | None
    num_classes: int
    cols: list[str]
    key: jax.Array
    xval: jnp.ndarray | None = None
    cval: jnp.ndarray | None = None
