from __future__ import annotations

import os
from pathlib import Path

from jax import config as jax_config
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
from ucimlrepo import fetch_ucirepo

from .dataset import Dataset

from .uci_custom import DATASET_SPECS as _CUSTOM_UCI_SPECS
from .uci_custom import load_local_uci_dataset as _load_local_uci_dataset


_REPO_ROOT = Path(__file__).resolve().parents[3]
_DATA_ROOT = _REPO_ROOT / "data"
_UCI_CACHE_DIR = _DATA_ROOT / "uci_cache"


def _feature_dtype() -> jnp.dtype:
    try:
        use_x64 = bool(jax_config.read("jax_enable_x64"))
    except Exception:
        # Fall back to float64 (previous behavior) if config cannot be read.
        use_x64 = True
    return jnp.float64 if use_x64 else jnp.float32


def _uci_cache_path(dataset_id: int) -> Path:
    return _UCI_CACHE_DIR / f"id_{dataset_id}.npz"


def _try_load_cached(
    dataset_id: int,
) -> tuple[str | None, jnp.ndarray | None, jnp.ndarray | None]:
    cache_path = _uci_cache_path(dataset_id)
    if not cache_path.exists():
        return None, None, None

    with np.load(cache_path, allow_pickle=True) as npz:
        name = str(npz["name"].item()) if "name" in npz else None
        x = jnp.asarray(npz["x"], dtype=_feature_dtype())
        y = jnp.asarray(npz["y"], dtype=jnp.int32)
    return name, x, y


def _save_cached(dataset_id: int, *, name: str, x: jnp.ndarray, y: jnp.ndarray) -> None:
    _UCI_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _uci_cache_path(dataset_id)
    # np.savez_compressed appends ".npz" if the given path does not end with ".npz".
    # Ensure our temporary file name ends with ".npz" so os.replace() can find it.
    tmp_path = cache_path.with_name(cache_path.name + ".tmp.npz")

    np.savez_compressed(
        tmp_path,
        name=np.asarray(name, dtype=object),
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.int32),
    )
    os.replace(tmp_path, cache_path)


def _split_indices(
    key: jr.KeyArray, total: int, n_train: int | None, n_test: int | None
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return train/test indices without replacement ensuring n_train+n_test == total."""
    if total <= 0:
        raise ValueError("UCI dataset has no rows")

    if n_train is None:
        n_train = total - n_test
    if n_test is None:
        n_test = total - n_train

    if n_train + n_test != total:
        raise ValueError(
            f"n_train + n_test = {n_train + n_test} must be equal to total number of rows {total}"
        )

    perm = jr.permutation(key, total)
    train_idx = perm[:n_train]
    test_idx = perm[n_train : n_train + n_test]
    return train_idx, test_idx


def _normalise_oneminusone_3(X, Xval, Xtest):
    minx = jnp.min(X, 0)
    maxx = jnp.max(X, 0)
    ranges = maxx - minx
    ranges = jnp.where(ranges == 0, 1, ranges)  # to avoid NaN
    Xn = (X - minx) / ranges
    Xvaln = (Xval - minx) / ranges
    Xtestn = (Xtest - minx) / ranges
    Xn = Xn * 2 - 1
    Xvaln = Xvaln * 2 - 1
    Xtestn = Xtestn * 2 - 1
    return Xn, Xvaln, Xtestn


def _normalise_unitvar_3(X, Xval, Xtest):
    meanX = jnp.mean(X, 0)
    stdX = jnp.std(X, 0)
    stdX = jnp.where(stdX == 0, 1, stdX)  # to avoid NaN
    Xn = (X - meanX) / stdX
    Xvaln = (Xval - meanX) / stdX
    Xtestn = (Xtest - meanX) / stdX
    return Xn, Xvaln, Xtestn


def load_uci(
    *,
    id: int,
    key: jr.KeyArray,
    n_train: int,
    n_test: int,
    normalize_method: str = "oneminusone",
) -> Dataset:
    """Load UCI dataset by its ID from ucimlrepo and return a Dataset.

    - Random train/test split (without replacement) sized so n_train + n_test = total rows.
    - Currently assumes classification labels in `data.targets`.
    """
    dataset_name, x_all, y_all = _try_load_cached(id)

    if x_all is None or y_all is None:
        # Prefer local cached raw data for custom datasets.
        if id in _CUSTOM_UCI_SPECS:
            x_np, y_np = _load_local_uci_dataset(id=id, force_download=False)
            x_all = jnp.asarray(x_np, dtype=_feature_dtype())
            y_all = jnp.asarray(y_np, dtype=jnp.int32)
            dataset_name = _CUSTOM_UCI_SPECS[id].name
        else:
            # Fall back to ucimlrepo download.
            uci = fetch_ucirepo(id=id)
            dataset_name = str(uci.metadata.name)

            X_df = uci.data.features
            y_df = uci.data.targets

            x_all = jnp.asarray(X_df.values, dtype=_feature_dtype())

            if id == 159:  # MAGIC
                y_all = (y_df.values == "h").astype(jnp.int32).reshape(-1)
            elif id == 59:  # Letter Recognition
                y_all = jnp.asarray([ord(c) - ord("A") for c in y_df.values.squeeze()])
            elif id == 109:  # Wine — raw labels are 1-based
                y_all = jnp.asarray(y_df.values, dtype=jnp.int32).reshape(-1) - 1
            elif (
                id == 42
            ):  # Glass — raw labels {1,2,3,5,6,7} have a gap; remap to contiguous 0-based
                raw = jnp.asarray(y_df.values, dtype=jnp.int32).reshape(-1)
                unique_sorted = jnp.sort(jnp.unique(raw))
                label_map = {int(v): i for i, v in enumerate(unique_sorted)}
                y_all = jnp.asarray([label_map[int(v)] for v in raw], dtype=jnp.int32)
            else:
                if y_df is None:
                    raise ValueError(
                        f"UCI dataset id={id} does not provide targets; cannot build labels"
                    )

                y_all = jnp.asarray(y_df.values).reshape(-1)
                if y_all.ndim != 1:
                    y_all = y_all.reshape(-1)

        # Persist the fully-parsed (x,y) so future runs do not download.
        if dataset_name is None:
            dataset_name = f"uci_{id}"
        _save_cached(id, name=dataset_name, x=x_all, y=y_all)

    if dataset_name is None:
        dataset_name = f"uci_{id}"

    total = x_all.shape[0]
    train_idx_full, test_idx = _split_indices(key, total, n_train, n_test)

    # Create a validation split from the training data.
    n_train_full = int(train_idx_full.shape[0])
    if n_train_full >= 2:
        n_val = int(0.1 * n_train_full)
        n_val = max(1, min(n_val, n_train_full - 1))
    else:
        n_val = 0

    key, val_key = jr.split(key)
    perm_train = jr.permutation(val_key, n_train_full)
    val_local = perm_train[:n_val]
    train_local = perm_train[n_val:]
    val_idx = train_idx_full[val_local]
    train_idx = train_idx_full[train_local]

    x_train = x_all[train_idx]
    x_val = x_all[val_idx]
    x_test = x_all[test_idx]
    c_train = y_all[train_idx].astype(jnp.int32)
    c_val = y_all[val_idx].astype(jnp.int32)
    c_test = y_all[test_idx].astype(jnp.int32)

    if normalize_method == "unitvar":
        x_train, x_val, x_test = _normalise_unitvar_3(x_train, x_val, x_test)
    else:
        x_train, x_val, x_test = _normalise_oneminusone_3(x_train, x_val, x_test)

    num_classes = int(jnp.unique(y_all).size)
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    return Dataset(
        name=dataset_name,
        x=x_train,
        c=c_train,
        xtest=x_test,
        ctest=c_test,
        num_classes=num_classes,
        cols=list(cols),
        key=key,
        xval=x_val,
        cval=c_val,
    )
