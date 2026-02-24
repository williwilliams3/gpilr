import jax.numpy as jnp


def nll_from_probs(
    *, probs: jnp.ndarray, labels: jnp.ndarray, eps: float = 1e-12
) -> jnp.ndarray:
    """Negative log-likelihood from class probabilities."""
    probs = jnp.asarray(probs)
    labels = jnp.asarray(labels).astype(jnp.int32).reshape(-1)
    p_true = probs[jnp.arange(labels.shape[0]), labels]
    return -jnp.mean(jnp.log(jnp.clip(p_true, eps, 1.0)))


def calibration_test(p, y, nbins=10):
    """
    Returns ece:  Expected Calibration Error
            conf: confindence levels (as many as nbins)
            accu: accuracy for a certain confidence level
                  We are interested in the plot confidence vs accuracy
            bin_sizes: how many points lie within a certain confidence level
    """
    p = jnp.asarray(p)
    y = jnp.asarray(y).reshape(-1).astype(jnp.int32)
    edges = jnp.linspace(0.0, 1.0, int(nbins) + 1)
    conf = 0.5 * (edges[:-1] + edges[1:])

    # Multiclass: use top-1 confidence and predicted class.
    if p.ndim == 2 and p.shape[1] > 2:
        if p.shape[0] != y.shape[0]:
            raise ValueError("p must have shape (n, K) matching y shape (n,)")
        pred = jnp.argmax(p, axis=1).astype(jnp.int32)
        conf_scores = jnp.max(p, axis=1)
    else:
        # Binary: interpret p as probabilities of classes 1.
        if p.ndim != 2 or p.shape[1] != 2:
            raise ValueError("Binary calibration expects p with shape (n, 2)")
        if p.shape[0] != y.shape[0]:
            raise ValueError("p must have shape (n, 2) matching y shape (n,)")
        conf_scores = p[:, 1]
        pred = jnp.ones(y.shape[0], dtype=jnp.int32)

    conf_scores = jnp.clip(conf_scores, 0.0, 1.0)

    # Bin assignment without boolean indexing (avoids host materialization of masks).
    # idx in [0, nbins-1]. Use searchsorted to respect edges.
    bin_idx = jnp.searchsorted(edges, conf_scores, side="right") - 1
    bin_idx = jnp.clip(bin_idx, 0, int(nbins) - 1).astype(jnp.int32)

    correct = (pred == y).astype(jnp.float32)
    bin_sizes = jnp.bincount(bin_idx, length=int(nbins))
    correct_sums = jnp.bincount(bin_idx, weights=correct, length=int(nbins))

    bin_sizes_f = bin_sizes.astype(jnp.float32)
    accu = jnp.where(bin_sizes > 0, correct_sums / bin_sizes_f, jnp.nan)

    nonempty = bin_sizes > 0
    ece = (
        jnp.sum(jnp.abs(accu[nonempty] - conf[nonempty]) * bin_sizes_f[nonempty])
        / jnp.sum(bin_sizes_f[nonempty])
        if jnp.any(nonempty)
        else 0.0
    )
    return ece, conf, accu, bin_sizes
