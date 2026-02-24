import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt

import sys
from pathlib import Path


# Ensure `import src...` resolves to gpcat4/src
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import estimate_probs as ep
from src import bijection as bij


def main() -> None:
    n_samples = 100_000
    error_tol_list = (0.1, 0.01, 0.001, 0.0001)
    k_list = (2, 4, 8, 16, 32)
    # error_tol_list = [0.1]
    # k_list = [2]
    key = jr.PRNGKey(0)

    probs_by_k = {k: [] for k in k_list}

    for k in k_list:
        d = k - 1
        mu = jnp.array([1.0] + [0.0] * (k - 1))
        bijection = bij.ILR(n_parts=k)
        mean_ilr = bijection.transform(mu)
        for error_tol in error_tol_list:

            sigma = ep.bound_sigma(error_tolerance=error_tol, lam=0.99999, K=k)
            print("sigma:", sigma)
            key, subkey = jr.split(key)
            samples = (
                sigma * jr.normal(subkey, shape=(n_samples, d)) + mean_ilr[None, :]
            )

            samples_simples = bijection.inverse_transform(samples)
            argmax_idx = jnp.argmax(samples_simples, axis=-1)
            count = jnp.sum(argmax_idx != 0)
            prob = count / n_samples
            probs_by_k[k].append(float(prob))
            print(f"K={k} error_tol={error_tol}: count(argmax != 1) = {int(count)}")
            print(f"K={k} error_tol={error_tol}: Pr(argmax != 1) = {float(prob):.6f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for k in k_list:
        ax.plot(error_tol_list, probs_by_k[k], marker="o", label=f"K={k}")
    ax.set_xscale("log")
    ax.set_xlabel("error_tol")
    ax.set_ylabel("Pr(argmax != 1)")
    ax.set_title("ILR error probability vs error_tol")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
