import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import math

from matplotlib import rc

rc("text", usetex=True)
rc(
    "text.latex",
    preamble=r"\usepackage{amsmath}\usepackage{amsfonts}\usepackage{amssymb}",
)
# rc("font", family="serif")
rc("mathtext", fontset="cm")


def main() -> None:
    n_samples = 100_000
    alpha_eps_list = (0.5, 0.1, 0.01, 0.001, 0.0001)
    k_list = (2, 4, 8, 16, 32)
    key = jr.PRNGKey(0)

    probs_by_k = {k: [] for k in k_list}

    for k in k_list:
        for alpha_eps in alpha_eps_list:
            alpha = jnp.array([1.0 + alpha_eps] + [alpha_eps] * (k - 1))
            key, subkey = jr.split(key)
            sigma2 = jnp.log(1 + 1 / alpha)
            mu = jnp.log(alpha) - 0.5 * sigma2
            # samples = jr.dirichlet(subkey, alpha, shape=(n_samples,))
            samples = jnp.exp(
                mu + jnp.sqrt(sigma2) * jr.normal(subkey, shape=(n_samples, k))
            )
            argmax_idx = jnp.argmax(samples, axis=-1)
            count = jnp.sum(argmax_idx != 0)
            prob = count / n_samples
            probs_by_k[k].append(float(prob))
            print(f"K={k} alpha_eps={alpha_eps}: count(argmax != 1) = {int(count)}")
            print(f"K={k} alpha_eps={alpha_eps}: Pr(argmax != 1) = {float(prob):.6f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for k in k_list:
        ax.plot(alpha_eps_list, probs_by_k[k], marker="o", label=f"K={k}")

    ax.set_xscale("log")
    # Force a major tick at 1/2 and label it explicitly.
    xticks = list(alpha_eps_list)
    ax.set_xticks(xticks)
    xticklabels: list[str] = []
    for t in xticks:
        if math.isclose(float(t), 0.5, rel_tol=0.0, abs_tol=1e-12):
            xticklabels.append(r"$\frac{1}{2}$")
        else:
            exp = int(round(math.log10(float(t))))
            xticklabels.append(rf"$10^{{{exp}}}$")
    ax.set_xticklabels(xticklabels)
    ax.set_xlabel(r"$\alpha_\varepsilon$", fontsize=25)
    ax.set_ylabel(r"$\Pr(\arg\max \neq c)$", fontsize=20)
    # ax.set_title(r"Dirichlet error probability vs $\alpha_{\varepsilon}$")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    ax.legend(fontsize=16)
    fig.tight_layout()
    plt.savefig("figs/dirichlet_error_probability.png", dpi=300)
    # plt.show()


if __name__ == "__main__":
    main()
