# Simplex-to-Euclidean Bijection for Conjugate and Calibrated Multiclass Gaussian Process Classification

Code for the paper [*Simplex-to-Euclidean Bijection for Conjugate and Calibrated Multiclass Gaussian Process Classification*](https://arxiv.org/pdf/2603.16621), accepted at UAI 2026.

<img src="assets/lik.001.jpeg" width="600">


## Setup

We used Python `3.13.11`.

The GP models are implemented with [GPyTorch](https://github.com/cornellius-gp/gpytorch), and JAX is used for dataset loading, `kmeans++` inducing-point selection, and evaluation metrics.

The complete list of dependencies is provided in `requirements.txt`.

 
## Running Experiments

All experiments are launched through `main.py`. Arguments are passed via the CLI (see `gpilr/main.py` for the full set of options).

Running a script writes a `metrics.json` file (including Accuracy, discrete negative log-likelihood / NLL, and expected calibration error / ECE) to the directory specified by `--log-root`.

### Models (`--model`)

| Model | Type | Description | Reference |
|---|---|---|---|
| `gpd` | Conjugate | Dirichlet-based GP classifier | [Milios et al., *Dirichlet-based Gaussian Processes for Large-scale Calibrated Classification* (arXiv:1805.10915)](https://arxiv.org/abs/1805.10915) |
| `sgpd` | Sparse GPD | Sparse Dirichlet-based GP classifier | [Milios et al. (arXiv:1805.10915)](https://arxiv.org/abs/1805.10915) |
| `gpc` | Sparse VI | Scalable variational GP classification (softmax / Bernoulli likelihood) | [Hensman et al., *Scalable Variational Gaussian Process Classification* (arXiv:1411.2005)](https://arxiv.org/abs/1411.2005) |
| `ilr` | Conjugate (ours) | ILR-target GP classifier using the simplex-to-Euclidean bijection | This paper |
| `silr` | Sparse  (ours) | Sparse ILR-target GP classifier | This paper |
| `gpc_ilr` | Sparse VI (ours) | ILR-link sparse variational GP classifier | This paper |

For our methods (`ilr`, `silr`), `--lam` controls the interpolation, and `--sigma-error-tol` is the value of $\varepsilon$ (probability of misclasification) used in the bound for $\sigma$ in Proposition 1 of the paper (as implemented in the training code).

### Experiments (`--experiment`)

The available experiments are selected with `--experiment` and are detailed below. We provide example commands for running our method on the experiments considered in the paper.

### Toy

The toy experiment uses `K=3` classes. `--dataset-sigma` controls the overlap in the covariates:

- For `--dataset-sigma=-0.1`, classes are well-separated and a calibrated model should produce probabilities close to `1`.
- For `--dataset-sigma=0.7`, classes strongly overlap and a calibrated model should produce probabilities close to `1/3`.

Passing `--no-noise-free` includes likelihood noise in predictions. Use this to replicate the experiment **When does GPD break down?**.

```bash
python gpilr/main.py \
  	--experiment toy \
  	--model ilr \
  	--dataset-sigma 0.1 \
  	--sigma-error-tol 1e-06 \
  	--lam 0.9 \
	--seed 1 \
	--log-root logs/toy/ilr/sigma_0p1/lam_0p9/seed_1
```

### UCI Benchmarks (Conjugate models)

Conjugate models: `gpd`, `ilr`

Supported experiments: `uci_wine`, `uci_glass`, `uci_thyroid`

```bash
python gpilr/main.py \
	--experiment uci_glass \
	--model ilr \
	--lam 0.9999 \
	--sigma-error-tol 1e-06 \
	--learning-rate 0.01 \
	--num-train-iters 1000 \
	--normalization one_variance \
	--seed 1 \
	--log-root logs/uci/uci_glass/ilr/one_variance/lam_0p9999/lr_1e-02/seed_1
```


### UCI Benchmarks (Sparse / VI)

Sparse / VI models: `sgpd`, `gpc`, `silr`, `gpc_ilr`

Supported experiments: `uci_eeg`, `uci_htru2`, `uci_magic`, `uci_miniboo`, `uci_drive`, `uci_letter`, `uci_mocap`.

The number of inducing points is set with `--num-inducing`. Inducing points are selected with `kmeans++` by default (see Appendix B of the paper for the values used per experiment).


```bash
python gpilr/main.py \
	--experiment uci_eeg \
	--model silr \
	--num-inducing 200 \
	--lam 0.99 \
	--sigma-error-tol 1e-06 \
	--learning-rate 0.001 \
	--num-train-iters 1000 \
	--normalization one_variance \
	--seed 1 \
	--log-root logs/uci/uci_eeg/silr/one_variance/lam_0p99/lr_1e-03/seed_1
```



### Scaling

The scaling experiment takes the number of classes as input via `--dataset-num-classes`.

Supported models: `gpd`, `gpc`, `ilr`, `gpc_ilr` (for `gpc`, the paper setting uses 128 inducing points).

```bash
python gpilr/main.py \
  --experiment scaling \
  --model ilr \
  --dataset-num-classes 16 \
  --sigma-error-tol 1e-06 \
  --lam 0.99 \
  --seed 1 \
  --log-root logs/scaling/ilr/16/tol_1e-06/lam_0p99/seed_1
```

### Generating Figure 1

To reproduce the first figure shown in the paper, run the following commands
```bash
python gpilr/scripts/visualization/data.py
python gpilr/scripts/visualization/likelihood.py
python gpilr/scripts/visualization/posterior.py
```
