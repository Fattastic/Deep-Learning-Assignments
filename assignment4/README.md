# Assignment 4A — Variational Auto-Encoders (Group 56)

## Setup

From `assignment4/`, install PyTorch and torchvision for your hardware
([installation guide](https://pytorch.org/get-started/locally/)), then install
the remaining requirements with `python -m pip install -r requirements.txt`.
The supplied lecturer helper functions are in `helpers_4a.py`
([original gist](https://gist.github.com/pbloem/4cf75f8947406ff288524835f9092421)).
The MNIST dataset is downloaded automatically; do not commit data or checkpoints.

## Architecture and ownership

| Component | Questions | Responsibility |
|---|---|---|
| `models/networks.py`, `models/latent.py`, `experiments/q1_samples.py` | 1–4 | Isabela |
| `models/vae.py` (VAE), `experiments/train_vae.py` (ELBO/training) | 5–7 | Ahmed |
| 2D latent plots and `VAEMultivarPrior` | 8–9 | Eryn |

The encoder accepts normalized images of shape (B, 1, 28, 28) and returns
posterior means and log variances of shape (B, latent). The Bernoulli decoder
returns (B, 1, 28, 28); the categorical decoder returns (B, 1, 28, 28, 256).
Both reconstruction NLL and KL retain the batch dimension until the final mean.

## Reproduction

Run all commands from `assignment4/`. The default device is CUDA, MPS or CPU
in that order; override with `--device cpu`, `--device cuda` or `--device mps`.

```bash
python -m pytest -q
python -m experiments.q1_samples --seed 0
python -m experiments.train_vae --dist bernoulli --latent 20 --epochs 20 --batch-size 128 --seed 42
python -m experiments.train_vae --dist categorical --latent 20 --epochs 20 --batch-size 64 --seed 42
python -m experiments.train_vae --dist bernoulli --latent 2 --prior standard --epochs 20 --batch-size 128 --seed 42
python -m experiments.train_vae --dist bernoulli --latent 2 --prior gaussian --epochs 20 --batch-size 128 --seed 42
```

All training runs use a seeded 55,000/5,000 MNIST training/validation split,
300 hidden units, Adam with learning rate 0.001, and best validation checkpoint
selection. Q8 and Q9 plot the posterior means of all validation images with
ground-truth labels; the image plot uses a fixed random subset of 250 images.
Q9 uses prior mean (1, -1) and covariance [[2, 1], [1, 1]]; the encoder
posterior remains diagonal. Add `--latent-plot-limit 7` to both 2D commands
to produce equal-scale, common-axis plots for future comparisons. The
committed report figures are the original experiment outputs (auto-scaled).

The script writes `history.csv`, `summary.json`, `best.pt` and PDF/PNG figures
under `results/q5_q9/<dist>_z<latent>[_gaussian]_seed<seed>/`.
Use `--output results/new_runs` if you want to keep the archived results intact.
Q1 outputs are in `results/figures/`. New summaries include prior parameters.

## Recorded results

All four runs used seed 42 and achieved their lowest validation loss at
epoch 20; losses are negative ELBO in nats/image.

| Run | Validation NLL | Validation KL | Validation loss | Environment |
|---|---:|---:|---:|---|
| Q7 Bernoulli, z=20 | 57.8593 | 30.3314 | 88.1907 | CUDA, PyTorch 2.11.0+cu128 |
| Q7 Categorical, z=20 | 647.8719 | 42.6496 | 690.5215 | CUDA, PyTorch 2.11.0+cu128 |
| Q8 Bernoulli, z=2 standard | 142.2297 | 6.2426 | 148.4723 | MPS, PyTorch 2.7.1 |
| Q9 Bernoulli, z=2 Gaussian | 143.0921 | 6.2648 | 149.3569 | MPS, PyTorch 2.7.1 |

The first two models have different observation spaces and their absolute
losses are not directly comparable. The Q8/Q9 results are from one seed,
so the small difference does not establish a general advantage of either prior.
The original histories and figures are preserved. Reproduction can vary
across devices and PyTorch versions.

The historical CPU verification passed 14 tests
([run](https://github.com/Fattastic/Deep-Learning-Assignments/actions/runs/49191428027)).
The current suite additionally includes seven Q9 checks (KL against PyTorch,
identity-prior limit, sampling moments, gradient flow and invalid inputs).
All 21 tests passed on CPU (3.54 s) at commit `b7e5437` in the [verified GitHub Actions run](https://github.com/Fattastic/Deep-Learning-Assignments/actions/runs/50506253889). Use `python -m pytest -q` for current verification.

The full report source is `report/main.tex`. From `assignment4/`, compile it twice with `pdflatex report/main.tex` or use the supplied Overleaf archive with the same source and figures.
