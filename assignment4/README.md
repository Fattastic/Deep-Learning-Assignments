# Assignment 4A — Variational Auto-Encoders

## Setup
From this directory, install PyTorch for your hardware (https://pytorch.org/get-started/locally/), then run `python -m pip install -r requirements.txt`.
`helpers_4a.py` is the lecturer's helper gist (original: https://gist.github.com/pbloem/4cf75f8947406ff288524835f9092421). Do not commit downloaded data.

## Architecture and ownership

| Component | Questions | Responsibility |
|---|---|---|
| models/networks.py (Encoder, Decoder), models/latent.py (sample, kl), experiments/q1_samples.py | 1–4 | Isabela |
| VAE module, ELBO training loop, training runs | 5–7 | Ahmed |
| 2D latent space, multivariate Gaussian prior | 8–9 | Eryn |

Shared interfaces: images are (B, 1, 28, 28) and the encoder expects floats in [0, 1]. The encoder returns `mu, log_var`, each (B, latent); `sample` returns z (B, latent) and `kl` one KL to N(0, I) per instance (B,). The Bernoulli decoder returns pixel probabilities (B, 1, 28, 28) and the categorical decoder probabilities over the 256 gray values (B, 1, 28, 28, 256), matching `log_bernoulli` and `log_categorical` in `helpers_4a.py`. Use one hidden layer of 300 units and latent size 20 (latent size 2 for Q8).

## Running
From assignment4: `python -m pytest` for the tests, `python -m experiments.q1_samples` for the Q1 figures, and `python -m experiments.speed_test` to time one training batch on your device (picks CUDA, then MPS, then CPU).

## Q5–7: VAE training (Ahmed)

Run from `assignment4`:
```bash
python -m pytest
python -m experiments.train_vae --dist bernoulli --epochs 20 --seed 42
# Optional grayscale likelihood (more compute/memory):
python -m experiments.train_vae --dist categorical --epochs 20 --batch-size 64 --seed 42
# Reuse for Q8:
python -m experiments.train_vae --latent 2 --epochs 20 --seed 42
```

The script uses a deterministic 55,000/5,000 MNIST training/validation split, Adam, 300 hidden units and latent dimension 20 by default. It records per-image negative ELBO, reconstruction NLL and KL, saves the best validation checkpoint, and produces loss curves, held-out reconstructions and prior samples as PNG/PDF. Files are in `results/q5_q7/<dist>_z<latent>_seed<seed>/` (history.csv, summary.json, best.pt and figures). Do not commit downloaded data or model checkpoints; figures and numerical results may be committed. The report fragment is `report/q5_q7.tex` (requires amsmath, listings, graphicx); includes the measured Bernoulli metrics and discussion. The Q9 implementation can subclass VAE and override `prior_kl` and `sample_prior` without changing the training loop.

Status: Q5–7 implemented; 14 tests passed in GitHub Actions and the 20-epoch Bernoulli MNIST run completed (CPU, seed 42). Best validation negative ELBO: 88.0834 nats/image at epoch 19. Metrics and all three PNG/PDF figure pairs are committed. The categorical likelihood is implemented and tested; its training run is optional. Provenance: https://github.com/Fattastic/Deep-Learning-Assignments/actions/runs/49191428027
