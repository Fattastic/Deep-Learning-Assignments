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
