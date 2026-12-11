import math
import torch
from torch.distributions import Normal, kl_divergence
from helpers_4a import log_bernoulli, log_categorical
from models.latent import sample, kl
from models.networks import Encoder, Decoder


def test_sample_shape_and_gradient():
    mu = torch.zeros(4, 3, requires_grad=True)
    log_var = torch.zeros(4, 3, requires_grad=True)
    z = sample(mu, log_var)
    assert z.shape == (4, 3)

    # The reparametrization trick has to let gradients reach both parameters
    z.sum().backward()
    assert mu.grad is not None and log_var.grad is not None


def test_sample_statistics():
    torch.manual_seed(0)
    mu = torch.full((100_000, 1), 2.0)
    log_var = torch.full((100_000, 1), math.log(0.25)) # sigma = 0.5
    z = sample(mu, log_var)
    assert abs(z.mean().item() - 2.0) < 0.01
    assert abs(z.std().item() - 0.5) < 0.01


def test_kl_zero_for_standard_normal():
    assert torch.allclose(kl(torch.zeros(2, 5), torch.zeros(2, 5)), torch.zeros(2))


def test_kl_matches_torch():
    torch.manual_seed(0)
    mu, log_var = torch.randn(8, 5), torch.randn(8, 5)
    q = Normal(mu, torch.exp(0.5 * log_var))
    p = Normal(torch.zeros(8, 5), torch.ones(8, 5))
    assert torch.allclose(kl(mu, log_var), kl_divergence(q, p).sum(dim=1), atol=1e-5)


def test_encoder_shapes():
    mu, log_var = Encoder(latent=7)(torch.rand(4, 1, 28, 28))
    assert mu.shape == (4, 7) and log_var.shape == (4, 7)


def test_bernoulli_decoder():
    p = Decoder(latent=7, dist='bernoulli')(torch.randn(4, 7))
    assert p.shape == (4, 1, 28, 28)
    assert (p > 0).all() and (p < 1).all()


def test_categorical_decoder():
    p = Decoder(latent=7, dist='categorical')(torch.randn(4, 7))
    assert p.shape == (4, 1, 28, 28, 256)
    assert torch.allclose(p.sum(dim=-1), torch.ones(4, 1, 28, 28))


def test_decoder_samples():
    z = torch.randn(4, 7)
    x = Decoder(latent=7, dist='bernoulli').sample(z)
    assert set(x.unique().tolist()) <= {0.0, 1.0}

    x = Decoder(latent=7, dist='categorical').sample(z)
    assert x.shape == (4, 1, 28, 28) and x.min() >= 0 and x.max() <= 255


def test_outputs_fit_gist_helpers():
    # The ELBO (Q6) uses the gist's log-likelihoods, so the decoder outputs must have matching shapes
    z = torch.randn(4, 7)
    x = torch.randint(0, 2, (4, 1, 28, 28)).float()
    assert log_bernoulli(x, Decoder(latent=7)(z), reduction='sum', dim=(1, 2, 3)).shape == (4,)

    x = torch.randint(0, 256, (4, 1, 28, 28))
    p = Decoder(latent=7, dist='categorical')(z)
    assert log_categorical(x, p, reduction='sum', dim=(1, 2, 3, 4)).shape == (4,)
