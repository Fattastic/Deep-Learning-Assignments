"""Independent checks for Q9's correlated Gaussian prior."""
import pytest
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from models.latent import kl
from models.vae import VAEMultivarPrior
from experiments.train_vae import elbo_loss, prepare_images


def test_correlated_kl_matches_torch():
    torch.manual_seed(7)
    model = VAEMultivarPrior(hidden=8).double()
    mu = torch.randn(17, 2, dtype=torch.float64, requires_grad=True)
    log_var = torch.randn(17, 2, dtype=torch.float64, requires_grad=True)
    q = MultivariateNormal(mu, covariance_matrix=torch.diag_embed(log_var.exp()))
    prior = MultivariateNormal(model.prior_mean, scale_tril=model.prior_L)
    actual = model.prior_kl(mu, log_var)
    # Buffers were constructed in float32 before conversion to double.
    torch.testing.assert_close(actual, kl_divergence(q, prior), atol=2e-6, rtol=2e-6)
    assert actual.shape == (17,)
    assert (actual >= 0).all()
    actual.mean().backward()
    assert torch.isfinite(mu.grad).all() and torch.isfinite(log_var.grad).all()


def test_identity_prior_reduces_to_standard_kl():
    model = VAEMultivarPrior(hidden=8, mean=(0., 0.), cov=((1., 0.), (0., 1.)))
    torch.manual_seed(12)
    mu, log_var = torch.randn(13, 2), torch.randn(13, 2)
    torch.testing.assert_close(model.prior_kl(mu, log_var), kl(mu, log_var))


def test_prior_sample_mean_and_covariance():
    torch.manual_seed(19)
    model = VAEMultivarPrior(hidden=8)
    draws = model.sample_prior(50_000)
    assert draws.shape == (50_000, 2)
    torch.testing.assert_close(draws.mean(0), torch.tensor([1., -1.]), atol=.025, rtol=0)
    torch.testing.assert_close(torch.cov(draws.T), torch.tensor([[2., 1.], [1., 1.]]),
                               atol=.05, rtol=0)


def test_gaussian_prior_training_and_generation():
    torch.manual_seed(23)
    model = VAEMultivarPrior(hidden=8)
    x, target = prepare_images(torch.rand(3, 1, 28, 28), model.dist)
    loss, rec, div = elbo_loss(model, x, target)
    assert rec.shape == div.shape == (3,)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    images = model.sample(4)
    assert images.shape == (4, 1, 28, 28)
    assert set(images.unique().tolist()) <= {0., 1.}


@pytest.mark.parametrize('kwargs', [
    {'mean': (0., 0., 0.)},
    {'cov': ((1., 1.), (0., 1.))},
    {'mean': (float('nan'), 0.)},
])
def test_invalid_prior_parameters(kwargs):
    with pytest.raises(ValueError):
        VAEMultivarPrior(hidden=8, **kwargs)
