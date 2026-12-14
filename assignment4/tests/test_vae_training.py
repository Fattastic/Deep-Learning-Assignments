import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from helpers_4a import log_categorical
from models.vae import VAE
from experiments.train_vae import elbo_loss, prepare_images, run_epoch


@pytest.mark.parametrize('dist', ['bernoulli', 'categorical'])
def test_forward_and_samples(dist):
    torch.manual_seed(0)
    model = VAE(latent=3, hidden=8, dist=dist)
    x = torch.rand(2, 1, 28, 28)
    p = model(x)
    expected = (2, 1, 28, 28) + ((256,) if dist == 'categorical' else ())
    assert p.shape == expected
    if dist == 'categorical':
        torch.testing.assert_close(p.sum(-1), torch.ones_like(x))
    images, means = model.sample(3, return_mean=True)
    assert images.shape == means.shape == (3, 1, 28, 28)
    assert 0 <= means.min() <= means.max() <= 1
    assert not images.requires_grad
    assert images.min() >= 0 and images.max() <= (1 if dist == 'bernoulli' else 255)
    if dist == 'bernoulli':
        assert set(images.unique().tolist()) <= {0., 1.}
    else:
        assert images.dtype == torch.long


@pytest.mark.parametrize('dist', ['bernoulli', 'categorical'])
def test_elbo_and_gradients(dist):
    torch.manual_seed(1)
    model = VAE(latent=3, hidden=8, dist=dist)
    x, target = prepare_images(torch.rand(2, 1, 28, 28), dist)
    torch.manual_seed(2)
    loss, rec, div = elbo_loss(model, x, target)
    assert rec.shape == div.shape == (2,)
    assert torch.isfinite(loss) and (div >= 0).all()
    torch.testing.assert_close(loss, (rec + div).mean())
    if dist == 'categorical':
        torch.manual_seed(2)
        p = model(x)
        torch.testing.assert_close(rec, -log_categorical(target, p, reduction='sum', dim=(1, 2, 3, 4)))
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()


def test_training_updates_and_validation_does_not():
    model = VAE(latent=3, hidden=8)
    loader = DataLoader(TensorDataset(torch.rand(5, 1, 28, 28), torch.zeros(5)), batch_size=3)
    before = [p.detach().clone() for p in model.parameters()]
    result = run_epoch(model, loader, 'cpu', torch.optim.Adam(model.parameters()))
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), before))
    assert abs(result['loss'] - result['reconstruction'] - result['kl']) < 1e-3
    before = [p.detach().clone() for p in model.parameters()]
    val = run_epoch(model, loader, 'cpu')
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before))
    assert abs(val['loss'] - val['reconstruction'] - val['kl']) < 1e-3
