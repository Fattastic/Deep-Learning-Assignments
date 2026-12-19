"""Q5: combine the shared encoder, decoder and latent helpers."""
import torch
from torch import nn
from models.networks import Encoder, Decoder
from models.latent import sample as sample_latent, kl


class VAE(nn.Module):
    def __init__(self, latent=20, hidden=300, dist='bernoulli'):
        super().__init__()
        self.latent = latent
        self.dist = dist
        self.encoder = Encoder(latent, hidden)
        self.decoder = Decoder(latent, hidden, dist)

    def forward(self, x, return_stats=False):
        """x: normalized images; return decoder probabilities (and optional posterior stats)."""
        mu, log_var = self.encoder(x)
        probs = self.decoder(sample_latent(mu, log_var))
        return (probs, mu, log_var) if return_stats else probs

    def prior_kl(self, mu, log_var):
        """One KL per image; overridable for the Q9 prior."""
        return kl(mu, log_var)

    def sample_prior(self, n):
        ref = next(self.parameters())
        return torch.randn(n, self.latent, device=ref.device, dtype=ref.dtype)

    def draw(self, probs):
        if self.dist == 'bernoulli':
            return torch.bernoulli(probs)
        return torch.distributions.Categorical(probs=probs).sample()

    def mean_image(self, probs):
        if self.dist == 'bernoulli':
            return probs
        levels = torch.arange(256, device=probs.device, dtype=probs.dtype) / 255
        return (probs * levels).sum(-1)

    @torch.no_grad()
    def sample(self, n=16, return_mean=False):
        """Sample z from the prior, then pixels from p(x|z); categorical samples are 0..255."""
        probs = self.decoder(self.sample_prior(n))
        images = self.draw(probs)
        return (images, self.mean_image(probs)) if return_mean else images


class VAEMultivarPrior(VAE):
    """Diagonal variational posterior with a fixed, correlated Gaussian prior."""
    def __init__(self, latent=2, hidden=300, dist='bernoulli', mean=(1., -1.), cov=((2.0, 1.0), (1.0, 1.0))):
        super().__init__(latent, hidden, dist)
        m = torch.as_tensor(mean, dtype=torch.get_default_dtype())
        covariance = torch.as_tensor(cov, dtype=m.dtype)
        if m.shape != (latent,) or covariance.shape != (latent, latent):
            raise ValueError('Prior mean and covariance must match latent dimension')
        if not torch.isfinite(m).all() or not torch.isfinite(covariance).all():
            raise ValueError('Prior parameters must be finite')
        if not torch.allclose(covariance, covariance.T):
            raise ValueError('Prior covariance must be symmetric')
        L = torch.linalg.cholesky(covariance)
        self.register_buffer('prior_mean', m)
        self.register_buffer('prior_L', L)
        self.register_buffer('prior_Sinv', torch.cholesky_inverse(L))
        self.register_buffer('prior_logdet', 2 * L.diagonal().log().sum())

    def prior_kl(self, mu, log_var):
        d = mu - self.prior_mean
        trace = (log_var.exp() * self.prior_Sinv.diagonal()).sum(-1)
        maha = ((d @ self.prior_Sinv) * d).sum(-1)
        return 0.5 * (trace + maha - self.latent + self.prior_logdet - log_var.sum(-1))

    def sample_prior(self, n):
        eps = super().sample_prior(n)
        return self.prior_mean + eps @ self.prior_L.T
