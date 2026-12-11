import torch


def sample(mu, log_var):
    # Reparametrization trick: z = mu + sigma * eps with eps ~ N(0, I), so the randomness sits in eps
    # and gradients can flow back into mu and log_var
    sigma = torch.exp(0.5 * log_var) # (b, latent), since log sigma^2 / 2 = log sigma
    eps = torch.randn_like(mu)       # (b, latent)
    return mu + sigma * eps          # (b, latent)


def kl(mu, log_var):
    # Closed-form KL(N(mu, sigma^2) || N(0, I)) for a diagonal Gaussian (Kingma & Welling, appendix B)
    # Summed over the latent dimensions, one value per instance
    return 0.5 * (mu.pow(2) + log_var.exp() - log_var - 1).sum(dim=1) # (b,)
