import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    # Deterministic map from a batch of images to the parameters of a diagonal Gaussian on the latent space
    def __init__(self, latent=20, hidden=300):
        super().__init__()
        self.hidden = nn.Linear(28 * 28, hidden)
        self.out = nn.Linear(hidden, 2 * latent)

    def forward(self, x):
        # Expects floats in [0, 1], so categorical data (0 to 255) should be divided by 255 first
        x = x.reshape(x.size(0), -1) # (b, 1, 28, 28) -> (b, 784)
        h = F.relu(self.hidden(x))   # (b, hidden)

        # One linear layer gives both the means and the log variances
        mu, log_var = self.out(h).chunk(2, dim=1) # (b, latent) each
        return mu, log_var


class Decoder(nn.Module):
    # Deterministic map from latent vectors to the parameters of a distribution over images
    def __init__(self, latent=20, hidden=300, dist='bernoulli', features=16):
        super().__init__()
        self.dist = dist
        self.features = features
        self.hidden = nn.Linear(latent, hidden)

        if dist == 'bernoulli':
            # One probability per pixel
            self.out = nn.Linear(hidden, 28 * 28)
        elif dist == 'categorical':
            # A small feature vector per pixel, then one layer shared by all pixels gives the 256 grey values.
            # A direct hidden -> 28*28*256 layer would need about 60M weights
            self.out = nn.Linear(hidden, 28 * 28 * features)
            self.pixel = nn.Linear(features, 256)
        else:
            raise ValueError(f'Unknown output distribution: {dist}')

    def forward(self, z):
        h = F.relu(self.hidden(z)) # (b, hidden)

        if self.dist == 'bernoulli':
            p = torch.sigmoid(self.out(h)) # (b, 784)
            return p.view(-1, 1, 28, 28)   # (b, 1, 28, 28)

        f = F.relu(self.out(h)).view(-1, 1, 28, 28, self.features) # (b, 1, 28, 28, features)
        return F.softmax(self.pixel(f), dim=-1)                    # (b, 1, 28, 28, 256), grey values last

    def sample(self, z):
        # Samples images from the output distribution instead of returning its parameters
        p = self(z)
        if self.dist == 'bernoulli':
            return torch.bernoulli(p)                            # (b, 1, 28, 28), values 0 or 1
        return torch.distributions.Categorical(probs=p).sample() # (b, 1, 28, 28), values 0 to 255
