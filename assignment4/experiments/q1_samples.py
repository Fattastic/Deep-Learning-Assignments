import argparse
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from models.networks import Decoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--latent', type=int, default=20)
    p.add_argument('--hidden', type=int, default=300)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', type=Path, default=Path('results/figures'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)

    for dist in ['bernoulli', 'categorical']:
        decoder = Decoder(a.latent, a.hidden, dist)     # Uninitialized, so no training at all
        z = torch.randn(a.n, a.latent)                  # Random input from the standard normal prior

        with torch.no_grad():
            probs = decoder(z)
            x = decoder.sample(z) # Random output from the decoder's distribution

        # Mean image of each output distribution, scaled to [0, 1]
        if dist == 'bernoulli':
            mean = probs
        else:
            mean = (probs * torch.arange(256)).sum(dim=-1) / 255
            x = x / 255

        print(f'{dist}: probability range [{probs.min().item():.6f}, '
              f'{probs.max().item():.6f}], mean {probs.mean().item():.6f}')
        if dist == 'categorical':
            print(f'Expected gray-level range [{(mean.min()*255).item():.3f}, '
                  f'{(mean.max()*255).item():.3f}]')

        fig, axes = plt.subplots(2, a.n, figsize=(a.n * 1.2, 2.6))
        for i in range(a.n):
            for row, images in enumerate([mean, x]):
                axes[row, i].imshow(images[i, 0], cmap='gray', vmin=0, vmax=1)
                axes[row, i].axis('off')
        axes[0, 0].set_title('mean', loc='left', fontsize=9)
        axes[1, 0].set_title('sample', loc='left', fontsize=9)
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(a.output / f'q1_{dist}.{ext}', dpi=200)
        plt.close(fig)
        print(f'Saved {a.output}/q1_{dist}.png')


if __name__ == '__main__':
    main()
