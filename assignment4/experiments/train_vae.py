"""Q6/Q7: reproducible MNIST training, held-out validation and figures."""
import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import torch
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from helpers_4a import EPS, log_bernoulli
from models.vae import VAE, VAEMultivarPrior
from experiments.devices import default_device


def prepare_images(x, dist):
    # A Bernoulli observation must be binary; categorical preserves the 256 gray levels.
    if dist == 'bernoulli':
        return (x >= 0.5).float(), (x >= 0.5).float()
    target = (255 * x).round().long()
    return target.float() / 255, target


def elbo_loss(model, x, target):
    probs, mu, log_var = model(x, return_stats=True)
    if model.dist == 'bernoulli':
        log_px = log_bernoulli(target, probs, reduction='sum', dim=(1, 2, 3))
    else:
        # Same selected-class log probability as log_categorical, without a huge one-hot tensor.
        selected = probs.gather(-1, target.long().unsqueeze(-1)).squeeze(-1)
        log_px = selected.clamp(EPS, 1 - EPS).log().sum(dim=(1, 2, 3))
    reconstruction = -log_px
    divergence = model.prior_kl(mu, log_var)
    return (reconstruction + divergence).mean(), reconstruction, divergence


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(3, dtype=torch.float64)
    count = 0
    with torch.set_grad_enabled(training):
        for images, _ in loader:
            x, target = prepare_images(images.to(device), model.dist)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, rec, div = elbo_loss(model, x, target)
            if training:
                loss.backward()
                optimizer.step()
            totals += torch.tensor([loss.item() * len(x), rec.detach().sum().item(),
                                    div.detach().sum().item()], dtype=torch.float64)
            count += len(x)
    return dict(zip(('loss', 'reconstruction', 'kl'), (totals / count).tolist()))


def make_loaders(data, batch_size, seed):
    dataset = MNIST(data, train=True, download=True, transform=ToTensor())
    train, val = random_split(dataset, [55000, 5000], generator=torch.Generator().manual_seed(seed))
    return (DataLoader(train, batch_size=batch_size, shuffle=True,
                       generator=torch.Generator().manual_seed(seed)),
            DataLoader(val, batch_size=batch_size, shuffle=False))


def save_figure(fig, path):
    for ext in ('png', 'pdf'):
        fig.savefig(path.with_suffix('.' + ext), dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_losses(history, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, metric, title in zip(axes, ('loss', 'reconstruction', 'kl'),
                                 ('Negative ELBO', 'Reconstruction NLL', 'KL divergence')):
        for split in ('train', 'val'):
            ax.plot([h['epoch'] for h in history], [h[f'{split}_{metric}'] for h in history],
                    label=split, marker='o', markersize=3)
        ax.set(xlabel='Epoch', ylabel='Nats / image', title=title)
        ax.legend(); ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(fig, output / 'loss_curves')


@torch.no_grad()
def plot_images(model, loader, device, output):
    model.eval()
    images, _ = next(iter(loader))
    x, _ = prepare_images(images[:10].to(device), model.dist)
    probs = model(x)
    sampled = model.draw(probs)
    generated, generated_mean = model.sample(10, return_mean=True)
    if model.dist == 'categorical':
        sampled, generated = sampled / 255, generated / 255
    for name, rows in [('reconstructions', [('Original', x), ('Mean', model.mean_image(probs)),
                                            ('Sample', sampled)]),
                       ('prior_samples', [('Mean', generated_mean), ('Sample', generated)])]:
        fig, axes = plt.subplots(len(rows), len(x), figsize=(11, 1.45 * len(rows)), squeeze=False)
        for r, (label, batch) in enumerate(rows):
            for i, image in enumerate(batch.detach().cpu()):
                ax = axes[r, i]
                ax.imshow(image.squeeze(), cmap='gray', vmin=0, vmax=1)
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_ylabel(label)
        fig.tight_layout()
        save_figure(fig, output / name)

#for q8
@torch.no_grad()
def encode_dataset(model, loader, device):
    """Return posterior means, labels and images for every item in the loader."""
    model.eval()
    mus, labels, imgs = [], [], []
    for images, y in loader:
        x, _ = prepare_images(images.to(device), model.dist)
        mu, _ = model.encoder(x)
        mus.append(mu.cpu()); labels.append(y); imgs.append(x.cpu())
    return torch.cat(mus).numpy(), torch.cat(labels).numpy(), torch.cat(imgs)

def plot_latent(model, loader, device, output, n_images=250, name='latent', plot_limit=None):
    mu, labels, imgs = encode_dataset(model, loader, device)

    # A common symmetric plotting range enables a fair visual comparison.
    # Fall back to an equal aspect ratio rather than silently clip outliers.
    if plot_limit is not None and abs(mu).max() > plot_limit:
        warnings.warn('Requested latent plot limit excludes points; using automatic limits.')
        plot_limit = None

    def format_axes(ax):
        ax.set_aspect('equal', adjustable='box')
        if plot_limit is not None:
            ax.set(xlim=(-plot_limit, plot_limit), ylim=(-plot_limit, plot_limit))

    # Latent space scatter
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sc = ax.scatter(mu[:, 0], mu[:, 1], c=labels, cmap='tab10', s=4, alpha=0.7)
    fig.colorbar(sc, ax=ax, ticks=range(10), label='Digit')
    ax.set(xlabel='$z_1$', ylabel='$z_2$', title='Latent space')
    format_axes(ax)
    save_figure(fig, output / f'{name}_scatter')

    #images at points
    idx = torch.randperm(len(mu), generator=torch.Generator().manual_seed(0))[:n_images]
    cmap = plt.get_cmap('tab10')
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(mu[idx, 0], mu[idx, 1], s=0)  # invisible points, just to set the axis limits
    for i in idx.tolist():
        box = OffsetImage(imgs[i].squeeze().numpy(), cmap='gray_r', zoom=0.7)
        ax.add_artist(AnnotationBbox(box, (mu[i, 0], mu[i, 1]), frameon=True, pad=0.1,
                                     bboxprops=dict(edgecolor=cmap(int(labels[i])), linewidth=1.2)))
    ax.margins(0.08)
    ax.set(xlabel='$z_1$', ylabel='$z_2$', title=f'Latent space - {n_images} images')
    format_axes(ax)
    save_figure(fig, output / f'{name}_images')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dist', choices=['bernoulli', 'categorical'], default='bernoulli')
    p.add_argument('--latent', type=int, default=20)
    p.add_argument('--hidden', type=int, default=300)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default=default_device())
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, default=Path('results/q5_q9'))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--prior', choices=['standard', 'gaussian'], default='standard')
    p.add_argument('--latent-plot-limit', type=float, default=None,
                   help='Common symmetric axis limit for 2D latent plots (e.g. 7)')
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.latent, a.hidden, a.threads) < 1 or a.lr <= 0:
        p.error('Positive epochs, batch size, latent size, hidden size, threads and learning rate required')

    if a.prior == 'gaussian' and a.latent != 2:
        p.error('Gaussian prior requires latent dimension 2')
    if a.latent_plot_limit is not None and a.latent_plot_limit <= 0:
        p.error('Latent plot limit must be positive')
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    tag = '' if a.prior == 'standard' else f'_{a.prior}'
    output = a.output / f'{a.dist}_z{a.latent}{tag}_seed{a.seed}'
    output.mkdir(parents=True, exist_ok=True)
    train, val = make_loaders(a.data, a.batch_size, a.seed)
    if a.prior == 'gaussian':
        model = VAEMultivarPrior(a.latent, a.hidden, a.dist).to(a.device)
    else:
        model = VAE(a.latent, a.hidden, a.dist).to(a.device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    history, best = [], float('inf')
    for epoch in range(1, a.epochs + 1):
        tr = run_epoch(model, train, a.device, opt)
        va = run_epoch(model, val, a.device)
        row = {'epoch': epoch, **{f'train_{k}': v for k, v in tr.items()},
               **{f'val_{k}': v for k, v in va.items()}}
        history.append(row)
        print(json.dumps(row), flush=True)
        if va['loss'] < best:
            best = va['loss']
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'latent': a.latent,
                        'hidden': a.hidden, 'dist': a.dist}, output / 'best.pt')
        with (output / 'history.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader(); writer.writerows(history)
    checkpoint = torch.load(output / 'best.pt', map_location=a.device, weights_only=True)
    model.load_state_dict(checkpoint['model'])
    plot_losses(history, output)
    torch.manual_seed(a.seed + 1)
    plot_images(model, val, a.device, output)
    if a.latent == 2: #q8
        plot_latent(model, val, a.device, output, plot_limit=a.latent_plot_limit)
    summary = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
               'dataset': 'MNIST', 'train_size': len(train.dataset), 'validation_size': len(val.dataset),
               'best_epoch': checkpoint['epoch'], 'best': history[checkpoint['epoch'] - 1],
               'first': history[0], 'last': history[-1], 'torch_version': torch.__version__}
    if a.prior == 'gaussian':
        L = model.prior_L.detach().cpu()
        summary['prior_parameters'] = {
            'mean': model.prior_mean.detach().cpu().tolist(),
            'covariance': (L @ L.T).tolist()
        }
    else:
        summary['prior_parameters'] = {'mean': [0.0] * a.latent, 'covariance': 'identity'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Results saved in {output}', flush=True)


if __name__ == '__main__':
    main()
