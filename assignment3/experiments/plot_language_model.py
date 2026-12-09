import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 13})


def load(path):
    return json.loads(Path(path).read_text())


def plot_loss(run, baselines, path):
    train = run['history']
    val = run['validation']
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot([h['batch'] for h in train], [h['train_bits'] for h in train], label='Training loss (average over 100 batches)')
    ax.plot([v['batch'] for v in val], [v['val_bits'] for v in val], 'o-', label='Validation loss (last position)')

    # Baselines as horizontal reference lines
    for name, style in [('uniform', ':'), ('bigram', '-.'), ('trigram', '--')]:
        ax.axhline(baselines[name], ls=style, c='grey', lw=1.2)
        ax.text(train[-1]['batch'] * 0.45, baselines[name] * 1.06, f'{name} baseline', fontsize=11, color='grey')

    # Log scale, since the training loss ends two orders of magnitude below where it starts
    ax.set_yscale('log')
    ax.set_xlabel('Batch')
    ax.set_ylabel('Bits per character (log scale)')
    ax.legend(loc='center right')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix('.pdf'))  # Vector version for the report
    plt.close(fig)


def plot_grad_norm(run, clip, path):
    train = run['history']
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot([h['batch'] for h in train], [h['grad_norm'] for h in train], c='tab:orange', label='Gradient norm (before clipping)')
    ax.axhline(clip, ls='--', c='grey', lw=1.2, label=f'Clipping threshold ({clip})')
    ax.set_xlabel('Batch')
    ax.set_ylabel('Gradient norm')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix('.pdf'))  # Vector version for the report
    plt.close(fig)


def plot_validation(runs, baselines, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, run in runs:
        val = [v for v in run['validation'] if v['batch'] > 0]
        ax.plot([v['batch'] for v in val], [v['val_bits'] for v in val], 'o-', label=label)
    ax.axhline(baselines['trigram'], ls='--', c='grey', lw=1.2, label='Trigram baseline')
    ax.set_xlabel('Batch')
    ax.set_ylabel('Validation bits per character')
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix('.pdf'))  # Vector version for the report
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, default=Path('results/language_modeling'))
    a = p.parse_args()

    out = a.results / 'figures'
    out.mkdir(exist_ok=True)
    baselines = load(a.results / 'baselines.json')['bits']
    q13 = load(a.results / 'q13' / 'metrics.json')

    plot_loss(q13, baselines, out / 'q13_loss.png')
    plot_grad_norm(q13, q13['config']['clip'], out / 'q13_grad_norm.png')

    # Validation curves of every finished run, for Q14
    runs = [('Q13: lr 3e-4, 100k characters', q13)]
    for folder, label in [('q14_100k', 'Q14 first run: lr 6e-4, 100k characters'),
                          ('q14_10m', 'Q14: lr 3e-4, 10M characters')]:
        if (a.results / folder / 'metrics.json').exists():
            runs.append((label, load(a.results / folder / 'metrics.json')))
    plot_validation(runs, baselines, out / 'q14_validation.png')
    if (a.results / 'q14_10m' / 'metrics.json').exists():
        plot_loss(load(a.results / 'q14_10m' / 'metrics.json'),
                  load(a.results / 'baselines_10m.json')['bits'],
                  out / 'q14_10m_loss.png')


if __name__ == '__main__':
    main()
