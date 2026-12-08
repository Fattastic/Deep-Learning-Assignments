import argparse
import json
import math
from pathlib import Path
import torch


def ngram_bits(train, val, n, vocab, alpha=1.0):
    # Give every window of n characters one id, like reading the characters as a number in base `vocab`
    def window_ids(data):
        length = data.size(0) - n + 1
        return sum(data[k:k + length] * vocab ** (n - 1 - k) for k in range(n))

    # Count every n-character window in the training data
    counts = torch.zeros(vocab ** n)
    ids = window_ids(train)
    counts.index_add_(0, ids, torch.ones(ids.size(0)))

    # One row per context of n - 1 characters, one column per next character, with add-alpha smoothing
    counts = counts.view(-1, vocab) + alpha                             # (vocab^(n-1), vocab)
    logp = (counts / counts.sum(1, keepdim=True)).log2()

    # Average bits per character on the validation data (the flat index of a window is its context row and next character)
    return -logp.flatten()[window_ids(val)].mean().item()


def main():
    from data_trf import load_toy
    p = argparse.ArgumentParser()
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--ntrain', type=int, default=100_000)
    p.add_argument('--output', type=Path, default=Path('results/language_modeling/baselines.json'))
    a = p.parse_args()

    (train, val), (i2c, c2i) = load_toy(ntrain=a.ntrain, final=False)
    train, val, vocab = train.long(), val.long(), len(i2c)

    # Baseline ladder: each rung sees one more character of context
    results = {'uniform': math.log2(vocab)}
    for n, name in [(1, 'unigram'), (2, 'bigram'), (3, 'trigram')]:
        results[name] = ngram_bits(train, val, n, vocab, a.alpha)

    for name, bits in results.items():
        print(f'{name:8s} {bits:.3f} bits per character')

    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(alpha=a.alpha, ntrain=a.ntrain, bits=results), indent=2))


if __name__ == '__main__':
    main()
