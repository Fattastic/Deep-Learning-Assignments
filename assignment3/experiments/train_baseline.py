import argparse
import json
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from datasets.batching import batches
from models.baseline import Baseline
from models.attention import SimpleAttention, FullSelfAttention


def evaluate(model, xs, ys, size, pad, device):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for x, y in batches(xs, ys, size, pad, device):
            correct += (model(x).argmax(-1) == y).sum().item()
            total += y.numel()
    return correct / total


def main():
    from data_trf import load_imdb, load_imdb_synth, load_xor
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=150, choices=range(1, 151)) #updated epochs to go upto 150 fpr Q5
    p.add_argument('--lr', type=float, default=.003)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--datasets', nargs='+', choices=['imdb', 'synth', 'xor'], default=['imdb', 'synth', 'xor'])
    p.add_argument('--output', type=Path, default=Path('results/classification/baseline'))
    p.add_argument('--model', choices=['baseline', 'simple', 'self'], default='baseline') #Q5 
    p.add_argument('--pools', nargs='+', default=['mean', 'max', 'select']) #Q5
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.datasets:
        loader = {'imdb': load_imdb, 'synth': load_imdb_synth, 'xor': load_xor}[name]
        (xt, yt), (xv, yv), (i2w, w2i), nc = (loader(final=False) if name == 'imdb' else loader())
        #for mode in ('mean', 'max', 'select'):
        for mode in a.pools: #for Q5
            random.seed(a.seed)
            torch.manual_seed(a.seed)
            #model = Baseline(len(i2w), nc, w2i['.pad'], mode).to(a.device)
            cls = {'baseline': Baseline, 'simple': SimpleAttention,
                   'self': FullSelfAttention}[a.model]
            model = cls(len(i2w), nc, w2i['.pad'], mode).to(a.device) 
            opt = torch.optim.Adam(model.parameters(), lr=a.lr)
            history = []
            for epoch in range(a.epochs):
                model.train()
                for x, y in batches(xt, yt, a.batch_size, w2i['.pad'], a.device, True):
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(x), y)
                    loss.backward()
                    opt.step()
                acc = evaluate(model, xv, yv, a.batch_size, w2i['.pad'], a.device)
                history.append(acc)
                print(name, mode, epoch + 1, acc, flush=True)
            rows.append(dict(dataset=name, pool=mode, history=history, seed=a.seed,
                             lr=a.lr, batch=a.batch_size, embedding=300, optimizer='Adam'))
            (a.output / 'metrics.json').write_text(json.dumps(rows, indent=2))
    if any(r['dataset'] == 'imdb' for r in rows):
        best = max(max(r['history']) for r in rows if r['dataset'] == 'imdb')
        if best < .8:
            print('IMDb target not reached; tune learning rate or batch size.')


if __name__ == '__main__':
    main()

#running experiments Q5: 
# python -m experiments.train_baseline --model simple --pools select --datasets imdb --epochs 10 --lr 0.01 --batch-size 8 --output results/classification/simple_attention
# python -m experiments.train_baseline --model simple --pools select --datasets synth --epochs 100 --lr 0.01 --batch-size 8 --device mps --output results/classification/simple_attention
# python -m experiments.train_baseline --model simple --pools select --datasets xor --epochs 15 --lr 0.01 --batch-size 8 --device mps --output results/classification/simple_attention