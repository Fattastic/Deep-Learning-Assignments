import argparse
import json
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from datasets.batching import batches
from models.baseline import Baseline
from models.attention import SimpleAttention, FullSelfAttention
from experiments.train_baseline import evaluate
from models.transformer import TransformerClassifier

model_choices = {'full': FullSelfAttention, 'simple': SimpleAttention , 'transformer': TransformerClassifier}


def main():
    from data_trf import load_imdb, load_imdb_synth, load_xor
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=150, choices=range(1, 151))
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--datasets', nargs='+', choices=['imdb', 'synth', 'xor'], default=['imdb', 'synth', 'xor'])
    p.add_argument('--output', type=Path, required=True)
    #p.add_argument('--model', choices=['simple', 'full', 'transformer' ], default='full')  
    p.add_argument('--pools', nargs='+', default=['mean', 'max', 'select']) 
    p.add_argument('--positions', action= 'store_true')
    p.add_argument('--model', choices=list(model_choices), default='full')
    p.add_argument('--blocks', type=int, default = 3)
    p.add_argument('--dropout', type=float, default = 0.1)

    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.datasets:
        loader = {'imdb': load_imdb, 'synth': load_imdb_synth, 'xor': load_xor}[name]
        (xt, yt), (xv, yv), (i2w, w2i), nc = (loader(final=False) if name == 'imdb' else loader())
        #random.seed(a.seed)
        #model = model_choices[a.model](len(i2w), nc, w2i['.pad'], a.pools).to(a.device)
    

        for mode  in a.pools:
            random.seed(a.seed)
            torch.manual_seed(a.seed)
            #model = model_choices[a.model](len(i2w) , nc , w2i['.pad'] ,mode).to(a.device)
            model = pos_emb(a, len(i2w), nc, w2i['.pad'], mode).to(a.device)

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
                print(name, a.model, epoch + 1, acc, flush=True)
            rows.append(dict(dataset=name, pool= mode, history=history, seed=a.seed,
                            lr=a.lr, batch=a.batch_size, embedding=300,heads =6 if a.model in ('full', 'transformer') else None , optimizer='Adam',positions =a.positions ,blocks=a.blocks if a.model == 'transformer' else None,dropout=a.dropout if a.model == 'transformer' else None))
            (a.output / 'metrics.json').write_text(json.dumps(rows, indent=2))

def pos_emb(a, vocab,nc, pad, mode):
    if a.model == 'simple':
        return SimpleAttention(vocab, nc, pad, mode, positions= a.positions)
    if a.model == 'transformer':
        return TransformerClassifier(vocab, nc, pad, mode, blocks= a.blocks, dropout = a.dropout, positions= a.positions)

    return model_choices[a.model](vocab, nc, pad, mode)


if __name__ == '__main__':
    main()

#running experiments Q5: 
# python -m experiments.train_attention --model simple  --pools select  --datasets xor  synth imdb --epochs 15 --lr 0.01 --batch-size 8 --device mps --output results/classification/simple_attention
# python -m experiments.train_attention --model full  --pools select  --datasets xor  synth imdb --epochs 15 --lr 0.01 --batch-size 8 --device mps --output results/classification/full_self_attention
# python -m experiments.train_attention --model full  --pools select  --datasets xor --epochs 15 --lr 0.01 --batch-size 8 --device mps --output results/classification/full_attention --seed 1 2 3

# python -m experiments.train_attention --model transformer --pools select --datasets imdb --blocks 3 --lr 0.0001 --batch-size 64 --epochs 8 --device mps --output results/classification/transformer 