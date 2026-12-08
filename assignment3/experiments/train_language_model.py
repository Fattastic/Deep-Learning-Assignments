import argparse
import json
import math
import random
import time
from pathlib import Path
import torch
import torch.distributions as dist
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datasets.language_modeling import slice_batch
from models.autoregressive import AutoregressiveTransformer


def default_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def lm_loss(model, x, y):
    logits = model(x)                                                   # (b, t, vocab)

    # Cross-entropy at every position. It wants the classes in dimension 1, so (b, t, vocab) -> (b, vocab, t)
    loss = F.cross_entropy(logits.transpose(1, 2), y, reduction='sum')

    # Divide by the number of tokens, so batch size and context length don't change the scale of the curve
    return loss / y.numel()


def validate(model, data, batches=1000, batch_size=32, context=256, device='cpu'):
    # Q12: log-probability of the next character at the last position only, where the model sees a full context
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for _ in range(batches):
            x, y = slice_batch(data, batch_size, context, device)       # (b, t), (b, t)
            logits = model(x)[:, -1, :]                                 # (b, vocab), last position only
            total += F.cross_entropy(logits, y[:, -1], reduction='sum').item()
            count += y.size(0)
    model.train()

    # Average negative log-probability per character, converted from nats to bits
    return total / count / math.log(2)


def sample(lnprobs, temperature=1.0):
    """
    Sample an element from a categorical distribution
    :param lnprobs: Outcome logits
    :param temperature: Sampling temperature. 1.0 follows the given
        distribution, 0.0 returns the maximum probability element.
    :return: The index of the sampled element.
    """
    # Given in the assignment
    if temperature == 0.0:
        return lnprobs.argmax()

    p = F.softmax(lnprobs / temperature, dim=0)
    cd = dist.Categorical(p)

    return cd.sample()


def generate(model, seed, length=200, temperature=1.0, context=256):
    # Q13: feed the seed through the model, sample from the last position, append, repeat
    model.eval()
    tokens = seed.clone()                                               # (S,)
    with torch.no_grad():
        for _ in range(length):
            # Crop to the last `context` characters, since the position table is only that long
            x = tokens[-context:][None, :]                              # (1, t)
            logits = model(x)[0, -1, :]                                 # (vocab,)
            tokens = torch.cat([tokens, sample(logits, temperature)[None]])
    model.train()
    return tokens                                                       # (S + length,)


def main():
    from data_trf import load_toy
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batches', type=int, default=50_000)
    p.add_argument('--ntrain', type=int, default=100_000, help='Characters of toy training data to generate (the default is the assignment\'s)')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--context', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--warmup', type=int, default=1000, help='Batches of linear learning-rate warmup (0 turns it off)')
    p.add_argument('--clip', type=float, default=1.0, help='Maximum gradient norm (0 turns clipping off)')
    p.add_argument('--emb', type=int, default=300)
    p.add_argument('--heads', type=int, default=6)
    p.add_argument('--blocks', type=int, default=6)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--val-every', type=int, default=10_000)
    p.add_argument('--val-batches', type=int, default=1000)
    p.add_argument('--seed-length', type=int, default=16)
    p.add_argument('--sample-length', type=int, default=200)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--device', default=default_device())
    p.add_argument('--output', type=Path, default=Path('results/language_modeling/run'))
    a = p.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(a.output / 'tensorboard')

    # The toy grammar can generate as much training data as we want, the validation data stays the same
    (train, val), (i2c, c2i) = load_toy(ntrain=a.ntrain, final=False)
    model = AutoregressiveTransformer(len(i2c), a.emb, a.heads, a.blocks, a.dropout, a.context).to(a.device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    # Warmup: the learning rate grows linearly from almost 0 to lr over the first `warmup` batches, then stays constant
    warmup = lambda i: min(1.0, (i + 1) / a.warmup) if a.warmup > 0 else 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup)

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}

    def save_metrics():
        (a.output / 'metrics.json').write_text(json.dumps(dict(config=config, history=history, validation=val_history), indent=2))

    def run_validation(i):
        bits = validate(model, val, a.val_batches, a.batch_size, a.context, a.device)

        # Random seed of S characters from the validation data, then sample a continuation
        start = random.randint(0, val.size(0) - a.seed_length)
        seed = val[start:start + a.seed_length].long().to(a.device)    # (S,)
        tokens = generate(model, seed, a.sample_length, a.temperature, a.context)
        text = ''.join(i2c[t] for t in tokens.tolist())
        sample_text = f'[{text[:a.seed_length]}]{text[a.seed_length:]}'  # Seed in brackets

        writer.add_scalar('val/bits', bits, i)
        writer.add_text('sample', sample_text, i)
        val_history.append(dict(batch=i, val_bits=bits, sample=sample_text))
        # tqdm.write prints above the progress bar instead of breaking it
        tqdm.write(f'batch {i} validation {bits:.3f} bits')
        tqdm.write(f'  sample: {sample_text}')

        # Save after every validation, so a crash or disconnect doesn't lose the results so far
        save_metrics()

    history, val_history = [], []
    run_validation(0)  # At initialization, before any training (Q12)

    running_loss, running_norm = 0.0, 0.0
    start_time = time.time()
    model.train()
    # Progress bar with speed and estimated time left
    bar = tqdm(range(1, a.batches + 1), desc='Training', unit='batch')
    for i in bar:
        x, y = slice_batch(train, a.batch_size, a.context, a.device)    # (b, t), (b, t)

        opt.zero_grad(set_to_none=True)
        loss = lm_loss(model, x, y)
        loss.backward()

        # Returns the norm from before clipping, which is what the gradient-norm curve should show
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip if a.clip > 0 else float('inf'))
        opt.step()
        sched.step()

        running_loss += loss.item()
        running_norm += norm.item()
        if i % a.log_every == 0:
            # Average over the last log_every batches, and convert nats to bits
            bits = running_loss / a.log_every / math.log(2)
            grad_norm = running_norm / a.log_every
            lr = sched.get_last_lr()[0]
            minutes = (time.time() - start_time) / 60  # Training time so far, for reporting the run length

            writer.add_scalar('train/bits', bits, i)
            writer.add_scalar('train/grad_norm', grad_norm, i)
            writer.add_scalar('train/lr', lr, i)
            history.append(dict(batch=i, train_bits=bits, grad_norm=grad_norm, lr=lr, minutes=minutes))
            bar.set_postfix(bits=f'{bits:.3f}', grad_norm=f'{grad_norm:.2f}')
            tqdm.write(f'batch {i} train {bits:.3f} bits, grad norm {grad_norm:.2f}, lr {lr:.2e}, '
                       f'{minutes:.1f} min ({60 * minutes / i:.2f} s per batch)')
            running_loss, running_norm = 0.0, 0.0

        if i % a.val_every == 0 or i == a.batches:
            run_validation(i)

    writer.close()
    save_metrics()


if __name__ == '__main__':
    main()
