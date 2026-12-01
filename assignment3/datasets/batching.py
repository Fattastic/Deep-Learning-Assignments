import random
import torch


def pad_batch(sequences, pad_idx, max_length=None):
    sequences = [s[:max_length] for s in sequences]
    if not sequences or any(len(s) == 0 for s in sequences):
        raise ValueError("Expected nonempty sequences")
    length = max(map(len, sequences))
    return torch.tensor(
        [list(s) + [pad_idx] * (length - len(s)) for s in sequences],
        dtype=torch.long,
    )


def batches(xs, ys, size, pad, device, shuffle=False, max_length=None):
    ids = list(range(len(xs)))
    if shuffle:
        random.shuffle(ids)
    ids.sort(key=lambda i: len(xs[i]))
    groups = [ids[i:i+size] for i in range(0, len(ids), size)]
    if shuffle:
        random.shuffle(groups)
    for group in groups:
        yield (pad_batch([xs[i] for i in group], pad, max_length).to(device),
               torch.tensor([ys[i] for i in group], dtype=torch.long, device=device))
