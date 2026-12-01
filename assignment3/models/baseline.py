import torch
from torch import nn


def pool(x, mask, mode):
    if mode == 'mean':
        return (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    if mode == 'max':
        return x.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
    if mode == 'select':
        return x[:, 0, :]
    raise ValueError(mode)


class Baseline(nn.Module):
    def __init__(self, vocab, numcls, pad_idx, pooling='mean', emb=300):
        super().__init__()
        self.embedding = nn.Embedding(vocab, emb, padding_idx=pad_idx)
        self.linear = nn.Linear(emb, numcls)
        self.pad_idx, self.pooling = pad_idx, pooling

    def forward(self, tokens):
        mask = tokens != self.pad_idx
        x = self.embedding(tokens)
        return self.linear(pool(x, mask, self.pooling))
