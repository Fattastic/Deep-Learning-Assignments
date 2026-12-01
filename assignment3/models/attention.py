import torch
from .baseline import Baseline, pool


def simple_attention(x, mask):
    scores = x @ x.transpose(-2, -1)
    scores = scores.masked_fill(~mask[:, None, :], -torch.inf)
    weights = scores.softmax(dim=-1)
    return weights @ x


class SimpleAttention(Baseline):
    def __init__(self, vocab, numcls, pad_idx, pooling='max', emb=300):
        super().__init__(vocab, numcls, pad_idx, pooling, emb)

    def forward(self, tokens):
        mask = tokens != self.pad_idx
        x = simple_attention(self.embedding(tokens), mask)
        return self.linear(pool(x, mask, self.pooling))
