import torch
from .baseline import Baseline, pool
from torch import nn
import torch.nn.functional as F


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

class SelfAttention(nn.Module):
    def __init__(self, emb=300, heads= 6): 
        super().__init__()
        assert emb% heads == 0 #check that embs is evenly divisable
        self.heads = heads
        self.tokeys = nn.Linear (emb, emb)
        self.toqueries= nn.Linear(emb, emb)
        self.tovalues= nn.Linear(emb, emb)
        self.merge= nn.Linear(emb, emb) #linear op
    
    def forward(self,x):
        batch, time, emb =x.size()
        heads= self.heads
        size = emb//self.heads 
        k=self.tokeys(x).view(batch, time,heads, size).transpose(1,2) #swap dims
        q = self.toqueries(x).view(batch, time, heads, size).transpose(1,2)
        v= self.tovalues(x).view(batch, time, heads,  size).transpose(1,2)
        weights= torch.matmul(q,k.transpose(2, 3))/size**0.5  #"compute the SA weights from dimensions 3 and 4 "" w scaling
        weights = F.softmax(weights, dim = 3)
        assert weights.size() == (batch, heads, time, time)

        z = torch.matmul(weights, v)
        assert z.size() == (batch, heads, time,size)
        z = z.transpose(1,2).reshape(batch, time,emb)
        return self.merge(z)#merge heads