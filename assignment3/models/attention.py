import torch
from .baseline import Baseline, pool
from torch import nn
import torch.nn.functional as F


def simple_attention(x, mask):
    scores = x @ x.transpose(-2, -1)
    scores = scores.masked_fill(~mask[:, None, :], -torch.inf)
    weights = scores.softmax(dim=-1)
    return weights @ x
max_length=256

"""
class SimpleAttention(Baseline):
    def __init__(self, vocab, numcls, pad_idx, pooling='max', emb=300):
        super().__init__(vocab, numcls, pad_idx, pooling, emb)

    def forward(self, tokens):
        tokens =tokens[:, :max_length] #setting max seq len to 256
        mask = tokens != self.pad_idx
        x = simple_attention(self.embedding(tokens), mask)
        return self.linear(pool(x, mask, self.pooling))
"""

class SimpleAttention(Baseline): #new simple attention class for pos embs (Q8)
    def __init__(self, vocab, numcls, pad_idx, pooling='max', emb=300, positions= False):
        super().__init__(vocab, numcls, pad_idx, pooling, emb)
        self.positions = nn.Embedding(max_length, emb) if positions else None


    def forward(self, tokens ):
        tokens =tokens[:, :max_length] #setting max seq len to 256
        mask = tokens != self.pad_idx
        x = self.embedding(tokens)
        if self.positions is not None :
           pos = torch.arange(tokens.size(1), device=tokens.device)
           x =x+self.positions(pos)

        x = simple_attention(x, mask)
        return self.linear(pool(x, mask, self.pooling))

class SelfAttention(nn.Module):
    def __init__(self, emb=300, heads= 6, causal=False): 
        super().__init__()
        assert emb% heads == 0 #check that embs is evenly divisable
        self.heads = heads
        self.causal = causal # Only the autoregressive model (Q11) turns this on
        self.tokeys = nn.Linear (emb, emb)
        self.toqueries= nn.Linear(emb, emb)
        self.tovalues= nn.Linear(emb, emb)
        self.merge= nn.Linear(emb, emb) #linear op
    
    def forward(self,x, mask=None ):
        batch, time, emb =x.size()
        heads= self.heads
        size = emb//self.heads 
        k=self.tokeys(x).view(batch, time,heads, size).transpose(1,2) #swap dims
        q = self.toqueries(x).view(batch, time, heads, size).transpose(1,2)
        v= self.tovalues(x).view(batch, time, heads,  size).transpose(1,2)
        weights= torch.matmul(q,k.transpose(2, 3))/size**0.5  #"compute the SA weights from dimensions 3 and 4 "" w scaling
        if self.causal:
            # Causal mask from the lecture: W'ij = -inf if j > i, so no position can attend to the future
            i, j = torch.triu_indices(time, time, offset=1, device=x.device)
            weights[..., i, j] = float('-inf')
        if mask is not None:
            weights = weights.masked_fill(~mask[:,None,None,:],  float('-inf'))
        weights = F.softmax(weights, dim = 3)
        assert weights.size() == (batch, heads, time, time)

        z = torch.matmul(weights, v)
        #assert z.size() == (batch, heads, time,size)
        z = z.transpose(1,2).reshape(batch, time,emb)
        return self.merge(z)#merge heads

class FullSelfAttention(Baseline):
    def __init__(self, vocab, numcls, pad_idx, pooling='max', emb=300, heads = 6):
        super().__init__(vocab, numcls, pad_idx, pooling, emb)
        self.attention = SelfAttention(emb, heads)

    def forward(self, tokens):
        tokens =tokens[:, :max_length]
        mask = tokens != self.pad_idx
        x = self.attention(self.embedding(tokens), mask)
        return self.linear(pool(x, mask, self.pooling))

#running Q7:
# python -m experiments.train_baseline --model self --pools select --datasets imdb --epochs 10 --lr 0.01 --batch-size 8 --output results/classification/self_attention
# python -m experiments.train_baseline --model self --pools select --datasets synth --epochs 100 --lr 0.01 --batch-size 8 --device mps --output results/classification/self_attention
# python -m experiments.train_baseline --model self --pools select --datasets xor --epochs 15 --lr 0.01 --batch-size 8 --device mps --output results/classification/self_attention