import torch
from torch import nn
from models.attention import SelfAttention, max_length
from models.baseline import Baseline, pool


class TransformerBlock(nn.Module):
    def __init__(self, emb=300, heads=6, feedfwd = 4, dropout=0.1, causal=False):
        super().__init__()
        self.norm1 =nn.LayerNorm(emb )
        self.norm2=nn.LayerNorm(emb)
        self.attention = SelfAttention(emb, heads, causal)
        
        self.ffwd= nn.Sequential(
            nn.Linear(emb, feedfwd * emb),
            nn.ReLU(),
            nn.Linear(feedfwd* emb , emb),
        )
        
        self.dropout = nn.Dropout(dropout )

    def forward(self, x, mask = None):                  
        y =  self.attention(self.norm1(x), mask)
        x =x + self.dropout(y)
        y= self.ffwd(self.norm2(x))
        return x + self.dropout(y)


class TransformerClassifier(Baseline):
    def __init__(self,  vocab , numcls,pad_idx, pooling='select' , emb = 300, heads=6, blocks =3, dropout= 0.1, positions=True):
        super().__init__( vocab, numcls , pad_idx, pooling, emb)
        self.positions = nn.Embedding(max_length, emb)  if positions else  None 
        self.blocks =  nn.ModuleList(TransformerBlock(emb, heads,4, dropout) for _ in range(blocks ))

    def forward(self,  tokens):
        tokens = tokens[:, :max_length]
        mask = tokens != self.pad_idx
        x = self.embedding(tokens)
        if  self.positions is not None:
            x =x + self.positions(torch.arange( tokens.size(1), device=tokens.device))
        for block in self.blocks:
            x =block(x, mask)
        return self.linear(pool(x, mask,self.pooling))