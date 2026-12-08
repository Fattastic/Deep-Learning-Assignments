import torch
from torch import nn
from models.attention import max_length
from models.transformer import TransformerBlock


class AutoregressiveTransformer(nn.Module):
    def __init__(self, vocab, emb=300, heads=6, blocks=6, dropout=0.1, context=max_length):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(vocab, emb)
        self.positions = nn.Embedding(context, emb)

        # Same blocks as the classifier, but with causal self-attention
        self.blocks = nn.ModuleList(TransformerBlock(emb, heads, 4, dropout, causal=True) for _ in range(blocks))

        # Final layer norm before the output layer, since the blocks normalize before attention (as in GPT-2)
        self.norm = nn.LayerNorm(emb)
        self.toprobs = nn.Linear(emb, vocab)

    def forward(self, tokens):
        b, t = tokens.size()
        assert t <= self.context, f'Sequence length {t} is longer than the position table ({self.context})'

        # Character embeddings plus position embeddings, like Q8
        x = self.embedding(tokens)                                          # (b, t, emb)
        x = x + self.positions(torch.arange(t, device=tokens.device))[None, :, :]

        for block in self.blocks:
            x = block(x)                                                    # (b, t, emb)

        # No pooling: one row of logits per position, softmax is left to the loss
        return self.toprobs(self.norm(x))                                   # (b, t, vocab)
