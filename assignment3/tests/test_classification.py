import torch
from datasets.batching import pad_batch
from models.baseline import Baseline
from models.attention import SimpleAttention, simple_attention


def test_padding():
    x = pad_batch([[1, 2, 3], [4]], 0)
    assert x.dtype == torch.long
    assert x.tolist() == [[1, 2, 3], [4, 0, 0]]


def test_models():
    for cls in (Baseline, SimpleAttention):
        for mode in ('mean', 'max', 'select'):
            model = cls(12, 2, 0, pooling=mode, emb=12)
            x = torch.tensor([[1, 2, 3], [4, 5, 0]])
            logits = model(x)
            assert logits.shape == (2, 2)
            assert torch.isfinite(logits).all()
            logits.sum().backward()
            assert model.embedding.weight.grad is not None
            with torch.no_grad():
                assert torch.allclose(model(x), model(torch.nn.functional.pad(x, (0, 2))), atol=1e-5)


def test_attention_shape():
    x = torch.randn(2, 3, 12)
    mask = torch.ones(2, 3, dtype=torch.bool)
    assert simple_attention(x, mask).shape == x.shape
