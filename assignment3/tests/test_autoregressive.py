import torch
from models.attention import SelfAttention
from models.autoregressive import AutoregressiveTransformer


def test_output_shape():
    model = AutoregressiveTransformer(31, emb=12, heads=2, blocks=2)
    x = torch.randint(0, 31, (2, 10))
    assert model(x).shape == (2, 10, 31)


def test_no_future_leakage():
    # Changing character 5 must leave the outputs at positions 0 to 4 untouched
    torch.manual_seed(0)
    model = AutoregressiveTransformer(31, emb=12, heads=2, blocks=2).eval()
    x = torch.randint(0, 31, (2, 10))
    x2 = x.clone()
    x2[:, 5] = (x2[:, 5] + 1) % 31

    with torch.no_grad():
        out, out2 = model(x), model(x2)

    assert torch.allclose(out[:, :5], out2[:, :5])
    assert not torch.allclose(out[:, 5:], out2[:, 5:])


def test_attention_default_not_causal():
    # The classifier keeps full attention, so changing a later token does change earlier outputs
    torch.manual_seed(0)
    attention = SelfAttention(12, 2)
    x = torch.randn(1, 6, 12)
    x2 = x.clone()
    x2[:, 5] += 1.0
    assert not torch.allclose(attention(x)[:, :5], attention(x2)[:, :5])
