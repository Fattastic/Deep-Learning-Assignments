import torch
from datasets.language_modeling import slice_batch


def test_slice_batch():
    # Consecutive numbers make it easy to check the windows
    data = torch.arange(100, dtype=torch.uint8)
    x, y = slice_batch(data, 8, 10)

    assert x.shape == y.shape == (8, 10)
    assert x.dtype == y.dtype == torch.long

    # Each row is a consecutive window of the data
    assert torch.equal(x[:, 1:] - x[:, :-1], torch.ones(8, 9, dtype=torch.long))

    # Each target is its input shifted by one position
    assert torch.equal(y, x + 1)


def test_slice_batch_edges():
    # With l = N - 1 there is only one possible window, so it must cover the whole tensor
    data = torch.arange(11, dtype=torch.uint8)
    x, y = slice_batch(data, 4, 10)
    assert torch.equal(x[0], torch.arange(10))
    assert torch.equal(y[0], torch.arange(1, 11))


def test_validate_uniform_model():
    # A model that gives the same logit to every character should score exactly log2(vocab) bits
    import math
    from experiments.train_language_model import validate

    class Uniform(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.size(0), x.size(1), 31)

    data = torch.randint(0, 31, (500,), dtype=torch.uint8)
    bits = validate(Uniform(), data, batches=5, batch_size=4, context=16)
    assert abs(bits - math.log2(31)) < 1e-5
