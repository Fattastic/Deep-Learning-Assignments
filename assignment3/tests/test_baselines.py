import math
import torch
from experiments.baselines import ngram_bits


def test_ngram_on_repeating_pattern():
    # In 0 1 2 0 1 2 ... the characters are equally common, but the previous one fully decides the next
    data = torch.tensor([0, 1, 2] * 100)
    assert abs(ngram_bits(data, data, 1, 3, alpha=1e-6) - math.log2(3)) < 1e-3
    assert ngram_bits(data, data, 2, 3, alpha=1e-6) < 1e-3
