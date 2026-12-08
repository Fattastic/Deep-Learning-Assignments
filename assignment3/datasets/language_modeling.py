import torch


def slice_batch(data, b, l, device='cpu'):
    # Random start positions, leaving room for l + 1 characters after each
    starts = torch.randint(0, data.size(0) - l, (b,))       # (b,)

    # One row of l + 1 consecutive indices per instance, built by broadcasting
    ids = starts[:, None] + torch.arange(l + 1)[None, :]     # (b, l+1)

    # Slice all instances at once and cast only this batch to long
    batch = data[ids].long().to(device)                      # (b, l+1)

    # Input is every character except the last, target is the same row shifted one step left
    return batch[:, :-1], batch[:, 1:]                       # (b, l), (b, l)
