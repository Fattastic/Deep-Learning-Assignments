import torch


def default_device():
    # NVIDIA GPU first, then the Apple GPU, otherwise the CPU
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def synchronize(device):
    # GPU work runs asynchronously, so wait for it before reading the clock
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()
