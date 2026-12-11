import argparse
import time
import torch
from helpers_4a import log_bernoulli, log_categorical
from models.latent import sample, kl
from models.networks import Encoder, Decoder
from experiments.devices import default_device, synchronize


def main():
    # Rough time per training batch on random data, to estimate how long training on MNIST will take
    p = argparse.ArgumentParser()
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--batches', type=int, default=50)
    p.add_argument('--device', default=default_device())
    a = p.parse_args()

    for dist in ['bernoulli', 'categorical']:
        encoder, decoder = Encoder().to(a.device), Decoder(dist=dist).to(a.device)
        params = list(encoder.parameters()) + list(decoder.parameters())
        opt = torch.optim.Adam(params, lr=1e-3)

        if dist == 'bernoulli':
            x = torch.randint(0, 2, (a.batch_size, 1, 28, 28), device=a.device).float()
        else:
            x = torch.randint(0, 256, (a.batch_size, 1, 28, 28), device=a.device)

        for i in range(a.batches + 5):
            if i == 5: # The first batches include warm-up overhead
                synchronize(a.device)
                start = time.time()
            mu, log_var = encoder(x.float() / x.max())
            out = decoder(sample(mu, log_var))
            if dist == 'bernoulli':
                rec = log_bernoulli(x, out, reduction='sum', dim=(1, 2, 3))
            else:
                rec = log_categorical(x, out, reduction='sum', dim=(1, 2, 3, 4))
            loss = (kl(mu, log_var) - rec).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        synchronize(a.device)

        per_batch = (time.time() - start) / a.batches
        epoch = per_batch * 60_000 / a.batch_size
        print(f'{dist:12s} {a.device}: {sum(q.numel() for q in params) / 1e6:.2f}M parameters, '
              f'{per_batch * 1000:.1f} ms/batch, about {epoch:.0f} s per MNIST epoch')


if __name__ == '__main__':
    main()
