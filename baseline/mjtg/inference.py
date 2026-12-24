import torch

from . import config as cfg


@torch.no_grad()
def sample(model, x, k):
    if k < 1:
        raise ValueError("k must be positive")
    if model.actor_updates.item() == 0:
        raise RuntimeError("Select an MJTG checkpoint trained through the E-WGAN stage")
    mu, logvar = model.vae.encode_stats(model._sequence(x))
    z = model.vae.reparametrize(mu.repeat_interleave(k, 0), logvar.repeat_interleave(k, 0))
    outputs = model.vae.decode(model.actor(z))
    return outputs.reshape(len(x), k, model.horizon, model.n, 2).transpose(2, 3) * cfg.SCALE_M
