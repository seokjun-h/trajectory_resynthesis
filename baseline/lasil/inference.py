import torch

from . import config as cfg


@torch.no_grad()
def sample(model, x, k):
    model._check(x)
    if k < 1:
        raise ValueError("k must be positive")
    origin = x[:, :, 0]
    policy, rot, _ = model._policy(x, origin)

    local = policy.sample((k,)).transpose(0, 1)
    world = torch.matmul(local * cfg.SCALE_M, rot.transpose(-1, -2).unsqueeze(1))
    return world + origin[:, None, :, None, :]
