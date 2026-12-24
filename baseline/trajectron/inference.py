import torch
from torch.nn import functional as F

from . import config as cfg
from .model import integrate


@torch.no_grad()
def sample(model, x, k):
    if k < 1:
        raise ValueError("positive sample count required")
    context, summary = model.encoder(x)

    modes = torch.multinomial(model.prior(summary).softmax(dim=-1), k, replacement=True)
    z = F.one_hot(modes.reshape(-1), cfg.MODES).to(dtype=x.dtype)
    actions, _ = model._decode(
        context.repeat_interleave(k, dim=0), summary.repeat_interleave(k, dim=0), z
    )
    trajectories = integrate(actions, model.dt)
    return (
        trajectories.reshape(x.shape[0], model.n, k, model.horizon, 2).transpose(1, 2).contiguous()
    )
