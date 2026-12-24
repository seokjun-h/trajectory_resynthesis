import torch
from torch import nn
from torch.nn import functional as F

from . import config as cfg
from .gmm2d import GMM2D
from .model import action_sequence, integrate


def train_batch(model, x, epoch):
    if not model.training:
        raise RuntimeError("train_batch requires train mode")
    model.optimizer.zero_grad(set_to_none=True)
    context, summary = model.encoder(x)
    truth = action_sequence(x, model.dt).reshape(-1, model.horizon, 2)
    _, (h, _) = model.target(truth)
    target_summary = torch.cat((h[0], h[1]), dim=-1)
    q = model.posterior(torch.cat((summary, target_summary), dim=-1))
    p = model.prior(summary)

    z = F.gumbel_softmax(q, tau=max(0.5, 1.5 - 0.02 * epoch), hard=True, dim=-1)
    actions, params = model._decode(context, summary, z)
    raw = torch.stack(params, dim=1)
    dist = GMM2D(torch.zeros_like(raw[..., :1]), raw[..., :2], raw[..., 2:4], raw[..., 4:5])
    nll = -dist.log_prob(truth)

    reconstruction = nll[:, 0].mean() + nll[:, 1:].mean()
    kl = (q.softmax(-1) * (q.log_softmax(-1) - p.log_softmax(-1))).sum(-1).mean()
    positions = integrate(actions, model.dt).reshape_as(x)
    drift = F.smooth_l1_loss(positions, x)
    loss = reconstruction + cfg.DRIFT_WEIGHT * drift + min(1.0, epoch / cfg.KL_WARMUP) * kl
    if not torch.isfinite(loss):
        raise FloatingPointError("Trajectron++ nonfinite training objective")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    model.optimizer.step()
    return {
        "loss": loss.item(),
        "nll": reconstruction.item(),
        "kl": kl.item(),
        "drift": drift.item(),
    }
