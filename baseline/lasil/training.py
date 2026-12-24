import torch
from torch import nn


def train_batch(model, x, epoch):
    model._check(x)
    model.optimizer.zero_grad(set_to_none=True)
    noisy_start, rec, kl = model._learner(x)

    origin = torch.cat((x[:, :, 0], noisy_start), dim=0)
    policy, _, targets = model._policy(torch.cat((x, x), dim=0), origin)
    bc = -policy.log_prob(targets).mean()
    loss = bc + rec + kl
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    model.optimizer.step()
    return {"loss": loss.item(), "bc": bc.item(), "rec": rec.item(), "kl": kl.item()}
