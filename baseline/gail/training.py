import torch
from torch.nn import functional as F

from . import config as cfg
from .model import update


def train_batch(model, x, epoch):
    features = model.reference(x).detach()
    real_state, real_action = model.expert(features)
    state, action, old_logp = model.rollout(features, 1, record=True)

    for _ in range(cfg.D_STEPS):
        context = model.discriminator.encoder(features)
        real = model.discriminator.net(torch.cat((real_state, context, real_action), -1))
        fake = model.discriminator.net(torch.cat((state, context, action), -1))
        disc_loss = F.softplus(-real).mean() + F.softplus(fake).mean()
        update(model.discriminator, model.opts["discriminator"], disc_loss)

    with torch.no_grad():
        reward = F.softplus(model.discriminator(features, state, action))
        weighted = reward * model.discount
        returns = weighted.flip(1).cumsum(1).flip(1) / model.discount
        advantage = returns - model.value(features, state)
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)

    for _ in range(cfg.PPO_PASSES):
        context = model.policy.encoder(features)
        dist = model.policy.distribution(state, context)
        logp = dist.log_prob(action).sum(dim=-1)
        ratio = (logp - old_logp).clamp(-20, 20).exp()
        clipped = ratio.clamp(1.0 - cfg.CLIP, 1.0 + cfg.CLIP)
        objective = torch.minimum(ratio * advantage, clipped * advantage).mean()
        entropy = dist.entropy().sum(dim=-1).mean()

        estimate = model.policy.distribution(real_state, context).mean
        bc = F.smooth_l1_loss(estimate[:, 0], real_action[:, 0]) + F.smooth_l1_loss(
            estimate[:, 1:], real_action[:, 1:]
        )
        policy_loss = -objective - cfg.ENTROPY_COEF * entropy + cfg.BC_COEF * bc
        update(model.policy, model.opts["policy"], policy_loss)
        value_loss = F.mse_loss(model.value(features, state), returns)
        update(model.value, model.opts["value"], cfg.VALUE_COEF * value_loss)

    return {
        "loss": float(
            policy_loss.detach() + cfg.VALUE_COEF * value_loss.detach() + disc_loss.detach()
        ),
        "policy_loss": float(policy_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "disc_loss": float(disc_loss.detach()),
        "expert_regularizer": float(bc.detach()),
        "reward": float(reward.mean()),
    }
