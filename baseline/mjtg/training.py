import torch

from . import config as cfg
from .model import kld_loss


def train_batch(model, x, epoch):
    target = model._sequence(x)
    if epoch < cfg.MIN_SELECTION_EPOCH:
        model.vae.requires_grad_(True)
        recon, (mu, logvar) = model.vae(target)
        kl = kld_loss(mu, logvar) / model.vae.z_dim
        paired = model._paired(recon, target)
        loss = paired + cfg.KL_WEIGHT * kl
        model._step("vae", loss)
        return {
            "loss": loss.item(),
            "paired": paired.item(),
            "kl": kl.item(),
            "critic": 0.0,
            "adversarial": 0.0,
        }

    model.vae.requires_grad_(False)
    model.vae.train()
    with torch.no_grad():
        mu, logvar = model.vae.encode_stats(target)
    model.critic.requires_grad_(True)
    for _ in range(cfg.CRITIC_STEPS):
        with torch.no_grad():
            real = model.vae.reparametrize(mu, logvar)
            fake = model.actor(model.vae.reparametrize(mu, logvar))
        d_loss = (
            model.critic(torch.cat((mu, fake), dim=-1)).mean()
            - model.critic(torch.cat((mu, real), dim=-1)).mean()
        )
        model._step("critic", d_loss)
        with torch.no_grad():
            for p in model.critic.parameters():
                p.clamp_(-0.05, 0.05)

    model.critic.requires_grad_(False)
    refined = model.actor(model.vae.reparametrize(mu, logvar))
    adversarial = -model.critic(torch.cat((mu, refined), dim=-1)).mean()
    paired = model._paired(model.vae.decode(refined), target)
    loss = paired + cfg.ADVERSARIAL_WEIGHT * adversarial
    model._step("actor", loss)
    model.actor_updates.add_(1)
    return {
        "loss": loss.item(),
        "paired": paired.item(),
        "kl": 0.0,
        "critic": d_loss.item(),
        "adversarial": adversarial.item(),
    }
