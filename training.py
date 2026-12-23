import math

import torch
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
)

from .data import to_device


def _optimizer(model, epochs, lr):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive.")
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("The model is frozen. Enable gradients before training.")
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=1e-4, fused=parameters[0].is_cuda)


def _statistics_loader(loader):
    if not isinstance(loader, DataLoader) or isinstance(loader.dataset, IterableDataset):
        return loader
    sampler = loader.sampler
    if (
        type(loader.batch_sampler) is not BatchSampler
        or loader.batch_sampler.sampler is not sampler
    ):
        return loader
    full_pass = type(sampler) is SequentialSampler or (
        type(sampler) is RandomSampler
        and not sampler.replacement
        and len(sampler) == len(loader.dataset)
    )
    if not full_pass or loader.batch_sampler.drop_last:
        return loader
    return DataLoader(loader.dataset, batch_size=128, collate_fn=loader.collate_fn)


def _batch_loss(model, batch, vae_options):
    if vae_options is None:
        loss = model.forward_train_step(batch)["loss"]
        return loss, {"loss": loss.detach()}
    loss, logs, _ = model(batch, **vae_options)
    return loss, {"loss": loss.detach(), "ade": logs["ade"], "kl": logs["kl_mean"]}


def _run_epoch(model, loader, *, optimizer=None, vae_options=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    totals = {}
    count = 0

    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss, values = _batch_loss(model, batch, vae_options)
            if training:
                loss.backward()
                values["grad_norm"] = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()

            weight = 1 if training else batch["X_nodes"].size(0)
            count += weight
            for key, value in values.items():
                totals[key] = totals.get(key, 0) + weight * value

    if count == 0:
        raise ValueError("Training and validation loaders must both be nonempty.")
    metrics = {key: (total / count).item() for key, total in totals.items()}
    if not training and vae_options is not None:
        penalty = vae_options["gamma"] * (metrics["kl"] - vae_options["C_t"]) ** 2
        metrics["loss"] = metrics["ade"] + penalty
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Nonfinite training or validation metrics.")
    prefix = "train" if training else "valid"
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def train_vae(model, train_loader, valid_loader, *, epochs=500, lr=1e-4, on_epoch=None):
    optimizer = _optimizer(model, epochs, lr)
    gamma = 10.0
    previous_loss = math.inf
    best_ade = math.inf

    for epoch in range(1, epochs + 1):
        ratio = min(1.0, max(0.0, (260 - epoch) / 60.0))
        model.set_hint_dropout_ps(feature_p=0.1 * ratio, token_p=0.2 * ratio)
        capacity = min(12.0, epoch / 15.0)
        options = {"use_capacity_anneal": True, "C_t": capacity, "gamma": gamma}

        metrics = _run_epoch(model, train_loader, optimizer=optimizer, vae_options=options)
        metrics.update(_run_epoch(model, valid_loader, vae_options=options))
        metrics.update(capacity=capacity, gamma=gamma)

        if metrics["train_loss"] > 1.2 * previous_loss:
            gamma = max(5.0, gamma - 2.0)
        elif metrics["train_kl"] < capacity - 1.0:
            gamma = min(20.0, gamma + 2.0)
        previous_loss = metrics["train_loss"]

        is_best = epoch >= min(150, epochs) and metrics["valid_ade"] < best_ade
        if is_best:
            best_ade = metrics["valid_ade"]
        if on_epoch is not None:
            on_epoch(epoch, metrics, is_best)
    return metrics


def train_diffusion(model, train_loader, valid_loader, *, epochs=50, lr=1e-4, on_epoch=None):
    model.vae.requires_grad_(False).eval()
    model.vae.zero_grad(set_to_none=True)
    optimizer = _optimizer(model, epochs, lr)
    model.fit_z_stats(_statistics_loader(train_loader), use_mu_only=False)
    if not torch.isfinite(model.znorm.mean).all() or not torch.isfinite(model.znorm.std).all():
        raise FloatingPointError("Nonfinite latent statistics.")
    if not (model.znorm.std > 0).all():
        raise FloatingPointError("Latent standard deviations must be positive.")

    for epoch in range(1, epochs + 1):
        metrics = _run_epoch(model, train_loader, optimizer=optimizer)
        metrics.update(_run_epoch(model, valid_loader))
        if on_epoch is not None:
            on_epoch(epoch, metrics, epoch == epochs)
    return metrics
