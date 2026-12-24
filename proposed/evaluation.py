import math
from contextlib import contextmanager
from statistics import fmean

import numpy as np
import torch

from .data import to_device


@contextmanager
def _inference(model, loader, seed):
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be a nonnegative 64-bit integer")
    device = next(model.parameters()).device
    devices = [device.index] if device.type == "cuda" else []
    training = model.training
    with torch.inference_mode(), torch.random.fork_rng(devices=devices):
        batches = iter(loader)
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        model.eval()
        try:
            yield device, batches
        finally:
            model.train(training)


def _coordinate_transform(xy_mean, xy_std, device):
    if xy_mean is None and xy_std is None:
        return 1.0, 0.0
    if xy_mean is None or xy_std is None:
        raise ValueError("Provide both xy_mean and xy_std")
    mean = torch.as_tensor(xy_mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(xy_std, dtype=torch.float32, device=device)
    if mean.shape != (2,) or std.shape != (2,):
        raise ValueError("Coordinate statistics must each contain x and y")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Coordinate statistics must be finite with positive standard deviations")
    return std, mean


def _sliced_wasserstein(target, predictions, seed):
    real = target.transpose(0, 1).flatten(1).double().cpu().numpy()
    generated = predictions.transpose(1, 2).flatten(2).flatten(0, 1).double().cpu().numpy()
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(128, real.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    distances = []
    for direction in directions:
        real_sorted = np.sort(np.einsum("ij,j->i", real, direction))
        generated_sorted = np.sort(np.einsum("ij,j->i", generated, direction))
        diff = np.repeat(real_sorted, len(predictions)) - generated_sorted
        distances.append(np.mean(diff**2) ** 0.5)
    return float(np.mean(distances))


def _scene_metrics(predictions, target, mask, seed=None):
    mask = mask.bool()
    if not mask.any():
        raise ValueError("Each scene must contain at least one valid timestep")
    predictions = predictions[:, mask]
    target = target[mask]
    samples = predictions.transpose(1, 2).contiguous()
    distances = torch.linalg.vector_norm(samples - target.transpose(0, 1), dim=-1)
    metrics = {
        "ADE": distances.mean().item(),
        "FDE": distances[..., -1].contiguous().mean().item(),
    }
    k = len(samples)
    if k > 1:
        left, right = torch.triu_indices(k, k, offset=1, device=samples.device)
        pairwise = torch.linalg.vector_norm(samples[left] - samples[right], dim=-1)
        metrics["APD"] = pairwise.mean().item()
        metrics["APFD"] = pairwise[..., -1].contiguous().mean().item()
        if seed is not None:
            metrics["WD"] = _sliced_wasserstein(target, predictions, seed)
    return metrics


def _average(rows):
    if not rows:
        raise ValueError("Evaluation requires at least one scene")
    result = {name: fmean(row[name] for row in rows) for name in rows[0]}
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError("Evaluation produced a nonfinite metric")
    return result


def evaluate_vae(model, loader, *, xy_mean=None, xy_std=None, seed=101):
    rows = []
    with _inference(model, loader, seed) as (device, batches):
        scale, offset = _coordinate_transform(xy_mean, xy_std, device)
        for batch in batches:
            batch = to_device(batch, device)
            _, _, posterior = model(batch)
            predictions = posterior["y_hat"][..., :2] * scale + offset
            targets = batch["Y_nodes"][..., :2] * scale + offset
            kl = model.kl_to_standard_normal(posterior["mu"], posterior["logvar"])
            for i, mask in enumerate(batch["time_mask"]):
                metrics = _scene_metrics(predictions[i : i + 1], targets[i], mask)
                metrics["KL"] = kl[i].item()
                rows.append(metrics)
    return _average(rows)


def _sample_trajectories(model, batch, num_samples, guidance_scale):
    nodes, edges, mask = batch["X_nodes"], batch["X_edges"], batch["time_mask"]
    batch_size, steps, num_nodes, _ = nodes.shape
    if guidance_scale is None:
        vae = model
        z = torch.randn(
            batch_size * num_samples, vae.num_latent_tokens, vae.z_dim, device=nodes.device
        )
    else:
        vae = model.vae
        tokens, context, _ = model.make_belief_tokens(nodes, edges, mask)
        z = model.reverse_latents(
            tokens.repeat_interleave(num_samples, dim=0),
            context.repeat_interleave(num_samples, dim=0),
            guidance_scale,
        )

    hint = vae.encode_context(nodes, edges, mask)
    decoded = vae.decoder(
        z,
        steps,
        num_nodes,
        time_mask=mask.repeat_interleave(num_samples, dim=0),
        hint=hint.repeat_interleave(num_samples, dim=0),
    )
    return decoded[..., :2].reshape(batch_size, num_samples, steps, num_nodes, 2)


def _evaluate_generation(model, loader, num_samples, xy_mean, xy_std, seed, guidance_scale=None):
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("Diversity metrics require at least two samples per scene")

    rows = []
    trajectories_by_length = {}
    with _inference(model, loader, seed) as (device, batches):
        scale, offset = _coordinate_transform(xy_mean, xy_std, device)
        for batch in batches:
            batch = to_device(batch, device)
            xy = _sample_trajectories(model, batch, num_samples, guidance_scale)
            predictions = xy * scale + offset
            targets = batch["Y_nodes"][..., :2] * scale + offset
            for i, mask in enumerate(batch["time_mask"]):
                rows.append(_scene_metrics(predictions[i], targets[i], mask))
                real = targets[i, mask].cpu()
                generated = predictions[i, :, mask].cpu()
                trajectories_by_length.setdefault(len(real), []).append((real, generated))
    metrics = _average(rows)
    total_wd = 0.0
    count = 0
    for group in trajectories_by_length.values():
        real, generated = zip(*group)
        target = torch.cat(real, dim=1)
        samples = torch.cat(generated, dim=2)
        total_wd += target.size(1) * _sliced_wasserstein(target, samples, seed)
        count += target.size(1)
    metrics["WD"] = total_wd / count
    if not math.isfinite(metrics["WD"]):
        raise FloatingPointError("Evaluation produced a nonfinite WD")
    return metrics


def evaluate_vae_prior(model, loader, *, num_samples=50, xy_mean=None, xy_std=None, seed=101):
    return _evaluate_generation(model, loader, num_samples, xy_mean, xy_std, seed)


def evaluate_diffusion(
    model,
    loader,
    *,
    num_samples=50,
    guidance_scale=1.5,
    xy_mean=None,
    xy_std=None,
    seed=101,
):
    if not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError("guidance_scale must be finite and nonnegative")
    return _evaluate_generation(
        model, loader, num_samples, xy_mean, xy_std, seed, guidance_scale
    )
