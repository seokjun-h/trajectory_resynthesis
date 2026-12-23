from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .belief_state import SimpleBeliefState
from .diffusion import LatentDiffusion
from .vae import GraphVAE


class ZNormalizer(nn.Module):
    def __init__(self, z_dim: int, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("mean", torch.zeros(z_dim))
        self.register_buffer("std", torch.ones(z_dim))
        self.eps = eps
        self.register_buffer("fitted", torch.tensor(False))

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.mean) / self.std.clamp_min(self.eps)

    def denormalize(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std.clamp_min(self.eps) + self.mean

    @torch.no_grad()
    def set_stats(self, mean: torch.Tensor, std: torch.Tensor):
        if mean.shape != self.mean.shape or std.shape != self.std.shape:
            raise ValueError("Expected one mean and standard deviation per latent channel.")
        self.mean.copy_(mean)
        self.std.copy_(std)
        self.fitted.fill_(True)


class TrajectoryGenModel(nn.Module):
    def __init__(
        self,
        vae: Optional[GraphVAE] = None,
        *,
        z_dim: int = 64,
        diffusion_layers: int = 12,
        diffusion_heads: int = 4,
        time_dim: int = 256,
        belief_d_b: int = 128,
        diffusion_steps: int = 1000,
        cond_drop_prob: float = 0.1,
        pred_mode: str = "v",
        edges_index=None,
    ):
        super().__init__()
        if vae is not None and edges_index is not None:
            raise ValueError("Set edges_index on the supplied GraphVAE.")
        if vae is None:
            vae = GraphVAE(z_dim=z_dim, edges_index=edges_index)
        if vae.z_dim != z_dim:
            raise ValueError(
                "The VAE and diffusion model must have matching latent dimensions."
            )

        self.z_dim = z_dim
        self.vae = vae.requires_grad_(False).eval()
        self.znorm = ZNormalizer(z_dim)
        self.belief = SimpleBeliefState(
            edge_index=vae.encoder.gat.edge_index, d_b=belief_d_b, H=z_dim
        )
        self.diffusion = LatentDiffusion(
            hidden_dim=z_dim,
            num_layers=diffusion_layers,
            num_heads=diffusion_heads,
            time_dim=time_dim,
            cond_dim=belief_d_b,
            diffusion_steps=diffusion_steps,
            cond_drop_prob=cond_drop_prob,
            pred_mode=pred_mode,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        return self

    @property
    def pred_mode(self):
        return self.diffusion.pred_mode

    def set_pred_mode(self, mode: str):
        self.diffusion.set_pred_mode(mode)

    @torch.no_grad()
    def encode_to_z(self, X_nodes, X_edges, time_mask=None):
        mu, _ = self.vae.encoder(X_nodes, X_edges, time_mask=time_mask)
        return mu

    @torch.no_grad()
    def decode_from_z(self, z, T: int, N: int, time_mask=None, hint=None):
        return self.vae.decoder(z, T=T, N=N, time_mask=time_mask, hint=hint)

    def make_belief_tokens(self, X_nodes, X_edges, time_mask=None):
        return self.belief(X_nodes, X_edges, time_mask)

    def predict_eps(self, z_t_tokens, kv_tokens, b_global, t):
        return self.diffusion.predict_eps(z_t_tokens, kv_tokens, b_global, t)

    def q_sample(self, z0_tokens, t, noise=None):
        return self.diffusion.q_sample(z0_tokens, t, noise)

    def forward(self, batch):
        nodes = batch["X_nodes"]
        edges = batch["X_edges"]
        mask = batch.get("time_mask")
        z0 = self.znorm.normalize(self.encode_to_z(nodes, edges, mask))
        kv_tokens, b_global, aux = self.make_belief_tokens(nodes, edges, mask)
        t = torch.randint(self.diffusion.num_timesteps, (nodes.size(0),), device=nodes.device)
        noise = torch.randn_like(z0)
        z_t = self.q_sample(z0, t, noise)
        prediction = self.diffusion(z_t, kv_tokens, b_global, t)

        if self.pred_mode == "v":
            alpha_bar = self.diffusion.alphas_cumprod[t].view(-1, 1, 1)
            signal = alpha_bar.clamp_min(1e-12).sqrt()
            sigma = (1.0 - alpha_bar).clamp_min(1e-12).sqrt()
            target = signal * noise - sigma * z0
        else:
            target = noise
        loss = F.mse_loss(prediction, target)
        logs = {
            "loss": loss.detach(),
            "t_mean": t.float().mean(),
            "znorm_fitted": self.znorm.fitted.to(dtype=nodes.dtype),
            "pred_mode": self.pred_mode,
        }
        return {"loss": loss, "logs": logs, "aux": aux}

    def forward_train_step(self, batch):
        return self(batch)

    @torch.no_grad()
    def fit_z_stats(
        self,
        data_loader,
        device=None,
        use_mu_only: bool = False,
        max_batches: Optional[int] = None,
    ):
        if device is None:
            device = self.znorm.mean.device
        count = 0
        for index, batch in enumerate(data_loader):
            nodes = batch["X_nodes"].to(device, non_blocking=True)
            edges = batch["X_edges"].to(device, non_blocking=True)
            mask = batch.get("time_mask")
            if mask is not None:
                mask = mask.to(device, non_blocking=True)
            mu, logvar = self.vae.encoder(nodes, edges, time_mask=mask)
            z = mu if use_mu_only else self.vae.reparameterize(mu, logvar)
            z = z.reshape(-1, self.z_dim)

            size = z.size(0)
            batch_mean = z.mean(dim=0)
            batch_m2 = ((z - batch_mean) ** 2).sum(dim=0)
            if count == 0:
                mean = batch_mean
                m2 = batch_m2
            else:
                total = count + size
                delta = batch_mean - mean
                mean = mean + delta * (size / total)
                m2 = m2 + batch_m2 + delta.square() * (count * size / total)
            count += size
            if max_batches is not None and index + 1 >= max_batches:
                break

        if count == 0:
            raise ValueError("Fitting latent statistics requires a nonempty batch.")
        variance = (m2 / max(count - 1, 1)).clamp_min(1e-8)
        self.znorm.set_stats(mean, variance.sqrt())

    @torch.no_grad()
    def reverse_latents(self, kv_tokens, b_global, guidance_scale: float = 1.5):
        batch_size = b_global.size(0)
        num_tokens = self.vae.num_latent_tokens
        device = b_global.device
        x = torch.randn(batch_size, num_tokens, self.z_dim, device=device)
        uncond_kv = torch.zeros_like(kv_tokens)
        uncond_global = torch.zeros_like(b_global)
        diffusion = self.diffusion

        for step in reversed(range(diffusion.num_timesteps)):
            t = torch.full((batch_size,), step, device=device, dtype=torch.long)
            if guidance_scale and guidance_scale > 0.0:
                eps = diffusion.predict_eps_cfg(
                    x,
                    kv_tokens,
                    b_global,
                    t,
                    guidance_scale=guidance_scale,
                    uncond_kv_tokens=uncond_kv,
                    uncond_b_global=uncond_global,
                )
            else:
                eps = diffusion.predict_eps(x, kv_tokens, b_global, t)

            beta = diffusion.betas[step]
            alpha = diffusion.alphas[step]
            alpha_bar = diffusion.alphas_cumprod[step]
            sigma = (1.0 - alpha_bar).clamp_min(1e-12).sqrt()
            if step > 0:
                x = (x - (beta / sigma) * eps) / alpha.clamp_min(1e-12).sqrt()
                x = x + beta.clamp_min(1e-12).sqrt() * torch.randn_like(x)
            else:
                x = (x - sigma * eps) / alpha_bar.clamp_min(1e-12).sqrt()
        return x

    @torch.no_grad()
    def sample_and_decode(
        self,
        X_nodes_ctx: torch.Tensor,
        X_edges_ctx: torch.Tensor,
        time_mask_ctx: Optional[torch.Tensor] = None,
        out_T: Optional[int] = None,
        out_N: Optional[int] = None,
        guidance_scale: float = 1.5,
    ):
        steps, num_nodes = X_nodes_ctx.shape[1:3]
        if out_T is None:
            out_T = steps
        if out_N is None:
            out_N = num_nodes
        if (out_T, out_N) != (steps, num_nodes):
            raise ValueError("The decoder output must match the context length and node count.")
        was_training = self.training
        self.eval()
        try:
            kv_tokens, b_global, _ = self.make_belief_tokens(
                X_nodes_ctx, X_edges_ctx, time_mask_ctx
            )
            z = self.reverse_latents(kv_tokens, b_global, guidance_scale)
            hint = self.vae.encode_context(X_nodes_ctx, X_edges_ctx, time_mask_ctx)
            return self.decode_from_z(
                self.znorm.denormalize(z), out_T, out_N, time_mask=time_mask_ctx, hint=hint
            )
        finally:
            self.train(was_training)
