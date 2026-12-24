import math

import torch
from torch import nn


class GlobalAdaLN(nn.Module):
    def __init__(self, hidden_dim: int, time_dim: int, cond_dim: int):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * hidden_dim))
        self.cond_mlp = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor, b_global: torch.Tensor):
        time_scale, time_shift = self.time_mlp(time_emb).chunk(2, dim=-1)
        cond_scale, cond_shift = self.cond_mlp(b_global).chunk(2, dim=-1)
        scale = 1 + time_scale + cond_scale
        shift = time_shift + cond_shift
        return self.norm(x) * scale.unsqueeze(1) + shift.unsqueeze(1)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2:
            raise ValueError("Rotary embeddings require an even head dimension")
        self.dim = dim
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        index = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", index, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)

    def apply_rope(self, pos: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        pos = pos.unsqueeze(0).unsqueeze(2)
        return t * pos.cos() + self._rotate_half(t) * pos.sin()


class DiT(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        time_dim: int,
        cond_dim: int,
        cond_drop_prob: float = 0.1,
        cross_attn_dropout: float = 0.1,
    ):
        super().__init__()
        if num_heads <= 0 or hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by a positive num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.cond_drop_prob = cond_drop_prob
        self.rotary = RotaryEmbedding(self.head_dim)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)

        self.q_cross = nn.Linear(hidden_dim, hidden_dim)
        self.k_cross = nn.Linear(hidden_dim, hidden_dim)
        self.v_cross = nn.Linear(hidden_dim, hidden_dim)
        self.o_cross = nn.Linear(hidden_dim, hidden_dim)
        self.cross_attn_dropout = nn.Dropout(cross_attn_dropout)

        self.mlp_fc1 = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.gate = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.act = nn.GELU()
        self.mlp_fc2 = nn.Linear(4 * hidden_dim, hidden_dim)

        self.ga_self = GlobalAdaLN(hidden_dim, time_dim, cond_dim)
        self.ga_cross = GlobalAdaLN(hidden_dim, time_dim, cond_dim)
        self.ga_mlp = GlobalAdaLN(hidden_dim, time_dim, cond_dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_heads, self.head_dim))

    def _attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        values = torch.matmul(torch.softmax(scores, dim=-1), v)
        return values.transpose(1, 2).flatten(2)

    def _maybe_drop_condition(self, kv_tokens: torch.Tensor, b_global: torch.Tensor):
        if self.training and self.cond_drop_prob > 0:
            keep = torch.rand((), device=kv_tokens.device) >= self.cond_drop_prob
            kv_tokens = kv_tokens * keep.to(kv_tokens.dtype)
            b_global = b_global * keep.to(b_global.dtype)
        return kv_tokens, b_global

    def forward(
        self,
        x: torch.Tensor,
        kv_tokens: torch.Tensor,
        b_global: torch.Tensor,
        time_emb: torch.Tensor,
        rotary_pos: torch.Tensor,
    ) -> torch.Tensor:
        h = self.ga_self(x, time_emb, b_global)
        q = self._split_heads(self.q_proj(h))
        k = self._split_heads(self.k_proj(h))
        v = self._split_heads(self.v_proj(h))
        q = self.rotary.apply_rope(rotary_pos, q)
        k = self.rotary.apply_rope(rotary_pos, k)
        x = self.o_proj(self._attn(q, k, v)) + x

        kv_tokens, b_global = self._maybe_drop_condition(kv_tokens, b_global)
        h = self.ga_cross(x, time_emb, b_global)
        q = self._split_heads(self.q_cross(h))
        k = self._split_heads(self.k_cross(kv_tokens))
        v = self._split_heads(self.v_cross(kv_tokens))
        x = self.o_cross(self.cross_attn_dropout(self._attn(q, k, v))) + x

        h = self.ga_mlp(x, time_emb, b_global)
        features = self.act(self.mlp_fc1(h))
        gate = torch.sigmoid(self.gate(h))
        return self.mlp_fc2(features * gate) + x


class LatentDiffusion(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 12,
        num_heads: int = 4,
        time_dim: int = 256,
        cond_dim: int = 128,
        diffusion_steps: int = 1000,
        pred_mode: str = "v",
        cond_drop_prob: float = 0.1,
    ):
        super().__init__()
        if num_layers < 1 or diffusion_steps < 1:
            raise ValueError("num_layers and diffusion_steps must be positive")
        if not 0 <= cond_drop_prob <= 1:
            raise ValueError("cond_drop_prob must be between 0 and 1")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.time_dim = time_dim
        self.cond_dim = cond_dim
        self.num_timesteps = diffusion_steps
        self.set_pred_mode(pred_mode)

        self.t_embed_table = nn.Embedding(diffusion_steps, time_dim)
        self.t_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.blocks = nn.ModuleList(
            DiT(hidden_dim, num_heads, time_dim, cond_dim, cond_drop_prob)
            for _ in range(num_layers)
        )
        self.rotary = RotaryEmbedding(hidden_dim // num_heads)
        self.proj_in = nn.Linear(hidden_dim, hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, hidden_dim)

        betas = self.cosine_beta_schedule(diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas", torch.sqrt(alphas))
        self.register_buffer("sqrt_one_minus_alphas", torch.sqrt(1.0 - alphas))
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def forward(
        self,
        x: torch.Tensor,
        kv_tokens: torch.Tensor,
        b_global: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        time_emb = self.t_mlp(self.t_embed_table(t.long()))
        rotary_pos = self.rotary(x.size(1), x.device)
        residual = self.proj_in(x)
        h = residual
        for block in self.blocks:
            h = block(h, kv_tokens, b_global, time_emb, rotary_pos)
        return self.proj_out(h + residual)

    @staticmethod
    def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float32)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        return betas.clamp(1e-6, 0.999)

    def set_pred_mode(self, mode: str = "v"):
        if mode not in ("eps", "v"):
            raise ValueError("pred_mode must be 'eps' or 'v'")
        self.pred_mode = mode

    def get_alpha_terms(self, t: torch.Tensor):
        t = t.long()
        signal = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        noise = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return signal, noise

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise=None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        signal_scale, noise_scale = self.get_alpha_terms(t)
        return signal_scale * x0 + noise_scale * noise

    @torch.no_grad()
    def pred_x0_from_v(self, x_t, v_pred, t):
        signal_scale, noise_scale = self.get_alpha_terms(t)
        return signal_scale * x_t - noise_scale * v_pred

    def predict_eps(self, x_t, kv_tokens, b_global, t):
        raw = self(x_t, kv_tokens, b_global, t)
        if self.pred_mode == "eps":
            return raw
        x0 = self.pred_x0_from_v(x_t, raw, t)
        signal_scale, noise_scale = self.get_alpha_terms(t)
        return (x_t - signal_scale * x0) / (noise_scale + 1e-12)

    def predict_eps_cfg(
        self,
        x_t,
        kv_tokens,
        b_global,
        t,
        guidance_scale: float = 0.0,
        uncond_kv_tokens=None,
        uncond_b_global=None,
    ):
        conditional = self.predict_eps(x_t, kv_tokens, b_global, t)
        if guidance_scale is None or guidance_scale == 0.0:
            return conditional
        if uncond_kv_tokens is None:
            uncond_kv_tokens = torch.zeros_like(kv_tokens)
        if uncond_b_global is None:
            uncond_b_global = torch.zeros_like(b_global)
        unconditional = self.predict_eps(x_t, uncond_kv_tokens, uncond_b_global, t)
        return unconditional + guidance_scale * (conditional - unconditional)
