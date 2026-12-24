import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .data import complete_graph


def masked_mean(x, mask, dims, eps=1e-8):
    if mask is None:
        return x.mean(dim=dims)
    while mask.dim() < x.dim():
        mask = mask.unsqueeze(-1)
    totals = (x * mask).sum(dim=dims)
    counts = mask.sum(dim=dims).clamp_min(eps)
    return totals / counts


def compute_ade(pred_xy, target_xy, time_mask):
    distances = torch.linalg.norm(pred_xy - target_xy, dim=-1)
    return masked_mean(distances, time_mask, dims=(1,)).mean()


def sinusoidal_pe(T: int, D: int, device: torch.device):
    pe = torch.zeros(T, D, device=device)
    position = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.arange(0, D, 2, device=device, dtype=torch.float32)
    div_term = torch.exp(frequencies * (-math.log(10000.0) / max(1, D)))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: D // 2])
    return pe


def _padding_mask(time_mask, num_nodes):
    if time_mask is None or time_mask.all():
        return None
    return (time_mask == 0).repeat_interleave(num_nodes, dim=1)


class EdgeMLP(nn.Module):
    def __init__(self, edge_dim, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(edge_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x_edge):
        return self.net(x_edge)


class FiLM(nn.Module):
    def __init__(self, z_dim, d_model):
        super().__init__()
        self.to_scale = nn.Linear(z_dim, d_model)
        self.to_shift = nn.Linear(z_dim, d_model)

    def forward(self, h, z):
        gamma = self.to_scale(z)[:, None, None, :]
        beta = self.to_shift(z)[:, None, None, :]
        return h * (1 + gamma) + beta


class STTransformer(nn.Module):
    def __init__(self, d_model, nheads=8, nlayers=3, dropout=0.2, z_dim=None):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nheads, batch_first=True, dropout=dropout
            )
            for _ in range(nlayers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.film = FiLM(z_dim, d_model) if z_dim is not None else None

    def forward(self, h, mask=None, z=None):
        x = h.flatten(1, 2)
        padding = _padding_mask(mask, h.size(2))
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=padding)
            if self.film is not None and z is not None:
                x = self.film(x.view_as(h), z).flatten(1, 2)
        return self.norm(x).view_as(h)


class GATv2Edge(nn.Module):
    def __init__(self, d_model, nheads=8, dropout=0.2, edge_index=None):
        super().__init__()
        if d_model % nheads != 0:
            raise ValueError("d_model must be divisible by nheads")
        self.d_model = d_model
        self.nheads = nheads
        self.head_dim = d_model // nheads
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.lin_node = nn.Linear(d_model, d_model, bias=False)
        self.lin_edge = nn.Linear(d_model, d_model, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(nheads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.out_proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

        if edge_index is None:
            edge_index = complete_graph(3)
        edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        if edge_index.ndim != 2 or edge_index.size(1) != 2:
            raise ValueError("edge_index must have shape [E, 2]")
        self.register_buffer("edge_index", edge_index, persistent=False)

    def _gat_aggregate(self, h, e):
        batch, steps, num_nodes, _ = h.shape
        num_edges = self.edge_index.size(0)
        if e.size(2) != num_edges:
            raise ValueError(f"Expected {num_edges} edges, received {e.size(2)}")

        nodes = self.lin_node(h).view(batch, steps, num_nodes, self.nheads, self.head_dim)
        edges = self.lin_edge(e).view(batch, steps, num_edges, self.nheads, self.head_dim)
        src, dst = self.edge_index.unbind(dim=1)
        values = nodes[:, :, src]
        features = values + nodes[:, :, dst] + edges
        logits = (self.leaky_relu(features) * self.attn_vec).sum(dim=-1)

        messages = []
        for node in range(num_nodes):
            incoming = dst == node
            if incoming.any():
                weights = logits[:, :, incoming].softmax(dim=2)
                weights = self.dropout(weights).unsqueeze(-1)
                message = (weights * values[:, :, incoming]).sum(dim=2)
            else:
                message = h.new_zeros((batch, steps, self.nheads, self.head_dim))
            messages.append(message)
        return torch.stack(messages, dim=2).flatten(-2)

    def forward(self, h, e, mask=None):
        messages = self._gat_aggregate(self.ln1(h), e)
        h = h + self.out_proj(self.dropout(messages))
        h = h + self.dropout(self.ffn(self.ln2(h)))
        if mask is not None:
            h = h * mask.float()[:, :, None, None]
        return h


class GraphEncoder(nn.Module):
    def __init__(
        self,
        node_dim,
        edge_dim,
        d_model,
        z_dim,
        st_blocks_enc=4,
        nheads=8,
        dropout=0.2,
        edges_index=None,
        *,
        num_latent_tokens: int,
    ):
        super().__init__()
        self.d_model = d_model
        self.node_proj = nn.Linear(node_dim, d_model)
        self.edge_mlp = EdgeMLP(edge_dim, d_model)
        self.gat = GATv2Edge(d_model, nheads, dropout, edge_index=edges_index)
        self.stt = STTransformer(d_model, nheads, st_blocks_enc, dropout)
        self.queries = nn.Parameter(torch.randn(1, num_latent_tokens, d_model) * 0.12)
        self.tokenize = nn.MultiheadAttention(d_model, nheads, batch_first=True)
        self.to_mu = nn.Linear(d_model, z_dim)
        self.to_logvar = nn.Linear(d_model, z_dim)

    def encode_context(self, x_node, x_edge, time_mask=None):
        h = self.node_proj(x_node)
        pe = sinusoidal_pe(h.size(1), self.d_model, h.device)
        return self.gat(h + pe[None, :, None, :], self.edge_mlp(x_edge), mask=time_mask)

    def forward(self, x_node, x_edge, time_mask=None):
        context = self.encode_context(x_node, x_edge, time_mask)
        memory = self.stt(context, mask=time_mask).flatten(1, 2)
        tokens, _ = self.tokenize(
            self.queries.expand(x_node.size(0), -1, -1),
            memory,
            memory,
            key_padding_mask=_padding_mask(time_mask, x_node.size(2)),
            need_weights=False,
        )
        mu = self.to_mu(tokens).float()
        logvar = self.to_logvar(tokens).float().clamp(-8, 8)
        return mu, logvar


class GraphDecoder(nn.Module):
    def __init__(
        self,
        node_dim,
        d_model,
        z_dim,
        st_blocks_dec=4,
        nheads=8,
        dropout=0.2,
        max_nodes=8,
        hint_feature_dropout_p=0.1,
        hint_token_dropout_p=0.2,
        hint_token_replace="dec_token",
        *,
        num_latent_tokens: int,
    ):
        super().__init__()
        self.num_latent_tokens = num_latent_tokens
        self.z_dim = z_dim
        self.d_model = d_model
        self.node_dim = node_dim
        self.max_nodes = max_nodes
        self.hint_feature_dropout_p = float(hint_feature_dropout_p)
        self.hint_token_dropout_p = float(hint_token_dropout_p)
        self.hint_token_replace = hint_token_replace

        latent_dim = num_latent_tokens * z_dim
        self.stt = STTransformer(d_model, nheads, st_blocks_dec, dropout, z_dim=latent_dim)
        self.film = FiLM(latent_dim, d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, node_dim),
        )
        self.dec_token = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        self.node_id_emb = nn.Embedding(max_nodes, d_model)
        nn.init.normal_(self.node_id_emb.weight, std=0.02)
        self.hint_proj = nn.Linear(d_model, d_model)

    def set_hint_dropouts(self, feature_p=None, token_p=None):
        if feature_p is not None:
            self.hint_feature_dropout_p = float(feature_p)
        if token_p is not None:
            self.hint_token_dropout_p = float(token_p)

    def _apply_token_dropout(self, h, time_mask):
        if not self.training or self.hint_token_dropout_p <= 0:
            return h

        batch, steps, nodes, _ = h.shape
        shape = (batch, steps, nodes, 1)
        if time_mask is None:
            valid = torch.ones(shape, dtype=torch.bool, device=h.device)
        else:
            valid = time_mask.bool()[:, :, None, None].expand(shape)
        keep = valid & (torch.rand(shape, device=h.device) >= self.hint_token_dropout_p)

        keep_flat = keep.view(batch, -1)
        valid_flat = valid.reshape(batch, -1)
        empty = valid_flat.any(dim=1) & ~keep_flat.any(dim=1)
        for b in torch.where(empty)[0].tolist():
            candidates = torch.where(valid_flat[b])[0]
            choice = torch.randint(candidates.numel(), (1,), device=h.device)
            keep_flat[b, candidates[choice]] = True

        if self.hint_token_replace.lower() == "zero":
            replacement = torch.zeros_like(h)
        else:
            replacement = self.dec_token.expand_as(h).contiguous()
        return keep.to(h.dtype) * h + (~keep).to(h.dtype) * replacement

    def forward(self, z, T, N, time_mask=None, hint=None):
        if z.shape[1:] != (self.num_latent_tokens, self.z_dim):
            raise ValueError(
                f"Expected latent shape [B, {self.num_latent_tokens}, {self.z_dim}]"
            )
        z = z.flatten(1)
        shape = (z.size(0), T, N, self.d_model)
        if hint is None:
            h = self.dec_token.expand(shape).contiguous()
        else:
            if hint.shape != shape:
                raise ValueError(f"Expected hint shape {shape}, received {tuple(hint.shape)}")
            h = F.dropout(hint, p=self.hint_feature_dropout_p, training=self.training)

        pe = sinusoidal_pe(T, self.d_model, h.device)
        node_ids = torch.arange(N, device=h.device).view(1, 1, N)
        h = h + pe[None, :, None, :] + self.node_id_emb(node_ids)
        if hint is not None:
            h = self._apply_token_dropout(h, time_mask)

        h = self.film(h, z)
        h = self.stt(h, mask=time_mask, z=z)
        return self.head(self.film(h, z))


class GraphVAE(nn.Module):
    def __init__(
        self,
        node_dim=7,
        edge_dim=4,
        d_model=128,
        z_dim=64,
        st_blocks_enc=4,
        st_blocks_dec=4,
        nheads=8,
        dropout=0.2,
        beta=0.0,
        edges_index=None,
        free_bits=0.0,
        decoder_hint_feature_dropout_p=0.1,
        decoder_hint_token_dropout_p=0.2,
        decoder_hint_token_replace="dec_token",
        *,
        num_latent_tokens: int = 4,
    ):
        super().__init__()
        if type(num_latent_tokens) is not int or num_latent_tokens < 1:
            raise ValueError("num_latent_tokens must be a positive integer")
        self.num_latent_tokens = num_latent_tokens
        self.z_dim = z_dim
        self.beta = float(beta)
        self.free_bits = float(free_bits)
        self.use_capacity_anneal = False
        self.gamma_default = 10.0

        self.encoder = GraphEncoder(
            node_dim,
            edge_dim,
            d_model,
            z_dim,
            st_blocks_enc,
            nheads,
            dropout,
            edges_index=edges_index,
            num_latent_tokens=num_latent_tokens,
        )
        self.decoder = GraphDecoder(
            node_dim,
            d_model,
            z_dim,
            st_blocks_dec,
            nheads,
            dropout,
            hint_feature_dropout_p=decoder_hint_feature_dropout_p,
            hint_token_dropout_p=decoder_hint_token_dropout_p,
            hint_token_replace=decoder_hint_token_replace,
            num_latent_tokens=num_latent_tokens,
        )

    def set_beta(self, beta_value: float):
        self.beta = float(beta_value)

    def set_capacity_anneal(self, use: bool = True, gamma: Optional[float] = None):
        self.use_capacity_anneal = bool(use)
        if gamma is not None:
            self.gamma_default = float(gamma)

    def set_hint_dropout_ps(self, feature_p=None, token_p=None):
        self.decoder.set_hint_dropouts(feature_p, token_p)

    @staticmethod
    def _kl_per_dim(mu, logvar):
        return 0.5 * (torch.exp(logvar) + mu**2 - 1.0 - logvar)

    @staticmethod
    def kl_to_standard_normal(mu, logvar):
        return 0.5 * torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=(1, 2))

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def encode_context(self, X_nodes, X_edges, time_mask=None):
        return self.encoder.encode_context(X_nodes, X_edges, time_mask)

    def forward(
        self,
        batch,
        *,
        C_t: Optional[float] = None,
        gamma: Optional[float] = None,
        use_capacity_anneal: Optional[bool] = None,
    ):
        nodes = batch["X_nodes"]
        edges = batch["X_edges"]
        targets = batch["Y_nodes"]
        mask = batch.get("time_mask")
        _, steps, num_nodes, _ = nodes.shape

        mu, logvar = self.encoder(nodes, edges, time_mask=mask)
        z = self.reparameterize(mu, logvar)
        hint = self.encode_context(nodes, edges, mask)
        y_hat = self.decoder(z, T=steps, N=num_nodes, time_mask=mask, hint=hint)

        ade = compute_ade(y_hat[..., :2], targets[..., :2], mask)
        kl_mean = self.kl_to_standard_normal(mu, logvar).mean()
        logs = {"ade": ade.detach(), "kl_raw": kl_mean.detach()}

        if use_capacity_anneal is None:
            use_capacity_anneal = self.use_capacity_anneal
        if use_capacity_anneal:
            gamma = self.gamma_default if gamma is None else float(gamma)
            capacity = 0.0 if C_t is None else float(C_t)
            penalty = gamma * (kl_mean - capacity) ** 2
            loss = ade + penalty
            logs.update(
                kl_mean=kl_mean.detach(),
                C_t=torch.tensor(capacity, device=ade.device),
                gamma=torch.tensor(gamma, device=ade.device),
                cap_pen=penalty.detach(),
                beta=torch.tensor(0.0, device=ade.device),
                free_bits=torch.tensor(0.0, device=ade.device),
            )
        else:
            kl = self._kl_per_dim(mu, logvar)
            if self.free_bits > 0:
                kl = kl.clamp_min(self.free_bits)
            kl_eff = kl.sum(dim=(1, 2)).mean()
            loss = ade + self.beta * kl_eff
            logs.update(
                kl=kl_eff.detach(),
                beta=torch.tensor(self.beta, device=ade.device),
                free_bits=torch.tensor(self.free_bits, device=ade.device),
            )

        logs["loss"] = loss.detach()
        return loss, logs, {"y_hat": y_hat, "z": z, "mu": mu, "logvar": logvar}
