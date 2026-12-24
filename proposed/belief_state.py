from typing import Optional

import torch
from torch import nn

from .vae import masked_mean, sinusoidal_pe


class SimpleBeliefState(nn.Module):
    def __init__(self, edge_index: torch.Tensor, d_b: int = 128, H: int = 64):
        super().__init__()
        self.d_b = d_b
        self.node_mlp = nn.Sequential(nn.Linear(7, d_b), nn.GELU(), nn.Linear(d_b, d_b))
        self.edge_mlp = nn.Sequential(nn.Linear(4, d_b), nn.GELU(), nn.Linear(d_b, d_b))
        self.fuse = nn.Sequential(nn.Linear(2 * d_b, d_b), nn.GELU(), nn.Linear(d_b, d_b))
        self.to_mu = nn.Linear(d_b, d_b)
        self.to_logvar = nn.Linear(d_b, d_b)
        self.kv_proj = nn.Linear(d_b, H)
        self.register_buffer("edge_dst_index", edge_index[:, 1].clone(), persistent=False)

    def forward(
        self,
        X_nodes: torch.Tensor,
        X_edges: torch.Tensor,
        time_mask: Optional[torch.Tensor] = None,
    ):
        batch_size, steps, num_nodes, _ = X_nodes.shape
        if X_edges.size(2) != self.edge_dst_index.numel():
            raise ValueError("The edge count must match the graph topology.")

        nodes = self.node_mlp(X_nodes)
        edges = self.edge_mlp(X_edges)
        positions = sinusoidal_pe(steps, self.d_b, nodes.device)
        nodes = nodes + positions.view(1, steps, 1, self.d_b)

        messages = []
        for node in range(num_nodes):
            incoming = self.edge_dst_index == node
            if incoming.any():
                message = edges[:, :, incoming, :].mean(dim=2)
            else:
                message = nodes.new_zeros(batch_size, steps, self.d_b)
            messages.append(message)

        features = self.fuse(torch.cat([nodes, torch.stack(messages, dim=2)], dim=-1))
        mu = self.to_mu(features)
        logvar = self.to_logvar(features).clamp(-8.0, 8.0)
        belief = mu
        if self.training:
            belief = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

        tokens = belief.reshape(batch_size, steps * num_nodes, self.d_b)
        kv_tokens = self.kv_proj(tokens)
        global_belief = masked_mean(mu, time_mask, dims=(1, 2))
        aux = {"mu_seq": mu, "logvar_seq": logvar, "belief_seq": tokens}
        return kv_tokens, global_belief, aux
