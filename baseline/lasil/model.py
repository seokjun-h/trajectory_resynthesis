import torch
from torch import nn
from torch.distributions import MultivariateNormal

from . import config as cfg


class GraphNet(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        width = cfg.WIDTH
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, width), nn.LayerNorm(width), nn.LeakyReLU(0.2)
        )
        self.edge_attention = nn.Sequential(
            nn.Linear(2 * width + 2, 1, bias=False), nn.LeakyReLU(0.2)
        )
        self.dropout = nn.Dropout(cfg.DROPOUT)
        self.edge_embed = nn.Linear(2 * width + 2, width, bias=False)
        self.decoder = nn.Linear(width, output_dim)
        nn.init.xavier_uniform_(self.decoder.weight, gain=0.1)
        nn.init.zeros_(self.decoder.bias)

    def forward(self, state, center_m, rotate):
        h = self.encoder(state)
        n = h.size(1)
        delta = center_m[:, None, :, :] - center_m[:, :, None, :]
        local = torch.matmul(delta, rotate) / cfg.SCALE_M
        edge = torch.cat(
            (h[:, None].expand(-1, n, -1, -1), local, h[:, :, None].expand(-1, -1, n, -1)), dim=-1
        )
        logits = self.edge_attention(edge).squeeze(-1)
        logits = logits.masked_fill(delta.square().sum(-1) > cfg.RADIUS_M**2, -torch.inf)
        weights = self.dropout(logits.softmax(dim=2))
        pooled = (weights.unsqueeze(-1) * self.edge_embed(edge)).sum(dim=2)
        return self.decoder(pooled.relu())


def rotation(start, goal):
    dx, dy = (goal - start).unbind(-1)
    yaw = torch.atan2(dy, dx)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c, -s, s, c), -1).reshape(*yaw.shape, 2, 2)


def gaussian(params):
    sx, sy = params[..., 3:5].clamp(-6.0, 2.0).exp().unbind(-1)
    cross = params[..., 2].tanh() * sy
    chol = torch.stack((sx, torch.zeros_like(sx), cross, sy), dim=-1)
    return MultivariateNormal(params[..., :2], scale_tril=chol.reshape(*sx.shape, 2, 2))


class FullEpisodeLASIL(nn.Module):
    def __init__(self, n, horizon):
        super().__init__()
        self.n, self.horizon = n, horizon
        latent_dim = cfg.LATENT_DIM

        self.encoder = GraphNet(2 * horizon, 2 * latent_dim)
        self.decoder = GraphNet(2 * (horizon - 1) + latent_dim, 5)
        self.policy_network = GraphNet(2 * horizon + 4, 5 * horizon)

    def _check(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.n, self.horizon, 2):
            raise ValueError("LASIL needs the complete [B,N,T,2] reference")

    def _learner(self, x):
        start = x[:, :, 0]
        rot = rotation(start, x[:, :, -1])
        scene = x / cfg.SCALE_M
        mu, logvar = self.encoder(scene.flatten(2), start, rot).chunk(2, dim=-1)
        logvar = logvar.clamp(-10.0, 6.0)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        context = torch.cat((z, scene[:, :, 1:].flatten(2)), dim=-1)
        rec = gaussian(self.decoder(context, start, rot))
        reconstruction = -rec.log_prob(scene[:, :, 0]).mean()
        kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum(-1).mean()

        displacement = (rec.sample() * cfg.SCALE_M - start).clamp(-6.0, 6.0)
        noisy_start = start + displacement + cfg.NOISE_M * torch.randn_like(start)
        return noisy_start, reconstruction, kl

    def _policy(self, x, origin):
        rot = rotation(origin, x[:, :, -1])
        local = torch.matmul(x - origin.unsqueeze(2), rot) / cfg.SCALE_M
        state = torch.cat((local.flatten(2), origin / cfg.SCALE_M, rot[..., 0]), dim=-1)
        params = self.policy_network(state, origin, rot)
        return gaussian(params.reshape(x.size(0), self.n, self.horizon, 5)), rot, local

    def optimizer_state(self):
        return self.optimizer.state_dict()

    def load_optimizer_state(self, state):
        self.optimizer.load_state_dict(state)


def build(n, horizon, dt, device):
    if (n, horizon) not in ((3, 125), (6, 300)):
        raise ValueError("Unsupported LASIL scenario")
    model = FullEpisodeLASIL(n, horizon).to(device)
    model.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LR, eps=1e-5)
    return model
