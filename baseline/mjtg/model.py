from typing import List, Tuple

import torch
from torch import nn

from . import config as cfg


class VAE(nn.Module):
    def __init__(self, z_dim: int, scene_len: int, scene_dim: int):
        super().__init__()
        self.z_dim = z_dim
        self.seq_dim = scene_dim
        self.seq_len = scene_len
        self.input_size = 128
        self.num_layers = 1
        self.hidden_size_encoder = 256
        self.hidden_size_decoder = 256
        self.embedding_encoder = nn.Sequential(nn.Linear(self.seq_dim, self.input_size), nn.ReLU())
        self.encoder_gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size_encoder,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.encoder = nn.Linear(2 * self.hidden_size_encoder, 2 * z_dim)
        self.z2hidden = nn.Sequential(nn.Linear(self.z_dim, self.hidden_size_decoder), nn.ReLU())
        self.hidden2input = nn.Sequential(
            nn.Linear(self.hidden_size_decoder, self.input_size // 2), nn.ReLU()
        )
        self.decoder_gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size_decoder,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.embedding_decoder = nn.Sequential(
            nn.Linear(self.seq_dim, self.input_size // 2), nn.ReLU()
        )
        self.decoder = nn.Linear(self.hidden_size_decoder, self.seq_dim)

    def encode_stats(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        x_embedding = self.embedding_encoder(x)
        hidden_encoder = torch.zeros(
            self.num_layers * 2,
            batch_size,
            self.hidden_size_encoder,
            device=x.device,
            dtype=x.dtype,
        )
        output, states = self.encoder_gru(x_embedding, hidden_encoder)
        endpoints = torch.cat((states[-2], states[-1]), dim=-1)
        stats = self.encoder(0.5 * (endpoints + output.mean(dim=1)))
        return stats[:, : self.z_dim], stats[:, self.z_dim :].clamp(-12.0, 6.0)

    @staticmethod
    def reparametrize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + logvar.div(2).exp() * torch.randn_like(mu)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        mu, logvar = self.encode_stats(x)
        return self.reparametrize(mu, logvar), [mu, logvar]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        batch_size = z.size(0)
        start_point = torch.zeros(batch_size, 1, self.seq_dim, device=z.device, dtype=z.dtype)
        hidden_decoder = self.z2hidden(z.view(batch_size, 1, self.z_dim)).permute(1, 0, 2)
        latent_context = self.hidden2input(hidden_decoder.permute(1, 0, 2))
        current_stage = self.embedding_decoder(start_point)
        start_embedding = torch.cat((current_stage, latent_context), dim=2)
        x_recon = []
        for _ in range(self.seq_len):
            output, hidden_decoder = self.decoder_gru(start_embedding, hidden_decoder)
            x_cur = self.decoder(output[:, -1, :]).view(batch_size, -1, self.seq_dim)
            x_recon.append(x_cur.view(batch_size, -1))
            current_stage = self.embedding_decoder(x_cur)
            hidden = self.hidden2input(hidden_decoder.permute(1, 0, 2)) + latent_context
            start_embedding = torch.cat((current_stage, hidden), dim=2)
        return torch.stack(x_recon, dim=0).permute(1, 0, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        z, statistics = self.encode(x)
        return self.decode(z), statistics


def latent_network(d_z, d_model, layer_num, output_dim):
    layers: List[nn.Module] = []
    for i in range(layer_num):
        layers.append(nn.Linear(d_z if i == 0 else d_model, d_model))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
    layers.append(nn.Linear(d_model, output_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, d_z: int, d_model: int, layer_num: int = 3):
        super().__init__()
        self.fw_layer = latent_network(d_z, d_model, layer_num, 2 * d_z)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_gate, dz = self.fw_layer(x).chunk(2, dim=-1)
        gate_value = self.gate(input_gate)
        return (1 - gate_value) * x + gate_value * dz


class Critic(nn.Module):
    def __init__(self, d_z: int, d_model: int, layer_num: int = 3, num_output: int = 1):
        super().__init__()
        self.fw_layer = latent_network(d_z, d_model, layer_num, num_output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fw_layer(x)


def kld_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)


class MJTG(nn.Module):
    def __init__(self, n, horizon, dt, device):
        super().__init__()
        self.n, self.horizon, self.dt = n, horizon, dt
        self.vae = VAE(cfg.LATENT_DIM, horizon, 2 * n)
        self.actor = Actor(cfg.LATENT_DIM, 256, layer_num=2)

        self.critic = Critic(2 * cfg.LATENT_DIM, 256, layer_num=2)
        self.register_buffer("actor_updates", torch.zeros((), dtype=torch.long))
        self.to(device)
        self.opts = {
            "vae": torch.optim.Adam(self.vae.parameters(), lr=cfg.VAE_LR),
            "actor": torch.optim.RMSprop(self.actor.parameters(), lr=cfg.GAN_LR),
            "critic": torch.optim.RMSprop(self.critic.parameters(), lr=cfg.GAN_LR),
        }

    def optimizer_state(self):
        return {name: opt.state_dict() for name, opt in self.opts.items()}

    def load_optimizer_state(self, state):
        for name, opt in self.opts.items():
            opt.load_state_dict(state[name])

    def _sequence(self, ref):
        if ref.ndim != 4 or ref.shape[1:] != (self.n, self.horizon, 2):
            raise ValueError("Expected complete reference [B,N,T,2]")
        return ref.transpose(1, 2).flatten(2) / cfg.SCALE_M

    def _paired(self, pred, target):
        error = pred - target
        position = error.square().mean()
        velocity = (error.diff(dim=1) / self.dt).square().mean()
        return position + cfg.VELOCITY_WEIGHT * velocity

    def _step(self, name, loss):
        opt = self.opts[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(getattr(self, name).parameters(), 5.0, error_if_nonfinite=True)
        opt.step()


def build(n, horizon, dt, device):
    return MJTG(n, horizon, dt, device)
