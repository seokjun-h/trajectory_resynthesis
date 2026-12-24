import torch
from torch import nn

from . import config as cfg
from .attention import TemporallyBatchedAdditiveAttention


def _derivative(signal, dt):
    delta = (signal[..., 1:, :] - signal[..., :-1, :]) / dt
    return torch.cat((delta[..., :1, :], delta), dim=-2)


def action_sequence(x, dt):
    p0 = x[..., :1, :] / cfg.POS_SCALE
    velocity = (x[..., 1:, :] - x[..., :-1, :]) / (dt * cfg.VEL_SCALE)
    return torch.cat((p0, velocity), dim=-2)


def integrate(actions, dt):
    p0 = actions[..., :1, :] * cfg.POS_SCALE
    displacement = actions[..., 1:, :].cumsum(dim=-2) * (dt * cfg.VEL_SCALE)
    return torch.cat((p0, p0 + displacement), dim=-2)


class EpisodeEncoder(nn.Module):
    def __init__(self, n, horizon, dt):
        super().__init__()
        self.n, self.horizon, self.dt = n, horizon, dt

        ids = torch.arange(n).expand(n, n)
        self.register_buffer("neighbors", ids[~torch.eye(n, dtype=torch.bool)].reshape(n, n - 1))
        self.node = nn.LSTM(6, 32, batch_first=True, bidirectional=True)
        self.edge = nn.LSTM(12, 32, batch_first=True, bidirectional=True)
        self.influence = TemporallyBatchedAdditiveAttention(64, 64)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.n, self.horizon, 2):
            raise ValueError("expected full [B,N,T,2] position input")
        b, n, t, _ = x.shape
        velocity = _derivative(x, self.dt)
        acceleration = _derivative(velocity, self.dt)

        state = torch.cat(
            (x / cfg.POS_SCALE, velocity / cfg.VEL_SCALE, acceleration / cfg.ACC_SCALE), dim=-1
        )
        node, _ = self.node(state.reshape(b * n, t, 6))
        source = state.unsqueeze(2).expand(-1, -1, n - 1, -1, -1)
        relative = state[:, self.neighbors] - source
        edge_input = torch.cat((source, relative), dim=-1)
        edge, _ = self.edge(edge_input.reshape(b * n * (n - 1), t, 12))
        influence, _ = self.influence(edge.reshape(b * n, n - 1, t, 64), node)
        context = torch.cat((node, influence), dim=-1)
        return context, context.mean(dim=1)


class EpisodeTrajectron(nn.Module):
    def __init__(self, n, horizon, dt):
        super().__init__()
        if n < 2 or horizon < 2 or dt <= 0:
            raise ValueError("expected N>=2, T>=2, dt>0")
        self.n, self.horizon, self.dt = n, horizon, dt
        self.encoder = EpisodeEncoder(n, horizon, dt)
        self.prior = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, cfg.MODES))
        self.target = nn.LSTM(2, 32, batch_first=True, bidirectional=True)
        self.posterior = nn.Linear(128 + 64, cfg.MODES)
        self.initial_h = nn.Linear(128 + cfg.MODES, 128)
        self.state_action = nn.Linear(128, 2)
        self.rnn_cell = nn.GRUCell(128 + cfg.MODES + 2, 128)

        self.projection = nn.Linear(128, 5)
        self.initial_projection = nn.Linear(128, 5)

    def _decode(self, context, summary, z):
        hidden = self.initial_h(torch.cat((summary, z), dim=-1))
        action = self.state_action(context[:, 0])
        outputs, params = [], []
        for step, features in enumerate(context.unbind(dim=1)):
            hidden = self.rnn_cell(torch.cat((features, z, action), dim=-1), hidden)
            head = self.initial_projection if step == 0 else self.projection
            raw = head(hidden)
            mu = raw[:, :2]
            log_sigma = raw[:, 2:4].clamp(-6.0, 2.0)
            corr = raw[:, 4:5].tanh() * 0.99

            eps = torch.randn_like(mu)
            noise_y = eps[:, :1] * corr + eps[:, 1:] * (1.0 - corr.square()).sqrt()
            action = mu + log_sigma.exp() * torch.cat((eps[:, :1], noise_y), dim=-1)
            outputs.append(action)
            if self.training:
                params.append(torch.cat((mu, log_sigma, corr), dim=-1))
        return torch.stack(outputs, dim=1), params

    def optimizer_state(self):
        return self.optimizer.state_dict()

    def load_optimizer_state(self, state):
        self.optimizer.load_state_dict(state)


def build(n, horizon, dt, device):
    net = EpisodeTrajectron(n, horizon, dt).to(device)
    net.optimizer = torch.optim.Adam(net.parameters(), lr=cfg.LR)
    return net
