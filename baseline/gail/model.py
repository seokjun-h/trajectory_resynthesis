import torch
from torch import nn
from torch.distributions import Normal

from . import config as cfg


def mlp(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 256),
        nn.Tanh(),
        nn.Linear(256, 256),
        nn.Tanh(),
        nn.Linear(256, outputs),
    )


class EpisodeEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gru = nn.GRU(2 * dim, 64, batch_first=True, bidirectional=True)
        self.project = nn.Sequential(nn.Linear(256, cfg.CONTEXT), nn.Tanh())

    def forward(self, features):
        local, ends = self.gru(features)
        summary = torch.cat((ends[0], ends[1]), dim=-1)
        summary = summary[:, None].expand(-1, features.size(1), -1)
        return self.project(torch.cat((local, summary), dim=-1))


class Policy(nn.Module):
    def __init__(self, dim, state_dim):
        super().__init__()
        self.encoder = EpisodeEncoder(dim)

        self.start = mlp(state_dim, dim)
        self.move = mlp(state_dim, dim)
        self.log_std = nn.Parameter(torch.full((2, dim), -2.5))

    def stdev(self):
        return self.log_std.clamp(-5.0, 0.0).exp()

    def sequence_scale(self, steps):
        scale = self.stdev()
        return torch.cat((scale[:1], scale[1:].expand(steps - 1, -1)), dim=0)

    def distribution(self, state, context):
        s = torch.cat((state, context), dim=-1)
        mean = torch.cat((self.start(s[:, :1]), self.move(s[:, 1:])), dim=1)
        sigma = self.sequence_scale(s.size(1))
        return Normal(mean, sigma, validate_args=False)


class Score(nn.Module):
    def __init__(self, dim, inputs):
        super().__init__()
        self.encoder = EpisodeEncoder(dim)
        self.net = mlp(inputs, 1)

    def forward(self, features, state, action=None):
        tensors = [state, self.encoder(features)]
        if action is not None:
            tensors.append(action)
        return self.net(torch.cat(tensors, dim=-1)).squeeze(-1)


def update(net, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), cfg.MAX_GRAD_NORM, error_if_nonfinite=True)
    opt.step()


class ConditionalGAIL(nn.Module):
    def __init__(self, n, horizon, dt, device):
        super().__init__()
        if n <= 0 or horizon < 2 or dt <= 0:
            raise ValueError("Expected positive n, dt and horizon >= 2")
        self.n, self.horizon, self.dim = n, horizon, 2 * n
        self.step_scale = cfg.SPEED_SCALE * dt
        steps = torch.arange(horizon, dtype=torch.float32)
        self.register_buffer(
            "clock", torch.stack((steps / (horizon - 1), (steps == 0).float()), -1)
        )
        self.register_buffer("discount", cfg.GAMMA**steps)
        state_dim = 2 * self.dim + 2 + cfg.CONTEXT
        self.policy = Policy(self.dim, state_dim)
        self.value = Score(self.dim, state_dim)
        self.discriminator = Score(self.dim, state_dim + self.dim)
        self.to(device)
        self.opts = {
            name: torch.optim.Adam(net.parameters(), lr=cfg.LR)
            for name, net in (
                ("policy", self.policy),
                ("value", self.value),
                ("discriminator", self.discriminator),
            )
        }

    def optimizer_state(self):
        return {name: opt.state_dict() for name, opt in self.opts.items()}

    def load_optimizer_state(self, state):
        if set(state) != set(self.opts):
            raise ValueError("Missing or unexpected GAIL optimizer keys")
        for name, opt in self.opts.items():
            opt.load_state_dict(state[name])

    def reference(self, x):
        if x.ndim != 4 or x.shape[1:] != (self.n, self.horizon, 2):
            raise ValueError("Expected complete [B,N,T,2] reference")
        xy = x.transpose(1, 2).reshape(x.size(0), self.horizon, self.dim)
        moves = (xy[:, 1:] - xy[:, :-1]) / self.step_scale
        velocity = torch.cat((torch.zeros_like(xy[:, :1]), moves), dim=1)
        return torch.cat((xy / cfg.POS_SCALE, velocity), dim=-1)

    def expert(self, features):
        xy, velocity = features.split(self.dim, dim=-1)
        previous = torch.cat((torch.zeros_like(features[:, :1]), features[:, :-1]), dim=1)
        state = torch.cat((previous, self.clock.expand(xy.size(0), -1, -1)), dim=-1)
        actions = torch.cat((xy[:, :1], velocity[:, 1:]), dim=1)
        return state, actions

    @torch.no_grad()
    def rollout(self, features, k, record):
        context = self.policy.encoder(features).repeat_interleave(k, dim=0)
        b = context.size(0)
        noise = context.new_empty(b, self.horizon, self.dim).normal_()
        scale = self.policy.stdev()
        position = context.new_zeros(b, self.dim)
        previous_delta = torch.zeros_like(position)
        states, actions, positions, means = [], [], [], []
        for t in range(self.horizon):
            state = torch.cat(
                (position / cfg.POS_SCALE, previous_delta, self.clock[t].expand(b, -1)), dim=-1
            )
            head = self.policy.start if t == 0 else self.policy.move
            mean = head(torch.cat((state, context[:, t]), dim=-1))
            action = mean + scale[int(t != 0)] * noise[:, t]
            if t == 0:
                position = action * cfg.POS_SCALE
            else:
                position = position + action * self.step_scale
                previous_delta = action
            if record:
                states.append(state)
                actions.append(action)
                means.append(mean)
            else:
                positions.append(position)
        if not record:
            return torch.stack(positions, dim=1)
        acts = torch.stack(actions, dim=1)
        sigma = self.policy.sequence_scale(self.horizon)
        old = Normal(torch.stack(means, dim=1), sigma, validate_args=False)
        return torch.stack(states, dim=1), acts, old.log_prob(acts).sum(dim=-1)


def build(n, horizon, dt, device):
    return ConditionalGAIL(n, horizon, dt, device)
