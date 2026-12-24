import numpy as np
import torch
import torch.distributions as td


class GMM2D(td.Distribution):
    arg_constraints = {}

    def __init__(self, log_pis, mus, log_sigmas, corrs):
        super().__init__(batch_shape=log_pis.shape[:-1], event_shape=torch.Size((2,)))
        self.components = log_pis.shape[-1]
        self.dimensions = 2

        log_pis = torch.clamp(log_pis, min=-1e5)
        self.log_pis = log_pis - torch.logsumexp(log_pis, dim=-1, keepdim=True)
        self.mus = self.reshape_to_components(mus)
        self.log_sigmas = self.reshape_to_components(log_sigmas)
        self.sigmas = torch.exp(self.log_sigmas)
        self.one_minus_rho2 = 1 - corrs**2
        self.one_minus_rho2 = torch.clamp(self.one_minus_rho2, min=1e-5, max=1)
        self.corrs = corrs

    def log_prob(self, value):
        value = torch.unsqueeze(value, dim=-2)
        dx = value - self.mus

        exp_nominator = torch.sum((dx / self.sigmas) ** 2, dim=-1) - 2 * self.corrs * torch.prod(
            dx, dim=-1
        ) / torch.prod(self.sigmas, dim=-1)

        component_log_p = (
            -(
                2 * np.log(2 * np.pi)
                + torch.log(self.one_minus_rho2)
                + 2 * torch.sum(self.log_sigmas, dim=-1)
                + exp_nominator / self.one_minus_rho2
            )
            / 2
        )

        return torch.logsumexp(self.log_pis + component_log_p, dim=-1)

    def reshape_to_components(self, tensor):
        return torch.reshape(tensor, list(tensor.shape[:-1]) + [self.components, self.dimensions])
