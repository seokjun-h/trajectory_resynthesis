import torch
from torch import nn


class Generator(nn.Module):
    def __init__(self, network, sample):
        super().__init__()
        self.network = network
        self.sample = sample
        self.train(network.training)

    def forward(self, reference, k):
        b, n, t, _ = reference.shape
        result = self.sample(self.network, reference, k)
        if result.shape != (b, k, n, t, 2) or result.device != reference.device:
            raise ValueError(f"Unexpected prediction {result.shape} on {result.device}")
        if not result.isfinite().all():
            raise FloatingPointError("Nonfinite predictions")
        return result


def batches(xy, batch_size):
    for reference in xy.split(batch_size):
        nodes = reference.transpose(1, 2)
        yield {"X_nodes": nodes, "X_edges": nodes.new_empty((*nodes.shape[:2], 0, 4))}


def sample_trajectories(model, batch, num_samples, guidance_scale):
    if guidance_scale is not None:
        raise ValueError("Baselines do not accept diffusion guidance")
    reference = batch["X_nodes"].transpose(1, 2)
    return model(reference, num_samples).transpose(2, 3)


@torch.inference_mode()
def predict(generator, xy, batch_size, k, seed):
    generator.eval()
    torch.manual_seed(seed)
    device = next(generator.parameters()).device
    return torch.cat([generator(batch.to(device), k).cpu() for batch in xy.split(batch_size)])
