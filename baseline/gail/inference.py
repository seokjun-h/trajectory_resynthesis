import torch


@torch.no_grad()
def sample(model, x, k):
    if k < 1:
        raise ValueError("Expected k >= 1")
    generated = model.rollout(model.reference(x), k, record=False)
    return generated.reshape(x.size(0), k, model.horizon, model.n, 2).transpose(2, 3).contiguous()
