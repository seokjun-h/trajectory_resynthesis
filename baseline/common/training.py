import json
import math
import random

import numpy as np
import torch

from .checkpoints import save
from .inference import Generator
from .scoring import validate


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def train_epoch(module, network, training, device, epoch, cfg):
    seed_all(100000 * cfg["seed"] + epoch)
    network.train()
    sums = {}
    for indices in torch.randperm(len(training)).split(cfg["batch_size"]):
        batch = training.index_select(0, indices).to(device)
        scores = module.train_batch(network, batch, epoch)
        if "loss" not in scores or not all(math.isfinite(v) for v in scores.values()):
            raise FloatingPointError(f"Invalid training loss at epoch {epoch}: {scores}")
        for key, value in scores.items():
            sums[key] = sums.get(key, 0.0) + float(value) * len(indices)
    return {"epoch": epoch, **{key: total / len(training) for key, total in sums.items()}}


def train(module, network, training, val, device, cfg, out, resume):
    last = out / "last.pt"
    start, best, history = 1, None, []
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Settings, input files or source code changed")
        network.load_state_dict(state["model"], strict=True)
        network.load_optimizer_state(state["optimizer"])
        start, best, history = state["epoch"] + 1, state["best"], state["history"]
        del state
    elif last.exists() or (out / "best.pt").exists():
        raise FileExistsError("Use --resume or select a new output directory")
    save(out / "config.json", cfg)
    first = cfg["min_selection_epoch"]
    generator = Generator(network, module.sample)
    for epoch in range(start, cfg["epochs"] + 1):
        row = train_epoch(module, network, training, device, epoch, cfg)
        if epoch >= first and (epoch in (first, cfg["epochs"]) or epoch % cfg["val_every"] == 0):
            score = validate(generator, val)
            row["val_ADE_m"] = score
            if best is None or score < best["val_ADE_m"]:
                best = dict(
                    epoch=epoch,
                    val_ADE_m=score,
                    model={
                        key: t.detach().cpu().clone() for key, t in network.state_dict().items()
                    },
                )
        history.append(row)
        save(
            last,
            dict(
                config=cfg,
                epoch=epoch,
                model=network.state_dict(),
                optimizer=network.optimizer_state(),
                best=best,
                history=history,
            ),
        )
        save(out / "training.json", history)
        print(json.dumps(row, allow_nan=False), flush=True)
    if best is None:
        raise RuntimeError("No eligible validation checkpoint")
    save(out / "best.pt", dict(config=cfg, **best))
