from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


def to_device(batch, device):
    nodes = batch["X_nodes"].to(device, non_blocking=True)
    target = batch.get("Y_nodes")
    mask = batch.get("time_mask")
    return {
        "X_nodes": nodes,
        "X_edges": batch["X_edges"].to(device, non_blocking=True),
        "Y_nodes": nodes if target is None else target.to(device, non_blocking=True),
        "time_mask": (
            torch.ones(nodes.shape[:2], dtype=torch.bool, device=device)
            if mask is None
            else mask.to(device, non_blocking=True)
        ),
    }


def _scene(item, nodes, edge_index):
    target = torch.as_tensor(item.get("Y_nodes", nodes), dtype=torch.float32)
    if target.shape != nodes.shape:
        raise ValueError("Y_nodes must match the shape of X_nodes.")
    mask = item.get("time_mask")
    if mask is None:
        mask = torch.ones(nodes.size(0), dtype=torch.bool)
    else:
        mask = torch.as_tensor(mask, dtype=torch.bool)
    if mask.shape != nodes.shape[:1] or not mask.any():
        raise ValueError("Each time_mask must have shape [T] with at least one valid step.")
    src, dst = edge_index.unbind(dim=1)
    edges = nodes[:, dst, :4] - nodes[:, src, :4]
    if "X_edges" in item:
        supplied = torch.as_tensor(item["X_edges"], dtype=torch.float32)
        if supplied.shape != edges.shape or not torch.allclose(
            supplied[mask], edges[mask], atol=1e-5
        ):
            raise ValueError("Expected [T, E, 4] destination minus source positions and velocities.")
    values = {"X_nodes": nodes, "X_edges": edges, "Y_nodes": target}
    for key, tensor in values.items():
        if not mask.all():
            tensor = tensor.masked_fill(~mask[:, None, None], 0)
        if not tensor.isfinite().all():
            raise ValueError(f"{key} contains nonfinite values at valid timesteps.")
        values[key] = tensor
    return dict(values, time_mask=mask)


def _scenes(split):
    if isinstance(split, dict):
        fields = {
            k: split[k] for k in ("X_nodes", "X_edges", "Y_nodes", "time_mask") if k in split
        }
        if "X_nodes" not in fields:
            raise ValueError("A split requires X_nodes.")
        count = len(fields["X_nodes"])
        if any(len(v) != count for v in fields.values()):
            raise ValueError("All tensors in a split must have the same number of scenes.")
        split = ({k: v[i] for k, v in fields.items()} for i in range(count))
    return split


def _collate(scenes):
    return {
        key: pad_sequence([scene[key] for scene in scenes], batch_first=True)
        for key in scenes[0]
    }


def complete_graph(nodes):
    return [(i, j) for i in range(nodes) for j in range(nodes) if i != j]


def _topology(data, nodes):
    if not 1 <= nodes <= 8:
        raise ValueError("Expected one to eight nodes.")
    pairs = complete_graph(nodes)
    index = data.get("edges_index")
    index = torch.as_tensor(pairs if index is None else index)
    if index.ndim != 2 or index.size(1) != 2 or index.dtype not in (torch.int32, torch.int64):
        raise ValueError("edges_index must contain integer (source, destination) pairs.")
    if not len(index) or index.min() < 0 or index.max() >= nodes:
        raise ValueError("Expected at least one edge with valid node indices.")
    if nodes in (3, 6) and sorted(map(tuple, index.tolist())) != pairs:
        raise ValueError("highD and CitySim require all directed pairs without self-loops.")
    return index


def _fit_normalization(scenes):
    stats = {}
    for key in ("X_nodes", "X_edges"):
        values = torch.cat([s[key][s["time_mask"]].flatten(0, 1) for s in scenes])
        std, mean = torch.std_mean(values, dim=0, correction=0)
        stats[key] = (mean, torch.where(std > 0, std, 1.0))
    return stats


def _standardize(scene, stats):
    for key in ("X_nodes", "X_edges", "Y_nodes"):
        mean, std = stats["X_nodes" if key == "Y_nodes" else key]
        values = (scene[key] - mean) / std
        scene[key] = values.masked_fill_(~scene["time_mask"][:, None, None], 0)


@dataclass
class TrajectoryData:
    loaders: dict
    edges_index: list
    num_nodes: int
    normalization: dict


def load_data(path, splits, batch_size=8, seed=1, normalization=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise ValueError("Expected a dictionary of graph splits.")
    if "xy_min" in data or "xy_max" in data or "node_minmax" in data.get("scale_info", {}):
        raise ValueError("Provide unscaled scene coordinates and kinematics for standardization.")
    samples = data.get("samples", data)
    loaders = {}
    edge_index = None
    num_nodes = None
    for name in splits:
        if name not in samples:
            raise ValueError(f"Missing '{name}' split in the input file.")
        scenes = []
        for item in _scenes(samples[name]):
            if "X_nodes" not in item:
                raise ValueError("A scene requires X_nodes.")
            nodes = torch.as_tensor(item["X_nodes"], dtype=torch.float32)
            if nodes.ndim != 3 or nodes.size(-1) != 7:
                raise ValueError("Expected [T, N, 7] states in x, y, vx, vy, ax, ay, heading order.")
            if edge_index is None:
                num_nodes = nodes.size(1)
                edge_index = _topology(data, num_nodes)
            if nodes.size(1) != num_nodes:
                raise ValueError("Node count must be consistent across scenes.")
            scenes.append(_scene(item, nodes, edge_index))
        if not scenes:
            raise ValueError("An input split cannot be empty.")
        loaders[name] = DataLoader(
            scenes,
            batch_size=batch_size,
            shuffle=name == "train",
            generator=torch.Generator().manual_seed(seed),
            collate_fn=_collate,
        )
    if not loaders:
        raise ValueError("Specify at least one split.")
    if normalization is None:
        if "train" not in loaders:
            raise ValueError("Provide training statistics for validation or evaluation.")
        normalization = _fit_normalization(loaders["train"].dataset)
    for key, size in (("X_nodes", 7), ("X_edges", 4)):
        mean, std = normalization[key]
        if mean.shape != (size,) or std.shape != (size,):
            raise ValueError(f"Expected {size} means and standard deviations for {key}.")
        if not mean.isfinite().all() or not std.isfinite().all() or (std <= 0).any():
            raise ValueError(f"Invalid standardization statistics for {key}.")
    for loader in loaders.values():
        for scene in loader.dataset:
            _standardize(scene, normalization)
    return TrajectoryData(loaders, edge_index.tolist(), num_nodes, normalization)
