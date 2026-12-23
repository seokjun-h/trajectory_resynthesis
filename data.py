from dataclasses import dataclass
from typing import Optional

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


def _scene(item):
    if "X_nodes" not in item or "X_edges" not in item:
        raise ValueError("A scene requires X_nodes and X_edges.")
    nodes = torch.as_tensor(item["X_nodes"], dtype=torch.float32)
    edges = torch.as_tensor(item["X_edges"], dtype=torch.float32)
    target = torch.as_tensor(item.get("Y_nodes", nodes), dtype=torch.float32)
    if nodes.ndim != 3 or nodes.size(-1) != 5 or target.shape != nodes.shape:
        raise ValueError("Each X_nodes and Y_nodes must have shape [T, N, 5].")
    if edges.ndim != 3 or edges.size(-1) != 2 or edges.size(0) != nodes.size(0):
        raise ValueError("Each X_edges must have shape [T, E, 2] with the same T as X_nodes.")
    if not 1 <= nodes.size(1) <= 8 or edges.size(1) < 1:
        raise ValueError("Expected one to eight nodes and at least one edge.")
    mask = item.get("time_mask")
    if mask is None:
        mask = torch.ones(nodes.size(0), dtype=torch.bool)
    else:
        mask = torch.as_tensor(mask, dtype=torch.bool)
    if mask.shape != nodes.shape[:1] or not mask.any():
        raise ValueError("Each time_mask must have shape [T] with at least one valid step.")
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
        if "X_nodes" not in fields or "X_edges" not in fields:
            raise ValueError("A split requires X_nodes and X_edges.")
        count = len(fields["X_nodes"])
        if any(len(v) != count for v in fields.values()):
            raise ValueError("All tensors in a split must have the same number of scenes.")
        split = ({k: v[i] for k, v in fields.items()} for i in range(count))
    scenes = [_scene(item) for item in split]
    if not scenes:
        raise ValueError("An input split cannot be empty.")
    return scenes


def _collate(scenes):
    return {
        key: pad_sequence([scene[key] for scene in scenes], batch_first=True)
        for key in scenes[0]
    }


def _topology(data, nodes, edges):
    index = data.get("edges_index")
    if index is None:
        if (nodes, edges) == (3, 3):
            index = [(0, 1), (2, 0), (1, 2)]
        elif edges == nodes * (nodes - 1):
            index = [(i, j) for i in range(nodes) for j in range(nodes) if i != j]
        else:
            raise ValueError("Provide edges_index in X_edges order for a custom graph.")
    index = torch.as_tensor(index)
    if index.shape != (edges, 2) or index.dtype not in (torch.int32, torch.int64):
        raise ValueError("edges_index must contain E integer (source, destination) pairs.")
    if index.min() < 0 or index.max() >= nodes:
        raise ValueError("edges_index refers to a node outside X_nodes.")
    return index.tolist()


def _bounds(data):
    low, high = data.get("xy_min"), data.get("xy_max")
    if low is None and high is None:
        scale = data.get("scale_info", {})
        if "node_minmax" not in scale:
            return None, None
        if tuple(scale.get("feature_range", (0, 1))) != (0, 1):
            raise ValueError("Coordinate recovery requires unit-interval scaling.")
        limits = scale["node_minmax"]
        columns = data.get("signature", {}).get("node_columns", list(limits))
        low, high = zip(*(limits[name] for name in columns[:2]))
    if low is None or high is None:
        raise ValueError("Provide xy_min and xy_max together.")
    bounds = torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in (low, high)])
    if bounds.shape != (2, 2) or not bounds.isfinite().all() or (bounds[1] < bounds[0]).any():
        raise ValueError(
            "Invalid coordinate bounds. Expected xy_min and xy_max in [x, y] order."
        )
    return bounds.tolist()


@dataclass
class TrajectoryData:
    loaders: dict
    edges_index: list
    num_nodes: int
    xy_min: Optional[list]
    xy_max: Optional[list]


def load_data(path, splits, batch_size=8, seed=1):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise ValueError("Expected a dictionary of graph splits.")
    samples = data.get("samples", data)
    loaders = {}
    graph = None
    for name in splits:
        if name not in samples:
            raise ValueError(f"Missing '{name}' split in the input file.")
        scenes = _scenes(samples[name])
        for scene in scenes:
            shape = (scene["X_nodes"].size(1), scene["X_edges"].size(1))
            if graph is None:
                graph = shape
            if graph != shape:
                raise ValueError("Node and edge counts must be consistent across scenes.")
        loaders[name] = DataLoader(
            scenes,
            batch_size=batch_size,
            shuffle=name == "train",
            generator=torch.Generator().manual_seed(seed),
            collate_fn=_collate,
        )
    if graph is None:
        raise ValueError("Specify at least one split.")
    return TrajectoryData(loaders, _topology(data, *graph), graph[0], *_bounds(data))
