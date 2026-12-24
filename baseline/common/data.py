import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from .config import EVAL_BATCH, INFERENCE_SEED, SCENARIOS, SPLITS, VAL_BATCH, VAL_K, VAL_SEED, K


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


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Episodes:
    def __init__(self, name, root, *, trusted_legacy_data=False):
        self.directory = Path(root) / name
        self.name = name
        self.spec = SCENARIOS[name]
        self.trusted_legacy_data = trusted_legacy_data
        self.hashes = {}
        self.ids = json.loads((self.directory / "splits.json").read_text(encoding="utf-8"))
        meta = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
        if (
            tuple(meta["agent_labels"]) != self.spec.labels
            or meta["focal_index"] != self.spec.focal
            or meta["dataset"] != name.replace("_", "-")
        ):
            raise ValueError("Metadata does not match the selected scenario")
        self.split_seed = meta.get("seed")
        if set(self.ids) != set(SPLITS) or any(
            not isinstance(ids, list) or not ids for ids in self.ids.values()
        ):
            raise ValueError("Expected nonempty train, val and test ID lists")
        all_ids = [str(i) for split in SPLITS for i in self.ids[split]]
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("Overlapping or duplicate episode IDs")

    def tensor(self, split):
        if split not in SPLITS:
            raise ValueError("Unknown split")
        s = self.spec
        filename = f"{split}.npz"
        content = (self.directory / filename).read_bytes()
        with np.load(io.BytesIO(content), allow_pickle=self.trusted_legacy_data) as archive:
            try:
                ids = archive["scene_ids"].tolist()
                labels = tuple(archive["agent_labels"].tolist())
            except ValueError as exc:
                if "Object arrays" not in str(exc):
                    raise
                raise ValueError(
                    "Use numeric or Unicode IDs and labels. For trusted legacy archives only, "
                    "pass --trusted-legacy-data to enable pickle."
                ) from exc
            if ids != self.ids[split] or labels != s.labels:
                raise ValueError(f"ID or agent ordering mismatch in {split}")
            xy = np.asarray(archive["positions"], dtype=np.float64)
        expected = (len(self.ids[split]), s.n, s.frames, 2)
        if xy.shape != expected or not np.isfinite(xy).all():
            raise ValueError(f"Expected complete finite {expected} positions")
        xy = (xy - xy[:, s.focal : s.focal + 1, :1, :]) * s.to_m
        self.hashes[filename] = digest(content)
        return torch.from_numpy(np.ascontiguousarray(xy, dtype=np.float32))

    def protocol(self):
        return dict(
            version=3,
            scenario=self.name,
            reference="focal_t0_centered_xy_m",
            labels=list(self.spec.labels),
            focal_index=self.spec.focal,
            frames=self.spec.frames,
            dt=self.spec.dt,
            source_scale=self.spec.to_m,
            split_seed=self.split_seed,
            source_sha256=dict(self.hashes),
            split_sizes=[len(self.ids[split]) for split in SPLITS],
            inference_seed=INFERENCE_SEED,
            K=K,
            validation_seed=VAL_SEED,
            validation_k=VAL_K,
            validation_batch=VAL_BATCH,
            evaluation_batch=EVAL_BATCH,
            reduction="trajectory_resynthesis_generation",
            wd="length_grouped_vehicle_sliced_W2",
            pairs=K * (K - 1) // 2,
        )
