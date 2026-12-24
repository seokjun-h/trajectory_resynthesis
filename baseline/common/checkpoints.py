import json
import os
import tempfile
from pathlib import Path

import torch

from .config import ROOT
from .data import digest


def source_hash(name):
    paths = [ROOT / "run.py", *(ROOT / "common").glob("*.py"), *(ROOT / name).glob("*.py")]
    files = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in paths}
    return digest(json.dumps(files, sort_keys=True).encode())


def save(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        if path.suffix == ".pt":
            torch.save(value, tmp)
        else:
            tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_selected(path, network, name, seed, data):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    protocol = cfg["protocol"]
    expected = data.protocol()
    if cfg["model"] != name or cfg["seed"] != seed:
        raise ValueError("Checkpoint model or seed does not match the requested run")
    if not cfg["min_selection_epoch"] <= state["epoch"] <= cfg["epochs"]:
        raise ValueError("Checkpoint is outside the selection period")
    for key in (
        "scenario",
        "reference",
        "labels",
        "focal_index",
        "frames",
        "dt",
        "source_scale",
    ):
        if expected[key] != protocol[key]:
            raise ValueError(f"Checkpoint data mismatch for {key}")
    if protocol["version"] == 3 and cfg["code_sha256"] != source_hash(name):
        raise ValueError("Checkpoint was trained with different source files")
    network.load_state_dict(state["model"], strict=True)
    return state["epoch"]
