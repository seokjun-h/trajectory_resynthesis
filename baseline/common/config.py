from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("gail", "lasil", "mjtg", "trajectron")
SPLITS = ("train", "val", "test")
K = 50
INFERENCE_SEED = 101
EVAL_BATCH = 32
VAL_SEED = 6101
VAL_K = 5
VAL_BATCH = 128
VAL_EVERY = 5


@dataclass(frozen=True)
class Scenario:
    labels: tuple
    focal: int
    frames: int
    dt: float
    to_m: float

    @property
    def n(self):
        return len(self.labels)


SCENARIOS = {
    "role_fixed": Scenario(("A1", "A2", "Ego"), 2, 125, 1 / 25, 1.0),
    "role_agnostic": Scenario(("v1", "v2", "v3", "v4", "v5", "v6"), 0, 300, 1 / 30, 0.3048),
}
