from .config import EVAL_BATCH, INFERENCE_SEED, VAL_BATCH, VAL_K, VAL_SEED, K
from .data import to_device
from .evaluation import _average, _evaluate_generation, _inference, _scene_metrics
from .inference import batches, sample_trajectories


def evaluate(generator, xy, batch_size=EVAL_BATCH, k=K, seed=INFERENCE_SEED):
    return _evaluate_generation(generator, batches(xy, batch_size), k, None, None, seed)


def validate(generator, xy):
    rows = []
    with _inference(generator, batches(xy, VAL_BATCH), VAL_SEED) as (device, loader):
        for batch in loader:
            batch = to_device(batch, device)
            predictions = sample_trajectories(generator, batch, VAL_K, None)
            for i, mask in enumerate(batch["time_mask"]):
                rows.append(_scene_metrics(predictions[i], batch["Y_nodes"][i], mask))
    return _average(rows)["ADE"]
