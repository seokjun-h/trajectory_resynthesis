import argparse
import fcntl
import importlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from common import config
from common.checkpoints import load_selected, save, source_hash
from common.data import Episodes, digest
from common.inference import Generator, predict
from common.scoring import evaluate
from common.training import seed_all, train


def parse_args():
    parser = argparse.ArgumentParser(description="Full-episode multi-vehicle resynthesis")
    parser.add_argument("action", choices=("train", "infer", "evaluate", "both"))
    parser.add_argument("--model", required=True, choices=config.MODELS)
    parser.add_argument("--scenario", required=True, choices=config.SCENARIOS)
    parser.add_argument("--data", type=Path, default=Path(os.getenv("BASELINE_DATA", "data")))
    parser.add_argument(
        "--trusted-legacy-data",
        action="store_true",
        help="Allow pickled NumPy arrays only for trusted legacy archives",
    )
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=1, help="Training seed")
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    commands = parser.add_argument_group("training")
    commands.add_argument("--resume", action="store_true")
    commands.add_argument("--epochs", type=int)
    commands.add_argument("--batch-size", type=int)
    samples = parser.add_argument_group("generation")
    samples.add_argument(
        "--checkpoint", type=Path, help="Selected full-episode weights, including legacy best.pt"
    )
    samples.add_argument("--samples", type=int, default=config.K)
    samples.add_argument("--inference-seed", type=int, default=config.INFERENCE_SEED)
    samples.add_argument("--eval-batch", type=int, default=config.EVAL_BATCH)
    args = parser.parse_args()
    if args.action in ("train", "both") and args.checkpoint:
        parser.error("--checkpoint is for infer and evaluate. Use --resume for training.")
    if args.action in ("infer", "evaluate") and (
        args.resume or args.epochs is not None or args.batch_size is not None
    ):
        parser.error("Training settings are valid only with train or both")
    if args.samples < (1 if args.action == "infer" else 2) or args.eval_batch < 1:
        parser.error("Use positive batch sizes and at least two samples for evaluation")
    if not (0 <= args.seed < 2**32 and 0 <= args.inference_seed < 2**64):
        parser.error("Expected unsigned 32-bit training and 64-bit inference seeds")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_all(args.seed)
    data = Episodes(args.scenario, args.data, trusted_legacy_data=args.trusted_legacy_data)
    spec = data.spec
    module = importlib.import_module(args.model)
    defaults = module.config
    out = args.output / args.model / args.scenario / f"train_seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    network = module.build(spec.n, spec.frames, spec.dt, device)
    if args.action in ("train", "both"):
        first = getattr(defaults, "MIN_SELECTION_EPOCH", 1)
        epochs = defaults.DEFAULT_EPOCHS if args.epochs is None else args.epochs
        batch = defaults.BATCH_SIZE[args.scenario] if args.batch_size is None else args.batch_size
        if epochs < first or batch < 1:
            raise ValueError(f"Expected at least {first} epochs and positive batch size")
        training, val = data.tensor("train"), data.tensor("val")
        cfg = dict(
            model=args.model,
            seed=args.seed,
            protocol=data.protocol(),
            epochs=epochs,
            batch_size=batch,
            min_selection_epoch=first,
            val_every=config.VAL_EVERY,
            code_sha256=source_hash(args.model),
            torch_version=str(torch.__version__),
            device=args.device,
            settings={k: v for k, v in vars(defaults).items() if k.isupper()},
        )
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(module, network, training, val, device, cfg, out, args.resume)
        if args.action == "train":
            return

    checkpoint = args.checkpoint or out / "best.pt"
    test = data.tensor("test")
    epoch = load_selected(checkpoint, network, args.model, args.seed, data)
    generator = Generator(network, module.sample)
    report = dict(
        model=args.model,
        scenario=args.scenario,
        training_seed=args.seed,
        epoch=epoch,
        inference_seed=args.inference_seed,
        K=args.samples,
        batch_size=args.eval_batch,
        scenes=len(test),
        units="m",
        checkpoint_sha256=digest(checkpoint.read_bytes()),
        test_sha256=data.hashes["test.npz"],
        code_sha256=source_hash(args.model),
        torch_version=str(torch.__version__),
        device=args.device,
    )
    if args.action == "infer":
        xy = predict(generator, test, args.eval_batch, args.samples, args.inference_seed)
        path = out / "predictions.pt"
        save(path, dict(metadata=report, scene_ids=data.ids["test"], predictions=xy))
        print(path, tuple(xy.shape))
    else:
        report["scores"] = evaluate(
            generator, test, args.eval_batch, args.samples, args.inference_seed
        )
        save(out / "evaluation.json", report)
        print(json.dumps(report["scores"]))


if __name__ == "__main__":
    main()
