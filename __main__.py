import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from . import citysim_extraction
from .data import load_data
from .model import TrajectoryGenModel
from .training import train_diffusion, train_vae
from .vae import GraphVAE


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m trajectory_resynthesis",
        description="Extract CitySim scenarios, train trajectory models, or evaluate a checkpoint.",
        epilog=(
            "Pass a torch.save dictionary with train and valid splits for training or a test "
            "split for evaluation. Supply unscaled scene-centric X_nodes [B,T,N,7] in "
            "x, y, vx, vy, ax, ay, heading order. X_edges [B,T,E,4] are derived as "
            "destination minus source positions and velocities for all directed pairs. "
            "Optional Y_nodes defaults to X_nodes and time_mask [B,T] defaults to all valid. "
            "A list of unbatched scenes also works. Use edges_index [E,2] to specify edge order."
        ),
    )
    commands = parser.add_subparsers(dest="action", required=True)
    extract = commands.add_parser(
        "extract-citysim",
        help="Extract six-vehicle scenarios from CitySim CSV files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    citysim_extraction.configure_parser(extract)
    vae = commands.add_parser(
        "train-vae", help="Train the VAE and save the selected checkpoint."
    )
    diffusion = commands.add_parser(
        "train-diffusion", help="Train diffusion and save the final model."
    )
    evaluate = commands.add_parser("evaluate", help="Evaluate a VAE or diffusion checkpoint.")
    for command in (vae, diffusion, evaluate):
        command.add_argument("--data", required=True, type=Path, help="Graph tensor file.")
        command.add_argument(
            "--batch-size", type=int, default=8, help="Scenes per batch (default 8)."
        )
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument(
            "--seed",
            type=int,
            default=101 if command is evaluate else 1,
            help="Random seed (default %(default)s).",
        )
    for command, epochs in ((vae, 500), (diffusion, 50)):
        command.add_argument(
            "--epochs", type=int, default=epochs, help="Training epochs (default %(default)s)."
        )
        command.add_argument(
            "--lr", type=float, default=1e-4, help="AdamW learning rate (default %(default)s)."
        )
        command.add_argument(
            "--output", type=Path, required=True, help="Destination checkpoint file."
        )
    vae.add_argument("--num-latent-tokens", type=int, help="Override the VAE token count.")
    diffusion.add_argument("--vae", required=True, type=Path, help="Trained VAE checkpoint.")
    diffusion.add_argument(
        "--diffusion-steps", type=int, default=1000, help="DDPM steps (default 1000)."
    )
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument(
        "--prior", action="store_true", help="Sample the VAE prior instead of reconstructing."
    )
    evaluate.add_argument(
        "--num-samples",
        type=int,
        default=50,
        help="Samples per scene for generation (default %(default)s, minimum 2).",
    )
    evaluate.add_argument(
        "--guidance-scale",
        type=float,
        default=1.5,
        help="Diffusion guidance scale (default 1.5).",
    )
    evaluate.add_argument(
        "--unit",
        choices=("input", "meters", "feet"),
        default="input",
        help="Coordinate unit after inverse scaling. Feet are converted to meters.",
    )
    evaluate.add_argument(
        "--output", type=Path, help="Optional JSON file for aggregate metrics."
    )
    return parser


def _save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _legacy_diffusion_state(state):
    prefixes = [key.removesuffix("betas") for key in state if key.endswith(".betas")]
    if len(prefixes) != 1:
        raise ValueError("Expected one diffusion schedule in the checkpoint.")
    prefix = prefixes[0]
    weights = {}
    for key, value in state.items():
        if key in ("hint_adapter.weight", "hint_adapter.bias"):
            continue
        if key.startswith(prefix):
            key = "diffusion." + key.removeprefix(prefix)
        weights[key] = value
    return weights


def _load(checkpoint, data):
    kind = checkpoint.get("model_variant")
    state = checkpoint.get("model_state")
    if kind in ("diffusion", "vae_dit") and any(k.startswith("znorm.") for k in state):
        raise ValueError("This checkpoint uses normalized latents. Retrain diffusion with the VAE.")
    if kind == "vae_dit":
        state = _legacy_diffusion_state(state)
        kind = "diffusion"
    if kind not in ("vae", "diffusion"):
        raise ValueError("Expected a VAE or diffusion checkpoint from this package.")
    if checkpoint.get("num_nodes", data.num_nodes) != data.num_nodes:
        raise ValueError("Node count does not match the checkpoint.")
    if checkpoint.get("edges_index", data.edges_index) != data.edges_index:
        raise ValueError("Edge order does not match the checkpoint.")
    vae = GraphVAE(
        edges_index=data.edges_index,
        num_latent_tokens=checkpoint["L"],
        z_dim=checkpoint["d_s"],
    )
    model = vae
    if kind == "diffusion":
        model = TrajectoryGenModel(
            vae=vae,
            z_dim=vae.z_dim,
            diffusion_steps=checkpoint["diffusion_steps"],
            pred_mode=checkpoint["pred_mode"],
        )
    model.load_state_dict(state, strict=True)
    return model


def _train(args, data, checkpoint):
    if args.action == "train-vae":
        options = {}
        if args.num_latent_tokens is not None:
            options["num_latent_tokens"] = args.num_latent_tokens
        vae = GraphVAE(edges_index=data.edges_index, **options)
        model, fit = vae, train_vae
        metadata = {"model_variant": "vae"}
    else:
        vae = _load(checkpoint, data)
        if not isinstance(vae, GraphVAE):
            raise ValueError("--vae must point to a VAE checkpoint.")
        model = TrajectoryGenModel(
            vae=vae, z_dim=vae.z_dim, diffusion_steps=args.diffusion_steps
        )
        fit = train_diffusion
        metadata = {
            "model_variant": "diffusion",
            "diffusion_steps": args.diffusion_steps,
            "pred_mode": model.pred_mode,
        }

    def on_epoch(epoch, metrics, selected):
        report = {"epoch": epoch, "metrics": metrics}
        if selected:
            _save(
                args.output,
                {
                    **metadata,
                    **report,
                    "model_state": model.state_dict(),
                    "L": vae.num_latent_tokens,
                    "d_s": vae.z_dim,
                    "edges_index": data.edges_index,
                    "normalization": data.normalization,
                    "num_nodes": data.num_nodes,
                    "training_seed": args.seed,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                },
            )
        print(json.dumps({**report, "saved": selected}, allow_nan=False), flush=True)

    fit(
        model.to(args.device),
        data.loaders["train"],
        data.loaders["valid"],
        epochs=args.epochs,
        lr=args.lr,
        on_epoch=on_epoch,
    )


def _evaluate(args, data, checkpoint):
    from .evaluation import evaluate_diffusion, evaluate_vae, evaluate_vae_prior

    model = _load(checkpoint, data).to(args.device)
    mean, std = data.normalization["X_nodes"]
    factor = 0.3048 if args.unit == "feet" else 1.0
    options = {"xy_mean": mean[:2] * factor, "xy_std": std[:2] * factor, "seed": args.seed}
    loader = data.loaders["test"]
    if isinstance(model, TrajectoryGenModel):
        if args.prior:
            raise ValueError("--prior requires a VAE checkpoint.")
        mode = "diffusion"
        metrics = evaluate_diffusion(
            model,
            loader,
            num_samples=args.num_samples,
            guidance_scale=args.guidance_scale,
            **options,
        )
    elif args.prior:
        mode = "vae_prior"
        metrics = evaluate_vae_prior(model, loader, num_samples=args.num_samples, **options)
    else:
        mode = "vae_reconstruction"
        metrics = evaluate_vae(model, loader, **options)
    report = {
        "mode": mode,
        "scenes": len(loader.dataset),
        "seed": args.seed,
        "samples_per_scene": 1 if mode == "vae_reconstruction" else args.num_samples,
        "coordinate_unit": "meters" if args.unit == "feet" else args.unit,
        "metrics": metrics,
    }
    if mode == "diffusion":
        report["guidance_scale"] = args.guidance_scale
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


def main():
    parser = _parser()
    args = parser.parse_args()
    if args.action == "extract-citysim":
        return citysim_extraction.run_from_args(args)
    if args.batch_size <= 0 or not 0 <= args.seed < 2**64:
        parser.error("Expected a positive batch size and an unsigned 64-bit seed.")
    if args.output:
        if args.output.is_dir():
            parser.error("--output requires a file path.")
        for name in ("data", "vae", "checkpoint"):
            source = getattr(args, name, None)
            if source and (
                source.resolve() == args.output.resolve()
                or (source.exists() and args.output.exists() and source.samefile(args.output))
            ):
                parser.error("Use a separate output file to preserve the input.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True, warn_only=True)
    testing = args.action == "evaluate"
    splits = ("test",) if testing else ("train", "valid")
    checkpoint = None
    normalization = None
    if args.action != "train-vae":
        path = args.checkpoint if testing else args.vae
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "normalization" not in checkpoint:
            raise ValueError("Retrain the VAE with seven node features and training statistics.")
        normalization = checkpoint["normalization"]
    data = load_data(
        args.data, splits, batch_size=args.batch_size, seed=args.seed, normalization=normalization
    )
    if testing:
        _evaluate(args, data, checkpoint)
    else:
        _train(args, data, checkpoint)


if __name__ == "__main__":
    main()
