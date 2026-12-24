# Graph-structured latent diffusion

## Usage

```bash
DATA=/path/to/scenes.pt
python -m proposed train-vae --data "$DATA" --output vae.pt
python -m proposed train-diffusion --data "$DATA" --vae vae.pt --output model.pt
python -m proposed evaluate --data "$DATA" --checkpoint model.pt --output metrics.json
```

The first command saves the VAE selected on the validation split. The second freezes the VAE and trains the diffusion model. Evaluation generates 50 samples per test scene by default and writes ADE, FDE, WD, APD, and APFD to `metrics.json`.

Run `python -m proposed --help` for all commands or `python -m proposed extract-citysim --help` for CitySim extraction options.
