# Interaction-aware conditional resynthesis of multi-vehicle traffic scenes using graph-structured latent diffusion

## Overview

This work generates multiple plausible replays of a recorded traffic scene while preserving how the vehicles interact. A graph variational autoencoder (VAE) encodes interactions over the full episode as latent tokens. A belief-conditioned Diffusion Transformer samples new tokens, and the VAE decoder jointly reconstructs all vehicle trajectories.

## Requirements

Trained on an NVIDIA H200 NVL using Python 3.9.25 and PyTorch 2.8.0.

```bash
python -m pip install -r requirements.txt
```

## Dataset

- [highD](https://levelxdata.com/highd-dataset/) — Three-vehicle cut-in scenes with fixed roles (5 seconds, 125 frames).
- [CitySim](https://github.com/UCF-SST-Lab/UCF-SST-CitySim1-Dataset#collaboration-location) — Six-vehicle scenes from Expressway A without predefined roles (10 seconds, 300 frames).

Request access directly from each provider. Redistribution restrictions prevent us from including the original data or extracted trajectories.

## Usage

```bash
cd ..
python -m trajectory_resynthesis train-vae --data example --output vae.pt
python -m trajectory_resynthesis train-diffusion --data example --vae vae.pt --output model.pt
python -m trajectory_resynthesis evaluate --data example --checkpoint model.pt
```
