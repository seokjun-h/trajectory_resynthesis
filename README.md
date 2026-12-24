# Interaction-aware conditional resynthesis of multi-vehicle traffic scenes using graph-structured latent diffusion

## Overview

This work generates multiple plausible replays of a recorded traffic scene while preserving how the vehicles interact. A graph variational autoencoder (VAE) encodes interactions over the full episode as latent tokens. A belief-conditioned Diffusion Transformer samples new tokens, and the VAE decoder jointly reconstructs all vehicle trajectories.

## Requirements

Trained on an NVIDIA H200 NVL using Python 3.9.25 and PyTorch 2.8.0.

```bash
python -m pip install -r requirements.txt
```

## Repository structure

```text
trajectory_resynthesis/
├── proposed/
│   ├── README.md
│   ├── __init__.py
│   ├── __main__.py
│   ├── citysim_extraction.py
│   ├── data.py
│   ├── vae.py
│   ├── belief_state.py
│   ├── diffusion.py
│   ├── model.py
│   ├── training.py
│   └── evaluation.py
├── baseline/
│   ├── README.md
│   ├── run.py
│   ├── common/
│   ├── gail/
│   ├── lasil/
│   ├── mjtg/
│   └── trajectron/
├── README.md
└── requirements.txt
```

- [Proposed model](proposed/README.md) contains the graph VAE, belief-conditioned latent diffusion model, and training and evaluation commands.
- [Baselines](baseline/README.md) contains four full-episode models and their shared data loading, training, and evaluation code.

## Dataset

- [highD](https://levelxdata.com/highd-dataset/) — Three-vehicle cut-in scenes with fixed roles (5 seconds, 125 frames).
- [CitySim](https://github.com/UCF-SST-Lab/UCF-SST-CitySim1-Dataset#collaboration-location) — Six-vehicle scenes from Expressway A without predefined roles (10 seconds, 300 frames).

Request access directly from each provider. Redistribution restrictions prevent us from including the original data or extracted trajectories.
