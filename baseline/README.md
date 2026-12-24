# Full-episode trajectory resynthesis baselines

## Models

| Model | Full-episode conditioning |
|---|---|
| [GAIL](https://arxiv.org/abs/1606.03476) | A bidirectional GRU encodes joint positions and velocities for a policy trained by adversarial imitation. |
| [LASIL](https://github.com/Kguo-cs/LSAIL) | A graph policy uses each vehicle’s full local trajectory, origin, heading and nearby vehicles to sample positions. |
| [MJTG](https://github.com/WentaoZheng945/MJTG) | A recurrent VAE encodes all vehicles jointly. An actor refines the sampled scene latent before decoding. |
| [Trajectron++](https://github.com/StanfordASL/Trajectron-plus-plus) | A graph CVAE encodes positions, velocities, accelerations and pairwise interactions to generate initial positions and subsequent velocities. |

## Input

All four models receive the full sequence of (x, y) positions during training and inference, including the last frame. The input shape is `[B, N, T, 2]`, where `B` is the batch size, `N` the number of vehicles and `T` the number of frames. The loader subtracts the focal vehicle’s initial position from every point and converts coordinates to meters.

| Scenario | Vehicle order | Focal vehicle | Frames | Source unit |
|---|---|---|---|---|
| `role_fixed` (highD) | A1, A2, Ego | Ego | 125 at 25 Hz | m |
| `role_agnostic` (CitySim) | v1, v2, v3, v4, v5, v6 | v1 | 300 at 30 Hz | ft |

Each model derives its conditioning features from these positions.

| Model | Feature shape | Input features |
|---|---|---|
| GAIL | `[B, T, 4N]` | Each frame combines all vehicles’ positions and velocities. Velocities come from consecutive positions and start at zero. |
| LASIL | `[B, N, 2T+4]` | Each vehicle contributes its full trajectory in local coordinates, the origin (x, y) and the cosine and sine of the direction from the origin to the last position. Training also uses perturbed origins. |
| MJTG | `[B, T, 2N]` | Each frame concatenates all vehicles’ (x, y) positions in the order shown above. The VAE encodes the resulting sequence as one scene. |
| Trajectron++ | Nodes `[B×N, T, 6]`, edges `[B×N×(N−1), T, 12]` | Each node contains 2D position, velocity and acceleration. Each directed edge combines the source vehicle’s state with the neighbor’s state minus the source state. |

## Usage

Run from the directory containing `run.py`. Set `BASELINE_DATA` to the parent of the scenario folders. Choose `gail`, `lasil`, `mjtg` or `trajectron`.

```bash
export BASELINE_DATA=/path/to/data
model=gail
scenario=role_fixed

python run.py train --model "$model" --scenario "$scenario"
python run.py infer --model "$model" --scenario "$scenario"
python run.py evaluate --model "$model" --scenario "$scenario"
```
