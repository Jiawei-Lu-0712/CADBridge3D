# Parameter-sensitivity experiments

This directory contains the standalone sensitivity implementation and drivers used for the archived C2P parameter study.

## Build

From the repository root:

```powershell
cmake -S experiments/sensitivity -B experiments/sensitivity/build_sensitivity -A x64
cmake --build experiments/sensitivity/build_sensitivity --config Release
```

## Run

The released inputs are under the repository `data/` directory. Set `CADBRIDGE3D_DATA_ROOT` only when intentionally using an alternate dataset location.

```powershell
python experiments/sensitivity/run_sensitivity.py --list
python experiments/sensitivity/run_sensitivity.py --block default
python experiments/sensitivity/run_sensitivity.py
python experiments/sensitivity/summarize_sensitivity.py
```

The sweep covers IVD radii, voxel size, keypoint cap, correspondence-pool size, geometric tolerances, curvature sampling, five-level scoring, ICP distance, and reduced-overlap inputs. Each stochastic configuration records its seed.

All generated MAE, RMSE, and tolerance coverage values use C2P against the sampled CAD template.

Archived aggregate tables and figures are under `../../results/sensitivity/`. Generated per-run JSON files and cropped overlap sets are intentionally ignored by Git.
