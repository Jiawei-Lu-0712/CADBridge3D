# CADBridge3D

CAD-anchored, overlap-independent multi-view point-cloud registration and fusion for large-field-of-view industrial measurement.

CADBridge3D registers each preprocessed local scan independently to a sampled CAD template, then composes inverse transforms to fuse all views in a physical reference frame. The release focuses on the paper's registration, fusion, and Cloud-to-Point (C2P) evaluation pipeline.

## Publication

This work, **“CAD-Guided Large-FOV Depth Map Stitching with Inverse Transformation Fusion,”** is published in *Measurement* (2026), article 123952. DOI: [10.1016/j.measurement.2026.123952](https://doi.org/10.1016/j.measurement.2026.123952).

## Repository layout

```text
CADBridge3D/
├── src/                         # proposed C++ registration/fusion/C2P tool
├── scripts/                     # experiment and checksum drivers
├── configs/                     # released workpiece metadata
├── baselines/                   # adapters, patches, and third-party links
├── experiments/sensitivity/     # sensitivity experiment implementation
├── results/                     # archived C2P summaries and transforms
└── data/                        # released CAD and preprocessed point clouds
```

## Data

The released CAD assets and preprocessed point clouds are included directly in this repository:

```text
CADBridge3D/data/
├── LICENSE-DATA.md
├── SHA256SUMS
└── vr_frame/
    ├── cad/
    └── preprocessed/
```

See [`data/README.md`](data/README.md) for file descriptions, preprocessing scope, licensing, and integrity checks.

## Requirements

- CMake 3.10 or newer
- C++14 compiler
- PCL 1.8 or newer: `common`, `io`, `filters`, `features`, `kdtree`, `search`, `registration`
- Eigen 3
- OpenMP
- Python 3 for experiment drivers

## Build

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
```

The executable is normally written to `build/Release/cadbridge3d.exe` with a multi-config generator.

## Run the released three-view experiment

```powershell
python scripts/run_experiment.py `
  --category main `
  --name vr-frame `
  --exe build/Release/cadbridge3d.exe `
  --template data/vr_frame/cad/cad_template_poisson_r0.5mm.pcd `
  --scenes `
    data/vr_frame/preprocessed/left_cleaned.pcd `
    data/vr_frame/preprocessed/middle_cleaned.pcd `
    data/vr_frame/preprocessed/right_cleaned.pcd `
  --overlap-radius 1.0
```

The formal archived C2P reference is under `results/paper_c2p/`. Stochastic experiments should retain their seed, command line, source revision, data hashes, and generated transform matrices.

## Baselines

Only project-authored adapters and minimal compatibility patches are included. Follow [`baselines/README.md`](baselines/README.md) to clone each official third-party implementation, check out the recorded commit, and download its official weights where applicable.

## Citation

```bibtex
@article{CAO2027123952,
title = {CAD-guided large-FOV depth map stitching with inverse transformation fusion},
journal = {Measurement},
volume = {296},
pages = {123952},
year = {2027},
issn = {0263-2241},
doi = {https://doi.org/10.1016/j.measurement.2026.123952},
url = {https://www.sciencedirect.com/science/article/pii/S0263224126036626},
author = {Ling Cao and Zidong Lin and Jiawei Lu and Hao Tong and Yong Yang and Daquan Feng and Wei Pan}
}
```

## License

Project-authored source code is released under the BSD 3-Clause License. The included project-authored dataset under `data/` is released under CC BY 4.0. Third-party projects and weights remain under their original licenses.
