# CADBridge3D dataset

The released CAD assets and preprocessed point clouds are included directly in this repository.

## Contents

| Path | Description |
|---|---|
| `vr_frame/cad/cad_mesh.ply` | Full VR-frame CAD mesh; provided as a reusable research asset. |
| `vr_frame/cad/cad_template_poisson_r0.5mm.pcd` | Prepared sampled CAD template used by registration and C2P evaluation. |
| `vr_frame/preprocessed/left_cleaned.pcd` | Preprocessed left-view scan. |
| `vr_frame/preprocessed/middle_cleaned.pcd` | Preprocessed middle/reference-view scan. |
| `vr_frame/preprocessed/right_cleaned.pcd` | Preprocessed right-view scan. |

Coordinates are expressed in millimetres. The middle scan is the default physical reference view during inverse-transform fusion.

The scan files have already undergone external manual ROI selection, denoising, and cropping. The CAD template has already undergone external Poisson-disk sampling.

The source repository evaluates output with Cloud-to-Point distance against the released template.

## Integrity

SHA-256 values are recorded in `SHA256SUMS`. Run from the repository root:

```powershell
python scripts/verify_data_hashes.py
```

## License

The project-authored dataset is released under CC BY 4.0. See `LICENSE-DATA.md`.
