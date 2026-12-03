# Paper-aligned formal C2P reference

## Formal seed-0 reference

The paper uses the following noise-free, seed-0 result as the formal C2P reference in the noise-robustness section:

| Metric | Value |
|---|---:|
| Coverage@0.5 mm | 87.61% |
| MAE | 0.4133 mm |
| RMSE | 0.6613 mm |

## Three-seed formal-default aggregate

The parameter-sensitivity section reports the formal configuration over RANSAC seed offsets 0, 1, and 2:

| Metric | Paper value |
|---|---:|
| Coverage@0.5 mm | 87.6% ± 0.03 percentage points |
| Worst-seed Coverage@0.5 mm | 87.6% |
| MAE | 0.4132 mm |
| RMSE | 0.6613 ± 0.0001 mm |
| Worst-seed RMSE | 0.6614 mm |
| Mean registration time | 5.88 s/view |

The corresponding formal transformation matrices are under `transforms/`. Final multi-realization noise results are under `../noise/`, and the paper-aligned sensitivity aggregates are under `../sensitivity/`.
