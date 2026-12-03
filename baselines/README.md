# Third-party baselines

This repository includes only CADBridge3D-authored adapters, experiment drivers, and minimal compatibility patches. It does not redistribute complete third-party repositories or pretrained weights.

## SC2-PCR++

- Official repository: https://github.com/ZhiChen902/SC2-PCR-plusplus
- Recorded revision: `5a654fd2280fc3b3c8f6703d57148cb24a5125e8`
- Upstream license: MIT
- Local integration: `sc2pcr/`

Clone the official project into `baselines/sc2pcr/SC2-PCR-plusplus`, check out the recorded revision, then apply `sc2pcr/patches/SC2_PCR_device.patch`.

## GeoTransformer

- Official repository: https://github.com/qinzheng93/GeoTransformer
- Recorded revision: `e7a135af4c318ff3b8d7f6c963df094d7e4ea540`
- Official release weight: `geotransformer-3dmatch.pth.tar`
- Local integration: `geotransformer/`

Clone the official project into `baselines/geotransformer/GeoTransformer` and obtain the pretrained 3DMatch weight from the official project release. The reported experiment is zero-shot transfer; no retraining or fine-tuning was performed.

## MAC++

The adapter under `macpp/` is included for provenance, but no third-party MAC++ executable or repository is redistributed. Configure the external executable location explicitly before running the adapter.

All baseline results in this repository use the C2P protocol described in the root README.
