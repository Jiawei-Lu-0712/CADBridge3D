# -*- coding: utf-8 -*-
"""GeoTransformer zero-shot inference for scan-to-CAD pairs.

Inputs are scaled point clouds (.npy, N x 3) prepared by run_compare3.py.
The model and weights are the official 3DMatch release; only resolution-
proportional hyperparameters are adapted (see 说明文档.md).

Usage:
  python gt_register.py --exp-dir <GeoTransformer experiment dir> \
      --weights weights/geotransformer-3dmatch.pth.tar \
      --out-dir <workdir> ref.npy src1.npy src2.npy ...

Outputs (in out-dir):
  T_<srckey>_to_ref.txt      4x4 transform, scaled frame, src -> ref
  gt_timing.json             timing / vram / correspondence diagnostics
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--exp-dir', required=True, help='GeoTransformer 3DMatch experiment directory')
    p.add_argument('--weights', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--voxel', type=float, default=0.0075, help='init voxel size (scaled units)')
    p.add_argument('pairs', nargs='+', help='ref.npy src1.npy [src2.npy ...]')
    return p.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, os.path.abspath(args.exp_dir))
    gt_root = os.path.dirname(os.path.dirname(os.path.abspath(args.exp_dir)))
    if gt_root not in sys.path:
        sys.path.insert(0, gt_root)

    os.makedirs(args.out_dir, exist_ok=True)

    from config import make_cfg  # noqa: E402  (must run after sys.path setup)
    from model import create_model  # noqa: E402
    from geotransformer.utils.data import registration_collate_fn_stack_mode  # noqa: E402
    from geotransformer.utils.torch import to_cuda, release_cuda  # noqa: E402

    cfg = make_cfg()
    # Resolution-proportional zero-shot adaptation (ratios identical to the
    # 3DMatch training config: fine grid = 2v, superpoint grid = 8v,
    # acceptance radius = 4v, KPConv radius = 2.5v, sigma_d = 8v).
    v = args.voxel
    cfg.backbone.init_voxel_size = v
    cfg.backbone.init_radius = cfg.backbone.base_radius * v
    cfg.backbone.init_sigma = cfg.backbone.base_sigma * v
    cfg.fine_matching.acceptance_radius = 4.0 * v
    cfg.geotransformer.sigma_d = 8.0 * v

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    t0 = time.time()
    model = create_model(cfg)
    state_dict = torch.load(args.weights, map_location='cpu', weights_only=False)
    model.load_state_dict(state_dict['model'])
    model = model.cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    load_s = time.time() - t0
    device = torch.cuda.get_device_name(0)

    neighbor_limits = [38, 36, 36, 38]  # official 3DMatch setting
    paths = [os.path.abspath(p) for p in args.pairs]
    ref = np.load(paths[0]).astype(np.float32)
    results = {'device': device, 'model_load_s': load_s, 'pairs': [], 'neighbor_limits': neighbor_limits,
               'voxel': v}
    results['ref_points'] = int(ref.shape[0])

    for src_path in paths[1:]:
        key = os.path.splitext(os.path.basename(src_path))[0]
        src = np.load(src_path).astype(np.float32)
        t1 = time.time()
        data_dict = {
            'ref_points': ref,
            'src_points': src,
            'ref_feats': np.ones((ref.shape[0], 1), dtype=np.float32),
            'src_feats': np.ones((src.shape[0], 1), dtype=np.float32),
            'transform': np.eye(4, dtype=np.float32),  # placeholder, unused at inference
        }
        data_dict = registration_collate_fn_stack_mode(
            [data_dict], cfg.backbone.num_stages, cfg.backbone.init_voxel_size,
            cfg.backbone.init_radius, neighbor_limits)
        t2 = time.time()
        torch.cuda.synchronize()
        t3 = time.time()
        with torch.no_grad():
            data_dict = to_cuda(data_dict)
            output_dict = model(data_dict)
        torch.cuda.synchronize()
        t4 = time.time()
        data_dict = release_cuda(data_dict)
        output_dict = release_cuda(output_dict)
        est = np.asarray(output_dict['estimated_transform'], dtype=np.float64)
        n_corr = int(output_dict['ref_corr_points'].shape[0])
        mat_path = os.path.join(args.out_dir, 'T_%s_to_ref.txt' % key)
        np.savetxt(mat_path, est, fmt='%.8g')
        results['pairs'].append({
            'src': key, 'src_points': int(src.shape[0]), 'collate_s': t2 - t1,
            'transfer_s': t3 - t2, 'inference_s': t4 - t3, 'correspondences': n_corr,
        })
        print('[gt] %s: %d corr, collate %.2fs, inference %.2fs' % (
            key, n_corr, t2 - t1, t4 - t3), flush=True)

    results['peak_vram_mb'] = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    with open(os.path.join(args.out_dir, 'gt_timing.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print('[gt] device=%s peak_vram=%.0fMB model_load=%.1fs' % (
        device, results['peak_vram_mb'], load_s), flush=True)


if __name__ == '__main__':
    main()
