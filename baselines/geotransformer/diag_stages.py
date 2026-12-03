# -*- coding: utf-8 -*-
"""Stage-by-stage diagnostic of GeoTransformer on a self-pair with known GT."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'GeoTransformer'))
sys.path.insert(0, os.path.join(HERE, 'GeoTransformer', 'experiments',
                                'geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn'))

from config import make_cfg
from model import create_model
from geotransformer.utils.data import registration_collate_fn_stack_mode
from geotransformer.utils.torch import to_cuda, release_cuda

VOXEL = 0.0075

cfg = make_cfg()
v = VOXEL
cfg.backbone.init_voxel_size = v
cfg.backbone.init_radius = cfg.backbone.base_radius * v
cfg.backbone.init_sigma = cfg.backbone.base_sigma * v
cfg.fine_matching.acceptance_radius = 4.0 * v
cfg.geotransformer.sigma_d = 8.0 * v

model = create_model(cfg)
sd = torch.load(os.path.join(HERE, 'GeoTransformer', 'weights', 'geotransformer-3dmatch.pth.tar'),
                map_location='cpu', weights_only=False)
model.load_state_dict(sd['model'])
model = model.cuda().eval()

ref = np.load(os.path.join(HERE, 'smoke', 'ref.npy')).astype(np.float32)
T0 = np.load(os.path.join(HERE, 'smoke', 'self_T0.txt.npy')).astype(np.float32)
src = (ref @ T0[:3, :3].T + T0[:3, 3]).astype(np.float32)

data_dict = {
    'ref_points': ref, 'src_points': src,
    'ref_feats': np.ones((ref.shape[0], 1), dtype=np.float32),
    'src_feats': np.ones((src.shape[0], 1), dtype=np.float32),
    'transform': T0.astype(np.float32),  # real GT this time (harmless at inference)
}
data_dict = registration_collate_fn_stack_mode(
    [data_dict], cfg.backbone.num_stages, cfg.backbone.init_voxel_size,
    cfg.backbone.init_radius, [38, 36, 36, 38])
with torch.no_grad():
    data_dict = to_cuda(data_dict)
    output_dict = model(data_dict)
    out = release_cuda(output_dict)
    dd = release_cuda(data_dict)

ref_c, src_c = out['ref_points_c'], out['src_points_c']
print('superpoints: ref %d src %d' % (ref_c.shape[0], src_c.shape[0]))

# ground-truth correspondence for each src superpoint: nearest ref point after applying T0
src_gt = src_c @ T0[:3, :3].T + T0[:3, 3]
d = np.linalg.norm(src_gt[:, None, :] - ref_c[None, :, :], axis=2)
gt_nn = d.argmin(1)
gt_dist = d.min(1)
print('%% src superpoints with an exact twin (<1e-4): %.1f%%' % (100.0 * (gt_dist < 1e-4).mean()))

# coarse feature matching accuracy under mutual NN
fc, fs = out['ref_feats_c'], out['src_feats_c']
sim = fs @ fc.T
mutual_src = sim.argmax(1)
mutual_ref = sim.argmax(0)
pred = mutual_src
acc = (pred == gt_nn).mean()
mutual = (mutual_ref[mutual_src] == np.arange(len(fs)))
print('coarse: src->ref NN acc = %.3f, mutual rate = %.3f' % (acc, mutual.mean()))
# feature discriminability: std of similarity to random ref feats
print('coarse feats: mean top1 sim %.4f, mean sim %.4f' % (
    sim.max(1).mean(), sim.mean()))

# fine correspondences inlier ratio under T0
rc, sc = out['ref_corr_points'], out['src_corr_points']
err = np.linalg.norm((rc @ T0[:3, :3].T + T0[:3, 3]) - sc, axis=1)
print('fine corr: %d, inlier(4v=%.3f) ratio = %.3f' % (len(err), 4 * v, (err < 4 * v).mean()))
est = out['estimated_transform']
rre = np.degrees(np.arccos(np.clip((np.trace(est[:3, :3].T @ T0[:3, :3]) - 1) / 2, -1, 1)))
rte = np.linalg.norm(est[:3, 3] - T0[:3, 3])
print('final: RRE %.2f deg, RTE %.4f scaled (%.2f mm)' % (rre, rte, rte / 0.012))
