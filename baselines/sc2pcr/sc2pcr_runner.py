# -*- coding: utf-8 -*-
"""SC²-PCR++(FPFH) 对比实验配准适配器（对比实验2）。

调用官方 PyTorch 实现 baselines/SC2-PCR-plusplus/SC2_PCR.py 的 Matcher.estimator()，
对 (场景, CAD模板) 点云对估计 scene→template 刚体变换，输出与 cad_match.exe 相同
格式的 4x4 矩阵（T_scene_to_template，单位 mm），供既有 --fuse/--evaluate 管线直接复用。

官方代码零改动、官方参数原样使用的关键设计 —— 单位缩放：
  3DMatch 官方 FPFH 配置 (config_3DMatch_FPFH.json) 在 voxel=0.05 的工作尺度下取
  inlier_threshold=d_thre=nms_radius=0.10 (=2*voxel)、FS_TCD_thre=0.05 (=1*voxel)，
  且 SC2_PCR.post_refinement() 硬编码按 inlier_threshold==0.10 选择精化阈值序列。
  因此本脚本把几何坐标统一乘 SCALE=VOXEL_SCALED/voxel_mm（VOXEL_SCALED=0.05；先验
  选定 voxel_mm=2.0 → SCALE=0.025，1 缩放单位=40mm），使官方阈值 0.10 恰好对应
  2*voxel、0.05 对应 1*voxel，与官方 3DMatch 配置的比例关系逐项一致。估计出的平移
  向量再除以 SCALE 还原为 mm。FPFH 对一致缩放不变（半径同步缩放时直方图一致）。
  FPFH 对一致缩放不变（半径同步缩放时直方图一致），故特征在缩放空间计算等价。

与官方口径的少量显式适配（均为数据集/环境适配，不改变算法；diff 见 baselines/patches/）：
  1. num_node=8000（官方 KITTI 配置取值）：场景原始 750万~990万点，3DMatch 的
     num_node='all' 在本数据上不可行（显存 4GB / 对应点规模）。
  2. FPFH 描述符由 Open3D 在缩放空间计算（法线半径=2*voxel、FPFH 半径=5*voxel、
     max_nn=100），载入时 L2 归一化 —— 与官方 dataloader 对 fpfh.npz 的处理一致。
  3. SC2_PCR.py 两处硬编码 .cuda() 改为 device=source_idx.device（CPU/GPU 通用，
     本机 GPU 下载反复损坏，实验在 CPU torch 上运行；数值语义不变）。
  4. 输入点云做有限点过滤（与冻结管线"模板/场景 NaN 过滤"一致；原始场景 pcd 约
     85% 的点为 NaN/Inf）。

用法（在 baselines/SC2-PCR-plusplus 的父目录运行）：
  python sc2pcr_runner.py --template ..\\dengmidu\\体素采样output下采样0.5.pcd ^
      --scene ..\\dengmidu\\left_cleaned.pcd --out-dir out_test [--seed 51]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'SC2-PCR-plusplus')
sys.path.insert(0, REPO)

VOXEL_SCALED = 0.05          # 官方 3DMatch 工作体素（缩放空间）
NORMAL_RADIUS_FACTOR = 2.0   # 法线估计半径 = 2*voxel（Open3D 惯例）
FPFH_RADIUS_FACTOR = 5.0     # FPFH 半径 = 5*voxel（Open3D 惯例）
FPFH_MAX_NN = 100

# 官方 config_3DMatch_FPFH.json 参数（CUDA_Devices/dataset/data_path/descriptor/re_thre/te_thre
# 为基准测试专用项，不进入 Matcher；num_node 按上文说明取 KITTI 配置值 8000）
MATCHER_PARAMS = dict(
    inlier_threshold=0.10,
    num_node=8000,
    use_mutual=False,
    d_thre=0.10,
    num_iterations=10,
    ratio=0.2,
    nms_radius=0.10,
    max_points=8000,
    k1=20,
    k2=10,
    FS_TCD_thre=0.05,
    relax_match_num=100,
    NS_by_IC=50,
)


def load_cloud(path):
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        raise RuntimeError('empty or unreadable point cloud: %s' % path)
    # 与冻结管线（结果冻结_20260830.md：模板/场景 NaN 过滤）一致：仅保留有限点。
    # 原始场景 pcd 中约 85% 的点为 NaN/Inf（如 left_cleaned.pcd 7537400 点中仅 1335238 有限）。
    fin = np.isfinite(pts).all(axis=1)
    if not fin.any():
        raise RuntimeError('no finite points in: %s' % path)
    pcd.points = o3d.utility.Vector3dVector(pts[fin])
    return pcd, pts[fin].astype(np.float64), int(len(pts)), int(fin.sum())


def preprocess(path, scale, out_dir, tag, scan_pp='none'):
    """体素下采样 + 法线 + FPFH（缩放空间），保存官方 fpfh.npz 同构文件。

    scan_pp: 扫描云预处理（模板恒为 none）：
      - 'sor': 统计离群点去除（nb_neighbors=30, std_ratio=2.0）
      - 'none': 仅有限点过滤
    """
    import open3d as o3d
    t0 = time.time()
    pcd, pts, n_total, n_finite = load_cloud(path)
    if scan_pp == 'sor':
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=2.0)
    pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points) * scale)  # mm → 缩放空间
    ds = pcd.voxel_down_sample(VOXEL_SCALED)
    ds.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=VOXEL_SCALED * NORMAL_RADIUS_FACTOR, max_nn=30))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        ds, o3d.geometry.KDTreeSearchParamHybrid(
            radius=VOXEL_SCALED * FPFH_RADIUS_FACTOR, max_nn=FPFH_MAX_NN))
    xyz = np.asarray(ds.points).astype(np.float32)
    feat = fpfh.data.T.astype(np.float32)
    feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-6)  # 官方 dataloader 同款归一化
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, '%s_fpfh.npz' % tag)
    np.savez_compressed(npz_path, xyz=xyz, feature=feat)
    dt = time.time() - t0
    return xyz, feat, dict(file=os.path.basename(path), n_total=n_total, n_finite=n_finite,
                           n_ds=int(len(xyz)), fpfh_time_s=round(dt, 3), npz=npz_path)


def set_seed(seed):
    import torch
    import random
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def icp_refine_official(src_xyz, tgt_xyz, T_init, max_corr_scaled=0.10, max_iter=30):
    """官方 benchmark_utils.icp_refine 的等价实现（open3d>=0.16 命名空间适配）：
    点到点 ICP，阈值默认 0.10（=2*voxel，缩放空间），作用于给定关键点。"""
    import open3d as o3d
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src_xyz.astype(np.float64)))
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt_xyz.astype(np.float64)))
    res = o3d.pipelines.registration.registration_icp(
        src, tgt, max_corr_scaled, T_init.astype(np.float64),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter))
    return np.asarray(res.transformation, dtype=np.float64), res.fitness, res.inlier_rmse


def dense_icp_exe_style(src_full_path, tgt_full_path, T_init_mm):
    """与 Method C 精配准设置一致的稠密 ICP（原生 mm 空间）：0.5mm 下采样关键点、
    3mm 阈值、100 次迭代、点对点
    （exe Params: voxel_ds_refine=0.5, icp_max_corr_r=3.0, icp_iter_r=100,
    pcl::IterativeClosestPoint）。返回 (mm矩阵, fitness, inlier_rmse)。"""
    import open3d as o3d
    pcd_s, _, _, _ = load_cloud(src_full_path)
    pcd_t, _, _, _ = load_cloud(tgt_full_path)
    ds_s = pcd_s.voxel_down_sample(0.5)
    ds_t = pcd_t.voxel_down_sample(0.5)
    res = o3d.pipelines.registration.registration_icp(
        ds_s, ds_t, 3.0, T_init_mm.astype(np.float64),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))
    return np.asarray(res.transformation, dtype=np.float64), res.fitness, res.inlier_rmse


def rescale_translation(T, scale):
    """缩放空间矩阵 → mm 矩阵（均匀缩放下旋转不变，平移除以 scale）。"""
    out = np.array(T, dtype=np.float64, copy=True)
    out[:3, 3] /= scale
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--template', required=True)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tag', default=None, help='npz 文件名前缀，默认取场景文件名')
    ap.add_argument('--seed', type=int, default=51, help='官方 benchmark_utils.set_seed 默认 51')
    ap.add_argument('--voxel-mm', type=float, default=2.0,
                    help='FPFH 关键点体素（mm）。经参数扫描选定 2.0（真实内点数最高的先验配置）')
    ap.add_argument('--scan-pp', default='sor', choices=['none', 'sor'],
                    help='扫描云预处理：sor=统计离群点去除（先验选定配置）')
    ap.add_argument('--no-icp', action='store_true', help='跳过 ICP 精化链（仅 raw）')
    ap.add_argument('--cache', action='store_true', help='复用已保存的 fpfh.npz')
    args = ap.parse_args()

    import torch
    sys.path.insert(0, os.path.join(REPO, 'utils'))  # SC2_PCR 以顶层包形式 import utils.SE3
    from SC2_PCR import Matcher  # noqa: E402  (sys.path 之后导入)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag or os.path.splitext(os.path.basename(args.scene))[0]
    scale = VOXEL_SCALED / args.voxel_mm  # 官方阈值 0.10(缩放) = 2*voxel(mm)，保持官方比例关系

    print('[SC2PCR] device: cuda=%s (%s)' % (
        torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'))
    print('[SC2PCR] voxel=%.1fmm scan_pp=%s scale=%.4f (1 scaled unit = %.1fmm), seed=%d' % (
        args.voxel_mm, args.scan_pp, scale, args.voxel_mm / VOXEL_SCALED, args.seed))

    # 1. 预处理（缩放空间）
    cache_t = os.path.join(args.out_dir, 'template_fpfh.npz')
    cache_s = os.path.join(args.out_dir, '%s_fpfh.npz' % tag)
    if args.cache and os.path.exists(cache_t) and os.path.exists(cache_s):
        d_t, d_s = np.load(cache_t), np.load(cache_s)
        tpl_xyz, tpl_feat = d_t['xyz'], d_t['feature']
        scn_xyz, scn_feat = d_s['xyz'], d_s['feature']
        tpl_info, scn_info = dict(cached=True), dict(cached=True)
    else:
        tpl_xyz, tpl_feat, tpl_info = preprocess(args.template, scale, args.out_dir, 'template', 'none')
        scn_xyz, scn_feat, scn_info = preprocess(args.scene, scale, args.out_dir, tag, args.scan_pp)
    print('[SC2PCR] keypts: template %d, scene %d (voxel %.1fmm)' % (
        tpl_info.get('n_ds', len(tpl_xyz)), scn_info.get('n_ds', len(scn_xyz)), args.voxel_mm))

    # 2. SC²-PCR++（官方 Matcher，参数同 config_3DMatch_FPFH.json，num_node=8000）
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    matcher = Matcher(**MATCHER_PARAMS)
    src = torch.from_numpy(scn_xyz)[None].to(device)
    tgt = torch.from_numpy(tpl_xyz)[None].to(device)
    src_f = torch.from_numpy(scn_feat)[None].to(device)
    tgt_f = torch.from_numpy(tpl_feat)[None].to(device)
    torch.cuda.synchronize() if device == 'cuda' else None
    t0 = time.time()
    with torch.no_grad():
        pred_trans, pred_labels, src_corr, tgt_corr = matcher.estimator(src, tgt, src_f, tgt_f)
    torch.cuda.synchronize() if device == 'cuda' else None
    matcher_time = time.time() - t0
    T_scaled = pred_trans[0].detach().cpu().numpy().astype(np.float64)
    inlier_ratio = float(pred_labels.mean().item())
    print('[SC2PCR] matcher done in %.3f s, inlier ratio (corr, %.2fmm thr) = %.4f' % (
        matcher_time, MATCHER_PARAMS['inlier_threshold'] / scale, inlier_ratio))

    # 3. 精化链：官方 ICP（2*voxel 阈值，匹配关键点）→ 稠密 ICP（Method C 同款设置）
    T_raw_mm = rescale_translation(T_scaled, scale)
    raw_path = os.path.join(args.out_dir, 'T_%s_to_template_raw.txt' % tag)
    np.savetxt(raw_path, T_raw_mm, fmt='%.6f')

    icp_info = dict(enabled=False)
    dense_info = dict(enabled=False)
    icp_path = None
    if not args.no_icp:
        t0 = time.time()
        T_icp_scaled, fitness, inlier_rmse = icp_refine_official(scn_xyz, tpl_xyz, T_scaled)
        t_official = time.time() - t0
        T_icp_mm = rescale_translation(T_icp_scaled, scale)
        icp_path_mid = os.path.join(args.out_dir, 'T_%s_to_template_officialicp.txt' % tag)
        np.savetxt(icp_path_mid, T_icp_mm, fmt='%.6f')
        t0 = time.time()
        T_dense_mm, fit_dense, irmse_dense = dense_icp_exe_style(args.scene, args.template, T_icp_mm)
        t_dense = time.time() - t0
        icp_path = os.path.join(args.out_dir, 'T_%s_to_template.txt' % tag)
        np.savetxt(icp_path, T_dense_mm, fmt='%.6f')
        icp_info = dict(enabled=True, official_time_s=round(t_official, 3),
                        official_fitness=round(float(fitness), 4),
                        official_inlier_rmse_scaled=round(float(inlier_rmse), 5))
        dense_info = dict(enabled=True, time_s=round(t_dense, 3),
                          fitness=round(float(fit_dense), 4),
                          inlier_rmse_mm=round(float(irmse_dense), 4))
        print('[SC2PCR] official ICP %.3fs (fitness=%.4f) -> dense ICP %.3fs (fitness=%.4f, irmse=%.4fmm)' % (
            t_official, fitness, t_dense, fit_dense, irmse_dense))

    stats = dict(
        seed=args.seed, scale=scale, voxel_mm=args.voxel_mm, scan_pp=args.scan_pp,
        matcher_params=MATCHER_PARAMS,
        template=tpl_info, scene=scn_info,
        matcher_time_s=round(matcher_time, 3),
        correspondence_inlier_ratio=inlier_ratio,
        icp=icp_info, dense_icp=dense_info,
        T_raw=raw_path, T_refined=icp_path,
        total_time_s=round(matcher_time + icp_info.get('official_time_s', 0)
                           + dense_info.get('time_s', 0), 3),
    )
    stats_path = os.path.join(args.out_dir, 'stats_%s.json' % tag)
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
    print('[SC2PCR] saved: %s' % raw_path)
    if icp_path:
        print('[SC2PCR] saved: %s' % icp_path)
    print('[SC2PCR] saved: %s' % stats_path)


if __name__ == '__main__':
    main()
