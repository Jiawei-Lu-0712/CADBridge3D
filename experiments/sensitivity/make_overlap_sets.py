# -*- coding: utf-8 -*-
r"""生成不同“实际重叠率”的裁剪场景（重叠率通过数据裁剪实现，不是算法参数）。

方法（全部确定性，无随机成分）：
1. 用冻结 exe 的 --noise-batch --noise-generate-only（sigma 比例 0，加零噪声）
   把 binary_compressed 的左/中/右原始场景转成未压缩 binary xyz PCD（点坐标逐位不变）。
2. 以正式基线 workdir 的 T_*_to_template.txt 作为“基准真值配准”，把三个视角
   变换到 CAD 模板坐标系（仅用于裁剪与重叠率测量，不用于评分）。
3. 对每个视角，沿其自身方向 d_i = normalize(视角原点_i - 物体质心) 在模板系中
   做半空间裁剪：保留 (p-c)·d_i >= 分位数 q 的点，再逆变换回各视角自身坐标系
   保存（因此裁剪场景与原始场景的配准任务性质完全相同）。q 对三视角统一。
4. 实际重叠率代理（与 --overlap 一致的 1mm 口径）：两视角在模板系下 1.0mm 体素
   占用集合，A→B 重叠 = |vox(A) ∩ dilate1mm(vox(B))| / |vox(A)|，取 3 对双向平均。
   对 q 做二分搜索，使平均重叠率达到基线（未裁剪）值 × 目标因子 {0.8,0.6,0.4,0.2}。
   实测值写入 overlap_sets_manifest.json（“实际重叠率”，非名义值）。

输出：
  sensitivity/overlap_sets/ov80|ov60|ov40|ov20/{left,middle,right}.pcd
  sensitivity/overlap_sets/overlap_sets_manifest.json

用法：
  python experiments\sensitivity\make_overlap_sets.py
  python experiments\sensitivity\make_overlap_sets.py --list
"""
import argparse
import datetime
import io
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

DATA_ROOT = os.environ.get('CADBRIDGE3D_DATA_ROOT', os.path.join(ROOT, 'data'))
FROZEN_EXE = os.path.join(ROOT, 'build', 'Release', 'cadbridge3d.exe')
BASELINE_WORKDIR = os.path.join(ROOT, 'results', 'paper_c2p', 'transforms')
TEMPLATE = os.path.join(DATA_ROOT, 'vr_frame', 'cad', 'cad_template_poisson_r0.5mm.pcd')
SCENE_DIR = os.path.join(DATA_ROOT, 'vr_frame', 'preprocessed')
SCENES = [('left', os.path.join(SCENE_DIR, 'left_cleaned.pcd')),
          ('middle', os.path.join(SCENE_DIR, 'middle_cleaned.pcd')),
          ('right', os.path.join(SCENE_DIR, 'right_cleaned.pcd'))]

OUT_DIR = os.path.join(HERE, 'overlap_sets')
CONVERT_DIR = os.path.join(OUT_DIR, '_converted')
VOXEL_MM = 1.0          # 重叠率代理的体素尺寸（= --overlap 的 1mm 口径）
DILATION_VOX = 1        # ±1 体素 ≈ 1mm 邻域
TARGET_FACTORS = [('ov80', 0.8), ('ov60', 0.6), ('ov40', 0.4), ('ov20', 0.2)]
MAX_Q = 0.98            # 最多裁掉 98%
BISECT_ITERS = 12

PCL_DLL_DIRS = [p for p in os.environ.get('CADBRIDGE3D_PCL_DLL_DIRS', '').split(os.pathsep) if p]


def make_env():
    env = dict(os.environ)
    env['PATH'] = os.pathsep.join(PCL_DLL_DIRS + [env.get('PATH', '')])
    return env


def decode(b):
    for enc in ('utf-8', 'gbk'):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode('utf-8', errors='replace')


# ------------------------------ PCD binary xyz IO ------------------------------
def read_pcd_binary_xyz(path):
    """读取未压缩 binary xyz PCD，返回 float32 (N,3)；丢弃非有限点
    （原始场景含少量 NaN/Inf，正式管线在加载后同样执行 keep_finite_points 过滤）。"""
    with open(path, 'rb') as f:
        header = b''
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError('PCD header truncated: ' + path)
            header += line
            if line.strip().startswith(b'DATA'):
                data_tag = line.strip().split()[1]
                break
        text = header.decode('ascii', errors='replace')
        fields = dict(re.findall(r'^(\w+)\s+(.+)$', text, re.M))
        n = int(fields['POINTS'].split()[0])
        if data_tag != b'binary':
            raise RuntimeError('expect DATA binary, got %s in %s' % (data_tag, path))
        if fields.get('FIELDS', '').split() != ['x', 'y', 'z']:
            raise RuntimeError('expect FIELDS x y z in ' + path)
        arr = np.fromfile(f, dtype='<f4', count=3 * n).reshape(n, 3)
    finite = np.isfinite(arr).all(axis=1)
    if not finite.all():
        print('[Reader] %s: dropped %d non-finite points' % (os.path.basename(path), int((~finite).sum())))
    return np.ascontiguousarray(arr[finite])


def write_pcd_binary_xyz(path, pts):
    pts = np.ascontiguousarray(pts, dtype='<f4')
    n = pts.shape[0]
    header = ('# .PCD v0.7 - Point Cloud Data file format\n'
              'VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n'
              'WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (n, n))
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        pts.tofile(f)


def convert_via_noise_path():
    """冻结 exe 的 --noise-batch --noise-generate-only（ratio=0）= 无损转存 binary xyz。"""
    os.makedirs(CONVERT_DIR, exist_ok=True)
    # ASCII 硬链接别名，避免 exe 窄字符命令行的编码问题
    aliases = []
    for name, src in SCENES:
        alias = os.path.join(CONVERT_DIR, name + '_cleaned.pcd')
        if not os.path.exists(alias):
            os.link(src, alias)
        aliases.append(alias)
    for name, _src in SCENES:
        out = os.path.join(CONVERT_DIR, 'noisy_%s_cleaned.pcd' % name)
        if os.path.exists(out):
            print('[Convert] exists, skip: %s' % out)
            continue
        cmd = [FROZEN_EXE, '--noise-batch', TEMPLATE, CONVERT_DIR, '0', '--noise-generate-only'] + aliases
        print('[Convert] frozen exe zero-noise pass ...')
        p = subprocess.run(cmd, capture_output=True, timeout=3600, env=make_env(), cwd=CONVERT_DIR)
        if p.returncode != 0 or not os.path.exists(out):
            sys.exit('convert failed rc=%d:\n%s' % (p.returncode, decode(p.stdout + p.stderr)[-800:]))
    return [os.path.join(CONVERT_DIR, 'noisy_%s_cleaned.pcd' % name) for name, _ in SCENES]


# ------------------------------ overlap proxy ------------------------------
def vox_keys(pts, origin_shift=4096):
    q = np.floor(pts / VOXEL_MM).astype(np.int64) + origin_shift
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def dilate(keys):
    offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    parts = []
    for dx, dy, dz in offs:
        parts.append(keys + ((dx << 42) | (dy << 21) | dz))
    return np.unique(np.concatenate(parts))


def mean_pairwise_overlap(clouds_tpl):
    """clouds_tpl: list of (N,3) 模板系点云。返回 (mean, per_pair dict)。"""
    occ = [np.unique(vox_keys(c)) for c in clouds_tpl]
    dil = [dilate(o) for o in occ]
    names = ['left', 'middle', 'right']
    per_pair = {}
    vals = []
    for i in range(3):
        for j in range(i + 1, 3):
            ij = float(np.intersect1d(occ[i], dil[j]).size) / float(occ[i].size)
            ji = float(np.intersect1d(occ[j], dil[i]).size) / float(occ[j].size)
            per_pair['%s-%s' % (names[i], names[j])] = {'i_to_j': round(ij, 4), 'j_to_i': round(ji, 4),
                                                        'mean': round(0.5 * (ij + ji), 4)}
            vals.append(0.5 * (ij + ji))
    return float(np.mean(vals)), per_pair


# ------------------------------ cropping ------------------------------
def load_matrix(path):
    return np.array([[float(x) for x in line.split()] for line in
                     io.open(path, encoding='utf-8', errors='replace') if line.strip()], dtype=np.float64)


def transform(pts, T):
    homo = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=pts.dtype)], axis=1)
    return (pts @ T[:3, :3].T) + T[:3, 3]


def load_baseline():
    if not os.path.isdir(BASELINE_WORKDIR):
        sys.exit('baseline workdir not found: %s (overlap measurement needs the formal baseline matrices)' % BASELINE_WORKDIR)
    mats = []
    for name, _src in SCENES:
        T = load_matrix(os.path.join(BASELINE_WORKDIR, 'T_%s_cleaned_to_template.txt' % name))
        mats.append(T)
    return mats


def crop_cloud(pts_view, T_view, direction, quantile, center):
    """模板系半空间裁剪后变换回视角系。direction: 单位向量（指向该视角一侧）。
    center 必须与搜索阶段使用的全局质心一致。"""
    pts_tpl = transform(pts_view, T_view)
    proj = (pts_tpl - center) @ direction
    thr = np.quantile(proj, quantile)
    keep = proj >= thr
    kept_tpl = pts_tpl[keep]
    return transform(kept_tpl, np.linalg.inv(T_view)), float(keep.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true', help='只测量并打印基线重叠率')
    ap.add_argument('--factors', default='', help='逗号分隔的自定义目标因子（如 0.9,0.7）')
    args = ap.parse_args()

    t_start = time.time()
    views = convert_via_noise_path()
    clouds_view = [read_pcd_binary_xyz(p) for p in views]
    mats = load_baseline()
    clouds_tpl0 = [transform(c, T) for c, T in zip(clouds_view, mats)]

    # 每个视角的裁剪方向：视角原点（模板系）- 模板质心
    center = np.mean(np.concatenate(clouds_tpl0), axis=0)
    dirs = []
    for T in mats:
        origin_tpl = T[:3, 3]  # T * (0,0,0): 视角坐标系原点在模板系中的位置
        d = origin_tpl - center
        dirs.append(d / np.linalg.norm(d))
    print('[Crop] per-view crop directions (template frame):')
    for (name, _s), d in zip(SCENES, dirs):
        print('   %-6s (%.3f, %.3f, %.3f)' % (name, d[0], d[1], d[2]))

    base_mean, base_pairs = mean_pairwise_overlap(clouds_tpl0)
    print('[Baseline] mean pairwise overlap proxy = %.4f  per pair: %s'
          % (base_mean, {k: v['mean'] for k, v in base_pairs.items()}))
    if args.list:
        return

    factors = TARGET_FACTORS
    if args.factors:
        factors = [('ov%02d' % round(f * 100), f) for f in (float(x) for x in args.factors.split(','))]

    os.makedirs(OUT_DIR, exist_ok=True)
    sets_manifest = {}
    for label, factor in factors:
        target = factor * base_mean
        lo, hi = 0.0, MAX_Q     # q=0 保留全部 -> 重叠率最高
        best = None
        for it in range(BISECT_ITERS):
            q = 0.5 * (lo + hi)
            cropped_tpl = []
            for c_tpl, d in zip(clouds_tpl0, dirs):
                proj = (c_tpl - center) @ d
                cropped_tpl.append(c_tpl[proj >= np.quantile(proj, q)])
            mean_ov, pairs = mean_pairwise_overlap(cropped_tpl)
            kept = cropped_tpl[0].shape[0] / clouds_tpl0[0].shape[0]
            print('[%s] iter %02d q=%.4f kept=%.3f mean_overlap=%.4f (target %.4f)'
                  % (label, it + 1, q, kept, mean_ov, target))
            if best is None or abs(mean_ov - target) < abs(best[1] - target):
                best = (q, mean_ov, pairs, kept)
            if abs(mean_ov - target) < 0.01:
                break
            if mean_ov > target:
                lo, hi = q, hi
            else:
                lo, hi = lo, q
        q, mean_ov, pairs, _kept = best

        # 用最终 q 实际生成裁剪文件（视角系）
        set_dir = os.path.join(OUT_DIR, label)
        os.makedirs(set_dir, exist_ok=True)
        kept_fracs = []
        for (name, _src), c_view, T, d in zip(SCENES, clouds_view, mats, dirs):
            pts_cropped, kept_frac = crop_cloud(c_view, T, d, q, center)
            out = os.path.join(set_dir, '%s.pcd' % name)
            write_pcd_binary_xyz(out, pts_cropped)
            kept_fracs.append(round(kept_frac, 4))
            print('[%s] wrote %s (%d pts, kept %.3f)' % (label, out, pts_cropped.shape[0], kept_frac))
        sets_manifest[label] = {
            'dir': set_dir, 'files': ['left.pcd', 'middle.pcd', 'right.pcd'],
            'crop_quantile_q': round(q, 4), 'crop_fraction': round(q, 4),
            'kept_fraction_per_view': kept_fracs,
            'mean_pairwise_overlap': round(mean_ov, 4), 'per_pair_overlap': pairs,
            'target_mean_pairwise_overlap': round(target, 4),
        }

    manifest = {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'baseline_workdir': BASELINE_WORKDIR,
        'gt_matrices_used_for_crop_and_measurement_only': True,
        'source_scenes': {name: src for name, src in SCENES},
        'converted_binaries': views,
        'method': ('half-space crop per view along its own direction d_i = normalize(view_origin_i - centroid) '
                   'in the CAD template frame (same global quantile q for all views); overlap proxy = 1.0mm '
                   'voxel occupancy, A->B overlap = |vox(A) n dilate1mm(vox(B))| / |vox(A)|, mean over 3 pairs '
                   'both directions; measured with the formal-baseline matrices (GT for measurement only, '
                   'never used for scoring).'),
        'baseline_mean_pairwise_overlap': round(base_mean, 4),
        'baseline_per_pair_overlap': base_pairs,
        'sets': sets_manifest,
    }
    mpath = os.path.join(OUT_DIR, 'overlap_sets_manifest.json')
    with io.open(mpath, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print('[Done] manifest -> %s  (%.1fs total)' % (mpath, time.time() - t_start))


if __name__ == '__main__':
    main()
