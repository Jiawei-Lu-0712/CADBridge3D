# -*- coding: utf-8 -*-
"""对比试验3：GeoTransformer（公开预训练，零样本迁移）。

流程（与 run_experiment.py 同一套融合/评估口径）：
  1. 预处理：原始 PCD（mm）→ 统一缩放 s=0.012（mm→缩放米制）→ 体素下采样（scaled 0.0075）
  2. GeoTransformer 逐视角独立配准：每个 scan → CAD 模板（缩放系），
     平移分量按 1/s 反缩放回 mm
  3. 统一融合：exe --fuse，T_{i->r} = M_r^{-1} M_i（参考帧=中视角）
  4. 评估：exe --evaluate（融合云 vs 模板，C2P，tau=0.5mm）
  5. （可选）重叠区一致性：exe --overlap
  6. 归档：driver.log / matrices.txt / index.csv（含训练设置、设备、显存、耗时）

用法（在项目根目录）：
  python baselines\\geotransformer\\run_compare3.py
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from scripts import run_experiment as driver  # noqa: E402
from pcd_io import read_pcd, voxel_downsample  # noqa: E402

GT_DIR = os.path.join(HERE, 'GeoTransformer')
EXP_DIR = os.path.join(GT_DIR, 'experiments', 'geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn')
WEIGHTS = os.path.join(GT_DIR, 'weights', 'geotransformer-3dmatch.pth.tar')
PY = sys.executable

# ---- zero-shot scale adaptation ----
SCALE = 0.012         # mm -> scaled metres: template diag 208.17 mm -> 2.498 m (3DMatch regime)
VOXEL_SCALED = 0.0075  # init voxel in scaled units = 0.625 mm in original units
DATA_ROOT = os.environ.get('CADBRIDGE3D_DATA_ROOT', os.path.join(ROOT, 'data'))
TEMPL = os.path.join(DATA_ROOT, 'vr_frame', 'cad', 'cad_template_poisson_r0.5mm.pcd')
SCENES = [os.path.join(DATA_ROOT, 'vr_frame', 'preprocessed', n) for n in
          ('left_cleaned.pcd', 'middle_cleaned.pcd', 'right_cleaned.pcd')]
SCENE_TAGS = [u'左视角', u'中视角', u'右视角']
REF_INDEX = 1
TAU = 0.5
OVERLAP_RADIUS = 1.0

EXP_LABEL = u'对比试验3：GeoTransformer（零样本迁移）'
NOTE_ZS = (u'公开3DMatch预训练权重，零样本迁移不微调；输入统一缩放12倍至3DMatch片段尺度，'
           u'体素/半径/σd按比例适配，仅scan-to-CAD独立配准，无scan-to-scan')
NOTE_DOMAIN = u'存在传感器/点密度/尺度域差异（3DMatch室内Kinect vs 工业扫描毫米级），非完全公平最优比较'


def run(cmd, log_path, workdir, timeout=3600):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, timeout=timeout, env=driver.make_env(), cwd=workdir)
    dt = time.time() - t0
    text = driver.decode(p.stdout) + driver.decode(p.stderr)
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write('$ (cwd=%s)\n%s\n\n%s\n[exit=%d, wall=%.3f s]\n' % (
            workdir, ' '.join('"%s"' % c if ' ' in str(c) else str(c) for c in cmd), text, p.returncode, dt))
    if p.returncode != 0:
        print(text[-3000:])
        raise RuntimeError('command failed (%d): %s' % (p.returncode, cmd[0]))
    return text, dt


def prepare_clouds(workdir):
    """Read raw PCDs (mm), scale, voxel-downsample in scaled units, save npy."""
    prep = {'clouds': []}
    files = [(u'ref', TEMPL)] + [(u'src%d' % i, s) for i, s in enumerate(SCENES)]
    for key, path in files:
        t0 = time.time()
        pts = read_pcd(path)
        read_s = time.time() - t0
        scaled = (pts * SCALE).astype(np.float32)
        t1 = time.time()
        ds = voxel_downsample(scaled, VOXEL_SCALED)
        ds_s = time.time() - t1
        npy = os.path.join(workdir, '%s.npy' % key)
        np.save(npy, ds)
        prep['clouds'].append({'key': key, 'file': os.path.basename(path), 'raw_points': int(pts.shape[0]),
                               'scaled_points': int(ds.shape[0]), 'read_s': read_s, 'downsample_s': ds_s})
        print('[prep] %s: %d -> %d pts (read %.1fs, ds %.1fs)' % (
            key, pts.shape[0], ds.shape[0], read_s, ds_s), flush=True)
    prep['scale'] = SCALE
    prep['voxel_scaled'] = VOXEL_SCALED
    return prep


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run the released three-view GeoTransformer baseline adapter.'
    )
    return parser.parse_args()


def main():
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    workdir = os.path.join(driver.RUN_ROOT, u'baseline_GeoTransformer_%s' % ts)
    os.makedirs(workdir)
    date = datetime.date.today().isoformat()
    print('[Driver] workdir =', workdir, flush=True)

    # 1. preprocess
    prep = prepare_clouds(workdir)
    npy_files = [os.path.join(workdir, '%s.npy' % c['key']) for c in prep['clouds']]

    # 2. GeoTransformer registration (one process, model loaded once)
    gt_cmd = [PY, os.path.join(HERE, 'gt_register.py'), '--exp-dir', EXP_DIR, '--weights', WEIGHTS,
              '--out-dir', workdir, '--voxel', str(VOXEL_SCALED)] + npy_files
    gt_out, gt_s = run(gt_cmd, os.path.join(workdir, 'step2_geotransformer.log'), workdir)
    timing = json.load(open(os.path.join(workdir, 'gt_timing.json'), encoding='utf-8'))
    print('[Driver] GT registration ok:', json.dumps(timing['pairs']), flush=True)

    # 3. unscale translations: scaled frame -> mm (R unchanged, t /= SCALE)
    matrices = []
    for i, s in enumerate(SCENES):
        src_txt = os.path.join(workdir, 'T_src%d_to_ref.txt' % i)
        est = np.loadtxt(src_txt).reshape(4, 4)
        est[:3, 3] /= SCALE
        mat = os.path.join(workdir, 'T_%s_to_template.txt' % driver.stem(s))
        np.savetxt(mat, est, fmt='%.8g')
        matrices.append(mat)

    exe = driver.EXE_DEFAULT

    # 4. unified fusion (T_{i->r} = Mr^{-1} Mi inside the exe; ref = middle view)
    fuse_args = [exe, '--fuse', str(REF_INDEX), os.path.join(workdir, 'fused')]
    for s, m in zip(SCENES, matrices):
        fuse_args += [s, m]
    fuse_out, fuse_s = run(fuse_args, os.path.join(workdir, 'step4_fuse.log'), workdir)
    n_fused = driver.g(r'fused \(CAD frame[^\)]*\) = [^(]*\((\d+) pts\)', fuse_out, int)

    # 5. evaluate fused cloud vs template
    eval_out, eval_s = run([exe, '--evaluate', os.path.join(workdir, 'fused.pcd'), TEMPL,
                            os.path.join(workdir, 'eval_fused.csv'), str(TAU)],
                           os.path.join(workdir, 'step5_eval.log'), workdir)
    tpl_spacing = driver.g(r'median NN spacing = ([\d.]+) mm', eval_out)
    metrics = dict(
        mae=driver.g(r'MAE = ([\d.eE+-]+) mm', eval_out), rmse=driver.g(r'RMSE = ([\d.eE+-]+) mm', eval_out),
        std=driver.g(r'Std = ([\d.eE+-]+) mm', eval_out),
        p50=driver.g(r'P50 = ([\d.eE+-]+) mm', eval_out), p90=driver.g(r'P90 = ([\d.eE+-]+) mm', eval_out),
        p95=driver.g(r'P95 = ([\d.eE+-]+) mm', eval_out), p99=driver.g(r'P99 = ([\d.eE+-]+) mm', eval_out),
        cov=driver.g(r'Coverage@[\d.]+mm = ([\d.]+)', eval_out))
    print('[Driver] evaluate:', metrics, flush=True)

    # 6. overlap consistency (pairs without physical overlap are reported as 0 by the exe)
    ov_out, ov_s = run([exe, '--overlap', str(OVERLAP_RADIUS), os.path.join(workdir, 'overlap.csv')]
                       + [x for s, m in zip(SCENES, matrices) for x in (s, m)],
                       os.path.join(workdir, 'step6_overlap.log'), workdir, timeout=1800)
    overlap_stats = re.findall(
        r'pair (\d)-(\d): overlap (\d+)/(\d+) and (\d+)/(\d+) .*?MAE = ([\d.eE+-]+) mm, '
        r'RMSE = ([\d.eE+-]+) mm, Std = ([\d.eE+-]+) mm', ov_out)
    print('[Driver] overlap pairs:', len(overlap_stats), flush=True)

    # ---- archive ----
    blocks = [u'工作目录：%s\n模板：%s\n场景：%s\n缩放：%.1f，体素（缩放系）：%g\n'
              % (workdir, TEMPL, '; '.join(SCENES), SCALE, VOXEL_SCALED)]
    for title, fn in [(u'step1-2 预处理与GeoTransformer配准', 'step2_geotransformer.log'),
                      (u'step4 --fuse 统一融合（参考帧=中视角）', 'step4_fuse.log'),
                      (u'step5 --evaluate 融合云评估', 'step5_eval.log'),
                      (u'step6 --overlap 重叠区一致性', 'step6_overlap.log')]:
        blocks.append(u'----- %s -----\n%s' % (title, open(os.path.join(workdir, fn), encoding='utf-8').read()))
    driver.log_append(EXP_LABEL, blocks)
    driver.matrix_append(u'%s（模板 %s，scene→template，mm）' % (EXP_LABEL, os.path.basename(TEMPL)),
                         [(os.path.basename(m), open(m).read().strip()) for m in matrices])

    note_eval = u'C2P对模板点云（非C2M mesh），模板中位间距%smm构成误差下限' % tpl_spacing
    obj = u'融合点云(%d点)' % n_fused
    rows = []
    rows.append([u'对比', EXP_LABEL, date, obj, u'MAE', metrics['mae'], 'mm', NOTE_ZS + '；' + note_eval])
    rows.append([u'对比', EXP_LABEL, date, obj, u'RMSE', metrics['rmse'], 'mm', NOTE_DOMAIN])
    rows.append([u'对比', EXP_LABEL, date, obj, u'Std', metrics['std'], 'mm', ''])
    rows.append([u'对比', EXP_LABEL, date, obj, u'Coverage@%gmm' % TAU, metrics['cov'],
                 u'比例(=%.2f%%)' % (metrics['cov'] * 100), note_eval])
    for key, cname in [('p50', 'P50'), ('p90', 'P90'), ('p95', 'P95'), ('p99', 'P99')]:
        rows.append([u'对比', EXP_LABEL, date, obj, cname, metrics[key], 'mm', u'误差分位数'])

    for c, pr in zip(prep['clouds'][1:], timing['pairs']):
        tag = u'单视角%s' % SCENE_TAGS[int(pr['src'][3:])]
        rows.append([u'对比', EXP_LABEL, date, tag, u'配准总耗时', round(pr['collate_s'] + pr['inference_s'], 3), 's',
                     u'GT推理(collate%.3f+inference%.3f)，独立scan-to-CAD' % (pr['collate_s'], pr['inference_s'])])
        rows.append([u'对比', EXP_LABEL, date, tag, u'对应点数', pr['correspondences'], u'对',
                     u'细匹配输出对应（缩放系%d点）' % pr['src_points']])
    rows.append([u'对比', EXP_LABEL, date, u'预处理', u'耗时', round(sum(c['read_s'] + c['downsample_s'] for c in prep['clouds']), 2),
                 's', u'读取+缩放+体素下采样（CPU）'])
    rows.append([u'对比', EXP_LABEL, date, u'模型加载', u'耗时', round(timing['model_load_s'], 3), 's', u'权重载入+显存初始化'])
    rows.append([u'对比', EXP_LABEL, date, u'推理设备', u'名称', timing['device'], '', u'单卡'])
    rows.append([u'对比', EXP_LABEL, date, u'推理设备', u'峰值显存', round(timing['peak_vram_mb'], 1), 'MB',
                 u'torch.cuda.max_memory_allocated'])
    rows.append([u'对比', EXP_LABEL, date, u'训练设置', u'口径', u'公开预训练+零样本', '',
                 u'3DMatch/3DLoMatch官方权重；无需重训练；学习型方法'])
    rows.append([u'对比', EXP_LABEL, date, u'融合步骤', u'耗时', round(fuse_s, 3), 's', u'与本体方法共用同一融合框架'])
    rows.append([u'对比', EXP_LABEL, date, u'融合云评估步骤', u'耗时', round(eval_s, 3), 's', ''])
    idx_names = {str(i): SCENE_TAGS[i] for i in range(len(SCENES))}
    for (i, j, oi, ni, oj, nj, mae, rmse, std) in overlap_stats:
        tag = u'%s-%s视角对' % (idx_names[i], idx_names[j])
        if int(oi) == 0:
            rows.append([u'对比', EXP_LABEL, date, tag, u'重叠点数', 0, u'点',
                         u'两视角无物理重叠，仅独立scan-to-CAD配准，不计入scan-to-scan误差'])
            continue
        note = u'不依赖CAD，r=%gmm快速口径；重叠占比 %.1f%%/%.1f%%' % (
            OVERLAP_RADIUS, 100.0 * int(oi) / int(ni), 100.0 * int(oj) / int(nj))
        rows.append([u'对比', EXP_LABEL, date, tag, u'视角间一致性MAE', float(mae), 'mm', note])
        rows.append([u'对比', EXP_LABEL, date, tag, u'视角间一致性RMSE', float(rmse), 'mm', ''])
        rows.append([u'对比', EXP_LABEL, date, tag, u'视角间一致性Std', float(std), 'mm', ''])
    rows.append([u'对比', EXP_LABEL, date, u'重叠区一致性步骤', u'耗时', round(ov_s, 3), 's', u'快速口径'])
    driver.csv_append(rows)

    with open(os.path.join(workdir, u'运行说明.txt'), 'w', encoding='utf-8') as f:
        f.write(u'对比试验3：GeoTransformer（零样本迁移）\n缩放 %.1f，体素 %g（缩放系）\n'
                u'配准：gt_register.py（官方权重）\n融合/评估：cad_match.exe --fuse/--evaluate/--overlap\n' % (SCALE, VOXEL_SCALED))
    print('[Driver] archived: driver.log + matrices.txt + index.csv (%d rows)' % len(rows))
    print('[Driver] DONE. fused =', os.path.join(workdir, 'fused.pcd'))


if __name__ == '__main__':
    parse_args()
    main()
