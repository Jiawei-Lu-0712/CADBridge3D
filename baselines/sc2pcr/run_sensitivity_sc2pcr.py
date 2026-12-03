# -*- coding: utf-8 -*-
"""SC²-PCR++(FPFH) 配置敏感性扫描：voxel × scan_pp 全部三视角，逐视角用 exe 评测。

公平性原则：配置按数据集整体选择（不按视角挑选）。本扫描产出"配置 × 视角 → 成功/失败"
表格，用于（a）确认先验配置 (2.0, sor) 的代表性；（b）说明 FPFH 特征在本数据上的
成败模式。全部结果归档到工作目录 sensitivity_sc2pcr_<ts>/，不写入全局 index.csv。
"""
import io
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from scripts import run_experiment as rx  # noqa: E402

DATA_ROOT = os.environ.get('CADBRIDGE3D_DATA_ROOT', os.path.join(ROOT, 'data'))
TPL = os.path.join(DATA_ROOT, 'vr_frame', 'cad', 'cad_template_poisson_r0.5mm.pcd')
SCN = ['left_cleaned', 'middle_cleaned', 'right_cleaned']
SCENE_DIR = os.path.join(DATA_ROOT, 'vr_frame', 'preprocessed')
EXE = rx.EXE_DEFAULT
CONFIGS = [(1.0, 'none'), (1.0, 'sor'), (2.0, 'none'), (2.0, 'sor'), (3.0, 'none'), (3.0, 'sor')]

ts = rx.datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
outdir = os.path.join(rx.RUN_ROOT, u'sensitivity_sc2pcr_%s' % ts)
os.makedirs(outdir)
print('[Sweep] outdir =', outdir)

table = []
for voxel, pp in CONFIGS:
    tag_cfg = 'v%g_%s' % (voxel, pp)
    cdir = os.path.join(outdir, tag_cfg)
    os.makedirs(cdir)
    for s in SCN:
        rc, out, _ = rx.run_step(sys.executable, ['-m', 'sc2pcr_runner', '--template', TPL,
                                            '--scene', os.path.join(SCENE_DIR, s + '.pcd'),
                                            '--out-dir', cdir, '--tag', s,
                                            '--voxel-mm', str(voxel), '--scan-pp', pp],
                                 os.path.join(cdir, 'run_%s.log' % s), HERE)
        # rx.run_step 用 exe 的 PATH env 也无妨；直接 subprocess：
        if rc != 0:
            # run_step 以 exe 环境跑 python；失败信息排查
            print('[Sweep] %s/%s FAILED rc=%d' % (tag_cfg, s, rc))
            table.append((tag_cfg, s, None, None, None))
            continue
        st = json.load(io.open(os.path.join(cdir, 'stats_%s.json' % s), encoding='utf-8'))
        T = os.path.join(cdir, 'T_%s_to_template.txt' % s)
        csv_path = os.path.join(cdir, 'eval_%s.csv' % s)
        rc2, out2, _ = rx.run_step(EXE, ['--evaluate', os.path.join(SCENE_DIR, s + '.pcd'),
                                         TPL, csv_path, '0.5', T],
                                   os.path.join(cdir, 'eval_%s.log' % s), cdir)
        if rc2 != 0:
            print('[Sweep] %s/%s eval failed' % (tag_cfg, s))
            table.append((tag_cfg, s, None, None, None))
            continue
        mae = rx.g(r'MAE = ([\d.eE+-]+) mm', out2)
        cov = rx.g(r'Coverage@[\d.]+mm = ([\d.]+)', out2)
        table.append((tag_cfg, s, float(mae), float(cov), st['correspondence_inlier_ratio']))
        print('[Sweep] %s/%s: MAE=%.3f Cov=%.3f inlier=%.3f' % (tag_cfg, s, mae, cov, st['correspondence_inlier_ratio']))

print('\n==== 汇总（refined 矩阵，逐视角 Coverage@0.5mm） ====')
print('config      left    middle  right   成功视角数(Cov>0.5)')
summary = {}
for (voxel, pp) in CONFIGS:
    tag_cfg = 'v%g_%s' % (voxel, pp)
    row = [t for t in table if t[0] == tag_cfg]
    covs = {t[1]: t[3] for t in row}
    ok = sum(1 for t in row if t[3] is not None and t[3] > 0.5)
    summary[tag_cfg] = dict(covs=covs, ok=ok)
    print('%-10s  %s  %s  %s   %d/3' % (
        tag_cfg,
        ('%.3f' % covs['left_cleaned']) if covs['left_cleaned'] is not None else 'fail',
        ('%.3f' % covs['middle_cleaned']) if covs['middle_cleaned'] is not None else 'fail',
        ('%.3f' % covs['right_cleaned']) if covs['right_cleaned'] is not None else 'fail',
        ok))
with io.open(os.path.join(outdir, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('[Sweep] DONE.')
