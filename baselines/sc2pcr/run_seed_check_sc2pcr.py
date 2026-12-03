# -*- coding: utf-8 -*-
"""v3_sor 配置的种子鲁棒性检验：seed 52/53 重复三视角配准并逐视角评测。

目的：确认敏感性扫描的结论（left/right 成功、middle 失败）不是特定随机种子的产物。
结果归档到 seedcheck_sc2pcr_<ts>/，不写入全局 index.csv。
"""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from scripts import run_experiment as rx  # noqa: E402

DATA_ROOT = os.environ.get('CADBRIDGE3D_DATA_ROOT', os.path.join(ROOT, 'data'))
TPL = os.path.join(DATA_ROOT, 'vr_frame', 'cad', 'cad_template_poisson_r0.5mm.pcd')
SCN = ['left_cleaned', 'middle_cleaned', 'right_cleaned']
SCENE_DIR = os.path.join(DATA_ROOT, 'vr_frame', 'preprocessed')
EXE = rx.EXE_DEFAULT

ts = rx.datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
outdir = os.path.join(rx.RUN_ROOT, u'seedcheck_sc2pcr_%s' % ts)
os.makedirs(outdir)
print('[SeedCheck] outdir =', outdir)

summary = {}
for seed in (52, 53):
    sdir = os.path.join(outdir, 'seed%d_v3_sor' % seed)
    os.makedirs(sdir)
    for s in SCN:
        rc, out, _ = rx.run_step(sys.executable, ['-m', 'sc2pcr_runner', '--template', TPL,
                                            '--scene', os.path.join(SCENE_DIR, s + '.pcd'),
                                            '--out-dir', sdir, '--tag', s,
                                            '--voxel-mm', '3.0', '--scan-pp', 'sor',
                                            '--seed', str(seed)],
                                 os.path.join(sdir, 'run_%s.log' % s), HERE)
        if rc != 0:
            print('[SeedCheck] seed%d/%s runner FAILED' % (seed, s))
            summary.setdefault('seed%d' % seed, {})[s] = None
            continue
        T = os.path.join(sdir, 'T_%s_to_template.txt' % s)
        rc2, out2, _ = rx.run_step(EXE, ['--evaluate', os.path.join(SCENE_DIR, s + '.pcd'),
                                         TPL, os.path.join(sdir, 'eval_%s.csv' % s), '0.5', T],
                                   os.path.join(sdir, 'eval_%s.log' % s), sdir)
        cov = rx.g(r'Coverage@[\d.]+mm = ([\d.]+)', out2)
        mae = rx.g(r'MAE = ([\d.eE+-]+) mm', out2)
        summary.setdefault('seed%d' % seed, {})[s] = dict(mae=float(mae), cov=float(cov))
        print('[SeedCheck] seed%d/%s: MAE=%.3f Cov=%.3f' % (seed, s, mae, cov))

with io.open(os.path.join(outdir, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('[SeedCheck] 汇总（对照 seed51 扫描结果: left=0.846 middle=0.137 right=0.868）:')
for seed, views in summary.items():
    print(' ', seed, {k: (None if v is None else round(v['cov'], 3)) for k, v in views.items()})
print('[SeedCheck] DONE.')
