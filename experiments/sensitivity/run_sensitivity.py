# -*- coding: utf-8 -*-
r"""敏感性实验驱动（OAT 单因素 + RANSAC 种子 + voxel×IVD 交互 + 重叠率场景）。

对每个（配置 × 种子）调用现有 run_experiment.py 完成 配准→融合→评估→重叠区一致性，
其中 --exe 指向 sensitivity_main.cpp 编译出的 cad_match_sensitivity.exe，
--extra-args 携带敏感性参数开关。随后用该 exe 的 --evaluate 对每个单视角
矩阵做 C2P 评估（单视角 Coverage@0.5/MAE/RMSE），全部结果连同失败状态、
退出码、耗时写入 sensitivity/results/<tag>__s<seed>.json。

失败运行一律保留（JSON 中 status='failed' + stage + rc），绝不从统计中删除；
重跑时已存在的 JSON 默认跳过（--force 覆盖），因此脚本可断点续跑。

用法（在项目根目录下）：
  python experiments\sensitivity\run_sensitivity.py --list
  python experiments\sensitivity\run_sensitivity.py --block default
  python experiments\sensitivity\run_sensitivity.py
"""
import argparse
import datetime
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

DRIVER = os.path.join(ROOT, 'scripts', 'run_experiment.py')
EXE = os.path.join(HERE, 'build_sensitivity', 'Release', 'cad_match_sensitivity.exe')
RESULTS = os.path.join(HERE, 'results')
OVERLAP_SETS_MANIFEST = os.path.join(HERE, 'overlap_sets', 'overlap_sets_manifest.json')

DATA_ROOT = os.environ.get('CADBRIDGE3D_DATA_ROOT', os.path.join(ROOT, 'data'))
TEMPLATE = os.path.join(DATA_ROOT, 'vr_frame', 'cad', 'cad_template_poisson_r0.5mm.pcd')
VIEWS = [os.path.join(DATA_ROOT, 'vr_frame', 'preprocessed', n) for n in
         ('left_cleaned.pcd', 'middle_cleaned.pcd', 'right_cleaned.pcd')]
VIEW_NAMES = ['左', '中', '右']

SEEDS = [0, 1, 2]
OVERLAP_RADIUS = 1.0        # 与正式基线一致的重叠区一致性半径
EVAL_TAU_MM = 0.5           # 单视角/融合 Coverage@0.5mm（C2P 口径）

# ------------------------- 正式默认参数（与冻结版一致） -------------------------
DEFAULTS = {
    'coarse-voxel-mm': '1.0',
    'ivd-voxel-mm': '1.0',
    'ivd-radii': '2,4,8',
    'max-features': '3000',
    'knn-candidates': '1000',
    'distance-tolerance': '0.20',
    'normal-tolerance': '0.25',
    'curvature-threshold': '0.40',
    'curvature-high-ratio': '0.85',
    'curvature-low-ratio': '0.35',
    'score-radius-mm': '10.0',
    'score-thresholds': '0.1,0.25,0.5,0.75,1.0',
    'score-weights': '16,8,4,2,1',
    'icp-max-correspondence-mm': '3.0',
}


def _fmt(x):
    if isinstance(x, float):
        return ('%g' % x)
    return str(x)


def scaled_thresholds(scale):
    """默认内层阈值 × scale，最后一级固定 1.0。"""
    th = [0.10 * scale, 0.25 * scale, 0.50 * scale, 0.75 * scale, 1.00]
    return ','.join(_fmt(v) for v in th)


# ------------------------- OAT 单因素水平（每次只改一项） -------------------------
# (param, level_label, overrides)
def build_oat_levels():
    oat = []
    oat.append(('ivd_radii', '{1,2,4}', {'ivd-radii': '1,2,4'}))
    oat.append(('ivd_radii', '{1.5,3,6}', {'ivd-radii': '1.5,3,6'}))
    oat.append(('ivd_radii', '{2,4,8}*', {}))                       # 默认
    oat.append(('ivd_radii', '{2.5,5,10}', {'ivd-radii': '2.5,5,10'}))
    oat.append(('ivd_radii', '{3,6,12}', {'ivd-radii': '3,6,12'}))

    for v, label in [(0.5, '0.5'), (0.75, '0.75'), (1.0, '1.0*'), (1.25, '1.25'), (1.5, '1.5')]:
        ov = {} if v == 1.0 else {'coarse-voxel-mm': _fmt(v), 'ivd-voxel-mm': _fmt(v)}
        oat.append(('voxel', label, ov))                             # 同时改 coarse/IVD voxel

    for n in (50, 100, 150, 200, 3000):
        oat.append(('max_features', str(n) + ('*' if n == 3000 else ''), {} if n == 3000 else {'max-features': str(n)}))

    for n in (100, 250, 500, 1000, 2000):
        oat.append(('knn_candidates', str(n) + ('*' if n == 1000 else ''), {} if n == 1000 else {'knn-candidates': str(n)}))

    for v in (0.10, 0.15, 0.20, 0.25, 0.30):
        oat.append(('distance_tolerance', _fmt(v) + ('*' if v == 0.20 else ''), {} if v == 0.20 else {'distance-tolerance': _fmt(v)}))

    for v in (0.10, 0.20, 0.25, 0.30, 0.40):
        oat.append(('normal_tolerance', _fmt(v) + ('*' if v == 0.25 else ''), {} if v == 0.25 else {'normal-tolerance': _fmt(v)}))

    for v in (0.20, 0.30, 0.40, 0.50, 0.60):
        oat.append(('curvature_threshold', _fmt(v) + ('*' if v == 0.40 else ''), {} if v == 0.40 else {'curvature-threshold': _fmt(v)}))

    for v in (5.0, 7.5, 10.0, 12.5, 15.0):
        oat.append(('score_radius_mm', _fmt(v) + ('*' if v == 10.0 else ''), {} if v == 10.0 else {'score-radius-mm': _fmt(v)}))

    for v in (1.0, 2.0, 3.0, 4.0, 5.0):
        oat.append(('icp_max_corr_mm', _fmt(v) + ('*' if v == 3.0 else ''), {} if v == 3.0 else {'icp-max-correspondence-mm': _fmt(v)}))

    for s in (0.75, 0.9, 1.0, 1.1, 1.25):
        oat.append(('score_threshold_scale', _fmt(s) + ('*' if s == 1.0 else ''),
                    {} if s == 1.0 else {'score-thresholds': scaled_thresholds(s)}))

    oat.append(('score_weights', 'uniform', {'score-weights': '1,1,1,1,1'}))
    oat.append(('score_weights', 'linear', {'score-weights': '5,4,3,2,1'}))
    oat.append(('score_weights', 'default*', {}))
    oat.append(('score_weights', 'steep_a', {'score-weights': '32,8,4,2,1'}))
    oat.append(('score_weights', 'steep_b', {'score-weights': '64,16,4,2,1'}))
    return oat


# ------------------------- voxel × IVD 半径尺度 3×3 交互 -------------------------
def build_interaction_levels():
    inter = []
    for vx in (0.75, 1.0, 1.5):
        for rs in (0.5, 1.0, 1.5):
            radii = ','.join(_fmt(r * rs) for r in (2.0, 4.0, 8.0))
            ov = {}
            if vx != 1.0:
                ov['coarse-voxel-mm'] = _fmt(vx)
                ov['ivd-voxel-mm'] = _fmt(vx)
            if rs != 1.0:
                ov['ivd-radii'] = radii
            inter.append(('voxel_x_radii', 'v%s_r%s' % (_fmt(vx), _fmt(rs)), ov))
    return inter


def config_signature(overrides):
    merged = dict(DEFAULTS)
    merged.update({k: _fmt(v) for k, v in overrides.items()})
    return json.dumps(merged, sort_keys=True, ensure_ascii=True)


def build_catalog():
    """返回去重后的配置列表；默认点只保留一份，供所有 OAT 参数的默认水平复用。"""
    catalog, seen = [], {}
    entries = [('default', 'default', 'default', {})]
    entries += [('oat', p, l, o) for (p, l, o) in build_oat_levels()]
    entries += [('interaction', p, l, o) for (p, l, o) in build_interaction_levels()]
    for block, param, label, ov in entries:
        sig = config_signature(ov)
        if sig in seen:
            continue
        tag = 'default' if block == 'default' else '%s_%s' % (param, re.sub(r'[^0-9A-Za-z_.\-*]+', '_', label))
        cfg = {'block': block, 'param': param, 'level': label, 'tag': tag,
               'overrides': {k: _fmt(v) for k, v in ov.items()}}
        catalog.append(cfg)
        seen[sig] = tag
    return catalog


def extra_args_for(cfg, seed):
    args = ['--%s %s' % (k, v) for k, v in sorted(cfg['overrides'].items())]
    args.append('--ransac-seed-offset %d' % seed)
    return ' '.join(args)


def decode(b):
    for enc in ('utf-8', 'gbk'):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode('utf-8', errors='replace')


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def g(pattern, text, cast=float, required=True, group=1):
    m = re.search(pattern, text)
    if not m:
        if required:
            raise RuntimeError('parse failed: ' + pattern)
        return None
    return cast(m.group(group))


def parse_step_log(log_path):
    """从 step1_batch.log 提取每视角配准耗时、模板/场景实际 keypoint 数。"""
    txt = io.open(log_path, encoding='utf-8', errors='replace').read()
    reg_times = [float(x) for x in re.findall(r'Total Time: ([\d.]+) s', txt)]
    tpl_features = g(r'template_cache_build = [\d.]+ s .*features=(\d+)', txt, int, required=False)
    tpl_sel = g(r'Sensitivity-Run\] keypoint_cap=(\d+) template_selected=(\d+) scene_selected=(\d+)',
                txt, int, required=False, group=2)
    scene_sel = [int(x) for x in re.findall(
        r'Sensitivity-Run\] keypoint_cap=\d+ template_selected=\d+ scene_selected=(\d+)', txt)]
    return reg_times, tpl_features, tpl_sel, scene_sel


def evaluate_single_views(cfg, seed, workdir, scenes, exe):
    """对每个视角矩阵做单视角 C2P 评估（--evaluate），返回逐视角结果列表。"""
    results = []
    for scene in scenes:
        stem = os.path.splitext(os.path.basename(scene))[0]
        matrix = os.path.join(workdir, 'T_%s_to_template.txt' % stem)
        entry = {'view': stem, 'ok': False, 'mae': None, 'rmse': None, 'coverage': None, 'eval_s': None}
        if not os.path.exists(matrix):
            entry['error'] = 'matrix missing (registration failed for this view)'
            results.append(entry)
            continue
        csv_path = os.path.join(workdir, 'eval_single_%s.csv' % stem)
        cmd = [exe, '--evaluate', scene, TEMPLATE, csv_path, str(EVAL_TAU_MM), matrix]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=600,
                               env=make_driver_env(), cwd=workdir)
            txt = decode(p.stdout) + decode(p.stderr)
            entry['eval_s'] = round(time.time() - t0, 3)
            if p.returncode == 0:
                entry.update(ok=True,
                             mae=g(r'MAE = ([\d.eE+-]+) mm', txt),
                             rmse=g(r'RMSE = ([\d.eE+-]+) mm', txt),
                             coverage=g(r'Coverage@[\d.]+mm = ([\d.]+)', txt))
            else:
                entry['error'] = 'evaluate rc=%d: %s' % (p.returncode, txt[-300:])
        except Exception as e:  # noqa: BLE001 - keep failure evidence, keep going
            entry['error'] = 'evaluate exception: %r' % (e,)
        results.append(entry)
    return results


def make_driver_env():
    """与 run_experiment.py 相同的 PCL DLL PATH。"""
    env = dict(os.environ)
    dirs = [p for p in os.environ.get('CADBRIDGE3D_PCL_DLL_DIRS', '').split(os.pathsep) if p]
    env['PATH'] = os.pathsep.join(dirs + [env.get('PATH', '')])
    return env


def parse_overlap_pairs(log_path):
    txt = io.open(log_path, encoding='utf-8', errors='replace').read()
    rows = re.findall(
        r'pair (\d)-(\d): overlap (\d+)/(\d+) and (\d+)/(\d+) .*?MAE = ([\d.eE+-]+) mm, '
        r'RMSE = ([\d.eE+-]+) mm, Std = ([\d.eE+-]+) mm', txt)
    pairs = []
    for (i, j, _oi, _ni, _oj, _nj, mae, rmse, std) in rows:
        pairs.append({'pair': '%s-%s' % (VIEW_NAMES[int(i)], VIEW_NAMES[int(j)]),
                      'mae': float(mae), 'rmse': float(rmse), 'std': float(std)})
    return pairs


def run_one(cfg, seed, scenes, exe, timeout_s, force=False):
    tag = cfg['tag']
    run_id = '%s__s%d' % (tag, seed)
    out_json = os.path.join(RESULTS, run_id + '.json')
    if os.path.exists(out_json) and not force:
        print('[Skip] %s (result exists)' % run_id)
        return 'skip'

    extra = extra_args_for(cfg, seed)
    cmd = [sys.executable, DRIVER,
           '--category', '敏感性', '--name', run_id,
           '--template', TEMPLATE, '--scenes'] + scenes + [
           '--overlap-radius', str(OVERLAP_RADIUS), '--exe', exe, '--extra-args', extra]
    record = {
        'run_id': run_id, 'tag': tag, 'block': cfg['block'], 'param': cfg['param'],
        'level': cfg['level'], 'seed': seed,
        'config': dict(sorted({**DEFAULTS, **cfg['overrides']}.items())),
        'extra_args': extra, 'exe': exe, 'exe_sha256': sha256_of(exe),
        'template': TEMPLATE, 'scenes': scenes, 'overlap_radius': OVERLAP_RADIUS,
        'eval_tau_mm': EVAL_TAU_MM, 'status': 'failed', 'stage': None, 'rc': None,
        'workdir': None, 'wall_s': None,
        'fused': None, 'single_view': [], 'overlap_pairs': [],
        'reg_times_s': None, 'template_features': None, 'template_selected': None,
        'scene_selected': None, 'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    print('[Run ] %s  extra: %s' % (run_id, extra))
    t0 = time.time()
    driver_log = None
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout_s, cwd=ROOT)
        rc, stdout = p.returncode, decode(p.stdout)
        driver_log = decode(p.stderr) + stdout
        record['rc'] = rc
        m = re.search(r'workdir = (.+)', stdout)
        if m:
            record['workdir'] = m.group(1).strip()
    except subprocess.TimeoutExpired as e:
        rc = None
        record['stage'] = 'timeout'
        driver_log = decode(e.stdout or b'') + '\nTIMEOUT after %ds' % timeout_s
        m = re.search(r'workdir = (.+)', decode(e.stdout or b''))
        if m:
            record['workdir'] = m.group(1).strip()
    record['wall_s'] = round(time.time() - t0, 1)

    wd = record['workdir']
    if rc == 0 and wd and os.path.isdir(wd):
        try:
            step1 = os.path.join(wd, 'step1_batch.log')
            reg_times, tpl_features, tpl_sel, scene_sel = parse_step_log(step1)
            record['reg_times_s'] = reg_times
            record['template_features'] = tpl_features
            record['template_selected'] = tpl_sel
            record['scene_selected'] = scene_sel

            out3 = io.open(os.path.join(wd, 'step3_eval_fused.log'), encoding='utf-8', errors='replace').read()
            record['fused'] = {
                'n_pts': g(r'fused \(CAD frame[^\)]*\) = [^(]*\((\d+) pts\)',
                           io.open(os.path.join(wd, 'step2_fuse.log'), encoding='utf-8', errors='replace').read(),
                           int),
                'mae': g(r'MAE = ([\d.eE+-]+) mm', out3), 'rmse': g(r'RMSE = ([\d.eE+-]+) mm', out3),
                'std': g(r'Std = ([\d.eE+-]+) mm', out3),
                'coverage': g(r'Coverage@[\d.]+mm = ([\d.]+)', out3),
            }
            record['status'] = 'ok'
            record['stage'] = 'complete'
            if os.path.exists(os.path.join(wd, 'step4_overlap.log')):
                record['overlap_pairs'] = parse_overlap_pairs(os.path.join(wd, 'step4_overlap.log'))
            record['single_view'] = evaluate_single_views(cfg, seed, wd, scenes, exe)
        except Exception as e:  # noqa: BLE001
            record['status'] = 'failed'
            record['stage'] = 'parse:' + repr(e)
    elif rc == 0:
        record['stage'] = 'workdir-not-found'
    else:
        # registration rc=2 (no coarse alignment) / rc=3 (ICP no converge) /
        # rc=60 (parameter validation) ... failure runs are KEPT, never deleted.
        tail = driver_log or ''
        for key, stage_name in (('registration failed', 'registration'), ('fuse failed', 'fusion'),
                                ('evaluate failed', 'evaluate'), ('overlap failed', 'overlap')):
            if key in tail:
                record['stage'] = stage_name
                break
        else:
            record['stage'] = 'driver-failed(rc=%s)' % rc
        if wd and os.path.isdir(wd):
            for step in ('step1_batch.log', 'step2_fuse.log', 'step3_eval_fused.log', 'step4_overlap.log'):
                fp = os.path.join(wd, step)
                if os.path.exists(fp):
                    try:
                        record['reg_times_s'], record['template_features'], record['template_selected'], \
                            record['scene_selected'] = parse_step_log(fp)
                    except Exception:
                        pass
                    break

    record['driver_log_tail'] = (driver_log or '')[-1500:]
    os.makedirs(RESULTS, exist_ok=True)
    with io.open(out_json, 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    append_progress(record)
    print('[Done] %s status=%s stage=%s wall=%.1fs' % (run_id, record['status'], record['stage'], record['wall_s']))
    return record['status']


PROGRESS_CSV = os.path.join(RESULTS, '_progress.csv')


def append_progress(rec):
    new = not os.path.exists(PROGRESS_CSV)
    with io.open(PROGRESS_CSV, 'a', encoding='utf-8', newline='') as f:
        if new:
            f.write('run_id,block,param,level,seed,status,stage,rc,wall_s,'
                    'fused_coverage,fused_mae,fused_rmse,fused_overlap_mae,workdir\n')
        ov_mae = ''
        if rec.get('overlap_pairs'):
            vals = [p['mae'] for p in rec['overlap_pairs']]
            ov_mae = '%.6f' % (sum(vals) / len(vals))
        fus = rec.get('fused') or {}
        cell = lambda v: ('' if v is None else v)  # noqa: E731
        f.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' % (
            rec['run_id'], rec['block'], rec['param'], rec['level'], rec['seed'],
            rec['status'], rec['stage'], rec['rc'], rec['wall_s'],
            cell(fus.get('coverage')), cell(fus.get('mae')), cell(fus.get('rmse')), ov_mae,
            rec.get('workdir') or ''))


def load_overlap_scenarios():
    """重叠率裁剪场景：返回 [(label, [scene paths], measured info)]。"""
    if not os.path.exists(OVERLAP_SETS_MANIFEST):
        sys.exit('overlap sets not found; run make_overlap_sets.py first:\n  python sensitivity\\make_overlap_sets.py')
    man = json.load(io.open(OVERLAP_SETS_MANIFEST, encoding='utf-8'))
    out = []
    for label in man['sets'].keys():
        s = man['sets'][label]
        paths = [os.path.join(s['dir'], fn) for fn in s['files']]
        for pth in paths:
            if not os.path.exists(pth):
                sys.exit('missing scenario file: ' + pth)
        out.append((label, paths, {k: s[k] for k in ('mean_pairwise_overlap', 'per_pair_overlap', 'crop_fraction', 'kept_fraction_per_view')}))
    # 按 crop_fraction 降序（重叠率从高到低）
    out.sort(key=lambda t: -t[2]['mean_pairwise_overlap'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--block', default='all', choices=['all', 'default', 'oat', 'interaction', 'overlap'])
    ap.add_argument('--seeds', default=','.join(str(s) for s in SEEDS))
    ap.add_argument('--only', default='', help='正则过滤 tag（default 块永远保留）')
    ap.add_argument('--force', action='store_true', help='重跑并覆盖已有结果 JSON')
    ap.add_argument('--timeout', type=int, default=3600, help='单个 run_experiment 的超时秒数')
    ap.add_argument('--list', action='store_true', help='只打印实验计划')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',') if s != '']

    if not os.path.exists(EXE):
        sys.exit('sensitivity exe not found: %s\nbuild first:\n  cmake -S experiments/sensitivity -B experiments/sensitivity/build_sensitivity -A x64\n  cmake --build experiments/sensitivity/build_sensitivity --config Release' % EXE)

    catalog = build_catalog()
    plan = [c for c in catalog if c['block'] == 'default' or not args.only
            or re.search(args.only, c['tag'])]
    if args.block in ('default', 'oat', 'interaction'):
        plan = [c for c in plan if c['block'] == args.block]
    if args.block == 'overlap':
        plan = []

    total = len(plan) * len(seeds)
    print('[Plan] configs=%d seeds=%s -> %d run_experiment invocations (exe=%s)'
          % (len(plan), seeds, total, os.path.basename(EXE)))
    for c in plan:
        print('   [%-11s] %-34s overrides: %s' % (c['block'], c['tag'], c['overrides'] or '(all defaults)'))
    if args.list:
        if args.block in ('all', 'overlap'):
            scen = []
            if os.path.exists(OVERLAP_SETS_MANIFEST):
                scen = load_overlap_scenarios()
                print('[Plan] overlap scenarios: %d' % len(scen))
                for label, paths, info in scen:
                    print('   [overlap    ] %-34s mean_overlap=%.3f crop=%.2f  files=%d'
                          % (label, info['mean_pairwise_overlap'], info['crop_fraction'], len(paths)))
            else:
                print('[Plan] overlap scenarios: NOT GENERATED (make_overlap_sets.py)')
        return

    os.makedirs(RESULTS, exist_ok=True)
    n_done = n_fail = 0
    for c in plan:
        for seed in seeds:
            st = run_one(c, seed, VIEWS, EXE, args.timeout, force=args.force)
            n_done += 1
            if st == 'failed':
                n_fail += 1
    if args.block in ('all', 'overlap') and (not args.only or args.only == 'overlap'):
        for label, paths, info in load_overlap_scenarios():
            cfg = {'block': 'overlap', 'param': 'overlap_scenario', 'level': label,
                   'tag': 'overlap_%s' % label, 'overrides': {}}
            for seed in seeds:
                st = run_one(cfg, seed, paths, EXE, args.timeout, force=args.force)
                n_done += 1
                if st == 'failed':
                    n_fail += 1
    print('[Finished] %d runs executed, %d failed (failures are KEPT in results/).' % (n_done, n_fail))


if __name__ == '__main__':
    main()
