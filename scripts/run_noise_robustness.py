# -*- coding: utf-8 -*-
"""抗噪性验证编排：多 sigma × 多种子 × 两配置，配准→融合→评估→单视角评估→汇总。

用法（在项目根目录下）：
  python scripts\\run_noise_robustness.py

流程：
  1. 每个 (sigma, seed) 只生成一次加噪场景（exe 内 std::mt19937，与既有噪声实验同源），
     存 noise_robustness_gen/s<sigma>_seed<seed>/noisy_{left,middle,right}_cleaned.pcd；
  2. 两种配置复用同一加噪场景分别调用 run_experiment.py：
       window = 正式默认（persistence 开 + min_spacing 开 + hyp_select=window）
       alloff = --persistence 0 --min-spacing 0（与既有"全关"口径一致）
  3. 每个视角用 --evaluate <场景> <模板> <csv> 3.0 <矩阵> 做全分辨率单视角评估，
     判定该视角是否坍塌（exe rc=0 不代表没坍塌）；失败运行也记录，不丢弃；
  4. 汇总 noise_robustness_runs.csv / noise_robustness_summary.csv / noise_robustness_manifest.md。
     中断后重跑会跳过已完成组合（以 runs.csv 为准）。
"""
import argparse
import csv
import datetime
import hashlib
import io
import os
import re
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
DATA_ROOT = os.environ.get('CADBRIDGE3D_DATA_ROOT', os.path.join(ROOT, 'data'))
EXE_DEFAULT = os.path.join(ROOT, 'build', 'Release', 'cadbridge3d.exe')
TEMPLATE = os.path.join(DATA_ROOT, 'vr_frame', 'cad', 'cad_template_poisson_r0.5mm.pcd')
SCENES = [os.path.join(DATA_ROOT, 'vr_frame', 'preprocessed', s) for s in
          ('left_cleaned.pcd', 'middle_cleaned.pcd', 'right_cleaned.pcd')]
GEN_ROOT = os.path.join(ROOT, 'results', 'runs', 'noise_robustness_gen')
RUNS_CSV = os.path.join(GEN_ROOT, 'noise_robustness_runs.csv')
SUMMARY_CSV = os.path.join(GEN_ROOT, 'noise_robustness_summary.csv')
MANIFEST_MD = os.path.join(GEN_ROOT, 'noise_robustness_manifest.md')
DRIVER_LOG = os.path.join(GEN_ROOT, 'noise_robustness_driver.log')

# 与既有正式口径一致：window 开 = 无附加参数（默认），全关 = persistence+min_spacing 关
CONFIGS = {
    'window': '',
    'alloff': '--persistence 0 --min-spacing 0',
}
VIEWS = ('left', 'middle', 'right')
FUSED_TAU = 0.5
VIEW_TAU = 3.0


def log(msg):
    os.makedirs(GEN_ROOT, exist_ok=True)
    line = '[%s] %s' % (datetime.datetime.now().strftime('%H:%M:%S'), msg)
    print(line)
    with io.open(DRIVER_LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def decode(b):
    for enc in ('utf-8', 'gbk'):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode('utf-8', errors='replace')


def fmt_sigma(sigma):
    return ('%g' % sigma)


def gen_dir_for(sigma, seed):
    return os.path.join(GEN_ROOT, 's%s_seed%d' % (fmt_sigma(sigma), seed))


def generate_noisy(exe, sigma, seed):
    """生成一次加噪场景；已存在则跳过（生成是确定性的，可安全复用）。"""
    gdir = gen_dir_for(sigma, seed)
    noisy = [os.path.join(gdir, 'noisy_%s_cleaned.pcd' % v) for v in VIEWS]
    if all(os.path.exists(p) for p in noisy):
        log('gen skip (exists): %s' % gdir)
        return noisy
    os.makedirs(gdir, exist_ok=True)
    cmd = [exe, '--noise-batch', TEMPLATE, gdir, '0',
           '--noise-sigma-mm', str(sigma), '--noise-seed-offset', str(seed),
           '--noise-generate-only'] + SCENES
    p = subprocess.run(cmd, capture_output=True)
    text = decode(p.stdout) + decode(p.stderr)
    with io.open(os.path.join(gdir, 'gen.log'), 'w', encoding='utf-8') as f:
        f.write('$ %s\n\n%s\n[exit=%d]\n' % (' '.join(cmd), text, p.returncode))
    if p.returncode != 0 or not all(os.path.exists(x) for x in noisy):
        raise RuntimeError('noise generation failed for sigma=%s seed=%d:\n%s'
                           % (sigma, seed, text[-2000:]))
    sigmas = re.findall(r'\[Noise\] source=(\S+) sigma=([\d.eE+-]+)', text)
    log('gen ok: %s -> %s' % (gdir, sigmas))
    return noisy


def parse_step3(step3_path):
    """从 step3_eval_fused.log 提取融合云 C2P 指标。"""
    if not os.path.exists(step3_path):
        return {}
    text = io.open(step3_path, encoding='utf-8', errors='replace').read()
    out = {}
    m = re.search(r'Coverage@([\d.]+)mm = ([\d.]+)', text)
    if m:
        out['fused_cov'] = float(m.group(2))
    for key, pat in (('fused_mae', r'MAE = ([\d.eE+-]+) mm'),
                     ('fused_rmse', r'RMSE = ([\d.eE+-]+) mm')):
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    return out


def parse_step1_views(step1_path, n_views=3):
    """从 step1_batch.log 每个场景块取最终 [Metrics] Coverage@3mm / RMSE。"""
    res = []
    if not os.path.exists(step1_path):
        return res
    text = io.open(step1_path, encoding='utf-8', errors='replace').read()
    blocks = re.split(r'========== Scene \d+', text)[1:]
    for b in blocks[:n_views]:
        m = re.search(r'\[Metrics\] Best ICP Coverage@3mm = ([\d.]+) RMSE=([\d.eE+-]+)', b)
        res.append((float(m.group(1)), float(m.group(2))) if m else (None, None))
    return res


def view_eval(exe, noisy_scene, matrix, workdir, view):
    """单视角全分辨率 C2P 评估（tau=3mm）：坍塌的视角 rc=0 也会在这里现形。"""
    if not os.path.exists(matrix):
        return None
    out_csv = os.path.join(workdir, 'view_eval_%s.csv' % view)
    cmd = [exe, '--evaluate', noisy_scene, TEMPLATE, out_csv, str(VIEW_TAU), matrix]
    p = subprocess.run(cmd, capture_output=True)
    text = decode(p.stdout) + decode(p.stderr)
    if p.returncode != 0:
        log('view eval failed: %s rc=%d' % (view, p.returncode))
        return None
    m = re.search(r'Coverage@([\d.]+)mm = ([\d.]+)', text)
    r = re.search(r'RMSE = ([\d.eE+-]+) mm', text)
    return (float(m.group(2)) if m else None, float(r.group(1)) if r else None)


def load_done():
    done = set()
    if os.path.exists(RUNS_CSV):
        with io.open(RUNS_CSV, 'r', encoding='utf-8-sig', errors='replace') as f:
            for row in csv.DictReader(f):
                try:
                    done.add((float(row['sigma_mm']), int(row['seed_offset']), row['config']))
                except (KeyError, ValueError):
                    continue
    return done


def append_runs_csv(fieldnames, row):
    new = not os.path.exists(RUNS_CSV)
    with io.open(RUNS_CSV, 'a', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(exe, sigma, seed, config):
    cfg_args = CONFIGS[config]
    noisy = generate_noisy(exe, sigma, seed)
    name = 'a%smm_seed%d_%s' % (fmt_sigma(sigma), seed, config)
    cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'run_experiment.py'),
           '--category', u'噪声鲁棒性', '--name', name,
           '--template', TEMPLATE, '--scenes'] + noisy + [
          '--sigma-mm', str(sigma), '--seed-offset', str(seed), '--exe', exe]
    if cfg_args:
        cmd += ['--extra-args', cfg_args]
    log('run: %s' % ' '.join(cmd))
    rc, stdout, workdir = -1, '', ''
    try:
        p = subprocess.run(cmd, capture_output=True, cwd=ROOT, timeout=7200)
        rc, stdout = p.returncode, decode(p.stdout) + decode(p.stderr)
    except subprocess.TimeoutExpired as e:
        stdout = 'TIMEOUT after 7200s\n' + decode(e.stdout or b'') + decode(e.stderr or b'')
        rc = -9
    m = re.search(r'\[Driver\] workdir = (\S+)', stdout)
    if m:
        workdir = m.group(1)

    row = {
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'sigma_mm': sigma, 'seed_offset': seed, 'config': config,
        'return_code': rc, 'workdir': os.path.basename(workdir) if workdir else '',
        'failure_mode': '' if rc == 0 else ('timeout' if rc == -9 else 'run_failed_rc%d' % rc),
    }
    if workdir and os.path.isdir(workdir):
        # 单视角：矩阵存在 + step1 最终指标 + 全分辨率 3mm 评估
        view_cov, view_rmse = {}, {}
        for i, v in enumerate(VIEWS):
            matrix = os.path.join(workdir, 'T_noisy_%s_cleaned_to_template.txt' % v)
            row['reg_ok_%s' % v] = 1 if os.path.exists(matrix) else 0
            ev = view_eval(exe, noisy[i], matrix, workdir, v)
            if ev:
                view_cov[v], view_rmse[v] = ev
            else:
                view_cov[v], view_rmse[v] = None, None
            row['cov3_%s' % v] = view_cov[v] if view_cov[v] is not None else ''
            row['rmse3_%s' % v] = view_rmse[v] if view_rmse[v] is not None else ''
        # step1 日志口径（与既有基线可比）+ 融合云指标
        s1 = parse_step1_views(os.path.join(workdir, 'step1_batch.log'))
        for i, v in enumerate(VIEWS):
            if i < len(s1) and s1[i][0] is not None:
                row['icp_cov3_%s' % v] = s1[i][0]
            else:
                row['icp_cov3_%s' % v] = ''
        s3 = parse_step3(os.path.join(workdir, 'step3_eval_fused.log'))
        row['fused_cov05'] = s3.get('fused_cov', '')
        row['fused_rmse'] = s3.get('fused_rmse', '')
        row['fused_mae'] = s3.get('fused_mae', '')
        # 融合缺失但配准失败等：补充失败模式细节
        if rc == 0 and row.get('fused_cov05') in (None, ''):
            row['failure_mode'] = 'rc0_but_missing_fused_metrics'
    else:
        for v in VIEWS:
            row['reg_ok_%s' % v] = ''
            row['cov3_%s' % v] = ''
            row['rmse3_%s' % v] = ''
            row['icp_cov3_%s' % v] = ''
        row['fused_cov05'] = row['fused_rmse'] = row['fused_mae'] = ''
    append_runs_csv(FIELDS, row)
    log('done: sigma=%s seed=%d config=%s rc=%s fused_cov05=%s cov3=%s'
        % (sigma, seed, config, rc, row.get('fused_cov05'),
           {v: row.get('cov3_%s' % v) for v in VIEWS}))
    return row


FIELDS = ['timestamp', 'sigma_mm', 'seed_offset', 'config', 'return_code', 'workdir',
          'failure_mode',
          'reg_ok_left', 'reg_ok_middle', 'reg_ok_right',
          'cov3_left', 'rmse3_left', 'cov3_middle', 'rmse3_middle', 'cov3_right', 'rmse3_right',
          'icp_cov3_left', 'icp_cov3_middle', 'icp_cov3_right',
          'fused_cov05', 'fused_rmse', 'fused_mae']


def aggregate(done_sigmas, done_seeds):
    """汇总每个 (sigma, config)：均值±标准差、单视角成功率、最差视角、失败计数。"""
    if not os.path.exists(RUNS_CSV):
        return
    rows = []
    with io.open(RUNS_CSV, 'r', encoding='utf-8-sig', errors='replace') as f:
        for r in csv.DictReader(f):
            rows.append(r)

    def fl(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    def mean_std(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return '', '', 0
        n = len(vals)
        mu = sum(vals) / n
        var = sum((v - mu) ** 2 for v in vals) / n if n > 1 else 0.0
        return round(mu, 6), round(var ** 0.5, 6), n

    out = []
    sigmas = sorted({fl(r['sigma_mm']) for r in rows if fl(r['sigma_mm']) is not None})
    for sigma in sigmas:
        for config in CONFIGS:
            sel = [r for r in rows
                   if fl(r['sigma_mm']) == sigma and r.get('config') == config]
            if not sel:
                continue
            rec = {'sigma_mm': sigma, 'config': config, 'n_runs': len(sel)}
            ok = [r for r in sel if str(r.get('return_code')) == '0']
            rec['n_ok'] = len(ok)
            rec['n_failed'] = len(sel) - len(ok)
            rec['failure_modes'] = ';'.join(sorted({r.get('failure_mode', '') for r in sel
                                                    if r.get('failure_mode')})) or ''
            for key in ('fused_cov05', 'fused_rmse'):
                mu, sd, n = mean_std([fl(r.get(key)) for r in ok])
                rec[key + '_mean'], rec[key + '_std'], rec[key + '_n'] = mu, sd, n
            all3 = 0
            for v in VIEWS:
                rates = [int(r['reg_ok_%s' % v]) for r in sel if str(r.get('reg_ok_%s' % v)) in ('0', '1')]
                rec['reg_ok_rate_%s' % v] = round(sum(rates) / len(rates), 4) if rates else ''
                mu, sd, n = mean_std([fl(r.get('cov3_%s' % v)) for r in sel])
                rec['cov3_%s_mean' % v], rec['cov3_%s_std' % v], rec['cov3_%s_n' % v] = mu, sd, n
            withall = [r for r in sel if all(str(r.get('reg_ok_%s' % v)) == '1' for v in VIEWS)]
            all3 = len(withall)
            rec['all3_rate'] = round(all3 / len(sel), 4) if sel else ''
            covs = [fl(r.get('cov3_%s' % v)) for r in sel for v in VIEWS]
            covs = [c for c in covs if c is not None]
            rec['min_cov3_observed'] = min(covs) if covs else ''
            out.append(rec)

    with io.open(SUMMARY_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()) if out else
                           ['sigma_mm', 'config', 'n_runs'])
        w.writeheader()
        for rec in out:
            w.writerow(rec)
    log('summary written: %s (%d rows)' % (SUMMARY_CSV, len(out)))


def write_manifest(exe, sigmas, seeds):
    def entry(path):
        try:
            return '%s (md5=%s)' % (path, md5(path))
        except IOError:
            return '%s (missing!)' % path
    lines = [
        '# 噪声鲁棒性实验 manifest',
        '',
        '- 生成时间: %s' % datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        '- exe: %s' % entry(exe),
        '- 模板(C2P 参考): %s' % entry(TEMPLATE),
        '- 干净场景源: %s' % ' | '.join(entry(s) for s in SCENES),
        '- sigma(mm): %s' % ', '.join(fmt_sigma(s) for s in sigmas),
        '- seed_offset: %s (噪声种子 = 4200 + offset*1000 + 视角序号)' % ', '.join(map(str, seeds)),
        '- 配置: %s' % '; '.join('%s: "%s"' % (k, v or '(默认)') for k, v in CONFIGS.items()),
        '- 加噪场景目录: noise_robustness_gen/s<sigma>_seed<seed>/ (每种 sigma×seed 只生成一次, 两配置复用)',
        '- 指标口径: 融合云 C2P 对模板点云 tau=%.1fmm; 单视角 C2P tau=%.1fmm (全分辨率); '
        'icp_cov3_* 为 step1 日志 [Metrics] 口径(与既有基线可比)' % (FUSED_TAU, VIEW_TAU),
        '- 注意: 全部为 C2P(模板点云)口径, 不能替代最终论文的 C2M(mesh)主指标',
        '- 运行明细: noise_robustness_runs.csv; 汇总: noise_robustness_summary.csv',
    ]
    with io.open(MANIFEST_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    log('manifest written: %s' % MANIFEST_MD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sigmas', type=float, nargs='+', default=[0.1, 0.5, 1.0])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--configs', nargs='+', default=['window', 'alloff'], choices=list(CONFIGS))
    ap.add_argument('--exe', default=EXE_DEFAULT)
    ap.add_argument('--no-skip-done', action='store_true', help='忽略 runs.csv 已有记录，全部重跑')
    args = ap.parse_args()
    exe = os.path.abspath(args.exe)

    done = set() if args.no_skip_done else load_done()
    jobs = [(s, d, c) for s in args.sigmas for d in args.seeds for c in args.configs]
    todo = [j for j in jobs if (float(j[0]), int(j[1]), j[2]) not in done]
    log('campaign: %d jobs, %d done, %d to run' % (len(jobs), len(jobs) - len(todo), len(todo)))
    if not os.path.exists(TEMPLATE):
        sys.exit('template missing: %s' % TEMPLATE)

    for i, (sigma, seed, config) in enumerate(todo, 1):
        log('=== job %d/%d: sigma=%s seed=%d config=%s ===' % (i, len(todo), sigma, seed, config))
        try:
            run_one(exe, sigma, seed, config)
        except Exception as e:
            log('JOB ERROR sigma=%s seed=%d config=%s: %s' % (sigma, seed, config, e))
            row = {'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                   'sigma_mm': sigma, 'seed_offset': seed, 'config': config,
                   'return_code': -8, 'workdir': '', 'failure_mode': 'orchestrator_error: %s' % e[:120]}
            for k in FIELDS[6:]:
                row.setdefault(k, '')
            append_runs_csv(FIELDS, row)

    aggregate(args.sigmas, args.seeds)
    write_manifest(exe, args.sigmas, args.seeds)
    log('campaign finished. runs=%s summary=%s' % (RUNS_CSV, SUMMARY_CSV))


if __name__ == '__main__':
    main()
