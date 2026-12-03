# -*- coding: utf-8 -*-
"""Experiment driver: registration -> fusion -> C2P evaluation -> archive.

用法示例（在项目根目录下）：
  python scripts\\run_experiment.py --category main --name vr-frame ^
      --template "data\\vr_frame\\cad\\cad_template_poisson_r0.5mm.pcd" ^
      --scenes "data\\vr_frame\\preprocessed\\left_cleaned.pcd" "data\\vr_frame\\preprocessed\\middle_cleaned.pcd" "data\\vr_frame\\preprocessed\\right_cleaned.pcd" ^
      --overlap-radius 1.0

产出：
  1. results/runs/{类别}_{名称}_{时间戳}/：各步骤日志、变换矩阵、融合点云 fused.pcd、评估 CSV
  2. 追加 results/runs/index.csv：本实验的指标行（类别/实验/日期/对象/指标/数值/单位/备注）
  3. 追加 results/runs/driver.log：本次各步骤完整输出
  4. 追加 results/runs/matrices.txt：本实验的变换矩阵
"""
import argparse
import datetime
import io
import os
import re
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
RUN_ROOT = os.path.join(ROOT, 'results', 'runs')
EXE_DEFAULT = os.path.join(ROOT, 'build', 'Release', 'cadbridge3d.exe')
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


def run_step(exe, args, log_path, workdir, timeout=1800):
    t0 = time.time()
    p = subprocess.run([exe] + args, capture_output=True, timeout=timeout, env=make_env(), cwd=workdir)
    dt = time.time() - t0
    text = decode(p.stdout) + decode(p.stderr)
    with io.open(log_path, 'w', encoding='utf-8') as f:
        f.write('$ (cwd=%s) %s\n\n%s\n[exit=%d, wall=%.3f s]\n' % (workdir, ' '.join(args), text, p.returncode, dt))
    return p.returncode, text, dt


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def g(pattern, text, cast=float, required=True):
    m = re.search(pattern, text)
    if not m:
        if required:
            raise RuntimeError('parse failed: ' + pattern)
        return None
    return cast(m.group(1))


def append_locked(path, writer, attempts=8, wait=3):
    """Append to a file, retrying while it is locked (e.g. open in Excel)."""
    last_err = None
    for _ in range(attempts):
        try:
            with io.open(path, 'a', encoding='utf-8', newline='') as f:
                writer(f)
            return
        except PermissionError as e:
            last_err = e
            time.sleep(wait)
    pending = path + u'.待写入.txt'
    with io.open(pending, 'a', encoding='utf-8', newline='') as f:
        writer(f)
    print('[Driver] WARNING: %s is locked (%s); content parked in %s' % (path, last_err, pending))


def csv_append(rows):
    path = os.path.join(RUN_ROOT, 'index.csv')
    new = not os.path.exists(path)

    def writer(f):
        if new:
            f.write(u'\ufeff类别,实验,日期,对象,指标,数值,单位,备注\n')
        for r in rows:
            f.write(u','.join([str(x) for x in r]) + u'\n')
    append_locked(path, writer)


def log_append(title, blocks):
    path = os.path.join(RUN_ROOT, 'driver.log')

    def writer(f):
        f.write(u'\n' + u'=' * 70 + u'\n')
        f.write(u'>>>>> %s（%s）\n' % (title, datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
        f.write(u'=' * 70 + u'\n')
        for b in blocks:
            f.write(b if b.endswith('\n') else b + '\n')
    append_locked(path, writer)


def matrix_append(exp_label, matrix_texts):
    path = os.path.join(RUN_ROOT, 'matrices.txt')

    def writer(f):
        f.write(u'\n===== %s（%s） =====\n' % (exp_label, datetime.datetime.now().strftime('%Y-%m-%d %H:%M')))
        for name, txt in matrix_texts:
            f.write(u'--- %s ---\n%s\n' % (name, txt))
    append_locked(path, writer)


def main():
    os.makedirs(RUN_ROOT, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--category', required=True, help='本体/对比/消融/噪声鲁棒性/其他')
    ap.add_argument('--name', required=True)
    ap.add_argument('--template', required=True)
    ap.add_argument('--scenes', required=True, nargs='+')
    ap.add_argument('--ref-index', type=int, default=1)
    ap.add_argument('--tau', type=float, default=0.5)
    ap.add_argument('--overlap-radius', type=float, default=None,
                    help='设置后追加重叠区一致性步骤（不设则跳过，节省时间）')
    ap.add_argument('--extra-args', default='',
                    help='附加给 exe 配准步骤的参数（如 "--persistence 0 --min-spacing 0"，空格分隔）')
    ap.add_argument('--exe', default=EXE_DEFAULT)
    ap.add_argument('--sigma-mm', type=float, default=None,
                    help='噪声实验用：仅记录到备注列（不参与计算）')
    ap.add_argument('--seed-offset', type=int, default=None,
                    help='噪声实验用：仅记录到备注列（不参与计算）')
    args = ap.parse_args()

    if len(args.scenes) < 2:
        sys.exit('fusion needs >= 2 scenes')
    template = os.path.abspath(args.template)
    scenes = [os.path.abspath(s) for s in args.scenes]
    exe = os.path.abspath(args.exe)

    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    workdir = os.path.join(RUN_ROOT, u'%s_%s_%s' % (args.category, args.name, ts))
    os.makedirs(workdir)
    date = datetime.date.today().isoformat()
    exp_label = u'%s实验：%s' % (args.category, args.name)
    print('[Driver] workdir =', workdir)

    matrices = [os.path.join(workdir, 'T_%s_to_template.txt' % stem(s)) for s in scenes]

    # 噪声实验元信息：追加到 index.csv 备注列，保证每组结果自描述
    noise_note = ''
    if args.sigma_mm is not None:
        noise_note = u'sigma=%gmm' % args.sigma_mm
    if args.seed_offset is not None:
        noise_note = (noise_note + u';' if noise_note else u'') + u'seed_offset=%d' % args.seed_offset

    # 逐视角成功判定：--batch 模式下 exe 把 4x4 矩阵写到 cwd（=workdir），
    # 单视角配准完成才会写出矩阵文件；据此识别"个别视角失败但 exe 继续跑"的情况。
    def matrix_ok(path):
        if not os.path.exists(path):
            return False
        try:
            vals = [float(x) for x in io.open(path, encoding='utf-8', errors='replace').read().split()]
        except ValueError:
            return False
        return len(vals) == 16 and all(v == v for v in vals)

    # 失败运行也归档：失败行写入 index.csv + 已产出矩阵照常入档，再以非零码退出
    def fail(failure_mode, out_text, step_title):
        log_append(u'%s（失败于%s）' % (exp_label, step_title), [out_text])
        mats = [(os.path.basename(m), io.open(m, 'r').read().strip())
                for m in matrices if os.path.exists(m)]
        if mats:
            matrix_append(u'%s（失败于%s）' % (exp_label, step_title), mats)
        rows = []
        for s, ok in zip(scenes, [matrix_ok(m) for m in matrices]):
            rows.append([args.category, exp_label, date, u'单视角%s' % stem(s), u'配准成功',
                         1 if ok else 0, u'0/1',
                         u'matrix存在' if ok else u'matrix缺失或非法'])
        rows.append([args.category, exp_label, date, u'运行状态', u'失败', failure_mode, '',
                     u'详见workdir日志 %s' % workdir])
        csv_append(rows)
        sys.exit('%s failed (failure rows archived, workdir=%s)' % (failure_mode, workdir))

    # step1 batch registration
    extra = args.extra_args.split() if args.extra_args else []
    rc, out1, dt1 = run_step(exe, ['--batch', template] + extra + scenes,
                             os.path.join(workdir, 'step1_batch.log'), workdir)
    view_ok = [matrix_ok(m) for m in matrices]
    reg_times = [float(x) for x in re.findall(r'Total Time: ([\d.]+) s', out1)]
    if rc != 0:
        fail(u'registration_rc%d' % rc, out1, u'配准')
    print('[Driver] step1 registration ok, times =', reg_times, 'view_ok =', view_ok)

    # step2 fuse (CAD-frame single output; the exe appends .pcd to output_base)
    fuse_args = ['--fuse', str(args.ref_index), os.path.join(workdir, 'fused')]
    for s, m in zip(scenes, matrices):
        fuse_args += [s, m]
    rc, out2, dt2 = run_step(exe, fuse_args, os.path.join(workdir, 'step2_fuse.log'), workdir)
    if rc != 0:
        fail(u'fuse_rc%d' % rc, out2, u'融合')
    n_fused = g(r'fused \(CAD frame[^\)]*\) = [^(]*\((\d+) pts\)', out2, int)
    print('[Driver] step2 fuse ok, fused pts =', n_fused)

    # step3 evaluate fused vs template
    rc, out3, dt3 = run_step(exe, ['--evaluate', os.path.join(workdir, 'fused.pcd'), template,
                                   os.path.join(workdir, 'eval_fused.csv'), str(args.tau)],
                             os.path.join(workdir, 'step3_eval_fused.log'), workdir)
    if rc != 0:
        fail(u'evaluate_rc%d' % rc, out3, u'评估')
    tpl_spacing = g(r'median NN spacing = ([\d.]+) mm', out3)
    metrics = dict(
        mae=g(r'MAE = ([\d.eE+-]+) mm', out3), rmse=g(r'RMSE = ([\d.eE+-]+) mm', out3),
        std=g(r'Std = ([\d.eE+-]+) mm', out3),
        p50=g(r'P50 = ([\d.eE+-]+) mm', out3), p90=g(r'P90 = ([\d.eE+-]+) mm', out3),
        p95=g(r'P95 = ([\d.eE+-]+) mm', out3), p99=g(r'P99 = ([\d.eE+-]+) mm', out3),
        cov=g(r'Coverage@[\d.]+mm = ([\d.]+)', out3))
    print('[Driver] step3 evaluate ok:', metrics)

    # step4 optional overlap consistency
    overlap_stats, dt4 = None, None
    if args.overlap_radius is not None:
        ov_args = ['--overlap', str(args.overlap_radius), os.path.join(workdir, 'overlap.csv')]
        for s, m in zip(scenes, matrices):
            ov_args += [s, m]
        rc, out4, dt4 = run_step(exe, ov_args, os.path.join(workdir, 'step4_overlap.log'), workdir, timeout=1800)
        if rc != 0:
            fail(u'overlap_rc%d' % rc, out4, u'重叠区一致性')
        overlap_stats = re.findall(
            r'pair (\d)-(\d): overlap (\d+)/(\d+) and (\d+)/(\d+) .*?MAE = ([\d.eE+-]+) mm, '
            r'RMSE = ([\d.eE+-]+) mm, Std = ([\d.eE+-]+) mm', out4)
        print('[Driver] step4 overlap ok, pairs =', len(overlap_stats))

    # ---- archive: 日志 first, then 矩阵, then CSV (all with lock retry) ----
    blocks = [u'工作目录：%s\n模板：%s\n场景：%s\n融合输出：fused.pcd（CAD帧）\n' % (
        workdir, template, '; '.join(scenes))]
    for title, fn in [('step1 --batch 配准', 'step1_batch.log'), ('step2 --fuse 融合', 'step2_fuse.log'),
                      ('step3 --evaluate 融合云评估', 'step3_eval_fused.log')]:
        blocks.append(u'----- %s -----\n%s' % (title, io.open(os.path.join(workdir, fn), encoding='utf-8').read()))
    if overlap_stats is not None:
        blocks.append(u'----- step4 --overlap 重叠区一致性 -----\n%s' % io.open(
            os.path.join(workdir, 'step4_overlap.log'), encoding='utf-8').read())
    log_append(exp_label, blocks)

    matrix_append(u'%s（模板 %s，scene→template）' % (exp_label, os.path.basename(template)),
                  [(os.path.basename(m), io.open(m, 'r').read().strip()) for m in matrices])

    note_eval = u'C2P对模板点云（非C2M mesh），模板中位间距%smm构成误差下限' % tpl_spacing
    rows = []
    obj = u'融合点云(%d点)' % n_fused
    rows.append([args.category, exp_label, date, obj, u'MAE', metrics['mae'], 'mm', note_eval])
    rows.append([args.category, exp_label, date, obj, u'RMSE', metrics['rmse'], 'mm', note_eval])
    rows.append([args.category, exp_label, date, obj, u'Std', metrics['std'], 'mm', ''])
    rows.append([args.category, exp_label, date, obj, u'Coverage@%gmm' % args.tau, metrics['cov'],
                 u'比例(=%.2f%%)' % (metrics['cov'] * 100), note_eval])
    for key, cname in [('p50', 'P50'), ('p90', 'P90'), ('p95', 'P95'), ('p99', 'P99')]:
        rows.append([args.category, exp_label, date, obj, cname, metrics[key], 'mm', u'误差分位数'])
    for s, ok in zip(scenes, view_ok):
        rows.append([args.category, exp_label, date, u'单视角%s' % stem(s), u'配准成功', 1 if ok else 0,
                     u'0/1', u'matrix存在且为4x4' if ok else u'matrix缺失或非法'])
    for s, t in zip(scenes, reg_times):
        rows.append([args.category, exp_label, date, u'单视角%s' % stem(s), u'配准总耗时', t, 's',
                     u'粗配准+ICP，exe内部计时'])
    rows.append([args.category, exp_label, date, u'融合步骤', u'耗时', round(dt2, 3), 's', u'CAD帧单输出'])
    rows.append([args.category, exp_label, date, u'融合云评估步骤', u'耗时', round(dt3, 3), 's', ''])
    if overlap_stats is not None:
        idx_names = {str(i): stem(s) for i, s in enumerate(scenes)}
        for (i, j, oi, ni, oj, nj, mae, rmse, std) in overlap_stats:
            tag = u'%s-%s视角对' % (idx_names[i], idx_names[j])
            if int(oi) == 0:
                rows.append([args.category, exp_label, date, tag, u'重叠点数', 0, u'点', u'两视角无物理重叠'])
                continue
            note = u'不依赖CAD，r=%gmm，0.05mm下采样+每方向≤30万查询点口径；重叠占比 %.1f%%/%.1f%%' % (
                args.overlap_radius, 100.0 * int(oi) / int(ni), 100.0 * int(oj) / int(nj))
            rows.append([args.category, exp_label, date, tag, u'视角间一致性MAE', float(mae), 'mm', note])
            rows.append([args.category, exp_label, date, tag, u'视角间一致性RMSE', float(rmse), 'mm', ''])
            rows.append([args.category, exp_label, date, tag, u'视角间一致性Std', float(std), 'mm', ''])
        rows.append([args.category, exp_label, date, u'重叠区一致性步骤', u'耗时', round(dt4, 3), 's', u'快速口径'])
    if noise_note:
        rows = [r[:7] + [(r[7] + u';' + noise_note) if r[7] else noise_note] for r in rows]
    csv_append(rows)

    print('[Driver] archived: driver.log + matrices.txt + index.csv (%d rows)' % len(rows))
    print('[Driver] DONE. Fused cloud for visualization: %s' % os.path.join(workdir, 'fused.pcd'))


if __name__ == '__main__':
    main()
