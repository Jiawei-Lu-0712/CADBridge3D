# -*- coding: utf-8 -*-
"""对比实验驱动脚本（published-method 基线）：SC²-PCR++（FPFH）。

流程（与 run_experiment.py 完全同口径，仅把 step1 配准换成官方 SC²-PCR++）：
  1. sc2pcr_runner.py：官方 Matcher 估计 scene→template 变换（raw 与官方ICP精化两套矩阵）
  2. exe --evaluate：逐视角 C2P 指标（两种矩阵各评一次）
  3. exe --fuse + --evaluate：融合云 C2P 指标（两种矩阵各跑一次）
  4. 可选 exe --overlap：视角间一致性（仅精化矩阵）
  5. 归档：工作目录 + driver.log + matrices.txt + index.csv

用法示例（项目根目录）：
  python baselines\\sc2pcr\\run_experiment_baseline.py --name SC2PCR-FPFH ^
      --template "data\\vr_frame\\cad\\cad_template_poisson_r0.5mm.pcd" ^
      --scenes "data\\vr_frame\\preprocessed\\left_cleaned.pcd" "data\\vr_frame\\preprocessed\\middle_cleaned.pcd" "data\\vr_frame\\preprocessed\\right_cleaned.pcd" ^
      --overlap-radius 1.0
"""
import argparse
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time

BASELINE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(BASELINE_DIR))
sys.path.insert(0, ROOT)
from scripts import run_experiment as rx  # noqa: E402

EXE_DEFAULT = rx.EXE_DEFAULT
RUNNER = os.path.join(BASELINE_DIR, 'sc2pcr_runner.py')
METHOD = u'SC2-PCR++(FPFH)'
LINK_DIR = os.path.join(BASELINE_DIR, 'ascii_links')


def ensure_ascii_path(p):
    """open3d 在 Windows 上对非 ASCII 路径会按 UTF-8 窄化后再经 ANSI 代码页打开而失败；
    对非 ASCII 路径建立内容逐字节相同的 ASCII 硬链接（失败则复制）并返回该路径。"""
    p = os.path.abspath(p)
    try:
        p.encode('ascii')
        return p
    except UnicodeEncodeError:
        pass
    os.makedirs(LINK_DIR, exist_ok=True)
    sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()[:10]
    stem, ext = os.path.splitext(os.path.basename(p))
    stem_ascii = ''.join(c for c in stem if ord(c) < 128) or 'file'
    target = os.path.join(LINK_DIR, '%s_%s%s' % (stem_ascii, sha, ext))
    if not os.path.exists(target):
        try:
            os.link(p, target)
        except OSError:
            shutil.copy2(p, target)
    return target


def run_python(script, args, log_path, workdir, timeout=3600):
    t0 = time.time()
    p = subprocess.run([sys.executable, script] + args, capture_output=True,
                       timeout=timeout, cwd=workdir)
    dt = time.time() - t0
    text = rx.decode(p.stdout) + rx.decode(p.stderr)
    with io.open(log_path, 'w', encoding='utf-8') as f:
        f.write('$ (cwd=%s) %s %s\n\n%s\n[exit=%d, wall=%.3f s]\n' % (
            workdir, script, ' '.join(args), text, p.returncode, dt))
    return p.returncode, text, dt


def eval_cloud(exe, cloud, template, csv_path, tau, workdir, matrix=None):
    """exe --evaluate（可带变换矩阵），返回 (metrics_dict, output_text)。"""
    args = ['--evaluate', cloud, template, csv_path, str(tau)]
    if matrix:
        args.append(matrix)
    rc, out, _ = rx.run_step(exe, args, csv_path.replace('.csv', '.log'), workdir)
    if rc != 0:
        sys.exit('evaluate failed: %s' % out[-800:])
    return dict(
        mae=rx.g(r'MAE = ([\d.eE+-]+) mm', out), rmse=rx.g(r'RMSE = ([\d.eE+-]+) mm', out),
        std=rx.g(r'Std = ([\d.eE+-]+) mm', out),
        p50=rx.g(r'P50 = ([\d.eE+-]+) mm', out), p90=rx.g(r'P90 = ([\d.eE+-]+) mm', out),
        p95=rx.g(r'P95 = ([\d.eE+-]+) mm', out), p99=rx.g(r'P99 = ([\d.eE+-]+) mm', out),
        cov=rx.g(r'Coverage@[\d.]+mm = ([\d.]+)', out)), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--template', required=True)
    ap.add_argument('--scenes', required=True, nargs='+')
    ap.add_argument('--ref-index', type=int, default=1)
    ap.add_argument('--tau', type=float, default=0.5)
    ap.add_argument('--overlap-radius', type=float, default=None)
    ap.add_argument('--seed', type=int, default=51)
    ap.add_argument('--voxel-mm', type=float, default=2.0, help='FPFH 关键点体素（mm），先验扫描选定 2.0')
    ap.add_argument('--scan-pp', default='sor', choices=['none', 'sor'])
    ap.add_argument('--no-icp', action='store_true', help='只评测 raw，不跑 ICP 精化链')
    ap.add_argument('--exe', default=EXE_DEFAULT)
    args = ap.parse_args()

    if len(args.scenes) < 2:
        sys.exit('fusion needs >= 2 scenes')
    template = ensure_ascii_path(args.template)
    scenes = [ensure_ascii_path(s) for s in args.scenes]
    scenes_orig = [os.path.abspath(s) for s in args.scenes]
    exe = os.path.abspath(args.exe)
    variants = ['raw'] + ([] if args.no_icp else ['icp'])

    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    workdir = os.path.join(rx.RUN_ROOT, u'baseline_%s_%s_%s' % (METHOD, args.name, ts))
    os.makedirs(workdir)
    date = datetime.date.today().isoformat()
    print('[Driver] workdir =', workdir)

    # ---------- step1: SC²-PCR++ registration (all scenes, once) ----------
    reg_stats = {}
    for s in scenes:
        tag = rx.stem(s)
        rc, out, _ = run_python(RUNNER, [
            '--template', template, '--scene', s, '--out-dir', workdir,
            '--tag', tag, '--seed', str(args.seed),
            '--voxel-mm', str(args.voxel_mm), '--scan-pp', args.scan_pp]
            + (['--no-icp'] if args.no_icp else []),
            os.path.join(workdir, 'step1_sc2pcr_%s.log' % tag), workdir)
        if rc != 0:
            rx.log_append(u'对比实验2 %s（失败于配准 %s）' % (args.name, tag), [out])
            sys.exit('sc2pcr_runner failed for %s:\n%s' % (tag, out[-1500:]))
        reg_stats[tag] = json.load(io.open(os.path.join(workdir, 'stats_%s.json' % tag), encoding='utf-8'))
        st = reg_stats[tag]
        print('[Driver] step1 %s ok: matcher %.2fs, icp %.2fs (official %.2fs + dense %.2fs), inlier %.3f' % (
            tag, st['matcher_time_s'],
            (st['icp'].get('official_time_s') or 0) + (st['dense_icp'].get('time_s') or 0),
            st['icp'].get('official_time_s') or 0, st['dense_icp'].get('time_s') or 0,
            st['correspondence_inlier_ratio']))

    matrices = {v: {rx.stem(s): os.path.join(workdir, 'T_%s_to_template%s.txt' % (rx.stem(s), '' if v == 'icp' else '_raw'))
                    for s in scenes} for v in variants}

    # ---------- step2: per-view evaluation (both variants) ----------
    per_view = {v: {} for v in variants}
    for v in variants:
        for s in scenes:
            tag = rx.stem(s)
            m, _ = eval_cloud(exe, s, template,
                              os.path.join(workdir, 'eval_view_%s_%s.csv' % (v, tag)),
                              args.tau, workdir, matrix=matrices[v][tag])
            per_view[v][tag] = m
            print('[Driver] step2 %s/%s: MAE=%.4f Cov=%.4f' % (v, tag, m['mae'], m['cov']))

    # ---------- step3: fuse + evaluate fused (both variants) ----------
    fused_metrics, fused_pts = {}, None
    for v in variants:
        fuse_args = ['--fuse', str(args.ref_index), os.path.join(workdir, 'fused_%s' % v)]
        for s in scenes:
            fuse_args += [s, matrices[v][rx.stem(s)]]
        rc, out_f, dt_fuse = rx.run_step(exe, fuse_args, os.path.join(workdir, 'step3_fuse_%s.log' % v), workdir)
        if rc != 0:
            rx.log_append(u'对比实验2 %s（失败于融合 %s）' % (args.name, v), [out_f])
            sys.exit('fuse failed (%s): %s' % (v, out_f[-800:]))
        fused_path = os.path.join(workdir, 'fused_%s.pcd' % v)
        m, _ = eval_cloud(exe, fused_path, template,
                          os.path.join(workdir, 'eval_fused_%s.csv' % v), args.tau, workdir)
        fused_metrics[v] = dict(metrics=m, fuse_time_s=round(dt_fuse, 3))
        fused_pts = fused_pts or rx.g(r'\((\d+) pts\)', out_f, int)
        print('[Driver] step3 %s fused: MAE=%.4f RMSE=%.4f Cov=%.4f' % (
            v, m['mae'], m['rmse'], m['cov']))

    # ---------- step4: optional overlap consistency (refined variant only) ----------
    overlap_stats, dt4 = None, None
    if args.overlap_radius is not None and 'icp' in variants:
        ov_args = ['--overlap', str(args.overlap_radius), os.path.join(workdir, 'overlap.csv')]
        for s in scenes:
            ov_args += [s, matrices['icp'][rx.stem(s)]]
        rc, out4, dt4 = rx.run_step(exe, ov_args, os.path.join(workdir, 'step4_overlap.log'), workdir)
        if rc != 0:
            rx.log_append(u'对比实验2 %s（失败于重叠区一致性）' % args.name, [out4])
            sys.exit('overlap failed: %s' % out4[-800:])
        overlap_stats = re.findall(
            r'pair (\d)-(\d): overlap (\d+)/(\d+) and (\d+)/(\d+) .*?MAE = ([\d.eE+-]+) mm, '
            r'RMSE = ([\d.eE+-]+) mm, Std = ([\d.eE+-]+) mm', out4)
        print('[Driver] step4 overlap ok, pairs =', len(overlap_stats))

    # ---------- archive ----------
    blocks = [u'工作目录：%s\n模板：%s\n场景：%s\n方法：SC²-PCR++ 官方 PyTorch 实现 (FPFH, voxel=%.1fmm, '
              u'scan_pp=%s, num_node=8000, 其余参数=config_3DMatch_FPFH.json, 单位缩放 1u=%.1fmm, seed=%d)\n' % (
                  workdir, template, '; '.join(scenes), args.voxel_mm, args.scan_pp,
                  args.voxel_mm / 0.05, args.seed)]
    for tag, st in reg_stats.items():
        blocks.append(u'----- step1 %s -----\n%s' % (tag, io.open(
            os.path.join(workdir, 'step1_sc2pcr_%s.log' % tag), encoding='utf-8').read()))
    for v in variants:
        blocks.append(u'----- step3 fuse(%s) -----\n%s' % (v, io.open(
            os.path.join(workdir, 'step3_fuse_%s.log' % v), encoding='utf-8').read()))
    if overlap_stats is not None:
        blocks.append(u'----- step4 overlap -----\n%s' % io.open(
            os.path.join(workdir, 'step4_overlap.log'), encoding='utf-8').read())
    rx.log_append(u'对比实验2：SC²-PCR++（FPFH） %s' % args.name, blocks)

    rx.matrix_append(u'对比实验2：SC²-PCR++（FPFH） %s（模板 %s，scene→template）' % (
        args.name, os.path.basename(template)),
        [(v + '_' + os.path.basename(m), io.open(m, 'r').read().strip())
         for v in variants for m in matrices[v].values()])

    note_scale = u'官方代码+官方参数（config_3DMatch_FPFH.json；num_node=8000取自官方KITTI配置）；单位缩放1u=20mm使官方阈值0.10=2mm对应1mm体素'
    rows = []
    for v in variants:
        vname = u'raw无精化' if v == 'raw' else u'官方ICP精化'
        exp_label = u'对比实验2：SC²-PCR++（FPFH）%s' % vname
        for s in scenes:
            tag = rx.stem(s)
            m = per_view[v][tag]
            note = u'单视角C2P对模板；%s；%s' % (note_scale, reg_stats[tag]['scene'].get('note', ''))
            rows.append([u'对比', exp_label, date, u'单视角%s' % tag, u'MAE', m['mae'], 'mm', note])
            rows.append([u'对比', exp_label, date, u'单视角%s' % tag, u'RMSE', m['rmse'], 'mm', ''])
            rows.append([u'对比', exp_label, date, u'单视角%s' % tag, u'Coverage@%gmm' % args.tau,
                         m['cov'], u'比例(=%.2f%%)' % (m['cov'] * 100), note_scale])
            st = reg_stats[tag]
            rows.append([u'对比', exp_label, date, u'单视角%s' % tag, u'FPFH特征耗时',
                         st['scene'].get('fpfh_time_s', ''), 's', u'有限点%d→%d关键点(voxel=%.1fmm,%s)' % (
                             st['scene'].get('n_finite', -1), st['scene'].get('n_ds', -1),
                             st.get('voxel_mm', -1), st.get('scan_pp', ''))])
            rows.append([u'对比', exp_label, date, u'单视角%s' % tag, u'SC²-PCR++匹配耗时',
                         st['matcher_time_s'], 's', u'对应点内点率%.3f' % st['correspondence_inlier_ratio']])
            if v == 'icp':
                rows.append([u'对比', exp_label, date, u'单视角%s' % tag, u'ICP精化耗时',
                             round((st['icp'].get('official_time_s') or 0)
                                   + (st['dense_icp'].get('time_s') or 0), 3), 's',
                             u'官方ICP(2×voxel阈值)+稠密ICP(Method C同款0.5mm/3mm/100次,点对点)'])
        fm = fused_metrics[v]
        obj = u'融合点云'
        note = u'与Method C同融合/评估管线；%s' % note_scale
        rows.append([u'对比', exp_label, date, obj, u'MAE', fm['metrics']['mae'], 'mm', note])
        rows.append([u'对比', exp_label, date, obj, u'RMSE', fm['metrics']['rmse'], 'mm', ''])
        rows.append([u'对比', exp_label, date, obj, u'Std', fm['metrics']['std'], 'mm', ''])
        rows.append([u'对比', exp_label, date, obj, u'Coverage@%gmm' % args.tau, fm['metrics']['cov'],
                     u'比例(=%.2f%%)' % (fm['metrics']['cov'] * 100), note])
        for key, cname in [('p50', 'P50'), ('p90', 'P90'), ('p95', 'P95'), ('p99', 'P99')]:
            rows.append([u'对比', exp_label, date, obj, cname, fm['metrics'][key], 'mm', u'误差分位数'])
        rows.append([u'对比', exp_label, date, u'融合步骤', u'耗时', fm['fuse_time_s'], 's', u'CAD帧单输出'])
    if overlap_stats is not None:
        idx_names = {str(i): rx.stem(s) for i, s in enumerate(scenes)}
        for (i, j, oi, ni, oj, nj, mae, rmse, std) in overlap_stats:
            tag = u'%s-%s视角对' % (idx_names[i], idx_names[j])
            note = u'不依赖CAD，r=%gmm；重叠占比 %.1f%%/%.1f%%' % (
                args.overlap_radius, 100.0 * int(oi) / int(ni), 100.0 * int(oj) / int(nj))
            rows.append([u'对比', u'对比实验2：SC²-PCR++（FPFH）官方ICP精化', date, tag,
                         u'视角间一致性MAE', float(mae), 'mm', note])
            rows.append([u'对比', u'对比实验2：SC²-PCR++（FPFH）官方ICP精化', date, tag,
                         u'视角间一致性RMSE', float(rmse), 'mm', ''])
            rows.append([u'对比', u'对比实验2：SC²-PCR++（FPFH）官方ICP精化', date, tag,
                         u'视角间一致性Std', float(std), 'mm', ''])
    rx.csv_append(rows)
    print('[Driver] archived: driver.log + matrices.txt + index.csv (%d rows)' % len(rows))
    print('[Driver] DONE.')


if __name__ == '__main__':
    main()
