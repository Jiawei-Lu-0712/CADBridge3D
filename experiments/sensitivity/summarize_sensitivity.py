# -*- coding: utf-8 -*-
r"""汇总敏感性实验：表格（均值/标准差/最差）、敏感性曲线、失败率与耗时。

输入：sensitivity/results/*.json（由 run_sensitivity.py 生成，失败运行同样保留）
输出（sensitivity/summary/）：
  sensitivity_table_long.csv   每个（配置×种子）一行的明细长表
  sensitivity_table.csv        每个配置聚合：均值±标准差 + 最差值 + 成功率 + 耗时
  sensitivity_oat_table.csv    仅 OAT 块的论文用表（每参数每水平一行）
  fig_<param>.png              每个参数的 2×2 敏感性图（Coverage/RMSE/成功率/耗时，
                               默认值用竖线标出）
  fig_interaction_*.png        voxel × IVD 半径尺度 3×3 热图（Coverage/RMSE/成功率/耗时）
  fig_overlap.png              实际重叠率 vs Coverage/RMSE/失败率
  report.md                    结论性报告（含 C2P 口径说明、keypoint 上限 vs 实际、失败清单）

指标口径：Coverage@0.5mm / MAE / RMSE 均为当前 C2P（cloud-to-cloud 对模板点云，
非 C2M mesh）；三视角重叠区 MAE/RMSE 来自 --overlap 1.0（CAD 无关的视角间一致性）。

用法：python sensitivity\summarize_sensitivity.py
"""
import glob
import io
import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_sensitivity import build_catalog, DEFAULTS, VIEW_NAMES, RESULTS, EVAL_TAU_MM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
SUMMARY = os.path.join(ROOT, 'results', 'sensitivity')

FUSED_KEYS = ('coverage', 'mae', 'rmse')


def mean_std_worst(vals, worst='max'):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None, None, None
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    worst_v = (max(vals) if worst == 'max' else min(vals))
    return mean, std, worst_v


def fmt(x, nd=4):
    return '' if x is None else ('%.*f' % (nd, x))


def load_runs():
    runs = []
    for fp in sorted(glob.glob(os.path.join(RESULTS, '*.json'))):
        try:
            runs.append(json.load(io.open(fp, encoding='utf-8')))
        except Exception as e:  # noqa: BLE001
            print('[Warn] cannot read %s: %r' % (fp, e))
    return runs


def per_seed_row(rec):
    """把一条运行记录展开成（配置×种子）明细行。"""
    view_ok = [bool(v.get('ok')) for v in rec.get('single_view') or []]
    n_views_ok = sum(view_ok)
    fus = rec.get('fused') or {}
    pairs = rec.get('overlap_pairs') or []
    ov_mae = float(np.mean([p['mae'] for p in pairs])) if pairs else None
    ov_rmse = float(np.mean([p['rmse'] for p in pairs])) if pairs else None
    scene_sel = rec.get('scene_selected') or []
    reg_times = rec.get('reg_times_s') or []
    full_ok = rec.get('status') == 'ok' and n_views_ok == len(rec.get('scenes') or []) and bool(fus)
    cov = fus.get('coverage')
    # 描述性标记：流水线 rc=0 但明显失准（如 IVD 大半径水平出现的错误对齐）。
    # 不改变“流水线失败”的定义（rc/超时），只在汇总中同时报告两种口径。
    degenerate = (rec.get('status') == 'ok') and (cov is None or cov < 0.5)
    return {
        'block': rec['block'], 'param': rec['param'], 'level': rec['level'], 'tag': rec['tag'],
        'seed': rec['seed'], 'status': rec['status'], 'stage': rec.get('stage'), 'rc': rec.get('rc'),
        'views_ok': '%d/%d' % (n_views_ok, len(rec.get('scenes') or [])),
        'full_success': int(full_ok),
        'degenerate_alignment': int(degenerate),
        'view_success_rate': (n_views_ok / len(view_ok)) if view_ok else 0.0,
        'fused_coverage': fus.get('coverage'), 'fused_mae': fus.get('mae'), 'fused_rmse': fus.get('rmse'),
        'fused_std': fus.get('std'), 'fused_n_pts': fus.get('n_pts'),
        'overlap_mae_mean': ov_mae, 'overlap_rmse_mean': ov_rmse,
        'n_overlap_pairs': len(pairs),
        'reg_time_total_s': float(np.sum(reg_times)) if reg_times else None,
        'reg_time_mean_view_s': float(np.mean(reg_times)) if reg_times else None,
        'wall_s': rec.get('wall_s'),
        'keypoint_cap': rec.get('template_selected') and rec.get('config', {}).get('max-features'),
        'template_selected': rec.get('template_selected'),
        'scene_selected_mean': float(np.mean(scene_sel)) if scene_sel else None,
        'workdir': rec.get('workdir') or '',
        'scenario_overlap': (rec.get('config') or {}).get('scenario_mean_pairwise_overlap'),
    }


def aggregate(rows):
    """按 (block,param,level,tag) 聚合多种子统计。"""
    groups = {}
    for r in rows:
        groups.setdefault((r['block'], r['param'], r['level'], r['tag']), []).append(r)
    out = []
    for (block, param, level, tag), rs in sorted(groups.items()):
        n_seeds = len(rs)
        cov_m, cov_s, cov_w = mean_std_worst([r['fused_coverage'] for r in rs], worst='min')
        mae_m, mae_s, mae_w = mean_std_worst([r['fused_mae'] for r in rs], worst='max')
        rmse_m, rmse_s, rmse_w = mean_std_worst([r['fused_rmse'] for r in rs], worst='max')
        ov_mae_m, ov_mae_s, ov_mae_w = mean_std_worst([r['overlap_mae_mean'] for r in rs], worst='max')
        ov_rmse_m, ov_rmse_s, ov_rmse_w = mean_std_worst([r['overlap_rmse_mean'] for r in rs], worst='max')
        view_rate_m, view_rate_s, view_rate_w = mean_std_worst([r['view_success_rate'] for r in rs], worst='min')
        full_rate = float(np.mean([r['full_success'] for r in rs]))
        valid_align_rate = 1.0 - float(np.mean([r['degenerate_alignment'] for r in rs]))
        t_m, t_s, t_w = mean_std_worst([r['reg_time_mean_view_s'] for r in rs], worst='max')
        wall_m, wall_s, wall_w = mean_std_worst([r['wall_s'] for r in rs], worst='max')
        sel_m, sel_s, sel_w = mean_std_worst([r['scene_selected_mean'] for r in rs], worst='min')
        tpl_sel = [r['template_selected'] for r in rs if r['template_selected'] is not None]
        scen_ov = [r['scenario_overlap'] for r in rs if r['scenario_overlap'] is not None]
        out.append({
            'block': block, 'param': param, 'level': level, 'tag': tag, 'n_seeds': n_seeds,
            'n_failed_runs': sum(1 for r in rs if r['status'] != 'ok'),
            'fused_coverage_mean': cov_m, 'fused_coverage_std': cov_s, 'fused_coverage_worst': cov_w,
            'fused_mae_mean': mae_m, 'fused_mae_std': mae_s, 'fused_mae_worst': mae_w,
            'fused_rmse_mean': rmse_m, 'fused_rmse_std': rmse_s, 'fused_rmse_worst': rmse_w,
            'overlap_mae_mean': ov_mae_m, 'overlap_mae_std': ov_mae_s, 'overlap_mae_worst': ov_mae_w,
            'overlap_rmse_mean': ov_rmse_m, 'overlap_rmse_std': ov_rmse_s, 'overlap_rmse_worst': ov_rmse_w,
            'view_success_rate_mean': view_rate_m, 'view_success_rate_worst': view_rate_w,
            'full_success_rate': full_rate, 'valid_alignment_rate': valid_align_rate,
            'reg_time_mean_view_s': t_m, 'reg_time_std_view_s': t_s, 'reg_time_worst_view_s': t_w,
            'wall_s_mean': wall_m, 'wall_s_worst': wall_w,
            'scene_selected_mean': sel_m, 'scene_selected_std': sel_s, 'scene_selected_worst': sel_w,
            'template_selected_mean': float(np.mean(tpl_sel)) if tpl_sel else None,
            'scenario_overlap_mean': float(np.mean(scen_ov)) if scen_ov else None,
        })
    return out


CSV_COLS = ['block', 'param', 'level', 'tag', 'n_seeds', 'n_failed_runs',
            'fused_coverage_mean', 'fused_coverage_std', 'fused_coverage_worst',
            'fused_mae_mean', 'fused_mae_std', 'fused_mae_worst',
            'fused_rmse_mean', 'fused_rmse_std', 'fused_rmse_worst',
            'overlap_mae_mean', 'overlap_mae_std', 'overlap_mae_worst',
            'overlap_rmse_mean', 'overlap_rmse_std', 'overlap_rmse_worst',
            'view_success_rate_mean', 'view_success_rate_worst', 'full_success_rate',
            'valid_alignment_rate',
            'reg_time_mean_view_s', 'reg_time_std_view_s', 'reg_time_worst_view_s',
            'wall_s_mean', 'wall_s_worst',
            'scene_selected_mean', 'scene_selected_std', 'scene_selected_worst',
            'template_selected_mean', 'scenario_overlap_mean']


def write_csv(path, cols, rows):
    def cell(r, c):
        v = r.get(c)
        if v is None:
            return ''
        s = str(v)
        return s.replace(',', '/')  # 逗号会破坏 CSV 列对齐（如 radii 水平 {1,2,4}）
    with io.open(path, 'w', encoding='utf-8-sig', newline='') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join(cell(r, c) for c in cols) + '\n')


# ------------------------------ plots ------------------------------
def oat_series(agg, param, default_tag='default'):
    """返回 OAT 某参数的水平序列（按目录顺序），默认水平取 default 块。"""
    order = []
    for p, label in _oat_flat:
        if p == param and label not in order:
            order.append(label)
    by_level = {}
    for a in agg:
        if a['block'] == 'oat' and a['param'] == param:
            by_level[a['level']] = a
    series = []
    for label in order:
        a = by_level.get(label)
        if a is None and label.endswith('*'):
            a = next((x for x in agg if x['tag'] == default_tag), None)
            label = label[:-1] + '(default)'
        if a is not None:
            series.append((label, a))
    return series


def _save_both(fig, base):
    """同一图形保存 PNG（归档预览）与 PDF（论文矢量图）。base 不含扩展名。"""
    fig.savefig(base + '.png', dpi=150)
    fig.savefig(base + '.pdf')
    print('[Fig] %s.{png,pdf}' % base)


def plot_oat(param, series, base):
    labels = [s[0] for s in series]
    x = np.arange(len(series))
    panels = [
        ('fused_coverage_mean', 'fused_coverage_worst', 'Coverage@%.1fmm (C2P)' % EVAL_TAU_MM, 1),
        ('fused_rmse_mean', 'fused_rmse_worst', 'RMSE (mm)', 0),
        ('full_success_rate', None, 'All-3-view success rate', 1),
        ('reg_time_mean_view_s', 'reg_time_worst_view_s', 'Registration time per view (s)', 0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle('OAT sensitivity: %s' % param, fontsize=13)
    for ax, (key, worst_key, title, higher_better) in zip(axes.ravel(), panels):
        ys = [a[key] for _l, a in series]
        ws = [a[worst_key] for _l, a in series] if worst_key else None
        ax.plot(x, ys, 'o-', color='#1f77b4')
        if ws is not None and any(w is not None for w in ws):
            ax.plot(x, ws, 'x--', color='#d62728', alpha=0.6, label='worst over seeds')
            ax.legend(fontsize=8)
        if any(l.endswith('(default)') for l in labels):
            di = [i for i, l in enumerate(labels) if l.endswith('(default)')][0]
            ax.axvline(di, color='green', lw=1.2, ls=':', label='_')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
        if key in ('full_success_rate', 'view_success_rate_mean'):
            ax.set_ylim(-0.02, 1.05)
        ax.set_title(title + ('  (higher better)' if higher_better else '  (lower better)'), fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_both(fig, base)
    plt.close(fig)


def interaction_cell_tag(voxel, scale):
    radii = ','.join('%g' % (r * scale) for r in (2, 4, 8))
    overrides = {}
    if voxel != 1.0:
        overrides['coarse-voxel-mm'] = overrides['ivd-voxel-mm'] = '%g' % voxel
    if scale != 1.0:
        overrides['ivd-radii'] = radii
    # 直接用 run_sensitivity 的去重逻辑反查 tag
    for cfg in _catalog:
        if cfg['overrides'] == overrides:
            return cfg['tag'], cfg['overrides']
    return None, None


def plot_interaction(agg, base):
    voxels = [0.75, 1.0, 1.5]
    scales = [0.5, 1.0, 1.5]
    by_tag = {a['tag']: a for a in agg}
    panels = [('fused_coverage_mean', 'Coverage@%.1fmm (C2P)' % EVAL_TAU_MM),
              ('fused_rmse_mean', 'RMSE (mm)'),
              ('full_success_rate', 'All-3-view success rate'),
              ('reg_time_mean_view_s', 'Registration time per view (s)')]
    for key, title in panels:
        grid = np.full((len(voxels), len(scales)), np.nan)
        notes = []
        for i, v in enumerate(voxels):
            for j, s in enumerate(scales):
                tag, ov = interaction_cell_tag(v, s)
                a = by_tag.get(tag)
                if a is not None:
                    grid[i, j] = a[key]
                else:
                    notes.append('missing cell v=%g r=%g' % (v, s))
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        im = ax.imshow(grid, cmap='viridis' if key != 'fused_rmse_mean' else 'viridis_r')
        ax.set_xticks(range(len(scales)))
        ax.set_xticklabels(['%g' % s for s in scales])
        ax.set_yticks(range(len(voxels)))
        ax.set_yticklabels(['%g' % v for v in voxels])
        ax.set_xlabel('IVD radii scale ({1,2,4}×s)')
        ax.set_ylabel('coarse/IVD voxel (mm)')
        di, dj = voxels.index(1.0), scales.index(1.0)
        ax.add_patch(plt.Rectangle((dj - 0.5, di - 0.5), 1, 1, fill=False, edgecolor='red', lw=2))
        for i in range(len(voxels)):
            for j in range(len(scales)):
                if not math.isnan(grid[i, j]):
                    ax.text(j, i, '%.4g' % grid[i, j], ha='center', va='center',
                            color='white' if abs(grid[i, j] - np.nanmin(grid)) > 0.3 * (np.nanmax(grid) - np.nanmin(grid)) else 'black', fontsize=9)
        ax.set_title('voxel × IVD radius interaction: %s\n(red box = formal default)' % title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85)
        fig.tight_layout()
        _save_both(fig, '%s_%s' % (base, key))
        plt.close(fig)
        for n in notes:
            print('[Warn] interaction', n)


def plot_overlap(agg, base):
    ov_rows = sorted([a for a in agg if a['block'] == 'overlap' and a['scenario_overlap_mean'] is not None],
                     key=lambda a: a['scenario_overlap_mean'])
    if not ov_rows:
        print('[Warn] no overlap-block rows to plot')
        return
    base_row = next((a for a in agg if a['tag'] == 'default'), None)
    panels = [('fused_coverage_mean', 'Coverage@%.1fmm (C2P)' % EVAL_TAU_MM),
              ('fused_rmse_mean', 'RMSE (mm)'),
              ('full_success_rate', 'All-3-view success rate')]
    xs = [a['scenario_overlap_mean'] for a in ov_rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (key, title) in zip(axes, panels):
        ax.plot(xs, [a[key] for a in ov_rows], 'o-', color='#1f77b4')
        for a in ov_rows:
            ax.annotate(a['level'], (a['scenario_overlap_mean'], a[key]), fontsize=8,
                        textcoords='offset points', xytext=(4, 4))
        if base_row is not None and base_row[key] is not None:
            ax.axhline(base_row[key], color='green', ls=':', lw=1.2)
            ax.annotate('uncropped baseline', (xs[0], base_row[key]), fontsize=8, color='green',
                        textcoords='offset points', xytext=(2, -12))
        ax.set_xlabel('measured mean pairwise view overlap (proxy)')
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle('Overlap-ratio scenarios (cropped data, default algorithm params)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save_both(fig, base)
    plt.close(fig)


# ------------------------------ report ------------------------------
def write_report(agg, rows, path):
    L = []
    L.append('# 敏感性实验汇总报告\n')
    L.append('生成时间：见文件时间戳；所有 Coverage/MAE/RMSE 均为 **C2P 对模板点云** 口径'
             '（模板 0.5mm 采样，中位间距约 0.5mm 构成误差下限），非 C2M。\n')
    fails = [r for r in rows if r['status'] != 'ok']
    L.append('## 1. 运行概况\n')
    degenerate_n = sum(r['degenerate_alignment'] for r in rows)
    L.append('- 运行总数（配置×种子）：%d（其中流水线失败保留 %d，失败率 %.1f%%；'
             '另 %d 次流水线完成但明显失准（融合 Coverage@0.5 < 0.5），'
             '有效配准率 %.1f%%）'
             % (len(rows), len(fails), 100.0 * len(fails) / max(1, len(rows)),
                degenerate_n, 100.0 * (1.0 - degenerate_n / max(1, len(rows)))))
    L.append('- 每个配置报告 mean ± std 与最差值（最差 = 覆盖率取最低 / RMSE 取最高 / 耗时取最长），绝不只报最佳。\n')

    L.append('## 2. 默认参数（回归基准，3 种子）\n')
    d = next((a for a in agg if a['tag'] == 'default'), None)
    if d:
        L.append('| 指标 | mean ± std | worst |')
        L.append('|---|---|---|')
        L.append('| Coverage@0.5mm | %.4f ± %.4f | %.4f |' % (d['fused_coverage_mean'], d['fused_coverage_std'], d['fused_coverage_worst']))
        L.append('| MAE (mm) | %.4f ± %.4f | %.4f |' % (d['fused_mae_mean'], d['fused_mae_std'], d['fused_mae_worst']))
        L.append('| RMSE (mm) | %.4f ± %.4f | %.4f |' % (d['fused_rmse_mean'], d['fused_rmse_std'], d['fused_rmse_worst']))
        L.append('| 重叠区 MAE (mm) | %.4f ± %.4f | %.4f |' % (d['overlap_mae_mean'], d['overlap_mae_std'], d['overlap_mae_worst']))
        L.append('| 单视角成功率 | %.2f | %.2f (worst seed) |' % (d['view_success_rate_mean'], d['view_success_rate_worst']))
        L.append('| 三视角全部成功率 | %.2f | - |' % d['full_success_rate'])
        L.append('| 单视角配准耗时 (s) | %.2f ± %.2f | %.2f |' % (d['reg_time_mean_view_s'], d['reg_time_std_view_s'], d['reg_time_worst_view_s']))
    L.append('')

    L.append('## 3. OAT 单因素敏感性（每参数每水平：mean ± std | worst）\n')
    for param in _oat_params:
        series = oat_series(agg, param)
        if not series:
            continue
        L.append('\n### 参数 %s\n' % param)
        L.append('| 水平 | Coverage@0.5 | RMSE (mm) | 全部成功率 | 有效配准率 | 耗时(s/视角) | 实际keypoint(场景) |')
        L.append('|---|---|---|---|---|---|---|')
        for label, a in series:
            L.append('| %s | %.4f ± %.4f \\| %.4f | %.4f ± %.4f \\| %.4f | %.2f | %.2f | %.2f \\| %.2f | %s |' % (
                label,
                a['fused_coverage_mean'] or 0, a['fused_coverage_std'] or 0, a['fused_coverage_worst'] or 0,
                a['fused_rmse_mean'] or 0, a['fused_rmse_std'] or 0, a['fused_rmse_worst'] or 0,
                a['full_success_rate'], a['valid_alignment_rate'],
                a['reg_time_mean_view_s'] or 0, a['reg_time_worst_view_s'] or 0,
                ('%.0f' % a['scene_selected_mean']) if a['scene_selected_mean'] is not None else ''))
        sel = [a['scene_selected_mean'] for _l, a in series]
        if all(s is not None for s in sel) and len(set(round(s) for s in sel)) == 1:
            L.append('\n注：该参数各水平下实际选中 keypoint 数相同（见上表最后一列），'
                     '说明上限 3000 在 persistence/min-spacing 之后未生效——比较的是同一有效点数。')

    L.append('\n## 4. voxel × IVD 半径尺度交互（3×3）\n')
    L.append('单元格取值见 fig_interaction_*.png；与 OAT/默认参数重复的单元格自动复用相同结果（参数级去重）。\n')

    L.append('## 5. 重叠率裁剪场景\n')
    ov_rows = [a for a in agg if a['block'] == 'overlap']
    if ov_rows:
        L.append('| 场景 | 实测平均重叠率 | Coverage@0.5 | RMSE | 全部成功率 |')
        L.append('|---|---|---|---|---|')
        for a in sorted(ov_rows, key=lambda x: -(x['scenario_overlap_mean'] or 0)):
            L.append('| %s | %.3f | %.4f | %.4f | %.2f |' % (
                a['level'], a['scenario_overlap_mean'], a['fused_coverage_mean'] or 0,
                a['fused_rmse_mean'] or 0, a['full_success_rate']))

    L.append('\n## 6. keypoint 上限 vs 实际选中数量\n')
    L.append('| 配置 | 上限 | 模板实际 | 场景实际(均值) |')
    L.append('|---|---|---|---|')
    for a in agg:
        if a['template_selected_mean'] is None:
            continue
        L.append('| %s | %s | %.0f | %s |' % (
            a['tag'], a.get('_cap') or 3000, a['template_selected_mean'],
            ('%.0f ± %.0f' % (a['scene_selected_mean'], a['scene_selected_std'])) if a['scene_selected_mean'] is not None else ''))

    if fails:
        L.append('\n## 7. 失败运行清单（保留，不删除）\n')
        L.append('| run | 阶段 | rc |')
        L.append('|---|---|---|')
        for r in fails:
            L.append('| %s | %s | %s |' % (r['tag'] + '__s%d' % r['seed'], r['stage'], r['rc']))
    with io.open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')


def main():
    os.makedirs(SUMMARY, exist_ok=True)
    runs = load_runs()
    if not runs:
        sys.exit('no result JSONs in %s; run run_sensitivity.py first' % RESULTS)
    rows = [per_seed_row(r) for r in runs]
    # 重叠场景补充：从 manifest 读实测重叠率
    man_path = os.path.join(HERE, 'overlap_sets', 'overlap_sets_manifest.json')
    scen_lookup = {}
    if os.path.exists(man_path):
        man = json.load(io.open(man_path, encoding='utf-8'))
        scen_lookup = {label: info['mean_pairwise_overlap'] for label, info in man['sets'].items()}
        for r in rows:
            if r['block'] == 'overlap':
                r['scenario_overlap'] = scen_lookup.get(r['level'])

    agg = aggregate(rows)
    for a in agg:
        cap = next((r['keypoint_cap'] for r in rows if r['tag'] == a['tag'] and r['keypoint_cap']), None)
        a['_cap'] = cap
    write_csv(os.path.join(SUMMARY, 'sensitivity_table_long.csv'),
              ['block', 'param', 'level', 'tag', 'seed', 'status', 'stage', 'rc', 'views_ok',
               'full_success', 'degenerate_alignment', 'view_success_rate', 'fused_coverage',
               'fused_mae', 'fused_rmse', 'fused_std', 'fused_n_pts', 'overlap_mae_mean',
               'overlap_rmse_mean', 'n_overlap_pairs', 'reg_time_total_s', 'reg_time_mean_view_s',
               'wall_s', 'keypoint_cap', 'template_selected', 'scene_selected_mean',
               'scenario_overlap', 'workdir'], rows)
    write_csv(os.path.join(SUMMARY, 'sensitivity_table.csv'), CSV_COLS, agg)
    write_csv(os.path.join(SUMMARY, 'sensitivity_oat_table.csv'), CSV_COLS,
              [a for a in agg if a['block'] in ('oat', 'default')])

    for param in _oat_params:
        series = oat_series(agg, param)
        if series:
            plot_oat(param, series, os.path.join(SUMMARY, 'fig_%s' % param))
            print('[Fig] fig_%s (%d levels)' % (param, len(series)))
    plot_interaction(agg, os.path.join(SUMMARY, 'fig_interaction'))
    plot_overlap(agg, os.path.join(SUMMARY, 'fig_overlap'))
    plot_overview(agg, os.path.join(SUMMARY, 'fig_overview'))
    write_report(agg, rows, os.path.join(SUMMARY, 'report.md'))
    print('[Done] summary -> %s' % SUMMARY)


def plot_overview(agg, base):
    """单张总览图：11 个参数 × (Coverage, RMSE) 小倍数网格，默认水平高亮。"""
    import math as _m
    n = len(_oat_params)
    ncol = 4
    nrow = int(_m.ceil(n / ncol))
    fig, axes = plt.subplots(nrow * 2, ncol, figsize=(3.1 * ncol, 1.9 * nrow * 2), squeeze=False)
    for idx, param in enumerate(_oat_params):
        series = oat_series(agg, param)
        col, rowblock = idx % ncol, (idx // ncol) * 2
        for off, (key, title, lb) in enumerate([
                ('fused_coverage_mean', 'Coverage@0.5mm', 'higher better'),
                ('fused_rmse_mean', 'RMSE (mm)', 'lower better')]):
            ax = axes[rowblock + off][col]
            if not series:
                ax.axis('off')
                continue
            ys = [a[key] for _l, a in series]
            xs = list(range(len(series)))
            ax.plot(xs, ys, 'o-', ms=3, lw=1, color='#1f77b4')
            for i, (_l, a) in enumerate(series):
                if a['tag'] == 'default':
                    ax.axvline(i, color='green', ls=':', lw=1)
                    ax.plot([i], [ys[i]], 'o', ms=6, mfc='none', mec='green', mew=1.5)
            ax.set_xticks(xs)
            ax.set_xticklabels([l for l, _a in series], rotation=55, ha='right', fontsize=5.5)
            ax.tick_params(axis='y', labelsize=6)
            if key == 'fused_rmse_mean':
                ax.set_yscale('log')
                from matplotlib.ticker import FuncFormatter, NullFormatter
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: ('%g' % v)))
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            ax.set_title('%s: %s (%s)' % (param, title, lb), fontsize=7)
            ax.grid(alpha=0.3)
    for idx in range(n, nrow * ncol):
        for off in range(2):
            axes[(idx // ncol) * 2 + off][idx % ncol].axis('off')
    fig.tight_layout()
    _save_both(fig, base)
    plt.close(fig)


# 目录顺序（与 run_sensitivity.py 保持一致）
_oat_flat = [(p, l) for p, l, _o in __import__('run_sensitivity').build_oat_levels()]
_oat_params = []
for p, _l in _oat_flat:
    if p not in _oat_params:
        _oat_params.append(p)
_catalog = build_catalog()

if __name__ == '__main__':
    main()
