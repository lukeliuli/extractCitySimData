# -*- coding: utf-8 -*-
"""
analyze_full_multisite_results.py

对全量多站数据库（A01–A12，6 条直行入车道）上的零样本测试结果
（eval_zeroshot/{idm,fvdm,resnet}_predictions.csv）做整体/分组指标与长尾分析。
输出：eval_zeroshot/analysis/{metrics.json,*.csv,summary.md}
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'datasets', 'full_multisite_v4')
EVAL_DIR = os.path.join(BASE, 'eval_zeroshot')
OUT_DIR = os.path.join(EVAL_DIR, 'analysis')
MODELS = ['idm', 'fvdm', 'resnet']
MODEL_LABEL = {'idm': 'IDM(A01训练)', 'fvdm': 'FVDM(A01训练)', 'resnet': 'ResNet-MLP(A01训练)'}


def metric(g, model):
    if len(g) == 0:
        return None
    e = g[f'{model}_err'].to_numpy(float)
    pred = g[f'{model}_pred'].to_numpy(float)
    ae = np.abs(e)
    se = e ** 2
    order = np.argsort(-ae)
    n = len(e)
    k1 = max(1, int(round(n * 0.01)))
    return {
        'n': int(n),
        'mae': float(ae.mean()),
        'rmse': float(np.sqrt(se.mean())),
        'mse': float(se.mean()),
        'bias': float(e.mean()),
        'p50_abs': float(np.percentile(ae, 50)),
        'p90_abs': float(np.percentile(ae, 90)),
        'p95_abs': float(np.percentile(ae, 95)),
        'p99_abs': float(np.percentile(ae, 99)),
        'max_abs': float(ae.max()),
        'err_gt_5s': int((ae > 5).sum()),
        'err_gt_10s': int((ae > 10).sum()),
        'err_gt_20s': int((ae > 20).sum()),
        'err_gt_30s': int((ae > 30).sum()),
        'pred_ge_119p5': int((pred >= 119.5).sum()),
        'pred_negative': int((pred < 0).sum()),
        'top1pct_abs_share': float(ae[order[:k1]].sum() / max(ae.sum(), 1e-9)),
        'top1pct_mse_share': float(se[order[:k1]].sum() / max(se.sum(), 1e-9)),
    }


def add_metrics_table(rows, name, group_col, df):
    for model in MODELS:
        for key, g in df.groupby(group_col, observed=True):
            m = metric(g, model)
            if m:
                m.update({'group_type': name, 'group': str(key), 'model': model})
                rows.append(m)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    full = pd.read_csv(os.path.join(BASE, 'full_multisite_straight_v4_filtered.csv'),
                       usecols=['row_id', 'site', 'lane', 'frameNum', 'carID',
                                'redLightRemainingTime', 'time_to_vanish',
                                'split_random', 'split_trajectory', 'split_cycle',
                                'split_intersection'])
    cond = pd.read_csv(os.path.join(BASE, 'sample_conditions_full.csv'),
                       usecols=['row_id', 'queue_len', 'queue_len_bin', 'main_distance_to_stop_m',
                                'target_position_bin', 'remaining_red_s', 'remaining_red_bin',
                                'ttv_bin'])
    df = full.merge(cond, on='row_id', how='left')
    for model in MODELS:
        p = pd.read_csv(os.path.join(EVAL_DIR, f'{model}_predictions.csv'),
                        usecols=['row_id', 'y_true_s', 'y_pred_s', 'err_s', 'abs_err_s'])
        p = p.rename(columns={'y_true_s': f'{model}_true', 'y_pred_s': f'{model}_pred',
                              'err_s': f'{model}_err', 'abs_err_s': f'{model}_abs'})
        df = df.merge(p, on='row_id', how='left')
    assert not df.isna().any().any(), df.isna().sum().to_dict()
    df['y_true_s'] = df['time_to_vanish'].astype(float) / 30.0

    summary_json = json.load(open(os.path.join(BASE, 'dataset_summary.json'), encoding='utf-8'))
    inter_sites = summary_json['intersection_split_sites']
    df['dataset_group'] = np.where(df['site'] == 'A01', 'A01', '外部站点(A02–A12)')
    df['site_group'] = np.where(df['site'].isin(inter_sites['test']), 'inter_test_sites',
                                np.where(df['site'].isin(inter_sites['val']), 'inter_val_sites',
                                         np.where(df['site'].isin(inter_sites['train']), 'inter_train_sites', 'other')))
    # 外部站点 = 非 A01
    for scheme in ['random', 'trajectory', 'cycle', 'intersection']:
        df[f'{scheme}_test'] = np.where(df[f'split_{scheme}'] == 'test', 'test', 'non_test')

    rows = []
    add_metrics_table(rows, 'dataset_group', 'dataset_group', df)
    add_metrics_table(rows, 'site', 'site', df)
    add_metrics_table(rows, 'lane', 'lane', df)
    add_metrics_table(rows, 'queue_len', 'queue_len', df)
    add_metrics_table(rows, 'target_position_bin', 'target_position_bin', df)
    add_metrics_table(rows, 'remaining_red_bin', 'remaining_red_bin', df)
    add_metrics_table(rows, 'ttv_bin', 'ttv_bin', df)
    add_metrics_table(rows, 'split_random_test', 'random_test', df)
    add_metrics_table(rows, 'split_trajectory_test', 'trajectory_test', df)
    add_metrics_table(rows, 'split_cycle_test', 'cycle_test', df)
    add_metrics_table(rows, 'intersection_test_site', 'intersection_test', df)
    allm = pd.DataFrame(rows)
    allm.to_csv(os.path.join(OUT_DIR, 'metrics_by_group.csv'), index=False, encoding='utf-8-sig')

    # 长尾表：误差阈值占比、top 贡献
    lt_rows = []
    for model in MODELS:
        num, den = 0.0, 0.0
        ae = df[f'{model}_abs'].to_numpy(float)
        se = df[f'{model}_err'].to_numpy(float) ** 2
        order = np.argsort(-ae)
        for pct in [0.1, 0.5, 1, 2, 5, 10]:
            k = max(1, int(round(len(ae) * pct / 100.0)))
            lt_rows.append({
                'model': model, 'top_pct': pct, 'threshold_abs_s': float(ae[order[k - 1]]),
                'top_k': int(k),
                'abs_err_share': float(ae[order[:k]].sum() / ae.sum()),
                'mse_share': float(se[order[:k]].sum() / se.sum()),
            })
    pd.DataFrame(lt_rows).to_csv(os.path.join(OUT_DIR, 'longtail_contrib.csv'), index=False, encoding='utf-8-sig')

    # 每个模型最差样本
    worst_rows = []
    for model in MODELS:
        w = df.sort_values(f'{model}_abs', ascending=False).head(20).copy()
        w['model'] = model
        w = w.rename(columns={f'{model}_pred': 'y_pred_s', f'{model}_err': 'err_s',
                              f'{model}_abs': 'abs_err_s'})
        cols = ['model', 'row_id', 'site', 'lane', 'frameNum', 'carID', 'queue_len',
                'main_distance_to_stop_m', 'redLightRemainingTime', 'time_to_vanish',
                'y_true_s', 'y_pred_s', 'err_s', 'abs_err_s']
        worst_rows.append(w[cols])
    pd.concat(worst_rows, ignore_index=True).to_csv(
        os.path.join(OUT_DIR, 'worst_samples_top20.csv'), index=False, encoding='utf-8-sig')

    # 汇总 json
    metrics = {'overall': {}, 'dataset_group': {}, 'intersection_split_sites': inter_sites}
    for model in MODELS:
        metrics['overall'][model] = metric(df, model)
        for gname, g in df.groupby('dataset_group'):
            metrics['dataset_group'].setdefault(gname, {})[model] = metric(g, model)
    with open(os.path.join(OUT_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # ---------- Markdown 报告 ----------
    def fmt_row(m):
        return '%.4f / %.4f / %.4f / %+.4f' % (m['mae'], m['rmse'], m['mse'], m['bias'])

    L = []
    L.append('# 全量多站数据库（A01–A12 直行车道）零样本测试与长尾分析\n')
    L.append('数据：`datasets/full_multisite_v4/full_multisite_straight_v4_filtered.csv`（150,677 行，10 站，L5/6/7/22/23/24，v4 相位，项目过滤口径）。\n')
    L.append('模型：A01 直行训练得到的 IDM（run_05）、FVDM（run_06）、ResNet-MLP（归档 dt0.1 run_02），未在 A02–A12 上再训练，属于跨交叉口零样本测试。\n')
    L.append('## 1. 总体与 A01 / 外部站点\n')
    L.append('| 子集 | 模型 | n | MAE | RMSE | MSE | Bias | P95 | P99 | Max | >5s | >10s | >20s | >30s |')
    L.append('|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for gname in ['全部', 'A01', '外部站点(A02–A12)']:
        for model in MODELS:
            sub = df if gname == '全部' else df[df['dataset_group'] == gname]
            m = metric(sub, model)
            L.append('| %s | %s | %d | %.4f | %.4f | %.4f | %+.4f | %.3f | %.3f | %.2f | %d | %d | %d | %d |' % (
                gname, MODEL_LABEL[model], m['n'], m['mae'], m['rmse'], m['mse'], m['bias'],
                m['p95_abs'], m['p99_abs'], m['max_abs'], m['err_gt_5s'], m['err_gt_10s'],
                m['err_gt_20s'], m['err_gt_30s']))
    L.append('\n## 2. 审稿意见划分方案 test 子集（零样本，模型均只见过 A01）\n')
    L.append('交叉口互斥划分站点：train=%s, val=%s, test=%s。\n' % (
        inter_sites['train'], inter_sites['val'], inter_sites['test']))
    L.append('| 划分方案 test | 模型 | n | MAE | RMSE | Bias | P99 | Max | >10s |')
    L.append('|:---|:---|---:|---:|---:|---:|---:|---:|---:|')
    scheme_cols = [('random_test', 'test', 'random'), ('trajectory_test', 'test', 'trajectory'),
                   ('cycle_test', 'test', 'cycle'), ('intersection_test', 'test', 'intersection')]
    for col, val, name in scheme_cols:
        sub = df[df[col] == val]
        for model in MODELS:
            m = metric(sub, model)
            L.append('| %s-test | %s | %d | %.4f | %.4f | %+.4f | %.3f | %.2f | %d |' % (
                name, MODEL_LABEL[model], m['n'], m['mae'], m['rmse'], m['bias'],
                m['p99_abs'], m['max_abs'], m['err_gt_10s']))
    L.append('\n## 3. 分站点（全部 150,677 行）\n')
    L.append('| 站点 | n | IDM MAE | IDM RMSE | FVDM MAE | FVDM RMSE | ResNet MAE | ResNet RMSE |')
    L.append('|:---|---:|---:|---:|---:|---:|---:|---:|')
    for site, g in df.groupby('site'):
        vals = []
        for model in MODELS:
            m = metric(g, model)
            vals += ['%.4f' % m['mae'], '%.4f' % m['rmse']]
        L.append('| %s | %d | %s |' % (site, len(g), ' | '.join(vals)))
    L.append('\n## 4. 分车道（全部站点）\n')
    L.append('| lane | n | IDM MAE / RMSE | FVDM MAE / RMSE | ResNet MAE / RMSE |')
    L.append('|:---|---:|:---|:---|:---|')
    for lane, g in df.groupby('lane'):
        parts = []
        for model in MODELS:
            m = metric(g, model)
            parts.append('%.4f / %.4f' % (m['mae'], m['rmse']))
        L.append('| L%d | %d | %s |' % (lane, len(g), ' | '.join(parts)))
    L.append('\n## 5. 条件分层（全部站点，ResNet / IDM / FVDM MAE·RMSE）\n')
    for dim, col in [('队列长度 queued_vehicles', 'queue_len'),
                     ('主车距停止线(m)', 'target_position_bin'),
                     ('剩余红灯(s)', 'remaining_red_bin'),
                     ('目标消失时间(s)', 'ttv_bin')]:
        L.append('### %s\n' % dim)
        L.append('| 组 | n | ResNet MAE / RMSE | IDM MAE / RMSE | FVDM MAE / RMSE |')
        L.append('|:---|---:|:---|:---|:---|')
        order = sorted(df[col].dropna().unique().tolist(), key=lambda x: str(x))
        for key in order:
            g = df[df[col] == key]
            parts = []
            for model in ['resnet', 'idm', 'fvdm']:
                m = metric(g, model)
                parts.append('%.4f / %.4f' % (m['mae'], m['rmse']))
            L.append('| %s | %d | %s |' % (key, len(g), ' | '.join(parts)))
        L.append('')
    L.append('## 6. 长尾分析\n')
    L.append('### 6.1 误差阈值与 Top-k 贡献\n')
    L.append('| 模型 | >5s | >10s | >20s | >30s | P99 | Max | Top1% 绝对误差占比 | Top1% MSE 占比 | Top0.5% 绝对误差占比 |')
    L.append('|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for model in MODELS:
        m = metrics['overall'][model]
        lt = pd.DataFrame(lt_rows)
        r1 = lt[(lt['model'] == model) & (lt['top_pct'] == 1)].iloc[0]
        r05 = lt[(lt['model'] == model) & (lt['top_pct'] == 0.5)].iloc[0]
        L.append('| %s | %d | %d | %d | %d | %.3f | %.2f | %.2f%% | %.2f%% | %.2f%% |' % (
            MODEL_LABEL[model], m['err_gt_5s'], m['err_gt_10s'], m['err_gt_20s'], m['err_gt_30s'],
            m['p99_abs'], m['max_abs'], r1['abs_err_share'] * 100, r1['mse_share'] * 100,
            r05['abs_err_share'] * 100))
    L.append('\n### 6.2 最差样本（各模型 Top5）\n')
    for model in MODELS:
        L.append('**%s**\n' % MODEL_LABEL[model])
        w = worst_rows[MODELS.index(model)].head(5)
        L.append('| row_id | site | lane | queue_len | dist_stop(m) | red(s) | ttv(s) | pred(s) | err(s) |')
        L.append('|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|')
        for _, r in w.iterrows():
            L.append('| %d | %s | L%d | %d | %.2f | %.1f | %.2f | %.2f | %+.2f |' % (
                r['row_id'], r['site'], r['lane'], r['queue_len'],
                r['main_distance_to_stop_m'], r['redLightRemainingTime'] / 30.0,
                r['y_true_s'], r['y_pred_s'], r['err_s']))
        L.append('')
    L.append('### 6.3 长尾结构观察\n')
    for model in MODELS:
        m = metrics['overall'][model]
        L.append('- %s：Top1%% 样本贡献 %.1f%% 的绝对误差、%.1f%% 的 MSE；P99=%.3fs，Max=%.2fs；预测≥119.5s 超时样本 %d 条，负预测 %d 条。' % (
            MODEL_LABEL[model], m['top1pct_abs_share'] * 100, m['top1pct_mse_share'] * 100,
            m['p99_abs'], m['max_abs'], m['pred_ge_119p5'], m['pred_negative']))
    with open(os.path.join(OUT_DIR, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('WROTE', OUT_DIR)
    print('\n'.join(L[:60]))


if __name__ == '__main__':
    main()
