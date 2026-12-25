# -*- coding: utf-8 -*-
"""compare_datasets.py

生成“数据集与原始数据的区别对比”统计表：
  datasets/dataset_diff_summary.csv        关键特征的 mean/std/min/p50/max（宽表）
  datasets/dataset_diff_queued.csv         各数据集 queued_vehicles 分布
  datasets/dataset_diff_lanes.csv          各数据集按 lane 行数
  datasets/dataset_diff_slot_occupancy.csv 各数据集槽位占用数分布
  datasets/dataset_diff_rows.csv           各数据集行数 / 过滤情况
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'datasets')
os.makedirs(OUT, exist_ok=True)

LANE_POS_MAP = {5: 53.05, 6: 53.13, 7: 53.30, 22: 50.15, 23: 50.10, 24: 50.44}
N_SLOT = 20
FEATURES = ['car_position', 'car_speed', 'redLightRemainingTime',
            'laneMaxSpeed', 'laneAvgSpeed', 'maxAcceleration',
            'time_to_vanish', 'min_speed']


def queued_count(df, lane_map=LANE_POS_MAP):
    P = df[[f'car_position_{i}' for i in range(N_SLOT)]].to_numpy(float)
    inter = df['lane'].map(lane_map).to_numpy(float)
    main = df['car_position'].to_numpy(float)
    pc = np.where(P > 0, inter[:, None] - P, -1.0)
    mc = inter - main
    return ((pc >= 0) & (pc > mc[:, None])).sum(axis=1).astype(int)


def project_filter(df, lane_map=LANE_POS_MAP):
    q = queued_count(df, lane_map)
    ttv = df['time_to_vanish'].to_numpy(float)
    red = df['redLightRemainingTime'].to_numpy(float)
    keep = ~(((q > 5) | (q == 0)) | (ttv > 900) | (ttv < red))
    return keep, q


def main():
    orig = pd.read_csv(os.path.join(ROOT, 'trainsamples_lane_5_6_7.csv'))
    d = os.path.join(OUT)
    rev = pd.read_csv(os.path.join(d, 'trainsamples_lane_5_6_7_revphase_filtered.csv'))
    newf = pd.read_csv(os.path.join(d, 'straight_lanes_22_24_revphase_filtered.csv'))
    aug = pd.read_csv(os.path.join(d, 'trainsamples_straight_all_revphase_filtered.csv'))
    augfull = pd.read_csv(os.path.join(d, 'trainsamples_straight_all_revphase.csv'))

    keep_orig, q_orig = project_filter(orig)
    origf = orig[keep_orig].reset_index(drop=True)

    sets = {
        'orig_raw': orig,
        'orig_filtered': origf,
        'rev_filtered_567': rev,
        'new_filtered_222324': newf,
        'aug_filtered': aug,
        'aug_full': augfull,
    }

    # ---- rows / basic info
    rows = []
    for name, df in sets.items():
        rows.append({
            'dataset': name, 'rows': len(df),
            'lanes': ','.join(str(int(x)) for x in sorted(df['lane'].dropna().unique())),
            'n_lanes': int(df['lane'].nunique()),
            'columns': df.shape[1],
            'has_row_id': int('row_id' in df.columns),
            'has_data_source': int('data_source' in df.columns),
        })
    pd.DataFrame(rows).to_csv(os.path.join(d, 'dataset_diff_rows.csv'), index=False, encoding='utf-8-sig')

    # ---- feature summary (wide)
    recs = []
    for feat in FEATURES:
        row = {'feature': feat}
        for name, df in sets.items():
            s = df[feat].astype(float)
            row[f'{name}_mean'] = round(float(s.mean()), 3)
            row[f'{name}_std'] = round(float(s.std()), 3)
            row[f'{name}_min'] = round(float(s.min()), 3)
            row[f'{name}_p50'] = round(float(s.median()), 3)
            row[f'{name}_max'] = round(float(s.max()), 3)
        recs.append(row)
    pd.DataFrame(recs).to_csv(os.path.join(d, 'dataset_diff_summary.csv'), index=False, encoding='utf-8-sig')

    # ---- queued distribution
    qrows = []
    for name, df in sets.items():
        if name == 'orig_raw':
            q = q_orig
        else:
            q = queued_count(df)
        vc = pd.Series(q).value_counts().sort_index()
        for k, v in vc.items():
            qrows.append({'dataset': name, 'queued_vehicles': int(k), 'rows': int(v)})
    pd.DataFrame(qrows).to_csv(os.path.join(d, 'dataset_diff_queued.csv'), index=False, encoding='utf-8-sig')

    # ---- lane counts
    lrows = []
    for name, df in sets.items():
        vc = df['lane'].astype(int).value_counts().sort_index()
        for k, v in vc.items():
            lrows.append({'dataset': name, 'lane': int(k), 'rows': int(v)})
    pd.DataFrame(lrows).to_csv(os.path.join(d, 'dataset_diff_lanes.csv'), index=False, encoding='utf-8-sig')

    # ---- slot occupancy (number of occupied slots in car_position_0..19)
    orows = []
    for name, df in sets.items():
        P = df[[f'car_position_{i}' for i in range(N_SLOT)]].to_numpy(float)
        occ = (P >= 0).sum(axis=1)
        vc = pd.Series(occ).value_counts().sort_index()
        for k, v in vc.items():
            orows.append({'dataset': name, 'occupied_slots': int(k), 'rows': int(v)})
    pd.DataFrame(orows).to_csv(os.path.join(d, 'dataset_diff_slot_occupancy.csv'), index=False, encoding='utf-8-sig')

    print('written comparison csvs to', d)


if __name__ == '__main__':
    main()
