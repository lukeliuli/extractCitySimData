# -*- coding: utf-8 -*-
"""
build_full_multisite_datasets.py

基于 A01–A12（现有 10 站：A01/A02/A03/A05/A07/A08/A09/A10/A11/A12）原始轨迹 +
v4 相位表（A01 基准 + phase_v4/Axx；含 A11/A12 人工审核修正），生成
本项目（排队车辆过停止线消失时间预测）适配的多站 train/val/test 数据库。

数据口径与现有 A01 数据集完全一致（build_straight_lane_augment.py / build_revise_datasets.py）：
  - 样本车道：纯直行入车道 L5/6/7/22/23/24（与当前 IDM/FVDM/ResNet-MLP 的 LANE_POS_MAP 兼容）
  - 仅红灯帧（v4 状态=1）；redLightRemainingTime = 红灯区间结束帧 − frameNum
  - car_position / car_position_i = 沿车道投影到停止线的距离（米，越小越靠近停止线）
  - car_position_i / car_speed_i 按距停止线升序排列，最多 20 槽，空槽 -1
  - time_to_vanish = 该车在本车道最后出现帧 − 当前帧
  - 过滤：queued_vehicles ∈ [1,5]、time_to_vanish ≤ 900、time_to_vanish ≥ redLightRemainingTime、
    redLightRemainingTime > 0、无 NaN

面向审稿意见（R1.1/R2.6）的划分：
  - random         : 行级 60/20/20（random_state=42，与现有模型默认划分口径一致）
  - trajectory     : 按 (site, carID) 车辆轨迹组 60/20/20（同一轨迹不跨集合）
  - cycle          : 按 (site, lane, cycle_id) 信号周期组 60/20/20（同一周期不跨集合）
  - intersection   : 按整站互斥 60/20/20（6 训练站 / 2 验证站 / 2 测试站），用于跨交叉口外部验证

输出目录：datasets/full_multisite_v4/
  - full_multisite_straight_v4_filtered.csv   全部站点过滤后样本（含划分与元数据列）
  - splits/<scheme>/{train,val,test}.csv       各划分方案 train/val/test
  - sample_conditions_full.csv                条件元数据（队列/位置/剩余红灯/划分）
  - dataset_summary.json                      统计与校验
"""
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENH = os.path.join(os.path.dirname(ROOT), 'CitySimDataEnhance')
SRC_DIR = os.environ.get('SRC_DIR', r'E:\myData\Intersection A')
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(HERE, 'datasets', 'full_multisite_v4'))
GEO_CSV = os.environ.get('GEO_CSV', os.path.join(ENH, 'output_lane_time_features', 'lane_geometry.csv'))

SITES = ['A01', 'A02', 'A03', 'A05', 'A07', 'A08', 'A09', 'A10', 'A11', 'A12']
LANES = [5, 6, 7, 22, 23, 24]
N_SLOT = 20
FPS = 30
FT_TO_M = 0.3048
MPH_TO_MPS = 0.44704
MAX_TTV_FRAMES = 900

BASE_COLS = (
    ['carID', 'lane', 'frameNum', 'car_position', 'car_speed', 'redLightRemainingTime']
    + [f'car_position_{i}' for i in range(N_SLOT)]
    + [f'car_speed_{i}' for i in range(N_SLOT)]
    + ['laneMaxSpeed', 'laneAvgSpeed', 'maxAcceleration', 'time_to_vanish', 'min_speed']
)


def state_path(site):
    if site == 'A01':
        return os.path.join(ENH, 'l1_out', 'lane_signal_state_v4.csv')
    return os.path.join(ENH, 'l1_out', 'phase_v4', site, 'lane_signal_state_v4.csv')


def raw_path(site):
    return os.path.join(SRC_DIR, 'IntersectionA-%s.csv' % site[1:])


def red_remaining_lookup(state):
    """每一帧到当前红灯结束的剩余帧数（绿灯=0；红灯最后帧=1）。"""
    x = np.asarray(state).astype(np.int8)
    rem = np.zeros(len(x), dtype=np.int32)
    ch = np.r_[0, np.flatnonzero(np.diff(x) != 0) + 1, len(x)]
    for i in range(len(ch) - 1):
        a, b = int(ch[i]), int(ch[i + 1])
        if x[a] == 1:
            rem[a:b] = b - np.arange(a, b, dtype=np.int32)
    return rem


def cycle_ids_by_boundaries(state):
    """以红灯->绿灯的绿灯起点为周期边界编号；首个绿灯前为 -1。"""
    x = np.asarray(state).astype(np.int8)
    bounds = [f for f in range(len(x)) if x[f] == 0 and (f == 0 or x[f - 1] == 1)]
    if not bounds:
        return np.zeros(len(x), dtype=np.int32), 0
    bounds_arr = np.asarray(bounds)
    child = np.searchsorted(bounds_arr, np.arange(len(x)), side='right') - 1
    diffs = np.diff(bounds_arr)
    cycle_frames = int(np.median(diffs)) if len(diffs) else len(x)
    return child.astype(np.int32), cycle_frames


def build_site(site, geo):
    csv_path = raw_path(site)
    raw = pd.read_csv(csv_path, usecols=['frameNum', 'carId', 'laneId', 'carCenterXft',
                                         'carCenterYft', 'speed'])
    n_raw_all = int(len(raw))
    raw = raw[raw['laneId'].isin(LANES)].copy()
    state_df = pd.read_csv(state_path(site))
    state_df.columns = [c.strip().lower() for c in state_df.columns]

    recs = []
    attr = {'site': site, 'raw_rows_all_lanes': n_raw_all}
    per_lane = {}
    for lane in LANES:
        col = f'lane{lane}'
        if col not in state_df.columns:
            per_lane[str(lane)] = {'rows_filtered': 0, 'note': 'no phase column'}
            continue
        st = state_df[col].astype(np.int8).to_numpy()
        rem = red_remaining_lookup(st)
        cyc, cyc_frames = cycle_ids_by_boundaries(st)
        red_set = set(np.flatnonzero(st == 1).tolist())

        g = raw[raw['laneId'] == lane].copy()
        if g.empty:
            per_lane[str(lane)] = {'rows_filtered': 0, 'raw_rows_lane': 0}
            continue
        orig_lane_rows = int(len(g))
        g['x_m'] = g['carCenterXft'].to_numpy(np.float64) * FT_TO_M
        g['y_m'] = g['carCenterYft'].to_numpy(np.float64) * FT_TO_M
        g['v_mps'] = g['speed'].to_numpy(np.float64) * MPH_TO_MPS
        g = g.sort_values(['frameNum', 'carId'])

        sx, sy, ex, ey = [float(geo.loc[lane, c]) for c in ['start_x_m', 'start_y_m', 'end_x_m', 'end_y_m']]
        L = float(geo.loc[lane, 'length_m'])
        ux, uy = (ex - sx) / L, (ey - sy) / L
        g['pos_start'] = (g['x_m'].to_numpy() - sx) * ux + (g['y_m'].to_numpy() - sy) * uy
        g['dist_line'] = L - g['pos_start']

        car_stat = {}
        for cid, c in g.groupby('carId', sort=False):
            c = c.sort_values('frameNum')
            dt_f = c['frameNum'].diff()
            dv_f = c['v_mps'].diff()
            acc = dv_f / dt_f
            car_stat[int(cid)] = dict(
                last=int(c['frameNum'].max()),
                minS=float(c['v_mps'].min()),
                maxS=float(c['v_mps'].max()),
                avgS=float(c['v_mps'].mean()),
                maxA=float(acc.max()) if acc.notna().any() else 0.0,
            )
        cs = pd.DataFrame(car_stat).T
        laneMaxSpeed = float(np.percentile(cs['maxS'], 95))
        laneAvgSpeed = float(np.percentile(cs['avgS'], 50))
        maxAcceleration = float(np.percentile(cs['maxA'], 95))

        # 仅保留有红灯且落在观测范围内的帧
        g = g[g['frameNum'].astype(int).isin(red_set)]
        n_cand = 0
        n_qpass = n_ttvpass = n_redpass = 0
        for frame, fg in g.groupby('frameNum', sort=True):
            frame_i = int(frame)
            if frame_i < 0 or frame_i >= len(st):
                continue
            rt = int(rem[frame_i])
            if rt <= 0:
                continue
            fg = fg.sort_values('dist_line', kind='stable')
            ds = fg['dist_line'].to_numpy(np.float64)[:N_SLOT]
            vs = fg['v_mps'].to_numpy(np.float64)[:N_SLOT]
            cids = fg['carId'].astype(int).to_numpy()[:N_SLOT]
            # 主车按距停止线升序位于第 k 个（前方有 k 辆更近停止线的车）
            for k in range(len(cids)):
                n_cand += 1
                if k < 1 or k > 5:
                    continue
                n_qpass += 1
                cid = int(cids[k])
                if cid not in car_stat:
                    continue
                ttv = int(car_stat[cid]['last'] - frame_i)
                if ttv > MAX_TTV_FRAMES:
                    continue
                n_ttvpass += 1
                if ttv < rt:
                    continue
                n_redpass += 1
                slots_pos = np.full(N_SLOT, -1.0, dtype=np.float64)
                slots_spd = np.full(N_SLOT, -1.0, dtype=np.float64)
                slots_pos[:len(ds)] = ds
                slots_spd[:len(vs)] = vs
                rec = {
                    'carID': cid, 'lane': int(lane), 'frameNum': frame_i,
                    'car_position': float(ds[k]), 'car_speed': float(vs[k]),
                    'redLightRemainingTime': rt,
                    'laneMaxSpeed': laneMaxSpeed,
                    'laneAvgSpeed': laneAvgSpeed,
                    'maxAcceleration': maxAcceleration,
                    'time_to_vanish': ttv,
                    'min_speed': float(car_stat[cid]['minS']),
                    'site': site,
                    'cycle_id_local': int(cyc[frame_i]),
                    'cycle_frames': int(cyc_frames),
                }
                for j in range(N_SLOT):
                    rec[f'car_position_{j}'] = float(slots_pos[j])
                    rec[f'car_speed_{j}'] = float(slots_spd[j])
                recs.append(rec)
        per_lane[str(lane)] = {
            'raw_rows_lane': orig_lane_rows, 'candidate_main_rows': n_cand,
            'queued_pass': n_qpass, 'ttv_le_900_pass': n_ttvpass,
            'ttv_ge_red_pass': n_redpass, 'rows_filtered': int(n_redpass),
            'laneMaxSpeed': laneMaxSpeed, 'laneAvgSpeed': laneAvgSpeed,
            'maxAcceleration': maxAcceleration,
        }
    attr['per_lane'] = per_lane
    return pd.DataFrame(recs), attr


def make_intersection_split(df, seed=42):
    """整站互斥：6 训练站 / 2 验证站 / 2 测试站，枚举组合使行占比最接近 60/20/20。"""
    totals = df.groupby('site').size().to_dict()
    sites = sorted(totals)
    total = float(sum(totals.values()))
    best = None
    for val_sites in itertools.combinations(sites, 2):
        rest = [s for s in sites if s not in val_sites]
        for test_sites in itertools.combinations(rest, 2):
            train_sites = tuple(s for s in rest if s not in test_sites)
            tr = sum(totals[s] for s in train_sites) / total
            va = sum(totals[s] for s in val_sites) / total
            te = sum(totals[s] for s in test_sites) / total
            score = abs(tr - 0.6) + abs(va - 0.2) + abs(te - 0.2)
            key = (round(score, 12), tuple(sorted(val_sites)), tuple(sorted(test_sites)))
            if best is None or key < best[0]:
                best = (key, tuple(sorted(train_sites)), tuple(sorted(val_sites)), tuple(sorted(test_sites)))
    _, train_sites, val_sites, test_sites = best
    mapping = {}
    for s in train_sites:
        mapping[s] = 'train'
    for s in val_sites:
        mapping[s] = 'val'
    for s in test_sites:
        mapping[s] = 'test'
    return df['site'].map(mapping).to_numpy(), dict(train=list(train_sites), val=list(val_sites), test=list(test_sites))


def group_split(keys, seed=42, fracs=(0.6, 0.2, 0.2)):
    """按组键 60/20/20 划分（组内完全一致）。"""
    uniq = np.array(sorted(pd.unique(keys)), dtype=object)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n = len(uniq)
    n_train = int(round(n * fracs[0]))
    n_val = int(round(n * fracs[1]))
    n_train = max(1, min(n_train, n - 2))
    n_val = max(1, min(n_val, n - n_train - 1))
    tr = set(uniq[perm[:n_train]].tolist())
    va = set(uniq[perm[n_train:n_train + n_val]].tolist())
    te = set(uniq[perm[n_train + n_val:]].tolist())
    out = np.array(['train' if k in tr else ('val' if k in va else 'test') for k in keys], dtype=object)
    return out, dict(n_groups=n, n_train_groups=len(tr), n_val_groups=len(va), n_test_groups=len(te))


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    geo = pd.read_csv(GEO_CSV).rename(columns={'laneId': 'lane'}).set_index('lane')

    frames = []
    attrs = {}
    for site in SITES:
        t1 = time.time()
        df_site, attr = build_site(site, geo)
        attrs[site] = attr
        frames.append(df_site)
        print('[%s] rows=%d elapsed=%.1fs lanes=%s' % (
            site, len(df_site), time.time() - t1,
            {k: v.get('rows_filtered', 0) for k, v in attr['per_lane'].items()}), flush=True)

    df = pd.concat(frames, ignore_index=True)
    n = len(df)
    df['row_id'] = np.arange(n, dtype=np.int64)
    df['data_source'] = 'full_v4_' + df['site'].astype(str)
    df['trajectory_uid'] = df['site'].astype(str) + '_' + df['carID'].astype(str)
    df['cycle_uid'] = (df['site'].astype(str) + '_' + df['lane'].astype(str)
                       + '_' + df['cycle_id_local'].astype(str))

    # ---- 四套划分 ----
    idx = np.arange(n)
    _, tmp_idx = train_test_split(idx, test_size=0.4, random_state=42)
    _, test_idx = train_test_split(tmp_idx, test_size=0.5, random_state=42)
    val_idx = np.setdiff1d(tmp_idx, test_idx)
    train_idx = np.setdiff1d(idx, tmp_idx)
    split_random = np.empty(n, dtype=object)
    split_random[train_idx] = 'train'
    split_random[val_idx] = 'val'
    split_random[test_idx] = 'test'

    split_traj, traj_info = group_split(df['trajectory_uid'].to_numpy(), seed=42)
    split_cycle, cycle_info = group_split(df['cycle_uid'].to_numpy(), seed=42)
    split_inter, inter_info = make_intersection_split(df)

    df['split_random'] = split_random
    df['split_trajectory'] = split_traj
    df['split_cycle'] = split_cycle
    df['split_intersection'] = split_inter

    # ---- 基础校验 ----
    assert not df[['car_position', 'car_position_0', 'car_speed_0', 'laneMaxSpeed',
                   'laneAvgSpeed', 'maxAcceleration', 'redLightRemainingTime',
                   'time_to_vanish', 'min_speed']].isna().any().any()

    def split_stats(col):
        out = {}
        for sp in ['train', 'val', 'test']:
            sub = df[df[col] == sp]
            out[sp] = {
                'rows': int(len(sub)),
                'sites': sorted(sub['site'].unique().tolist()),
                'n_sites': int(sub['site'].nunique()),
                'n_trajectories': int(sub['trajectory_uid'].nunique()),
                'n_cycle_groups': int(sub['cycle_uid'].nunique()),
                'n_lanes': int(sub['lane'].nunique()),
            }
        return out

    schemes = ['random', 'trajectory', 'cycle', 'intersection']
    split_cols = {'random': 'split_random', 'trajectory': 'split_trajectory',
                  'cycle': 'split_cycle', 'intersection': 'split_intersection'}

    # ---- 写出数据集 ----
    full_cols = BASE_COLS + ['row_id', 'data_source', 'site', 'trajectory_uid', 'cycle_uid',
                             'cycle_id_local', 'cycle_frames'] + [split_cols[s] for s in schemes]
    full_df = df[full_cols].copy()
    full_df.to_csv(os.path.join(OUT_DIR, 'full_multisite_straight_v4_filtered.csv'),
                   index=False, encoding='utf-8-sig')

    split_out = {}
    for scheme in schemes:
        d = os.path.join(OUT_DIR, 'splits', scheme)
        os.makedirs(d, exist_ok=True)
        col = split_cols[scheme]
        for sp in ['train', 'val', 'test']:
            sub = full_df[full_df[col] == sp].reset_index(drop=True)
            sub.to_csv(os.path.join(d, f'{sp}.csv'), index=False, encoding='utf-8-sig')
            split_out[f'{scheme}/{sp}'] = int(len(sub))

    # 条件元数据（供 R1.1/R1.5 细分分析）
    # 复算 queued：前方车数（car_position_i 更小且 >0 的槽位数）
    P = df[[f'car_position_{i}' for i in range(N_SLOT)]].to_numpy(float)
    main_raw = df['car_position'].to_numpy(float)
    queued = ((P > 0) & (P < main_raw[:, None])).sum(axis=1).astype(np.int32)
    rem_s = df['redLightRemainingTime'].to_numpy(float) / FPS
    ttv_s = df['time_to_vanish'].to_numpy(float) / FPS
    cond = pd.DataFrame({
        'row_id': df['row_id'].to_numpy(),
        'site': df['site'].astype(str).to_numpy(),
        'carID': df['carID'].astype(int).to_numpy(),
        'lane': df['lane'].astype(int).to_numpy(),
        'frameNum': df['frameNum'].astype(int).to_numpy(),
        'trajectory_uid': df['trajectory_uid'].astype(str).to_numpy(),
        'cycle_uid': df['cycle_uid'].astype(str).to_numpy(),
        'queue_len': queued,
        'queue_len_bin': pd.cut(pd.Series(queued), bins=[-0.5, 0.5, 1.5, 2.5, 3.5, 5.5],
                                labels=['0', '1', '2', '3', '4-5']).astype(str),
        'main_distance_to_stop_m': main_raw,
        'target_position_bin': pd.cut(pd.Series(main_raw), bins=[-1, 10, 20, 30, 40, 100],
                                      labels=['<10m', '10-20m', '20-30m', '30-40m', '>=40m']).astype(str),
        'remaining_red_s': np.round(rem_s, 3),
        'remaining_red_bin': pd.cut(pd.Series(rem_s), bins=[-0.01, 0.0, 5, 10, 20, 1e4],
                                    labels=['0(green)', '(0,5]s', '(5,10]s', '(10,20]s', '>20s']).astype(str),
        'time_to_vanish_s': np.round(ttv_s, 3),
        'ttv_bin': pd.cut(pd.Series(ttv_s), bins=[0, 10, 20, 30, 1e4],
                          labels=['(0,10]s', '(10,20]s', '(20,30]s', '>30s']).astype(str),
    })
    for scheme in schemes:
        cond[f'split_{scheme}'] = df[split_cols[scheme]].to_numpy()
    cond.to_csv(os.path.join(OUT_DIR, 'sample_conditions_full.csv'), index=False, encoding='utf-8-sig')

    # ---- A01 对齐校验（与现有 A01 数据集对比）----
    a01_existing = os.path.join(HERE, 'datasets', 'trainsamples_straight_all_revphase_filtered.csv')
    a01_new = df[df['site'] == 'A01']
    a01_check = {'new_rows': int(len(a01_new)),
                 'existing_rows': int(len(pd.read_csv(a01_existing))) if os.path.exists(a01_existing) else None,
                 'new_by_lane': {str(k): int(v) for k, v in a01_new['lane'].value_counts().sort_index().items()}}
    if os.path.exists(a01_existing):
        old = pd.read_csv(a01_existing)
        a01_check['existing_by_lane'] = {str(int(k)): int(v) for k, v in old['lane'].value_counts().sort_index().items()}

    def desc(a):
        a = np.asarray(a, dtype=float)
        return dict(min=float(a.min()), p50=float(np.median(a)), mean=float(a.mean()),
                    p95=float(np.percentile(a, 95)), max=float(a.max()))

    summary = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'sites': SITES,
        'lanes': LANES,
        'rows_total': int(n),
        'trajectories_total': int(df['trajectory_uid'].nunique()),
        'cycles_total': int(df['cycle_uid'].nunique()),
        'rows_by_site': {str(k): int(v) for k, v in df['site'].value_counts().sort_index().items()},
        'rows_by_lane': {str(k): int(v) for k, v in df['lane'].value_counts().sort_index().items()},
        'rows_by_site_lane': {f'{s}_L{l}': int(v) for (s, l), v in df.groupby(['site', 'lane']).size().items()},
        'queue_len_counts': {str(k): int(v) for k, v in pd.Series(queued).value_counts().sort_index().items()},
        'time_to_vanish_s': desc(ttv_s),
        'red_remaining_s': desc(rem_s),
        'main_distance_to_stop_m': desc(main_raw),
        'site_attrs': attrs,
        'splits': {scheme: split_stats(split_cols[scheme]) for scheme in schemes},
        'trajectory_group_info': traj_info,
        'cycle_group_info': cycle_info,
        'intersection_split_sites': inter_info,
        'a01_alignment_check': a01_check,
        'outputs': {k: v for k, v in split_out.items()},
        'elapsed_s': round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, 'dataset_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'site_attrs'}, ensure_ascii=False, indent=2))
    print('OUT_DIR:', OUT_DIR, 'elapsed:', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
