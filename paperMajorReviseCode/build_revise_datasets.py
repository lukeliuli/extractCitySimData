# -*- coding: utf-8 -*-
"""
build_revise_datasets.py

applsci-4751113 大修数据集重建脚本。

输入（相对当前目录，可用环境变量覆盖）：
  1) ../trainsamples_lane_5_6_7.csv                      原始论文数据集（20437 行，51 列）
  2) ../../CitySimDataEnhance/l1_out/lane_signal_state.csv  修订后的相位状态表（9000 帧 × 车道，0=绿含黄，1=红含全红）
  3) ../../CitySimDataEnhance/IntersectionA-01.csv       原始轨迹（仅读取 frameNum/carId/laneId 用于轨迹级切分）

输出（本目录下 datasets/）：
  - trainsamples_lane_5_6_7_revphase.csv          原始 51 列 + row_id，仅 redLightRemainingTime 用修订相位重算
  - trainsamples_lane_5_6_7_revphase_filtered.csv 按规则过滤（queued 1..5、ttv<=900、ttv>=redTime、redTime>0）后的样本
  - phase_features_lanes567.csv                   (frameNum,lane) 粒度的修订相位特征（含未来 1..10s 红灯）
  - phase_intervals_lanes567.csv                  修订相位红/绿区间
  - sample_conditions.csv                         每个原始样本的轨迹 ID/信号周期 ID/条件分箱/两套互斥划分
  - miss_rand1.csv / miss_rand2.csv / miss_consec2.csv / miss_density.csv / miss_persistent.csv
                                                  感知丢失场景数据集（在原 51 列上做槽位遮挡，附 scenario/undetected_count/row_id）
  - split_trajectory_disjoint.csv                 按轨迹互斥的 train/val/test 划分（trajectory 级）
  - split_signalcycle_disjoint.csv                按信号周期互斥的 train/val/test 划分
  - build_summary.json                            全部统计（供 1+数据优化增强.md 引用）
"""
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENH = os.path.join(os.path.dirname(ROOT), 'CitySimDataEnhance')

ORIG_CSV = os.environ.get('ORIG_CSV', os.path.join(ROOT, 'trainsamples_lane_5_6_7.csv'))
STATE_CSV = os.environ.get('STATE_CSV', os.path.join(ENH, 'l1_out', 'lane_signal_state.csv'))
RAW_CSV = os.environ.get('RAW_CSV', os.path.join(ENH, 'IntersectionA-01.csv'))
OUT_DIR = os.path.join(HERE, 'datasets')
os.makedirs(OUT_DIR, exist_ok=True)

FPS = 30
LANES = [5, 6, 7]
LANE_POS_MAP = {5: 53.05, 6: 53.13, 7: 53.30}
N_SLOT = 20


def out(name):
    return os.path.join(OUT_DIR, name)


# ---------------------------------------------------------------- phase utils
def state_segments(state):
    """返回 [(start, end_exclusive, state), ...]"""
    x = np.asarray(state).astype(np.int8)
    ch = np.r_[0, np.flatnonzero(np.diff(x) != 0) + 1, len(x)]
    return [(int(ch[i]), int(ch[i + 1]), int(x[ch[i]])) for i in range(len(ch) - 1)]


def build_phase_tables(state_df):
    state_df.columns = [c.strip().lower() for c in state_df.columns]
    frames = state_df['frame'].astype(int).to_numpy()
    per_lane = {}
    interval_rows = []
    phase_rows = []
    for lane in LANES:
        col = f'lane{lane}'
        if col not in state_df.columns:
            raise KeyError(f'{STATE_CSV} 缺少列 {col}')
        s = state_df[col].astype(np.int8).to_numpy()
        segs = state_segments(s)
        seg_idx = np.zeros(len(s), dtype=np.int32)
        elapsed = np.zeros(len(s), dtype=np.int32)
        remain = np.zeros(len(s), dtype=np.int32)
        dur = np.zeros(len(s), dtype=np.int32)
        for k, (a, b, st) in enumerate(segs):
            seg_idx[a:b] = k
            elapsed[a:b] = np.arange(b - a, dtype=np.int32)
            remain[a:b] = b - np.arange(a, b, dtype=np.int32)  # 到红灯结束（下一绿灯帧 b）还剩的帧数，最后红灯帧=1
            dur[a:b] = b - a
            interval_rows.append({
                'lane': lane, 'state': 'red' if st == 1 else 'green',
                'start_frame': a, 'end_frame': b,
                'start_s': round(a / FPS, 3), 'end_s': round(b / FPS, 3),
                'dur_s': round((b - a) / FPS, 3),
            })
        # 周期：以绿灯起点为锚点（0=绿含黄）
        green_starts = [a for (a, b, st) in segs if st == 0 and a > 0]
        if len(green_starts) >= 2:
            cycle_frames = int(np.median(np.diff(green_starts)))
            anchor = green_starts[0]
        else:
            cycle_frames = int(len(s))
            anchor = 0
        cycle_id = np.floor((np.arange(len(s)) - anchor) / max(cycle_frames, 1)).astype(int)
        cycle_len = np.full(len(s), cycle_frames, dtype=np.int32)
        # 未来 1..10 s 真实红灯指示
        future = np.zeros((len(s), 10), dtype=np.int8)
        for t in range(1, 11):
            idx = np.minimum(np.arange(len(s)) + int(round(FPS * t)), len(s) - 1)
            future[:, t - 1] = s[idx]
        per_lane[lane] = dict(state=s, seg_idx=seg_idx, elapsed=elapsed,
                              remain=remain, dur=dur, cycle_id=cycle_id,
                              cycle_frames=cycle_frames, future=future, segs=segs)
        for f in range(len(s)):
            row = {
                'frameNum': int(frames[f]) if f < len(frames) else int(f),
                'lane': lane,
                'is_red': int(s[f]),
                'elapsed_frames': int(elapsed[f]),
                'remaining_frames': int(remain[f]),
                'cur_segment_frames': int(dur[f]),
                'cycle_frames': int(cycle_frames),
                'cycle_id': int(cycle_id[f]),
            }
            for t in range(1, 11):
                row[f'red_future_{t}s'] = int(future[f, t - 1])
            phase_rows.append(row)
    phase_df = pd.DataFrame(phase_rows)
    intervals_df = pd.DataFrame(interval_rows)
    return per_lane, phase_df, intervals_df


# ---------------------------------------------------------------- queue utils
def compute_queue(raw_pos, lane_values, main_raw_pos):
    """按模型特有的 bug 修补（pos = inter - raw，仅对 >0 槽）后，统计主车前方排队槽。"""
    inter = np.array([LANE_POS_MAP[int(l)] if pd.notna(l) else np.nan for l in lane_values], dtype=float)
    pos_corr = np.where(raw_pos > 0, inter[:, None] - raw_pos, -1.0)
    main_corr = inter - main_raw_pos
    ahead = (pos_corr >= 0) & (pos_corr > main_corr[:, None])
    return ahead  # bool (N,20)


def apply_removals(orig_df, remove_lists, meta_cols):
    """remove_lists: 每行要删除的槽位下标列表（按原始槽位下标）。返回修改后的 DataFrame。"""
    pos_cols = [f'car_position_{i}' for i in range(N_SLOT)]
    spd_cols = [f'car_speed_{i}' for i in range(N_SLOT)]
    P = orig_df[pos_cols].to_numpy(float).copy()
    S = orig_df[spd_cols].to_numpy(float).copy()
    outP = np.full_like(P, -1.0)
    outS = np.full_like(S, -1.0)
    for i, rem in enumerate(remove_lists):
        keep = np.ones(N_SLOT, dtype=bool)
        if rem:
            keep[list(rem)] = False
        vals_p = P[i][keep]
        vals_s = S[i][keep]
        outP[i, :len(vals_p)] = vals_p
        outS[i, :len(vals_s)] = vals_s
    df = orig_df.copy()
    df[pos_cols] = outP
    df[spd_cols] = outS
    for k, v in meta_cols.items():
        df[k] = v
    return df


# ---------------------------------------------------------------- trajectories
def build_trajectory_map(raw_csv, df):
    """读 raw 轨迹，按 carId 在帧间隔 >5 处切段，返回每个样本行的 trajectory_id。"""
    raw = pd.read_csv(raw_csv, usecols=['frameNum', 'carId', 'laneId'])
    raw = raw.sort_values(['carId', 'frameNum'], kind='stable')
    segs = {}
    tid = 0
    for cid, g in raw.groupby('carId', sort=True):
        fr = g['frameNum'].to_numpy(np.int64)
        ln = g['laneId'].to_numpy()
        br = np.flatnonzero(np.diff(fr) > 5)
        starts = np.r_[0, br + 1]
        ends = np.r_[br, len(fr) - 1]
        arr = []
        for s, e in zip(starts, ends):
            # 以段内出现最多的 laneId 作为段车道
            lanes_seg, cnt = np.unique(ln[s:e + 1], return_counts=True)
            lane_main = int(lanes_seg[np.argmax(cnt)])
            arr.append((int(fr[s]), int(fr[e]), lane_main, tid))
            tid += 1
        segs[int(cid)] = arr

    traj = np.full(len(df), -1, dtype=np.int64)
    traj_lane = np.full(len(df), -1, dtype=np.int64)
    for i, (cid, f, ln) in enumerate(zip(df['carID'].astype(int).to_numpy(),
                                         df['frameNum'].astype(int).to_numpy(),
                                         df['lane'].astype(int).to_numpy())):
        cand = [a for a in segs.get(cid, []) if a[0] <= f <= a[1]]
        if not cand:
            continue
        if len(cand) > 1:
            same = [a for a in cand if a[2] == ln]
            if len(same) == 1:
                cand = same
        traj[i] = cand[0][3]
        traj_lane[i] = cand[0][2]
    return traj, tid, segs


def main():
    rng = np.random.default_rng(42)

    orig = pd.read_csv(ORIG_CSV)
    n = len(orig)
    orig['row_id'] = np.arange(n, dtype=np.int64)
    base_cols = [c for c in orig.columns if c != 'row_id']

    state_df = pd.read_csv(STATE_CSV)
    per_lane, phase_df, intervals_df = build_phase_tables(state_df)
    phase_df.to_csv(out('phase_features_lanes567.csv'), index=False, encoding='utf-8-sig')
    intervals_df.to_csv(out('phase_intervals_lanes567.csv'), index=False, encoding='utf-8-sig')

    lane_arr = orig['lane'].astype(int).to_numpy()
    frame_arr = orig['frameNum'].astype(int).to_numpy()
    # 仅保留 lanes 5/6/7（原数据集本来就只有这三条）
    assert set(np.unique(lane_arr)).issubset(set(LANES)), np.unique(lane_arr)

    is_red = np.zeros(n, dtype=np.int8)
    remain_rev = np.zeros(n, dtype=np.int32)
    elapsed_rev = np.zeros(n, dtype=np.int32)
    dur_rev = np.zeros(n, dtype=np.int32)
    cycle_id = np.zeros(n, dtype=np.int32)
    cycle_frames = np.zeros(n, dtype=np.int32)
    for lane in LANES:
        m = lane_arr == lane
        f = frame_arr[m]
        P = per_lane[lane]
        is_red[m] = P['state'][f]
        remain_rev[m] = P['remain'][f]
        elapsed_rev[m] = P['elapsed'][f]
        dur_rev[m] = P['dur'][f]
        cycle_id[m] = P['cycle_id'][f]
        cycle_frames[m] = P['cycle_frames']

    # 修订相位重算 redLightRemainingTime：红灯时 = 到当前红灯区间结束的剩余帧数；绿灯时 = 0
    rev = orig[base_cols].copy()
    rev['redLightRemainingTime'] = np.where(is_red == 1, remain_rev, 0).astype(np.int64)
    rev['row_id'] = orig['row_id'].to_numpy()
    rev.to_csv(out('trainsamples_lane_5_6_7_revphase.csv'), index=False, encoding='utf-8-sig')

    # ---- 计算原始/修订下的排队数与过滤结果（与 model9idm/w99/fvdm 的过滤逻辑一致）
    P_raw = orig[[f'car_position_{i}' for i in range(N_SLOT)]].to_numpy(float)
    main_raw = orig['car_position'].to_numpy(float)
    ahead = compute_queue(P_raw, orig['lane'].to_numpy(), main_raw)
    queued = ahead.sum(axis=1).astype(np.int32)
    ttv = orig['time_to_vanish'].to_numpy(float)
    red_orig = orig['redLightRemainingTime'].to_numpy(float)
    red_rev = rev['redLightRemainingTime'].to_numpy(float)

    cond_q = (queued > 5) | (queued == 0)
    cond_v = ttv > 30 * 30
    cond_red = red_orig <= 0
    keep_orig = ~(cond_q | cond_v | (ttv < red_orig) | cond_red)
    cond_red_rev = red_rev <= 0
    keep_rev = ~(cond_q | cond_v | (ttv < red_rev) | cond_red_rev)
    rev_f = rev[keep_rev].reset_index(drop=True)
    rev_f.to_csv(out('trainsamples_lane_5_6_7_revphase_filtered.csv'), index=False, encoding='utf-8-sig')

    # ---- 轨迹映射与互斥划分
    traj_id, n_segs, _ = build_trajectory_map(RAW_CSV, orig)
    uniq_traj = np.unique(traj_id[traj_id >= 0])
    perm = rng.permutation(uniq_traj)
    n_tr = max(1, int(round(len(perm) * 0.70)))
    n_va = max(1, int(round(len(perm) * 0.15)))
    if n_tr + n_va >= len(perm):
        n_tr = max(1, len(perm) - 2)
        n_va = 1
    train_traj = set(perm[:n_tr].tolist())
    val_traj = set(perm[n_tr:n_tr + n_va].tolist())
    test_traj = set(perm[n_tr + n_va:].tolist())
    split_traj = np.array(['train' if t in train_traj else ('val' if t in val_traj else 'test')
                           for t in traj_id], dtype=object)
    split_traj[traj_id < 0] = 'unassigned'

    # ---- 周期互斥划分：按 cycle_id（同一车道按绿灯起点折叠）
    #   train = cycle 0, val = cycle -1, test = cycle 1；其余（如周期更后的）归 test
    split_cycle = np.where(cycle_id == 0, 'train', np.where(cycle_id == -1, 'val', 'test'))

    # ---- 条件分箱
    def qbin(q):
        return pd.cut(q, bins=[-0.5, 0.5, 1.5, 2.5, 3.5, 99], labels=['0', '1', '2', '3', '4+'])

    main_corr = np.array([LANE_POS_MAP[int(l)] for l in orig['lane']], dtype=float) - main_raw
    dist_stop = main_raw  # 原始 car_position 即主车距停止线的距离
    pos_bin = pd.qcut(pd.Series(main_corr), q=4, labels=False, duplicates='drop') if n > 0 else None
    main_pos_cat = pd.cut(main_corr, bins=[-1, 10, 20, 30, 40, 100],
                          labels=['<10m', '10-20m', '20-30m', '30-40m', '>=40m'])
    # 目标车在队列中的相对位置（主车前方排队数）用 queued
    rem_bin = pd.cut(pd.Series(np.where(is_red == 1, remain_rev / FPS, 0.0)),
                     bins=[-0.01, 0.0, 5, 10, 20, 1e4],
                     labels=['0(green)', '(0,5]s', '(5,10]s', '(10,20]s', '>20s'])

    cond = pd.DataFrame({
        'row_id': orig['row_id'].to_numpy(),
        'carID': orig['carID'].to_numpy(),
        'lane': orig['lane'].to_numpy(),
        'frameNum': orig['frameNum'].to_numpy(),
        'trajectory_id': traj_id,
        'cycle_id': cycle_id,
        'cycle_frames': cycle_frames,
        'trajectory_frame_span': None,
        'queue_len': queued,
        'queue_len_bin': qbin(queued).astype(str),
        'main_car_position_m': main_corr,
        'main_position_bin': pos_bin,
        'target_position_bin': main_pos_cat.astype(str),
        'revised_is_red': is_red,
        'remaining_red_frames': np.where(is_red == 1, remain_rev, 0),
        'remaining_red_s': np.round(np.where(is_red == 1, remain_rev / FPS, 0.0), 3),
        'remaining_red_bin': rem_bin.astype(str),
        'in_orig_filtered': keep_orig.astype(int),
        'in_rev_filtered': keep_rev.astype(int),
        'split_trajectory': split_traj,
        'split_cycle': split_cycle,
        'undetected_count': 0,
    })
    # trajectory 长度（帧跨度）
    tmap = {}
    for t in uniq_traj:
        idx = np.flatnonzero(traj_id == t)
        tmap[int(t)] = int(orig['frameNum'].iloc[idx].max() - orig['frameNum'].iloc[idx].min() + 1)
    cond['trajectory_frame_span'] = [tmap.get(int(t), 0) for t in traj_id]
    cond.to_csv(out('sample_conditions.csv'), index=False, encoding='utf-8-sig')

    split_traj_df = (cond.groupby('trajectory_id')
                     .agg(lane=('lane', 'first'),
                          n_samples=('row_id', 'size'),
                          frame_min=('frameNum', 'min'),
                          frame_max=('frameNum', 'max'),
                          split=('split_trajectory', 'first'))
                     .reset_index())
    split_traj_df.to_csv(out('split_trajectory_disjoint.csv'), index=False, encoding='utf-8-sig')

    cyc_df = cond.groupby(['lane', 'cycle_id', 'split_cycle']).agg(
        frame_min=('frameNum', 'min'), frame_max=('frameNum', 'max'),
        n_samples=('row_id', 'size')).reset_index()
    cyc_df.to_csv(out('split_signalcycle_disjoint.csv'), index=False, encoding='utf-8-sig')

    # ---- 感知丢失场景（所有场景共用原始行序；写入原始 51 列 + row_id + scenario + undetected_count）
    def write_scenario(name, rows_idx, removes, counts):
        df_sc = apply_removals(rev.iloc[rows_idx][base_cols].reset_index(drop=True), removes,
                               {'row_id': orig['row_id'].to_numpy()[rows_idx],
                                'scenario': name,
                                'undetected_count': counts})
        df_sc.to_csv(out(f'{name}.csv'), index=False, encoding='utf-8-sig')
        return len(df_sc)

    # 每行可删槽位：按队列中位置排序（ahead 的槽位按原始槽位下标升序）
    def queue_indices(i):
        return np.flatnonzero(ahead[i]).tolist()

    # rand1: 随机删 1 辆；要求删后前方至少还剩 1 辆（queued>=2）
    rows, rems, cnts = [], [], []
    for i in np.flatnonzero(queued >= 2):
        qidx = queue_indices(i)
        j = int(rng.integers(0, len(qidx)))
        rows.append(i); rems.append([qidx[j]]); cnts.append(1)
    n_rand1 = write_scenario('miss_rand1', np.array(rows), rems, cnts)

    # rand2: 随机删 2 辆；queued>=3 才删后仍剩 >=1
    rows, rems, cnts = [], [], []
    for i in np.flatnonzero(queued >= 3):
        qidx = queue_indices(i)
        pick = rng.choice(len(qidx), size=2, replace=False)
        rows.append(i); rems.append([qidx[k] for k in np.sort(pick)]); cnts.append(2)
    n_rand2 = write_scenario('miss_rand2', np.array(rows), rems, cnts)

    # consec2: 连续删 2 辆（队列中相邻），queued>=3
    rows, rems, cnts = [], [], []
    for i in np.flatnonzero(queued >= 3):
        qidx = queue_indices(i)
        s = int(rng.integers(0, len(qidx) - 1))
        rows.append(i); rems.append([qidx[s], qidx[s + 1]]); cnts.append(2)
    n_consec2 = write_scenario('miss_consec2', np.array(rows), rems, cnts)

    # density/occlusion: 删除队尾连续 ceil(队列数/2) 辆（高排队密度遮挡更重），queued>=2
    rows, rems, cnts = [], [], []
    for i in np.flatnonzero(queued >= 2):
        qidx = queue_indices(i)
        k = int(np.ceil(len(qidx) / 2.0))
        k = min(k, len(qidx) - 1)  # 至少保留 1 辆在前方
        # 选连续 k 辆（从队列尾端/靠近主车的一端开始）
        start = len(qidx) - k
        rows.append(i); rems.append([qidx[j] for j in range(start, len(qidx))]); cnts.append(k)
    n_density = write_scenario('miss_density', np.array(rows), rems, cnts)

    # persistent: 同一轨迹持续丢失同一“队列序位”车辆（跨帧相关丢失）
    rows, rems, cnts = [], [], []
    # 每个轨迹：取该轨迹内出现最多的 queued 数，若 queued>=2 选一个 rank；否则 rank=0
    for t in uniq_traj:
        idx = np.flatnonzero((traj_id == t) & (queued >= 2))
        if len(idx) == 0:
            continue
        # rank 以队列中从后往前数？这里用 0：最靠近主车前方的第 1 辆被持续漏检
        rank = 0
        for i in idx:
            qidx = queue_indices(i)
            if rank < len(qidx) and len(qidx) >= 2:
                rows.append(int(i)); rems.append([qidx[rank]]); cnts.append(1)
    n_persist = write_scenario('miss_persistent', np.array(rows), rems, cnts)

    # ---- summary
    def desc(a):
        a = np.asarray(a, dtype=float)
        return dict(min=float(np.min(a)), p50=float(np.median(a)), mean=float(np.mean(a)),
                    max=float(np.max(a)))

    summary = {
        'original_csv': ORIG_CSV,
        'state_csv': STATE_CSV,
        'raw_csv': RAW_CSV,
        'original_rows': int(n),
        'original_cols': int(orig.shape[1] - 1),
        'lanes': LANES,
        'phase': {
            'red_remaining_original': desc(red_orig),
            'red_remaining_revised': desc(red_rev),
            'delta_revised_minus_original': desc(red_rev - red_orig),
            'corr_original_vs_revised': float(np.corrcoef(red_orig, red_rev)[0, 1]),
            'revised_red_rows': int((is_red == 1).sum()),
            'revised_green_rows_set_zero': int((is_red == 0).sum()),
            'cycle_frames': {int(l): int(per_lane[l]['cycle_frames']) for l in LANES},
            'intervals': intervals_df.to_dict('records'),
        },
        'filters': {
            'queue_len_distribution': {str(int(k)): int(v) for k, v in pd.Series(queued).value_counts().sort_index().items()},
            'orig_kept': int(keep_orig.sum()),
            'rev_kept': int(keep_rev.sum()),
            'kept_both': int((keep_orig & keep_rev).sum()),
            'added_by_revision': int((keep_rev & ~keep_orig).sum()),
            'removed_by_revision': int((~keep_rev & keep_orig).sum()),
            'orig_red_removed': int((ttv < red_orig).sum()),
            'rev_red_removed': int((ttv < red_rev).sum()),
        },
        'trajectories': {
            'n_raw_segments': int(n_segs),
            'n_sample_trajectories': int(len(uniq_traj)),
            'unassigned_rows': int((traj_id < 0).sum()),
            'split_counts_rows': {s: int((split_traj == s).sum()) for s in ['train', 'val', 'test', 'unassigned']},
            'split_counts_trajectories': {'train': len(train_traj), 'val': len(val_traj), 'test': len(test_traj)},
        },
        'cycle_split': {str(k): int(v) for k, v in pd.Series(split_cycle).value_counts().items()},
        'cycle_id_counts': {str(k): int(v) for k, v in pd.Series(cycle_id).value_counts().sort_index().items()},
        'scenarios': {
            'miss_rand1': int(n_rand1), 'miss_rand2': int(n_rand2), 'miss_consec2': int(n_consec2),
            'miss_density': int(n_density), 'miss_persistent': int(n_persist),
        },
        'condition_strata': {
            'queue_len_bin': cond['queue_len_bin'].value_counts().to_dict(),
            'target_position_bin': cond['target_position_bin'].value_counts().to_dict(),
            'remaining_red_bin': cond['remaining_red_bin'].value_counts().to_dict(),
        },
        'outputs': sorted(os.listdir(OUT_DIR)),
    }
    with open(os.path.join(HERE, 'build_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
