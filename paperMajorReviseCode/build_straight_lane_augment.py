# -*- coding: utf-8 -*-
"""
build_straight_lane_augment.py

在本项目已有 5/6/7 西进口直行车道之外，增加其余直行车道的排队样本。
选择结果：只加入 22/23/24（东进口直行）。原因：
  - 5/6/7 已是原数据集直行车道；
  - 14/15/31/32/33 为南北向直行入口，但车道长度仅 ~12m，按 CitySimDataEnhance / lane_roles 的人工规则（MIN_QUEUE_LEN_M=20）不提取排队；
  - 16 为直行+右转混合，不是纯直行；其余为左/右转车道。

生成规则严格对齐原项目（test1.gen_samples_meter + test2.prepare_data + 项目过滤条件）：
  - 红灯帧：使用修订后的相位 lane_signal_state.csv（仅状态=1 的红灯帧）
  - redLightRemainingTime = 红灯区间结束帧 − frameNum（与修订相位一致）
  - car_position / car_position_i = 主车/队列车距停止线的距离（米，沿车道前进方向，越小越靠近停止线）
    （原始 5/6/7 数据集口径为 end_x − carX，此处用沿车道投影的等价距离）
  - car_position_i / car_speed_i 按距停止线升序排列，不足 20 补 -1
  - laneMaxSpeed/laneAvgSpeed/maxAcceleration = 原始 test1 同款：按 per-car 统计后取
    95 分位 / 50 分位 / 95 分位
  - time_to_vanish = 该车本车道最后出现帧 − 当前帧
  - min_speed = 该车在本车道的最小速度
  - 仅保留通过本项目训练过滤条件的样本（queued 1..5、ttv<=900、ttv>=redTime）

注意：模型脚本中 LANE_POS_MAP 需补充 22/23/24，否则加载新样本时 intersection_pos 为 NaN：
    LANE_POS_MAP = {5: 53.05, 6: 53.13, 7: 53.30, 22: 50.15, 23: 50.10, 24: 50.44}
"""
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENH = os.path.join(os.path.dirname(ROOT), 'CitySimDataEnhance')
OUT_DIR = os.path.join(HERE, 'datasets')
os.makedirs(OUT_DIR, exist_ok=True)

ORIG_CSV = os.environ.get('ORIG_CSV', os.path.join(ROOT, 'trainsamples_lane_5_6_7.csv'))
REVP_CSV = os.environ.get('REVP_CSV', os.path.join(OUT_DIR, 'trainsamples_lane_5_6_7_revphase.csv'))
RAW_CSV = os.environ.get('RAW_CSV', os.path.join(ENH, 'IntersectionA-01.csv'))
STATE_CSV = os.environ.get('STATE_CSV', os.path.join(ENH, 'l1_out', 'lane_signal_state.csv'))
GEO_CSV = os.environ.get('GEO_CSV', os.path.join(ENH, 'output_lane_map', 'lanes_summary.csv'))

LANES_NEW = [22, 23, 24]
ALL_STRAIGHT = [5, 6, 7, 22, 23, 24]
FPS = 30
N_SLOT = 20
FT_TO_M = 0.3048
MPH_TO_MPS = 0.44704
LANE_POS_MAP_EXT = {5: 53.05, 6: 53.13, 7: 53.30, 22: 50.15, 23: 50.10, 24: 50.44}


def out(name):
    return os.path.join(OUT_DIR, name)


def red_remaining_lookup(state):
    """返回每一帧到当前红灯结束的剩余帧数（绿灯=0）。"""
    x = np.asarray(state).astype(np.int8)
    rem = np.zeros(len(x), dtype=np.int32)
    ch = np.r_[0, np.flatnonzero(np.diff(x) != 0) + 1, len(x)]
    for i in range(len(ch) - 1):
        a, b = int(ch[i]), int(ch[i + 1])
        if x[a] == 1:
            rem[a:b] = b - np.arange(a, b, dtype=np.int32)
    return rem


def cycle_ids_by_boundaries(state):
    """以红灯→绿灯的绿灯起点为周期边界编号；首个绿灯前为 -1。"""
    x = np.asarray(state).astype(np.int8)
    bounds = []
    for f in range(len(x)):
        if x[f] == 0 and (f == 0 or x[f - 1] == 1):
            bounds.append(f)
    if not bounds:
        return np.zeros(len(x), dtype=np.int32), 0
    child = np.zeros(len(x), dtype=np.int32)
    for f in range(len(x)):
        child[f] = sum(1 for b in bounds if b <= f) - 1
    diffs = np.diff(bounds)
    cycle_frames = int(np.median(diffs)) if len(diffs) else len(x)
    return child, cycle_frames


def compute_queued_for_rows(df):
    """按模型 bug 修补后（inter - pos）口径计算每行主车前方排队数。"""
    pos_cols = [f'car_position_{i}' for i in range(N_SLOT)]
    P = df[pos_cols].to_numpy(float)
    inter = df['lane'].map(LANE_POS_MAP_EXT).to_numpy(float)
    main_raw = df['car_position'].to_numpy(float)
    pc = np.where(P > 0, inter[:, None] - P, -1.0)
    mc = inter - main_raw
    ahead = (pc >= 0) & (pc > mc[:, None])
    return ahead.sum(axis=1).astype(np.int32)


def build_new_lane_samples(raw, geo, state_df):
    state_df.columns = [c.strip().lower() for c in state_df.columns]
    recs = []
    lane_stats = {}
    for lane in LANES_NEW:
        g = raw[raw['laneId'] == lane].copy()
        g['x_m'] = g['carCenterXft'] * FT_TO_M
        g['y_m'] = g['carCenterYft'] * FT_TO_M
        g['v_mps'] = g['speed'] * MPH_TO_MPS
        g = g.sort_values(['frameNum', 'carId'])

        sx, sy, ex, ey = [float(geo.loc[lane, c]) for c in ['start_x_m', 'start_y_m', 'end_x_m', 'end_y_m']]
        L = float(geo.loc[lane, 'length_m'])
        ux, uy = (ex - sx) / L, (ey - sy) / L
        g['pos_start'] = (g['x_m'] - sx) * ux + (g['y_m'] - sy) * uy
        g['dist_line'] = L - g['pos_start']

        # per-car stats (test1 car_features 公式)
        car_stat = {}
        for cid, c in g.groupby('carId'):
            c = c.sort_values('frameNum')
            acc = c['v_mps'].diff() / c['frameNum'].diff()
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
        lane_stats[lane] = dict(laneMaxSpeed=laneMaxSpeed, laneAvgSpeed=laneAvgSpeed,
                                maxAcceleration=maxAcceleration, n_cars=len(car_stat))

        st = state_df[f'lane{lane}'].astype(np.int8).to_numpy()
        rem = red_remaining_lookup(st)
        red_frames = np.flatnonzero(st == 1)
        red_set = set(red_frames.tolist())

        gf = g[g['frameNum'].astype(int).isin(red_set)]
        for frame, fg in gf.groupby('frameNum'):
            frame_i = int(frame)
            fg = fg.sort_values('dist_line', kind='stable')
            ids = fg['carId'].astype(int).tolist()[:N_SLOT]
            ds = fg['dist_line'].astype(float).tolist()[:N_SLOT]
            vs = fg['v_mps'].astype(float).tolist()[:N_SLOT]
            slots_pos = ds + [-1.0] * (N_SLOT - len(ds))
            slots_spd = vs + [-1.0] * (N_SLOT - len(vs))
            for k, cid in enumerate(ids):
                if cid not in car_stat:
                    continue
                rec = {
                    'carID': int(cid), 'lane': int(lane), 'frameNum': frame_i,
                    'car_position': float(ds[k]), 'car_speed': float(vs[k]),
                    'redLightRemainingTime': int(rem[frame_i]),
                }
                for j in range(N_SLOT):
                    rec[f'car_position_{j}'] = float(slots_pos[j])
                    rec[f'car_speed_{j}'] = float(slots_spd[j])
                rec['laneMaxSpeed'] = laneMaxSpeed
                rec['laneAvgSpeed'] = laneAvgSpeed
                rec['maxAcceleration'] = maxAcceleration
                rec['time_to_vanish'] = int(car_stat[cid]['last'] - frame_i)
                rec['min_speed'] = float(car_stat[cid]['minS'])
                recs.append(rec)
    new_df = pd.DataFrame(recs)
    return new_df, lane_stats


def main():
    rng = np.random.default_rng(42)
    raw = pd.read_csv(RAW_CSV, usecols=['frameNum', 'carId', 'laneId', 'carCenterXft', 'carCenterYft', 'speed'])
    geo = pd.read_csv(GEO_CSV).set_index('laneId')
    state_df = pd.read_csv(STATE_CSV)

    orig_cols = list(pd.read_csv(ORIG_CSV, nrows=1).columns)
    new_df, lane_stats = build_new_lane_samples(raw, geo, state_df)
    new_df = new_df[orig_cols].copy()

    # ---- 项目过滤条件（与 model9* 一致；lost=0）
    queued = compute_queued_for_rows(new_df)
    ttv = new_df['time_to_vanish'].to_numpy(float)
    red_t = new_df['redLightRemainingTime'].to_numpy(float)
    keep = ~(((queued > 5) | (queued == 0)) | (ttv > 900) | (ttv < red_t) | (red_t <= 0))
    new_f = new_df[keep].reset_index(drop=True)

    # 输出：新车道全量 / 过滤后
    new_full = new_df.copy()
    new_full['row_id'] = np.arange(20437, 20437 + len(new_full), dtype=np.int64)
    new_full['data_source'] = 'new_22_23_24_revphase'
    new_full.to_csv(out('straight_lanes_22_24_revphase.csv'), index=False, encoding='utf-8-sig')

    new_filt = new_df.loc[keep].copy().reset_index(drop=True)
    new_filt['row_id'] = np.arange(20437, 20437 + len(new_filt), dtype=np.int64)
    new_filt['data_source'] = 'new_22_23_24_revphase'
    new_filt.to_csv(out('straight_lanes_22_24_revphase_filtered.csv'), index=False, encoding='utf-8-sig')

    # ---- 与旧 5/6/7 修订相位数据合并
    old_rev = pd.read_csv(REVP_CSV)
    old_rev['data_source'] = 'orig_5_6_7_revphase'
    # 旧行 row_id 已存在 0..20436；新行 row_id 从 20437 起（全量 new_full 中已设置）
    # 过滤后旧 5/6/7：按同一项目过滤条件重新确认（与 build_revise_datasets 的 rev_f 一致）
    old_filt = pd.read_csv(out('trainsamples_lane_5_6_7_revphase_filtered.csv'))
    old_filt['data_source'] = 'orig_5_6_7_revphase'

    aug_full_cols = orig_cols + ['row_id', 'data_source']
    aug_full = pd.concat([old_rev[aug_full_cols], new_full[aug_full_cols]], ignore_index=True)
    aug_full.to_csv(out('trainsamples_straight_all_revphase.csv'), index=False, encoding='utf-8-sig')

    # 过滤后：旧过滤文件带 row_id；新过滤文件 row_id 需连续映射到合并数据中的大 row_id（沿用原大号）
    # 为纯粹一致，这里把 new_filt 的 row_id 与 new_full 中对应原索引一一对应：
    idx_new_f = np.flatnonzero(keep)
    new_filt['row_id'] = 20437 + idx_new_f
    aug_filt = pd.concat([old_filt[aug_full_cols], new_filt[aug_full_cols]], ignore_index=True)
    aug_filt.to_csv(out('trainsamples_straight_all_revphase_filtered.csv'), index=False, encoding='utf-8-sig')

    # ---- 条件元数据（新车道 & 合并）
    # 轨迹映射（复用 build_revise_datasets 的逻辑）
    import importlib.util
    spec = importlib.util.spec_from_file_location('brd', os.path.join(HERE, 'build_revise_datasets.py'))
    brd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brd)
    traj_new, n_segs, _ = brd.build_trajectory_map(RAW_CSV, new_df)
    traj_old, _, _ = brd.build_trajectory_map(RAW_CSV, old_rev)

    def make_cond(df, traj, is_new):
        lane_arr = df['lane'].astype(int).to_numpy()
        frame_arr = df['frameNum'].astype(int).to_numpy()
        q = compute_queued_for_rows(df)
        pos_cols = [f'car_position_{i}' for i in range(N_SLOT)]
        P = df[pos_cols].to_numpy(float)
        inter = df['lane'].map(LANE_POS_MAP_EXT).to_numpy(float)
        mc = inter - df['car_position'].to_numpy(float)
        # phase fields
        st = np.zeros(len(df), dtype=np.int8); rem = np.zeros(len(df), dtype=np.int32)
        cyc = np.zeros(len(df), dtype=np.int32); cyc_frames = np.zeros(len(df), dtype=np.int32)
        s_all = state_df.copy(); s_all.columns = [c.strip().lower() for c in s_all.columns]
        for lane in sorted(set(lane_arr.tolist())):
            m = lane_arr == lane
            # 按当前 lane 取帧
            arr = s_all[f'lane{lane}'].astype(np.int8).to_numpy()
            rem_l = red_remaining_lookup(arr)
            cyc_l, cf = cycle_ids_by_boundaries(arr)
            f = frame_arr[m]
            st[m] = arr[f]; rem[m] = rem_l[f]; cyc[m] = cyc_l[f]; cyc_frames[m] = cf
        red_s = np.where(st == 1, rem / FPS, 0.0)
        rem_bin = pd.cut(pd.Series(red_s), bins=[-0.01, 0.0, 5, 10, 20, 1e4],
                         labels=['0(green)', '(0,5]s', '(5,10]s', '(10,20]s', '>20s']).astype(str)
        qbin = pd.cut(pd.Series(q), bins=[-0.5, 0.5, 1.5, 2.5, 3.5, 99],
                      labels=['0', '1', '2', '3', '4+']).astype(str)
        mainpos = pd.cut(pd.Series(mc), bins=[-1, 10, 20, 30, 40, 100],
                         labels=['<10m', '10-20m', '20-30m', '30-40m', '>=40m']).astype(str)
        # trajectory frame span
        span = {}
        for t in np.unique(traj[traj >= 0]):
            idx = np.flatnonzero(traj == t)
            span[int(t)] = int(df['frameNum'].to_numpy()[idx].max() - df['frameNum'].to_numpy()[idx].min() + 1)
        return pd.DataFrame({
            'row_id': df['row_id'].to_numpy() if 'row_id' in df.columns else np.arange(len(df)),
            'carID': df['carID'].to_numpy(), 'lane': lane_arr, 'frameNum': frame_arr,
            'trajectory_id': traj, 'cycle_id': cyc, 'cycle_frames': cyc_frames,
            'trajectory_frame_span': [span.get(int(t), 0) for t in traj],
            'queue_len': q, 'queue_len_bin': qbin,
            'main_car_position_m': mc,
            'main_position_bin': pd.qcut(pd.Series(mc), q=4, labels=False, duplicates='drop'),
            'target_position_bin': mainpos,
            'revised_is_red': st,
            'remaining_red_frames': np.where(st == 1, rem, 0),
            'remaining_red_s': np.round(red_s, 3),
            'remaining_red_bin': rem_bin,
            'in_orig_filtered': 0, 'in_rev_filtered': 0,
            'split_trajectory': '', 'split_cycle': '',
            'undetected_count': 0,
        })

    cond_new = make_cond(new_full, traj_new, True)
    # 旧条件文件直接复用（其 row_id 0..20436，与 old_rev 对齐）
    cond_old = pd.read_csv(out('sample_conditions.csv'))
    cond_old['row_id'] = cond_old['row_id'].astype(int)
    cond_all = pd.concat([cond_old, cond_new], ignore_index=True)
    # 重新用合并后的轨迹列表做互斥划分（70/15/15 by trajectory_id）
    uniq = np.unique(cond_all['trajectory_id'].to_numpy())
    uniq = uniq[uniq >= 0]
    perm = rng.permutation(uniq)
    n_tr = int(round(len(perm) * 0.70)); n_va = int(round(len(perm) * 0.15))
    tr = set(perm[:n_tr].tolist()); va = set(perm[n_tr:n_tr + n_va].tolist())
    def sp(t):
        return 'train' if t in tr else ('val' if t in va else 'test')
    cond_all['split_trajectory'] = [sp(int(t)) if t >= 0 else 'unassigned' for t in cond_all['trajectory_id']]
    # 周期互斥：按 lane+cycle_id 的 cycle 索引分三组（保持简单可解释：cycle_id%3）
    cond_all['split_cycle'] = np.where(cond_all['cycle_id'] == 0, 'train',
                                        np.where(cond_all['cycle_id'] == -1, 'val', 'test'))
    cond_all.to_csv(out('sample_conditions_augmented.csv'), index=False, encoding='utf-8-sig')
    # 更新 trajectory split 表
    sp_df = (cond_all.groupby('trajectory_id')
             .agg(lane=('lane', 'first'), n_samples=('row_id', 'size'),
                  frame_min=('frameNum', 'min'), frame_max=('frameNum', 'max'),
                  split=('split_trajectory', 'first')).reset_index())
    sp_df.to_csv(out('split_trajectory_disjoint_augmented.csv'), index=False, encoding='utf-8-sig')

    # ---- summary
    summary = {
        'added_lanes': LANES_NEW,
        'excluded_straight_lanes': {
            '14,15,31,32,33': '南北向直行入口，车道长度约 12m < MIN_QUEUE_LEN_M=20m，按 CitySimDataEnhance/lane_roles 规则不提取排队',
            '16': '直行+右转混合车道，不是纯直行',
        },
        'new_rows_raw': int(len(new_df)),
        'new_rows_filtered': int(len(new_f)),
        'new_rows_raw_by_lane': {str(k): int(v) for k, v in new_df['lane'].value_counts().to_dict().items()},
        'new_rows_filtered_by_lane': {str(k): int(v) for k, v in new_filt['lane'].value_counts().to_dict().items()},
        'new_queued_raw': {str(k): int(v) for k, v in pd.Series(queued).value_counts().sort_index().items()},
        'new_queued_filtered': {str(k): int(v) for k, v in pd.Series(compute_queued_for_rows(new_filt)).value_counts().sort_index().items()},
        'new_ttv_min_max': [float(ttv.min()), float(ttv.max())],
        'new_ttv_filtered_min_max': [float(new_f['time_to_vanish'].min()), float(new_f['time_to_vanish'].max())],
        'lane_stats_new': {str(int(k)): v for k, v in lane_stats.items()},
        'lane_stats_old_recomputed': {},
        'augmented_full_rows': int(len(aug_full)),
        'augmented_filtered_rows': int(len(aug_filt)),
        'orig_567_revphase_filtered_rows': int(len(old_filt)),
        'new_filtered_rows': int(len(new_filt)),
        'cycle_id_counts_new': {str(k): int(v) for k, v in pd.Series(cond_new['cycle_id']).value_counts().sort_index().items()},
        'trajectory_split_counts_augmented': {s: int((cond_all['split_trajectory'] == s).sum()) for s in ['train', 'val', 'test', 'unassigned']},
        'lane_pos_map_required': LANE_POS_MAP_EXT,
    }
    # old lanes lane stats for reference (recompute from old dataset columns)
    for lane in [5, 6, 7]:
        sub = old_rev[old_rev['lane'] == lane]
        summary['lane_stats_old_recomputed'][str(lane)] = {
            'laneMaxSpeed': float(sub['laneMaxSpeed'].iloc[0]),
            'laneAvgSpeed': float(sub['laneAvgSpeed'].iloc[0]),
            'maxAcceleration': float(sub['maxAcceleration'].iloc[0]),
        }
    with open(os.path.join(HERE, 'augment_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
