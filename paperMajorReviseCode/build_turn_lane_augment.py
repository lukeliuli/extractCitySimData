# -*- coding: utf-8 -*-
"""
build_turn_lane_augment.py

在已有直行车道（5/6/7 + 22/23/24）基础上，按 CitySimDataEnhance/lane_roles.py 规则
加入信号控制转弯车道的等待队列样本。

选道规则：
  - role='in' 且 move='turn'（纯转弯入口，不含 16 的直行+转弯混合）；
  - signal=True（最外侧转弯 8/25/34 不受灯控，不纳入信号配时下的过线时间训练）；
  - 车道长度 >= MIN_QUEUE_LEN_M=20m（12/13/29/30/34 长度约 11~13m，按规则不提取排队）。
满足条件：3、4、20、21（西/东进口信号控制左转入口车道）。
排除：8/25/34（最外侧转弯，lane_roles 标为 signal=False；且 25 无相位列）、
      12/13/29/30（长度 <20m）、16（直行+转弯混合）。

样本公式与过滤条件与 build_straight_lane_augment.py / 原项目一致：
  - 红灯帧：修订相位 l1_out/lane_signal_state.csv（lane3/4/20/21 各自状态列）
  - redLightRemainingTime = 红灯区间结束帧 - frameNum（绿灯=0）
  - car_position / car_position_i = 沿车道投影到停止线的距离（米，越小越靠近停止线）
  - car_position_i / car_speed_i 按距离停止线升序排列，不足 20 槽补 -1
  - laneMaxSpeed/laneAvgSpeed/maxAcceleration：按 per-car 统计后取 P95 / P50 / P95
  - time_to_vanish = 该车本车道最后出现帧 - 当前帧
  - 过滤：queued 1..5、ttv <= 900、ttv >= redLightRemainingTime、redTime > 0、无 NaN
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
RAW_CSV = os.environ.get('RAW_CSV', os.path.join(ENH, 'IntersectionA-01.csv'))
STATE_CSV = os.environ.get('STATE_CSV', os.path.join(ENH, 'l1_out', 'lane_signal_state.csv'))
GEO_CSV = os.environ.get('GEO_CSV', os.path.join(ENH, 'output_lane_map', 'lanes_summary.csv'))

LANES_TURN = [3, 4, 20, 21]
FPS = 30
N_SLOT = 20
FT_TO_M = 0.3048
MPH_TO_MPS = 0.44704


def out(name):
    return os.path.join(OUT_DIR, name)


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


def compute_queued_for_rows(df, lane_pos_map):
    """按模型 bug 修补后的 (inter - pos) 口径计算主车前方排队数。"""
    pos_cols = [f'car_position_{i}' for i in range(N_SLOT)]
    P = df[pos_cols].to_numpy(float)
    inter = df['lane'].map(lane_pos_map).to_numpy(float)
    main_raw = df['car_position'].to_numpy(float)
    pc = np.where(P > 0, inter[:, None] - P, -1.0)
    mc = inter - main_raw
    ahead = (pc >= 0) & (pc > mc[:, None])
    return ahead.sum(axis=1).astype(np.int32)


def build_turn_samples(raw, geo, state_df):
    state_df.columns = [c.strip().lower() for c in state_df.columns]
    recs = []
    lane_stats = {}
    for lane in LANES_TURN:
        g = raw[raw['laneId'] == lane].copy()
        g['x_m'] = g['carCenterXft'] * FT_TO_M
        g['y_m'] = g['carCenterYft'] * FT_TO_M
        g['v_mps'] = g['speed'] * MPH_TO_MPS
        g = g.sort_values(['frameNum', 'carId'])

        sx, sy, ex, ey = [float(geo.loc[lane, c]) for c in ['start_x_m', 'start_y_m', 'end_x_m', 'end_y_m']]
        L = float(geo.loc[lane, 'length_m'])
        ux, uy = (ex - sx) / L, (ey - sy) / L
        g['pos_start'] = (g['x_m'] - sx) * ux + (g['y_m'] - sy) * uy
        g['lat_abs'] = np.abs((g['x_m'] - sx) * (-uy) + (g['y_m'] - sy) * ux)
        g['dist_line'] = L - g['pos_start']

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
        lane_stats[int(lane)] = dict(
            laneMaxSpeed=round(laneMaxSpeed, 4), laneAvgSpeed=round(laneAvgSpeed, 4),
            maxAcceleration=round(maxAcceleration, 5), n_cars=len(car_stat),
            length_m=round(L, 3),
            lat_abs_p95=round(float(g['lat_abs'].quantile(0.95)), 3),
        )

        st = state_df[f'lane{lane}'].astype(np.int8).to_numpy()
        rem = red_remaining_lookup(st)
        red_set = set(np.flatnonzero(st == 1).tolist())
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
    return pd.DataFrame(recs), lane_stats


def main():
    raw = pd.read_csv(RAW_CSV, usecols=['frameNum', 'carId', 'laneId', 'carCenterXft', 'carCenterYft', 'speed'])
    geo = pd.read_csv(GEO_CSV).set_index('laneId')
    state_df = pd.read_csv(STATE_CSV, usecols=['frame'] + [f'lane{l}' for l in LANES_TURN])

    lane_pos_map = {int(l): round(float(geo.loc[l, 'length_m']), 2) for l in LANES_TURN}
    orig_cols = list(pd.read_csv(ORIG_CSV, nrows=1).columns)

    new_df, lane_stats = build_turn_samples(raw, geo, state_df)
    new_df = new_df[orig_cols].copy()

    queued = compute_queued_for_rows(new_df, lane_pos_map)
    ttv = new_df['time_to_vanish'].to_numpy(float)
    red_t = new_df['redLightRemainingTime'].to_numpy(float)
    keep = ~(((queued > 5) | (queued == 0)) | (ttv > 900) | (ttv < red_t) | (red_t <= 0))
    new_f = new_df[keep].reset_index(drop=True)
    if len(new_df):
        assert not new_df.isna().any().any(), '存在 NaN'
    if len(new_f):
        assert not new_f.isna().any().any(), '过滤后存在 NaN'

    base_row = 20437 + 41027  # 原 5/6/7(20437) + 直行新增 22/23/24(41027) 之后继续编号
    new_full = new_df.copy()
    new_full['row_id'] = np.arange(base_row, base_row + len(new_full), dtype=np.int64)
    new_full['data_source'] = 'new_turn_3_4_20_21_revphase'
    new_full.to_csv(out('turn_lanes_3_4_20_21_revphase.csv'), index=False, encoding='utf-8-sig')

    idx_new_f = np.flatnonzero(keep)
    new_filt = new_df.loc[keep].copy().reset_index(drop=True)
    new_filt['row_id'] = base_row + idx_new_f
    new_filt['data_source'] = 'new_turn_3_4_20_21_revphase'
    new_filt.to_csv(out('turn_lanes_3_4_20_21_revphase_filtered.csv'), index=False, encoding='utf-8-sig')

    # 与 straight_all_revphase 合并 -> all lanes（直行 5/6/7/22/23/24 + 转弯 3/4/20/21）
    straight_full = pd.read_csv(out('trainsamples_straight_all_revphase.csv'))
    straight_filt = pd.read_csv(out('trainsamples_straight_all_revphase_filtered.csv'))
    cols_full = orig_cols + ['row_id', 'data_source']
    all_full = pd.concat([straight_full[cols_full], new_full[cols_full]], ignore_index=True)
    all_full.to_csv(out('trainsamples_straight_turn_all_revphase.csv'), index=False, encoding='utf-8-sig')
    all_filt = pd.concat([straight_filt[cols_full], new_filt[cols_full]], ignore_index=True)
    all_filt.to_csv(out('trainsamples_straight_turn_all_revphase_filtered.csv'), index=False, encoding='utf-8-sig')

    # 条件表（供后续条件划分/分析用）
    import importlib.util
    spec = importlib.util.spec_from_file_location('brd', os.path.join(HERE, 'build_revise_datasets.py'))
    brd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(brd)
    traj_turn, _, _ = brd.build_trajectory_map(RAW_CSV, new_full)
    s_all = state_df.copy()
    s_all.columns = [c.strip().lower() for c in s_all.columns]
    lane_arr = new_full['lane'].astype(int).to_numpy()
    frame_arr = new_full['frameNum'].astype(int).to_numpy()
    q = compute_queued_for_rows(new_full, lane_pos_map)
    inter = new_full['lane'].map(lane_pos_map).to_numpy(float)
    mc = inter - new_full['car_position'].to_numpy(float)
    st = np.zeros(len(new_full), dtype=np.int8)
    rem = np.zeros(len(new_full), dtype=np.int32)
    cyc = np.zeros(len(new_full), dtype=np.int32)
    for lane in LANES_TURN:
        m = lane_arr == lane
        arr = s_all[f'lane{lane}'].astype(np.int8).to_numpy()
        rem_l = red_remaining_lookup(arr)
        cyc_l, _ = cycle_ids_by_boundaries(arr)
        f = frame_arr[m]
        st[m] = arr[f]
        rem[m] = rem_l[f]
        cyc[m] = cyc_l[f]
    cond = pd.DataFrame({
        'row_id': new_full['row_id'].to_numpy(),
        'carID': new_full['carID'].to_numpy(),
        'lane': lane_arr,
        'frameNum': frame_arr,
        'trajectory_id': traj_turn,
        'cycle_id': cyc,
        'queue_len': q,
        'main_car_position_m': np.round(mc, 4),
        'revised_is_red': st,
        'remaining_red_frames': np.where(st == 1, rem, 0),
        'in_rev_filtered': keep.astype(int),
    })
    cond.to_csv(out('sample_conditions_turn.csv'), index=False, encoding='utf-8-sig')

    summary = {
        'selected_turn_lanes': LANES_TURN,
        'selection_rule': 'role=in, move=turn, signal=True, length>=20m; outer turn (8/25/34) unsignalized; 12/13/29/30 short; 16 mixed',
        'lane_pos_map_turn': lane_pos_map,
        'full_rows': int(len(new_full)),
        'filtered_rows': int(len(new_filt)),
        'full_by_lane': {str(k): int(v) for k, v in new_full['lane'].value_counts().sort_index().items()},
        'filtered_by_lane': {str(k): int(v) for k, v in new_filt['lane'].value_counts().sort_index().items()},
        'filtered_queued': {str(k): int(v) for k, v in pd.Series(compute_queued_for_rows(new_filt, lane_pos_map)).value_counts().sort_index().items()},
        'filtered_ttv_range': [int(new_filt['time_to_vanish'].min()), int(new_filt['time_to_vanish'].max())] if len(new_filt) else None,
        'filtered_red_remaining_range': [int(new_filt['redLightRemainingTime'].min()), int(new_filt['redLightRemainingTime'].max())] if len(new_filt) else None,
        'lane_stats': lane_stats,
        'all_lanes_full_rows': int(len(all_full)),
        'all_lanes_filtered_rows': int(len(all_filt)),
    }
    with open(os.path.join(HERE, 'turn_augment_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
