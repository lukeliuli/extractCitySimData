# -*- coding: utf-8 -*-
"""
train_full_multisite.py

在 A01–A12 全量多站数据库（datasets/full_multisite_v4/splits/<scheme>/）上，
复用现有 model9idmRTlost / model9fvdmRTlost 的训练函数训练 IDM / FVDM / ResNet-MLP，
并输出测试集逐样本预测（供结果分析与长尾分析）。

预训练/数据预处理与 model9idmRTlost.main 完全一致（坐标变换、queued 计算、特征列顺序），
但 train/val/test 直接读取预先按审稿意见划分好的文件（random / trajectory / cycle / intersection）。
"""
import argparse
import importlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

N_SLOT = 20
LANE_POS_MAP = {5: 53.05, 6: 53.13, 7: 53.30,
                22: 50.15, 23: 50.10, 24: 50.44}


def load_split(csv_path):
    df = pd.read_csv(csv_path).dropna().reset_index(drop=True)
    meta_cols = ['row_id', 'site', 'lane', 'frameNum', 'carID', 'trajectory_uid',
                 'cycle_uid', 'redLightRemainingTime', 'time_to_vanish']
    meta = df[[c for c in meta_cols if c in df.columns]].copy()
    df = df.rename(columns={'car_position': 'main_car_position',
                            'car_speed': 'main_car_speed'})
    df['intersection_pos'] = df['lane'].map(LANE_POS_MAP).astype(np.float32)
    inter = df['intersection_pos']
    df['main_car_position'] = inter - df['main_car_position']
    for j in range(N_SLOT):
        col = f'car_position_{j}'
        pos = df[col]
        df[col] = pos.where(pos <= 0, inter - pos)
    P = df[[f'car_position_{j}' for j in range(N_SLOT)]].to_numpy(np.float32)
    main_pos = df['main_car_position'].to_numpy(np.float32)
    df['queued_vehicles'] = ((P > 0) & (P > main_pos[:, None])).sum(axis=1).astype(np.float32)

    feature_cols = ([f'car_position_{i}' for i in range(N_SLOT)]
                    + [f'car_speed_{i}' for i in range(N_SLOT)]
                    + ['intersection_pos', 'lane', 'main_car_position', 'main_car_speed',
                       'queued_vehicles', 'redLightRemainingTime'])
    X = df[feature_cols].to_numpy(np.float32)
    y = (df['time_to_vanish'].to_numpy(np.float32) / 30.0)
    raw = df[feature_cols].to_numpy(np.float32)
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y) & np.isfinite(raw).all(axis=1)
    meta = meta.loc[mask].reset_index(drop=True)
    return X[mask], y[mask], raw[mask], meta, feature_cols


def make_namespace(args):
    class NS:
        pass
    ns = NS()
    ns.model = 0
    ns.trainvalmode = 0
    ns.fixdata = 0
    ns.nC = 0
    ns.goffset = 1
    ns.num_types = 4
    ns.unit = args.unit
    ns.layNum = args.layNum
    ns.batch_size = args.batch_size
    ns.lr = args.lr
    ns.epochs = args.epochs
    ns.patience = args.patience
    ns.csv_path = f'datasets/full_multisite_v4/splits/{args.split_scheme}'
    ns.log_path = './tmpModes'
    ns.debug = False
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['idm', 'fvdm', 'resnet'], required=True)
    ap.add_argument('--split_scheme', choices=['random', 'trajectory', 'cycle', 'intersection'],
                    default='trajectory')
    ap.add_argument('--data_root', default='datasets/full_multisite_v4')
    ap.add_argument('--run_tag', default='')
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--patience', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=1300)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--unit', type=int, default=128)
    ap.add_argument('--layNum', type=int, default=32)
    ap.add_argument('--dt', type=float, default=0.5)
    ap.add_argument('--out_root', default='tmpModes/full_runs')
    args = ap.parse_args()
    if not args.run_tag:
        args.run_tag = f'{args.model}_{args.split_scheme}'
    out_dir = os.path.join(args.out_root, args.run_tag)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs('tmpModes', exist_ok=True)

    # 延迟导入（避免无谓加载全部模块）
    import tensorflow as tf
    if args.model == 'fvdm':
        M = importlib.import_module('model9fvdmRTlost')
        sim_name = 'tf_fvdm_simulation'
    else:
        M = importlib.import_module('model9idmRTlost')
        sim_name = 'tf_idm_simulation'

    ns = make_namespace(args)
    logger = M.setup_logger(ns)
    t_start = time.time()
    print(f'[FULL] 启动 model={args.model} split={args.split_scheme} tag={args.run_tag} '
          f'config=epochs:{args.epochs} patience:{args.patience} batch:{args.batch_size} '
          f'lr:{args.lr} unit:{args.unit} layNum:{args.layNum} dt:{args.dt}', flush=True)

    data = {}
    for sp in ['train', 'val', 'test']:
        p = os.path.join(args.data_root, 'splits', args.split_scheme, f'{sp}.csv')
        X, y, raw, meta, raw_cols = load_split(p)
        data[sp] = (X, y, raw, meta)
        print(f'[FULL] {sp}: rows={len(X)} queued_mean={meta["site"].notna().mean():.3f} '
              f'sites={meta["site"].nunique()} lanes={sorted(meta["lane"].unique().tolist())}', flush=True)
    X_train, y_train, raw_train, meta_train = data['train']
    X_val, y_val, raw_val, meta_val = data['val']
    X_test, y_test, raw_test, meta_test = data['test']

    train_ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train, raw_train))
                .batch(args.batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE))
    val_ds = (tf.data.Dataset.from_tensor_slices((X_val, y_val, raw_val))
              .batch(args.batch_size).prefetch(tf.data.AUTOTUNE))
    test_ds = (tf.data.Dataset.from_tensor_slices((X_test, y_test, raw_test))
               .batch(args.batch_size).prefetch(tf.data.AUTOTUNE))

    t_train = time.time()
    if args.model == 'resnet':
        model = M.train_model_mlp_reg(
            X_train, y_train, raw_train, train_ds, val_ds, raw_cols,
            ns, args.dt, raw_val=raw_val, test_dataset=test_ds)
    else:
        model = M.train_model_mlp_cf(
            X_train, y_train, raw_train, train_ds, val_ds, raw_cols,
            ns, args.dt, test_dataset=test_ds)
    train_sec = time.time() - t_train

    # 保存最终模型
    model_path = os.path.join(out_dir, 'final_model.keras')
    model.save(model_path)

    # 测试集逐样本预测
    t_pred = time.time()
    if args.model == 'resnet':
        preds = []
        for i in range(0, len(X_test), args.batch_size):
            xb = tf.convert_to_tensor(X_test[i:i + args.batch_size], dtype=tf.float32)
            preds.append(model(xb, training=False).numpy().reshape(-1))
        y_pred = np.concatenate(preds).astype(np.float32)
    else:
        sim_fn = getattr(M, sim_name)
        param_bounds = M.get_param_bounds(ns.num_types)
        pos_idx = tf.constant([i for i, c in enumerate(raw_cols) if c.startswith('car_position_')], tf.int32)
        speed_idx = tf.constant([i for i, c in enumerate(raw_cols) if c.startswith('car_speed_')], tf.int32)
        idx_main = tf.constant(raw_cols.index('main_car_position'), tf.int32)
        idx_inter = tf.constant(raw_cols.index('intersection_pos'), tf.int32)
        idx_red = tf.constant(raw_cols.index('redLightRemainingTime'), tf.int32)
        preds = []
        for i in range(0, len(X_test), args.batch_size):
            xb = tf.convert_to_tensor(X_test[i:i + args.batch_size], dtype=tf.float32)
            rb = tf.convert_to_tensor(raw_test[i:i + args.batch_size], dtype=tf.float32)
            nn = tf.clip_by_value(model(xb, training=False), 0.01, 0.99)
            pt = sim_fn(nn, rb, param_bounds, ns.num_types, pos_idx, speed_idx,
                        idx_main, idx_inter, idx_red, args.dt, ns.goffset)
            preds.append(pt.numpy().reshape(-1))
        y_pred = np.concatenate(preds).astype(np.float32)

    y_true = y_test.astype(np.float32)
    err = y_pred - y_true
    metrics = {
        'model': args.model,
        'split_scheme': args.split_scheme,
        'run_tag': args.run_tag,
        'config': {'epochs': args.epochs, 'patience': args.patience, 'batch_size': args.batch_size,
                   'lr': args.lr, 'unit': args.unit, 'layNum': args.layNum, 'dt': args.dt},
        'n_train': int(len(X_train)), 'n_val': int(len(X_val)), 'n_test': int(len(X_test)),
        'test_mae': float(np.mean(np.abs(err))),
        'test_rmse': float(np.sqrt(np.mean(np.square(err)))),
        'test_mse': float(np.mean(np.square(err))),
        'train_wall_sec': float(train_sec),
        'elapsed_sec': float(time.time() - t_start),
        'out_dir': out_dir,
    }
    print('[FULL] TEST METRICS ' + json.dumps(metrics, ensure_ascii=False), flush=True)

    pred_df = meta_test.copy()
    pred_df['y_true_s'] = y_true
    pred_df['y_pred_s'] = y_pred
    pred_df['abs_err_s'] = np.abs(err)
    pred_df['err_s'] = err
    pred_df.to_csv(os.path.join(out_dir, 'test_predictions.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print('[FULL] DONE tag=%s elapsed=%.1fs out=%s' % (args.run_tag, metrics['elapsed_sec'], out_dir), flush=True)


if __name__ == '__main__':
    main()
