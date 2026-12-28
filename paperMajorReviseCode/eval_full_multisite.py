# -*- coding: utf-8 -*-
"""eval_full_multisite.py —— 用已训练模型对全量多站数据库做逐样本预测（GPU/CPU 均可）。"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

from train_full_multisite import load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_type', choices=['idm', 'fvdm', 'resnet'], required=True)
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--dt', type=float, default=0.5)
    ap.add_argument('--goffset', type=int, default=1)
    ap.add_argument('--num_types', type=int, default=4)
    ap.add_argument('--batch_size', type=int, default=1300)
    args = ap.parse_args()

    import tensorflow as tf
    # 先导入模型模块（其内部在 GPU 初始化前配置 memory_growth），再加载 keras 模型
    M = None
    sim_fn = None
    if args.model_type == 'idm':
        M = importlib.import_module('model9idmRTlost')
        sim_fn = M.tf_idm_simulation
    elif args.model_type == 'fvdm':
        M = importlib.import_module('model9fvdmRTlost')
        sim_fn = M.tf_fvdm_simulation
    X, y, raw, meta, raw_cols = load_split(args.csv)
    print(f'[EVAL] rows={len(X)} model={args.model_type} path={args.model_path}', flush=True)
    model = tf.keras.models.load_model(args.model_path, compile=False)

    t0 = time.time()
    if args.model_type == 'resnet':
        preds = []
        for i in range(0, len(X), args.batch_size):
            xb = tf.convert_to_tensor(X[i:i + args.batch_size], dtype=tf.float32)
            preds.append(model(xb, training=False).numpy().reshape(-1))
        y_pred = np.concatenate(preds).astype(np.float32)
    else:
        param_bounds = M.get_param_bounds(args.num_types)
        pos_idx = tf.constant([i for i, c in enumerate(raw_cols) if c.startswith('car_position_')], tf.int32)
        speed_idx = tf.constant([i for i, c in enumerate(raw_cols) if c.startswith('car_speed_')], tf.int32)
        idx_main = tf.constant(raw_cols.index('main_car_position'), tf.int32)
        idx_inter = tf.constant(raw_cols.index('intersection_pos'), tf.int32)
        idx_red = tf.constant(raw_cols.index('redLightRemainingTime'), tf.int32)
        preds = []
        for i in range(0, len(X), args.batch_size):
            xb = tf.convert_to_tensor(X[i:i + args.batch_size], dtype=tf.float32)
            rb = tf.convert_to_tensor(raw[i:i + args.batch_size], dtype=tf.float32)
            nn = tf.clip_by_value(model(xb, training=False), 0.01, 0.99)
            pt = sim_fn(nn, rb, param_bounds, args.num_types, pos_idx, speed_idx,
                        idx_main, idx_inter, idx_red, args.dt, args.goffset)
            preds.append(pt.numpy().reshape(-1))
        y_pred = np.concatenate(preds).astype(np.float32)

    y_true = y.astype(np.float32)
    err = y_pred - y_true
    out = meta.copy()
    out['y_true_s'] = y_true
    out['y_pred_s'] = y_pred
    out['err_s'] = err
    out['abs_err_s'] = np.abs(err)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    out.to_csv(args.out_csv, index=False, encoding='utf-8-sig')
    m = {
        'model_type': args.model_type, 'model_path': args.model_path, 'csv': args.csv,
        'n': int(len(y_true)),
        'mae': float(np.mean(np.abs(err))),
        'rmse': float(np.sqrt(np.mean(np.square(err)))),
        'mse': float(np.mean(np.square(err))),
        'bias': float(np.mean(err)),
        'elapsed_s': float(time.time() - t0),
    }
    print('[EVAL] METRICS ' + json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
