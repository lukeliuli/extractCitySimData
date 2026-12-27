# 运行结果分析（run_03）

- 模型：IDM
- 数据集：`trainsamples_lane_5_6_7_revphase_filtered.csv`
- 脚本：`model9idmRTlost.py`
- 日志：2+运行结果_RUN\run_03\logs\full_idm_567_stdout.log
- 最终模型：2+运行结果_RUN\run_03\models\idm_model0_20261226_140619_M0_T0_B1300_F0_bestfinal_1_mae_1.5295.keras

## 配置

```json
{
  "csv_path": "datasets/trainsamples_lane_5_6_7_revphase_filtered.csv",
  "epochs": 2000,
  "patience": 100,
  "batch_size": 1300,
  "lr": 0.0001,
  "unit": 256,
  "layNum": 128,
  "dt": 0.1,
  "model": 0,
  "trainvalmode": 0,
  "fixdata": 0,
  "nC": 0,
  "goffset": 1
}
```

## 数据划分

- 过滤前/后：7073 / 7073
- 训练/验证/测试：4243 / 1415 / 1415

## 评估结果

- 验证集：MAE=1.5295，MSE=None，RMSE=None
- 测试集：MAE=1.5178，MSE=3.6929，RMSE=1.9217

## 早停 / 最佳 epoch

- best_epoch：1；best_val_mae：1.5295；stopped_epoch：103；early_stopped：True

## 耗时分析

- 开始时间：2026-12-26 14:06:19
- 结束时间：2026-12-26 14:32:34
- 总耗时：26m15s（1575.0 秒）
- 实际训练 epoch：103 / 2000
- 平均每 epoch 耗时：15.29 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：30580.0 秒（约 8.49 小时）
- 早停前实际节省的 epoch 数：1897

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
