# 运行结果分析（run_03）

- 模型：FVDM
- 数据集：`trainsamples_lane_5_6_7_revphase_filtered.csv`
- 脚本：`model9fvdmRTlost.py`
- 日志：2+运行结果_RUN\run_03\logs\dt05_fvdm_567_stdout.log
- 最终模型：2+运行结果_RUN\run_03\models\fvdm_model0_20261227_232516_M0_T0_B1300_F0_bestfinal_109_mae_1.14.keras

## 配置

```json
{
  "csv_path": "datasets/trainsamples_lane_5_6_7_revphase_filtered.csv",
  "epochs": 2000,
  "patience": 100,
  "batch_size": 1300,
  "lr": 0.0001,
  "unit": 128,
  "layNum": 32,
  "dt": 0.5,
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

- 验证集：MAE=1.1411，MSE=None，RMSE=None
- 测试集：MAE=1.1295，MSE=1.7837，RMSE=1.3356

## 早停 / 最佳 epoch

- best_epoch：109；best_val_mae：1.1411；stopped_epoch：211；early_stopped：True

## 耗时分析

- 开始时间：2026-12-27 23:25:16
- 结束时间：2026-12-27 23:35:40
- 总耗时：10m24s（624.0 秒）
- 实际训练 epoch：211 / 2000
- 平均每 epoch 耗时：2.96 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：5920.0 秒（约 1.64 小时）
- 早停前实际节省的 epoch 数：1789

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
