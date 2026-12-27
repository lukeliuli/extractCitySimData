# 运行结果分析（run_01）

- 模型：ResNet-MLP
- 数据集：`trainsamples_lane_5_6_7_revphase_filtered.csv`
- 脚本：`model9idmRTlost.py`
- 日志：2+运行结果_RUN\run_01\logs\full_mlp_567_stdout.log
- 最终模型：2+运行结果_RUN\run_01\models\model1_reg_20261226_122116_2000_0_1300_0_mae_0.82.keras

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
  "model": 1,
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

- 训练集：MAE=0.8626，MSE=1.3829，RMSE=1.1758
- 验证集：MAE=0.8248，MSE=1.2516，RMSE=1.1435
- 测试集：MAE=0.8603，MSE=1.3622，RMSE=1.2591

## 早停 / 最佳 epoch

- best_epoch：618；best_val_mae：0.8248；stopped_epoch：718；early_stopped：True

## 耗时分析

- 开始时间：2026-12-26 12:21:16
- 结束时间：2026-12-26 12:58:06
- 总耗时：36m50s（2210.0 秒）
- 实际训练 epoch：718 / 2000
- 平均每 epoch 耗时：3.08 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：6160.0 秒（约 1.71 小时）
- 早停前实际节省的 epoch 数：1282

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
