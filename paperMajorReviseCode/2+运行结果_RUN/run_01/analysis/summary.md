# 运行结果分析（run_01）

- 模型：ResNet-MLP
- 数据集：`trainsamples_lane_5_6_7_revphase_filtered.csv`
- 脚本：`model9idmRTlost.py`
- 日志：2+运行结果_RUN\run_01\logs\full_mlp_567_stdout.log
- 最终模型：2+运行结果_RUN\run_01\models\model1_reg_20261226_163449_2000_0_1300_0_mae_0.78.keras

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

- 训练集：MAE=0.7517，MSE=0.9749，RMSE=0.9873
- 验证集：MAE=0.7849，MSE=1.0664，RMSE=1.0221
- 测试集：MAE=0.7694，MSE=1.001，RMSE=1.0262

## 早停 / 最佳 epoch

- best_epoch：675；best_val_mae：0.7849；stopped_epoch：775；early_stopped：True

## 耗时分析

- 开始时间：2026-12-26 16:34:49
- 结束时间：2026-12-26 16:45:55
- 总耗时：11m06s（666.0 秒）
- 实际训练 epoch：775 / 2000
- 平均每 epoch 耗时：0.86 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：1720.0 秒（约 0.48 小时）
- 早停前实际节省的 epoch 数：1225

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
