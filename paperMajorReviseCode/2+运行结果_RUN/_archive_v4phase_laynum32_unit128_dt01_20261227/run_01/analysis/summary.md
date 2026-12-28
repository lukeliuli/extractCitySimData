# 运行结果分析（run_01）

- 模型：ResNet-MLP
- 数据集：`trainsamples_lane_5_6_7_revphase_filtered.csv`
- 脚本：`model9idmRTlost.py`
- 日志：2+运行结果_RUN\run_01\logs\full_mlp_567_stdout.log
- 最终模型：2+运行结果_RUN\run_01\models\model1_reg_20261227_165651_2000_0_1300_0_mae_0.83.keras

## 配置

```json
{
  "csv_path": "datasets/trainsamples_lane_5_6_7_revphase_filtered.csv",
  "epochs": 2000,
  "patience": 50,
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

- 训练集：MAE=0.7998，MSE=1.0568，RMSE=1.0279
- 验证集：MAE=0.8279，MSE=1.1142，RMSE=1.0733
- 测试集：MAE=0.7855，MSE=1.0199，RMSE=1.051

## 早停 / 最佳 epoch

- best_epoch：443；best_val_mae：0.8279；stopped_epoch：493；early_stopped：True

## 耗时分析

- 开始时间：2026-12-27 16:56:51
- 结束时间：2026-12-27 17:07:17
- 总耗时：10m26s（626.0 秒）
- 实际训练 epoch：493 / 2000
- 平均每 epoch 耗时：1.27 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：2540.0 秒（约 0.71 小时）
- 早停前实际节省的 epoch 数：1507

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
