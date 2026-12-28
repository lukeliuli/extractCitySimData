# 运行结果分析（run_02）

- 模型：ResNet-MLP
- 数据集：`trainsamples_straight_all_revphase_filtered.csv`
- 脚本：`model9idmRTlost.py`
- 日志：2+运行结果_RUN\run_02\logs\full_mlp_straight_stdout.log
- 最终模型：2+运行结果_RUN\run_02\models\model1_reg_20261227_170723_2000_0_1300_0_mae_0.50.keras

## 配置

```json
{
  "csv_path": "datasets/trainsamples_straight_all_revphase_filtered.csv",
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

- 过滤前/后：15217 / 15217
- 训练/验证/测试：9130 / 3043 / 3044

## 评估结果

- 训练集：MAE=0.4888，MSE=0.4033，RMSE=0.6351
- 验证集：MAE=0.4955，MSE=0.4094，RMSE=0.6404
- 测试集：MAE=0.4917，MSE=0.4193，RMSE=0.6459

## 早停 / 最佳 epoch

- best_epoch：565；best_val_mae：0.4955；stopped_epoch：615；early_stopped：True

## 耗时分析

- 开始时间：2026-12-27 17:07:23
- 结束时间：2026-12-27 17:25:29
- 总耗时：18m06s（1086.0 秒）
- 实际训练 epoch：615 / 2000
- 平均每 epoch 耗时：1.77 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：3540.0 秒（约 0.98 小时）
- 早停前实际节省的 epoch 数：1385

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
