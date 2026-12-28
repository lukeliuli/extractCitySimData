# 运行结果分析（run_06）

- 模型：FVDM
- 数据集：`trainsamples_straight_all_revphase_filtered.csv`
- 脚本：`model9fvdmRTlost.py`
- 日志：2+运行结果_RUN\run_06\logs\full_fvdm_straight_stdout.log
- 最终模型：2+运行结果_RUN\run_06\models\fvdm_model0_20261227_190501_M0_T0_B1300_F0_bestfinal_19_mae_2.99.keras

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
  "model": 0,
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

- 验证集：MAE=2.9915，MSE=None，RMSE=None
- 测试集：MAE=3.0252，MSE=18.2512，RMSE=4.2721

## 早停 / 最佳 epoch

- best_epoch：19；best_val_mae：2.9915；stopped_epoch：70；early_stopped：True

## 耗时分析

- 开始时间：2026-12-27 19:05:01
- 结束时间：2026-12-27 20:21:29
- 总耗时：1h16m28s（4588.0 秒）
- 实际训练 epoch：70 / 2000
- 平均每 epoch 耗时：65.54 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：131080.0 秒（约 36.41 小时）
- 早停前实际节省的 epoch 数：1930

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
