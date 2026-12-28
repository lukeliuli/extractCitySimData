# 运行结果分析（run_04）

- 模型：IDM
- 数据集：`trainsamples_straight_all_revphase_filtered.csv`
- 脚本：`model9idmRTlost.py`
- 日志：2+运行结果_RUN\run_04\logs\full_idm_straight_stdout.log
- 最终模型：2+运行结果_RUN\run_04\models\idm_model0_20261226_175300_M0_T0_B1300_F0_bestfinal_67_mae_2.0121.keras

## 配置

```json
{
  "csv_path": "datasets/trainsamples_straight_all_revphase_filtered.csv",
  "epochs": 2000,
  "patience": 100,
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

- 过滤前/后：15386 / 15386
- 训练/验证/测试：9231 / 3077 / 3078

## 评估结果

- 验证集：MAE=2.0121，MSE=None，RMSE=None
- 测试集：MAE=1.9189，MSE=14.7817，RMSE=3.8447

## 早停 / 最佳 epoch

- best_epoch：67；best_val_mae：2.0121；stopped_epoch：169；early_stopped：True

## 耗时分析

- 开始时间：2026-12-26 17:53:00
- 结束时间：2026-12-26 21:06:16
- 总耗时：3h13m16s（11596.0 秒）
- 实际训练 epoch：169 / 2000
- 平均每 epoch 耗时：68.62 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：137240.0 秒（约 38.12 小时）
- 早停前实际节省的 epoch 数：1831

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
