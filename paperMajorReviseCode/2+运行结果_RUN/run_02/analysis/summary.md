# 运行结果分析（run_02）

- 模型：IDM
- 数据集：`trainsamples_straight_all_revphase_filtered.csv`
- 脚本：`model9idmRTlost.py`
- 日志：2+运行结果_RUN\run_02\logs\dt05_idm_straight_stdout.log
- 最终模型：2+运行结果_RUN\run_02\models\idm_model0_20261227_223706_M0_T0_B1300_F0_bestfinal_85_mae_4.4415.keras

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
  "dt": 0.5,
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

- 验证集：MAE=4.4415，MSE=None，RMSE=None
- 测试集：MAE=4.3948，MSE=325.6895，RMSE=18.0469

## 早停 / 最佳 epoch

- best_epoch：85；best_val_mae：4.4415；stopped_epoch：187；early_stopped：True

## 耗时分析

- 开始时间：2026-12-27 22:37:06
- 结束时间：2026-12-27 23:25:10
- 总耗时：48m04s（2884.0 秒）
- 实际训练 epoch：187 / 2000
- 平均每 epoch 耗时：15.42 秒/epoch（含编译、验证与最终测试开销）
- 按该平均速度跑满 2000 epoch 的估计耗时：30840.0 秒（约 8.57 小时）
- 早停前实际节省的 epoch 数：1813

## 备注

- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。
- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。
