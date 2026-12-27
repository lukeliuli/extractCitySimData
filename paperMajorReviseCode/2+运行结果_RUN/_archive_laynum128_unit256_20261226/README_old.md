# 2+运行结果_RUN（远程 1660Ti 运行结果集中目录）

> 运行标记：`RUN`；子文件夹 `run_01`~`run_06` 对应本次 6 个训练任务（按次数编号）。
> 每个运行目录包含：`models/` 最终模型、`logs/` 原始训练日志、`analysis/` 结果分析（`summary.md`、`metrics.json`、`training_curve.csv`）。
> 远程脚本：[run_full_6.bat](../run_full_6.bat)；取回脚本：[collect_remote_results.py](../collect_remote_results.py)。

| 运行次数 | 模型 | 数据集 | 状态 | 测试结果 | 耗时/实际epoch/每epoch | 最终模型文件 |
|:---|:---|:---|:---|:---|:---|:---|
| run_01 | ResNet-MLP | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=0.8603, RMSE=1.2591 | 36m50s / 718 ep / 3.08 s/ep | model1_reg_20261226_122116_2000_0_1300_0_mae_0.82.keras |
| run_02 | ResNet-MLP | trainsamples_straight_all_revphase_filtered.csv | 已完成 | MAE=0.6416, RMSE=0.8576 | 1h08m01s / 628 ep / 6.5 s/ep | model1_reg_20261226_125812_2000_0_1300_0_mae_0.64.keras |
| run_03 | IDM | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=1.5178, RMSE=1.9217 | 26m15s / 103 ep / 15.29 s/ep | idm_model0_20261226_140619_M0_T0_B1300_F0_bestfinal_1_mae_1.5295.keras |
| run_04 | IDM | trainsamples_straight_all_revphase_filtered.csv | 未取回/未完成 | - | - | - |
| run_05 | FVDM | trainsamples_lane_5_6_7_revphase_filtered.csv | 未取回/未完成 | - | - | - |
| run_06 | FVDM | trainsamples_straight_all_revphase_filtered.csv | 未取回/未完成 | - | - | - |

说明：训练配置统一为 `epochs=2000, lr=1e-4, patience=100 epochs, 60/20/20 random split (seed=42), batch=1300, unit=256, layNum=128, dt=0.1, trainvalmode=0`；转弯数据集不参与本次训练/测试。
