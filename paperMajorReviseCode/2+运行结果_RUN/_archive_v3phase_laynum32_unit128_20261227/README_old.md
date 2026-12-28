# 2+运行结果_RUN（远程 1660Ti 运行结果集中目录）

> 运行标记：`RUN`；子文件夹 `run_01`~`run_06` 对应本次 6 个训练任务（32 residual blocks / 128 hidden units，按次数编号）。
> 旧架构（layNum=128/unit=256）已完成结果保存在 `_archive_laynum128_unit256_20261226/`。
> 每个运行目录包含：`models/` 最终模型、`logs/` 原始训练日志、`analysis/` 结果分析（`summary.md`、`metrics.json`、`training_curve.csv`）。
> 远程脚本：[run_full_6.bat](../run_full_6.bat)；取回脚本：[collect_remote_results.py](../collect_remote_results.py)。

| 运行次数 | 模型 | 数据集 | 状态 | 测试结果 | 耗时/实际epoch/每epoch | 最终模型文件 |
|:---|:---|:---|:---|:---|:---|:---|
| run_01 | ResNet-MLP | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=0.7694, RMSE=1.0262 | 11m06s / 775 ep / 0.86 s/ep | model1_reg_20261226_163449_2000_0_1300_0_mae_0.78.keras |
| run_02 | ResNet-MLP | trainsamples_straight_all_revphase_filtered.csv | 已完成 | MAE=0.346, RMSE=0.45 | 36m39s / 1252 ep / 1.76 s/ep | model1_reg_20261226_164601_2000_0_1300_0_mae_0.33.keras |
| run_03 | IDM | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=1.238, RMSE=1.6175 | 30m07s / 163 ep / 11.09 s/ep | idm_model0_20261226_172246_M0_T0_B1300_F0_bestfinal_61_mae_1.2109.keras |
| run_04 | IDM | trainsamples_straight_all_revphase_filtered.csv | 已完成 | MAE=1.9189, RMSE=3.8447 | 3h13m16s / 169 ep / 68.62 s/ep | idm_model0_20261226_175300_M0_T0_B1300_F0_bestfinal_67_mae_2.0121.keras |
| run_05 | FVDM | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=1.5447, RMSE=1.8922 | 2h30m19s / 163 ep / 55.33 s/ep | fvdm_model0_20261226_210624_M0_T0_B1300_F0_bestfinal_61_mae_1.50.keras |
| run_06 | FVDM | trainsamples_straight_all_revphase_filtered.csv | 未取回/未完成 | - | - | - |

说明：训练配置统一为 `epochs=2000, lr=1e-4, patience=100 epochs, 60/20/20 random split (seed=42), batch=1300, unit=128, layNum=32, dt=0.1, trainvalmode=0`；即 32 个残差块、每块 2 个 Dense(128)（论文口径 32 residual blocks / 128 hidden units）；转弯数据集不参与本次训练/测试。
