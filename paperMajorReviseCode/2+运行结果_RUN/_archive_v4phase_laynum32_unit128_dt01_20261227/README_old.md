# 2+运行结果_RUN（远程 1660Ti 运行结果集中目录）

> 运行标记：`RUN`；子文件夹 `run_01`~`run_06` 对应本次 6 个训练任务（32 residual blocks / 128 hidden units，按次数编号）。
> 旧架构（layNum=128/unit=256）已完成结果保存在 `_archive_laynum128_unit256_20261226/`。
> 每个运行目录包含：`models/` 最终模型、`logs/` 原始训练日志、`analysis/` 结果分析（`summary.md`、`metrics.json`、`training_curve.csv`）。
> 远程脚本：[run_full_6.bat](../run_full_6.bat)；取回脚本：[collect_remote_results.py](../collect_remote_results.py)。

| 运行次数 | 模型 | 数据集 | 状态 | 测试结果 | 耗时/实际epoch/每epoch | 最终模型文件 |
|:---|:---|:---|:---|:---|:---|:---|
| run_01 | ResNet-MLP | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=0.7855, RMSE=1.051 | 10m26s / 493 ep / 1.27 s/ep | model1_reg_20261227_165651_2000_0_1300_0_mae_0.83.keras |
| run_02 | ResNet-MLP | trainsamples_straight_all_revphase_filtered.csv | 已完成 | MAE=0.4917, RMSE=0.6459 | 18m06s / 615 ep / 1.77 s/ep | model1_reg_20261227_170723_2000_0_1300_0_mae_0.50.keras |
| run_03 | IDM | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=1.5073, RMSE=1.7692 | 10m25s / 55 ep / 11.36 s/ep | idm_model0_20261227_172534_M0_T0_B1300_F0_bestfinal_4_mae_1.5650.keras |
| run_04 | IDM | trainsamples_straight_all_revphase_filtered.csv | 已完成 | MAE=1.7617, RMSE=2.2059 | 1h20m08s / 70 ep / 68.69 s/ep | idm_model0_20261227_173604_M0_T0_B1300_F0_bestfinal_19_mae_1.7654.keras |
| run_05 | FVDM | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=1.5331, RMSE=2.3493 | 8m34s / 55 ep / 9.35 s/ep | fvdm_model0_20261227_185621_M0_T0_B1300_F0_bestfinal_4_mae_1.55.keras |
| run_06 | FVDM | trainsamples_straight_all_revphase_filtered.csv | 已完成 | MAE=3.0252, RMSE=4.2721 | 1h16m28s / 70 ep / 65.54 s/ep | fvdm_model0_20261227_190501_M0_T0_B1300_F0_bestfinal_19_mae_2.99.keras |

说明：训练配置统一为 `epochs=2000, lr=1e-4, patience=50 epochs, 60/20/20 random split (seed=42), batch=1300, unit=128, layNum=32, dt=0.1, trainvalmode=0`；数据集使用 A01 相位 v4（`lane_signal_state_v4.csv`）重生成并加入 `redLightRemainingTime>0` 过滤；即 32 个残差块、每块 2 个 Dense(128)（论文口径 32 residual blocks / 128 hidden units）；转弯数据集不参与本次训练/测试。
