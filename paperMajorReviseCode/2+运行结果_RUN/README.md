# 2+运行结果_RUN（远程 1660Ti 运行结果集中目录）

> 运行标记：`RUN`；`run_01`~`run_04` 为 **2026-12-27/28 晚 IDM/FVDM 修正版 dt=0.5、patience=100 四次训练**（掩码修复前）；`run_05`~`run_06` 为 **2026-12-28 上午直行 IDM/FVDM 掩码修复版（`mask_pos_valid = ~init_vanished`，修复主车被 `vehpos_offset` 推到负位置后冻结的问题）**（32 residual blocks / 128 hidden units）。
> 上一轮 v4 相位、修复前 dt=0.1、patience=50 的 6 个结果（含 ResNet-MLP）已归档至 `_archive_v4phase_laynum32_unit128_dt01_20261227/`。
> 旧架构（layNum=128/unit=256）与 v3 相位结果分别归档至 `_archive_laynum128_unit256_20261226/`、`_archive_v3phase_laynum32_unit128_20261227/`。
> 每个运行目录包含：`models/` 最终模型、`logs/` 原始训练日志、`analysis/` 结果分析（`summary.md`、`metrics.json`、`training_curve.csv`）。
> 远程脚本：[run_idm_fvdm_dt05.bat](../run_idm_fvdm_dt05.bat)（run_01~04）、[run_straight_dt05_fixed.bat](../run_straight_dt05_fixed.bat)（run_05~06）；取回脚本：[collect_remote_results.py](../collect_remote_results.py)。

## 本轮（dt=0.5 修正版）

| 运行次数 | 模型 | 数据集 | 状态 | 测试结果（MAE / RMSE / MSE） | 最佳epoch / 实际epoch | 耗时 / 每epoch | 最终模型文件 |
|:---|:---|:---|:---|:---|:---|:---|:---|
| run_01 | IDM | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=0.9506, RMSE=1.2025, MSE=1.4460 | 22 / 124 | 6m21s / 3.07 s/ep | idm_model0_20261227_223039_M0_T0_B1300_F0_bestfinal_22_mae_0.9857.keras |
| run_02 | IDM | trainsamples_straight_all_revphase_filtered.csv | 已完成（mask修复前） | MAE=4.3948, RMSE=18.0469, MSE=325.6895 | 85 / 187 | 48m04s / 15.42 s/ep | idm_model0_20261227_223706_M0_T0_B1300_F0_bestfinal_85_mae_4.4415.keras |
| run_03 | FVDM | trainsamples_lane_5_6_7_revphase_filtered.csv | 已完成 | MAE=1.1295, RMSE=1.3356, MSE=1.7837 | 109 / 211 | 10m24s / 2.96 s/ep | fvdm_model0_20261227_232516_M0_T0_B1300_F0_bestfinal_109_mae_1.14.keras |
| run_04 | FVDM | trainsamples_straight_all_revphase_filtered.csv | 已完成（mask修复前） | MAE=1.6755, RMSE=4.4401, MSE=19.7141 | 55 / 157 | 38m19s / 14.64 s/ep | fvdm_model0_20261227_233547_M0_T0_B1300_F0_bestfinal_55_mae_1.62.keras |
| run_05 | IDM | trainsamples_straight_all_revphase_filtered.csv | 已完成（mask修复后） | MAE=1.1065, RMSE=1.3880, MSE=1.9265 | 31 / 133 | 15m13s / 6.86 s/ep | idm_model0_20261228_081417_M0_T0_B1300_F0_bestfinal_31_mae_1.1083.keras |
| run_06 | FVDM | trainsamples_straight_all_revphase_filtered.csv | 已完成（mask修复后） | MAE=1.5081, RMSE=1.8465, MSE=3.4095 | 7 / 109 | 12m24s / 6.83 s/ep | fvdm_model0_20261228_082936_M0_T0_B1300_F0_bestfinal_7_mae_1.50.keras |

说明：训练配置统一为 `epochs=2000, lr=1e-4, patience=100 epochs, 60/20/20 random split (seed=42), batch=1300, unit=128, layNum=32, dt=0.5, trainvalmode=0`；模型已含 2026-12-27 物理/逻辑修复（IDM `s_opt` 标准动态 Δv 形式、FVDM `V_des` 指数饱和与固定车长 4m、消失判定与偏移修正等；红灯制动逻辑按人工意见保持原样）以及 2026-12-28 `mask_pos_valid = tf.logical_not(init_vanished)` 修复；数据集为 A01 相位 v4 过滤集。

## 与归档 dt=0.1（修复前）及 mask 修复前对比

| 模型/数据集 | dt=0.1 归档（MAE / RMSE） | dt=0.5 mask修复前（MAE / RMSE） | dt=0.5 mask修复后（MAE / RMSE） | 变化（相对 mask修复前） |
|:---|:---|:---|:---|:---|
| IDM / 5-6-7 | 1.5073 / 1.7692 | 0.9506 / 1.2025 | —（未重跑，无受影响样本） | — |
| FVDM / 5-6-7 | 1.5331 / 2.3493 | 1.1295 / 1.3356 | —（未重跑，无受影响样本） | — |
| IDM / 直行 | 1.7617 / 2.2059 | 4.3948 / 18.0469 | **1.1065 / 1.3880** | MAE 下降 74.8%，RMSE 下降 92.3% |
| FVDM / 直行 | 3.0252 / 4.2721 | 1.6755 / 4.4401 | **1.5081 / 1.8465** | MAE 下降 10.0%，RMSE 下降 58.4% |

注：直行数据集的 RMSE 长尾已定位并修复——主车原始位置 0.84m + `vehpos_offset`（负值）后被平移到负数，被 `mask_pos_valid = pos_in > 0.0` 误判为无效槽位而冻结，240 步未消失返回 120s；修复后 run_05（IDM 直行）测试 MAE=1.1065/RMSE=1.3880（原 4.3948/18.0469），run_06（FVDM 直行）测试 MAE=1.5081/RMSE=1.8465（原 1.6755/4.4401），与 numpy 预分析（约 1.19/1.8、1.52/1.88）一致。归档 dt=0.1 的 ResNet-MLP 结果：5-6-7 MAE=0.7855/RMSE=1.0510；直行 MAE=0.4917/RMSE=0.6459。
