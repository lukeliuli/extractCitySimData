# 0+ README（大修工作目录）

## 1. 项目简介

本项目围绕论文 *Hybrid Model for Predicting the Stop-Line Crossing Time of Queued Vehicles at Red-Light Intersections*（Applied Sciences，applsci-4751113，Pending major revision）的大修工作。

核心方法：ResNet-like MLP + 微观跟车仿真（IDM / FVDM；论文与代码副本均不保留 W99）+ 漏检车辆识别、虚拟插车与双路径融合。

本目录 `paperMajorReviseCode/` 用于**大修期间的代码副本、数据生成、实验和文档**；主目录 `E:\myCodes\extractCitySimData\` 的原代码保持不动。

## 2. 协作规则（必读）

见 [0+AI+Agent规则.md](0+AI+Agent规则.md)。关键约束：

1. 代码从主目录复制到本目录后再改，不改主目录；
2. 输入输出尽可能一致；
3. 非超参数选项不宜过多（一般 ≤6，过多则拆新主程序）；
4. 论文已无 W99，代码中也不应保留 W99；保留 IDM、FVDM、resnetlike-MLP（副本 W99 已于 2026-12-26 清理）；
5. 重大代码问题必须先人工审核后修改，否则不改；
6. 任何运行/修改前先确认；文档保持简洁，历史信息追加到汇总文档。

## 3. 当前状态（2026-12-27）

- **数据（2026-12-27 已切换 A01 相位 v4）**：按 `CitySimDataEnhance/1+从轨迹提取交叉口车道配时原理规则和结果分析_v4.md` 及 `l1_out/lane_signal_state_v4.csv` 重新生成全部数据集；A01 相位表见 [1+A01相位表_v4.md](1+A01相位表_v4.md) 与 `datasets/A01_phase_table_v4*.csv`；详见 [1+数据优化增强.md](1+数据优化增强.md)。
  - 过滤后：5/6/7 **7,073** 行；22/23/24 新直行 **8,144** 行；直行合并 **15,217** 行；转弯 3/4/20/21 **15,119** 行；直行+转弯合并 **30,336** 行；均满足 queued 1..5、ttv≤900、ttv≥redTime、redTime>0、无 NaN。
- **代码副本**：
  - `model9w99RTlost.py`、`tf_w99v2_simulation.py` 已按人工确认从副本删除；
  - `model9idmRTlost.py` / `model9fvdmRTlost.py` 的 `trainvalmode` 位运算 bug（#1）已修复；
  - 两个模型副本的 `model=0, trainvalmode=0` 已加入 `--patience`（默认 100 epochs）、60/20/20 随机划分（`random_state=42`）及独立测试集评估；
  - 其余已知重大问题见 [0+重大问题.md](0+重大问题.md)，仍待人工审核。
- **环境**：已实测远程 1660Ti 环境并记录于 [1+运行配置环境.md](1+运行配置环境.md)。
- **远程训练（2026-12-27 切换 v4 数据 + patience=50 重训）**：已中断原 v3 相位队列（FVDM/直行在 epoch ~480 被停止）；原 v3 相位结果（`run_01`~`run_05`，及 `layNum=128/unit=256` 更早期结果）分别归档到 `2+运行结果_RUN/_archive_v3phase_laynum32_unit128_20261227/` 和 `_archive_laynum128_unit256_20261226/`，不作为本轮论文结果。
- **新训练配置**：`epochs=2000, lr=1e-4, patience=50 epochs, 60/20/20 (seed=42), batch=1300, unit=128, layNum=32, dt=0.1, trainvalmode=0`；数据集为 v4 相位更新后的 `trainsamples_lane_5_6_7_revphase_filtered.csv`（7,073行）与 `trainsamples_straight_all_revphase_filtered.csv`（15,217行）。**2026-12-27 16:56 已上传并启动新队列**（日志确认 `patience=50`、数据集 5/6/7 为 7,073 行；当前 `[1/6]` 运行中）。
- **结果集中目录**：`2+运行结果_RUN/`（运行标记 `RUN`，子文件夹 `run_01`~`run_06` 按运行次数编号）；每个运行目录包含 `models/`（最终模型）、`logs/`（原始日志）、`analysis/`（`summary.md`、`metrics.json`、`training_curve.csv`）。取回脚本：[collect_remote_results.py](collect_remote_results.py)（后台轮询受远程 SSH 抖动影响，当前以手动/下次检查取回为准）。

- **2026-12-28 进展**：
  - 修复 `mask_pos_valid` 主车负位置冻结 bug，重跑直行 IDM/FVDM（dt=0.5、patience=100）：`run_05` IDM 直行 MAE 1.1065/RMSE 1.3880、`run_06` FVDM 直行 MAE 1.5081/RMSE 1.8465；更新 [2+运行结果_RUN/README.md](2+运行结果_RUN/README.md)。
  - 生成 A01–A12 全量多站直行数据库（150,677 行、10 站、4 套审稿互斥划分）：`datasets/full_multisite_v4/`，详见 [1+全量跨站数据库与测试分析.md](1+全量跨站数据库与测试分析.md)。
  - 现有 A01 模型零样本跨站评估（全部 150,677 行）：IDM 1.1868/1.5011、FVDM 1.2889/1.6336、ResNet-MLP 1.1205/1.4450；外部站点 A02–A12 上 1.1938/1.5112、1.2544/1.5995、1.1913/1.5089；无 >10s 误差或 120s 超时长尾。
  - 全量多站 intersection 互斥重训队列已启动（远程 1660Ti，11:44:58，IDM→FVDM→ResNet-MLP，`run_full_intersection.bat`，日志 `tmpModes/full_runs/`），结果待取回。
  - 换机复现说明与数据校验清单见 [1+换机复现说明.md](1+换机复现说明.md)；大 CSV/模型被 `.gitignore` 排除，Git 仅上传代码、文档与统计/校验文件，重生成方法与 sha256 见该文档及 `datasets/full_multisite_v4/repro_manifest.json`。

## 4. 代码文件导航与说明

### 4.1 快速入口（按任务找文件）

| 我要做什么 | 入口文件 | 说明 |
|:---|:---|:---|
| 重生成修订相位主数据集 / 缺失场景 / 条件划分 | [build_revise_datasets.py](build_revise_datasets.py) | 读取原数据与 CitySimDataEnhance 修订相位，输出 `datasets/` 下主数据集及辅助表 |
| 生成 22/23/24 直行车道等待队列样本 | [build_straight_lane_augment.py](build_straight_lane_augment.py) | 输出 `straight_lanes_22_24_*`、`trainsamples_straight_all_revphase*` |
| 生成 3/4/20/21 转弯车道等待队列样本 | [build_turn_lane_augment.py](build_turn_lane_augment.py) | 仅生成转弯数据（`turn_lanes_*`、直行+转弯合并集），不参与代码测试 |
| 比较原始/修订/新增数据集差异 | [compare_datasets.py](compare_datasets.py) | 输出 `dataset_diff_*.csv`，对应 [1+数据优化增强.md](1+数据优化增强.md) §8 |
| 运行 IDM 混合模型（主模型） | [model9idmRTlost.py](model9idmRTlost.py) | 依赖 [tf_idm_simulation.py](tf_idm_simulation.py)、[modelsLostReg.py](modelsLostReg.py) |
| 运行 FVDM 混合模型 | [model9fvdmRTlost.py](model9fvdmRTlost.py) | 依赖 [tf_fvdm_simulation.py](tf_fvdm_simulation.py)、[modelsLostReg.py](modelsLostReg.py) |
| 查函数/常量/模型口径细节 | [0+代码速查.md](0+代码速查.md) | 更细的函数、参数与已知问题索引 |

### 4.2 代码文件清单

| 文件 | 类型/作用 | 关键入口/说明 | 当前状态/注意 |
|:---|:---|:---|:---|
| [build_revise_datasets.py](build_revise_datasets.py) | 数据构建 | 生成修订相位主数据、相位特征、条件表、互斥划分、缺失场景；支持 `STATE_CSV` 环境变量指定相位表 | 已用 v4 相位重跑产出 `datasets/`；重跑前确认不覆盖必要结果 |
| [build_straight_lane_augment.py](build_straight_lane_augment.py) | 数据构建 | 直行车道 22/23/24 样本生成与合并；支持 `STATE_CSV` | 已用 v4 相位重跑；输出 15,217 行直行合并过滤集（redTime>0） |
| [build_turn_lane_augment.py](build_turn_lane_augment.py) | 数据构建 | 信号控制转弯车道 3/4/20/21 样本生成（按规则筛选） | 已运行；只产数据，不做转弯代码修改/测试 |
| [compare_datasets.py](compare_datasets.py) | 统计分析 | 对比原始/修订/直行合并数据集的行数、分布、槽位占用 | 已运行；输出 `dataset_diff_*.csv` |
| [collect_remote_results.py](collect_remote_results.py) | 结果取回/分析 | 从远程 1660Ti 取回模型/日志并生成分析（`--watch` 自动轮询） | v3 相位 run_01~run_05 已归档；待 v4 新队列启动后重新取回 run_01~run_06 |
| [model9idmRTlost.py](model9idmRTlost.py) | 模型主程序 | `--model 0` MLP+IDM 端到端；`--model 1` MLP 直接回归；`--model 2/3/4` 漏检/联合分支；`train_model_mlp_cf()` | 副本已扩 `LANE_POS_MAP` 到 5/6/7/22/23/24；已修 #1；已加 patience/60-20-20/test 评估；其他已知问题待审 |
| [model9fvdmRTlost.py](model9fvdmRTlost.py) | 模型主程序 | `--model 0` MLP+FVDM 端到端；其余分支同 IDM | 同上（无转弯映射；未接入转弯数据） |
| [tf_idm_simulation.py](tf_idm_simulation.py) | TF 物理仿真 | `tf_idm_simulation(nn_output, raw_batch, ...)` 可微 IDM 仿真，输出过线时间（秒） | 供 IDM 模型调用；修改需谨慎 |
| [tf_fvdm_simulation.py](tf_fvdm_simulation.py) | TF 物理仿真 | `tf_fvdm_simulation(...)` 可微 FVDM 仿真，输出过线时间（秒） | 供 FVDM 模型调用；修改需谨慎 |
| [modelsLostReg.py](modelsLostReg.py) | 数据处理/模型辅助 | `count_queued_vehicles`、缺失车辆/槽位删除与样本生成等公共函数 | 被模型 import；其中 #2~#4 等已知重大问题尚未修，需人工审核 |

> 说明：W99 相关副本（`model9w99RTlost.py`、`tf_w99v2_simulation.py`）已清理，不在本目录；主目录原 W99 文件仅作历史保留。转弯数据集输出在 `datasets/`，没有对应训练代码改动。

### 4.3 常用运行命令（人工确认后再执行）

```bash
cd E:/myCodes/extractCitySimData/paperMajorReviseCode

# 数据生成/对比（注意会写 datasets/）
python build_revise_datasets.py
python build_straight_lane_augment.py
python build_turn_lane_augment.py
python compare_datasets.py

# 模型训练示例（参数按当前日志基线 + 人工覆盖；需先确认数据口径与远程 GPU）
python model9idmRTlost.py \
  --csv_path datasets/trainsamples_lane_5_6_7_revphase_filtered.csv \
  --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 \
  --unit 256 --layNum 128 --dt 0.1 \
  --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100
```

> 全量训练在远程 1660Ti 上执行（见 [1+运行配置环境.md](1+运行配置环境.md)）；本地仅做轻量校验。远程需先加 `PATH=C:\myCode\envs\tf29\Library\bin;%PATH%`，并用 `python -u` 重定向日志。

## 5. 文档导航

| 文档 | 用途 |
|:---|:---|
| [0+AI+Agent规则.md](0+AI+Agent规则.md) | 协作/修改/文档规则 |
| [0+重大问题.md](0+重大问题.md) | 22 项静态审查问题及修复状态 |
| [0+实时规划运行计划.md](0+实时规划运行计划.md) | 按审稿人/逐条意见的修改清单（由易到难）+ 独立代码重大问题清单，留人工意见/确认栏 |
| [0+计划安排和结果分析.md](0+计划安排和结果分析.md) | 历史计划/执行/结果汇总 |
| [0+代码速查.md](0+代码速查.md) | 代码、函数、常量与口径速查 |
| [0+文件和项目速查.md](0+文件和项目速查.md) | 目录、文件、数据集清单 |
| [1+审稿意见与修改方案.md](1+审稿意见与修改方案.md) | 审稿意见原文/中译/初步方案 |
| [1+回复意见整理.md](1+回复意见整理.md) | R1.4/R2.2/R2.3/R3.2/R3.3/R4.Q2/R4.Q4 等回复与修改稿整理 |
| [1+数据优化增强.md](1+数据优化增强.md) | 数据生成、修订相位、新增直行/转弯车道、差异说明 |
| [1+运行配置环境.md](1+运行配置环境.md) | 远程 1660Ti 环境实测与运行配置 |
| [2+运行结果_RUN/README.md](2+运行结果_RUN/README.md) | 6 次远程运行结果/模型/日志/分析集中索引 |
