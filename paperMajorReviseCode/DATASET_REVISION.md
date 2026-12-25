# 大修数据集重建说明（paperMajorReviseCode）

对应稿件：applsci-4751113，*Hybrid Model for Predicting the Stop-Line Crossing Time of Queued Vehicles at Red-Light Intersections*
生成脚本：[build_revise_datasets.py](build_revise_datasets.py)（可重复执行，RNG seed=42）
统计快照：[build_summary.json](build_summary.json)
输出目录：[datasets/](datasets)

## 1. 数据来源

| 用途 | 源文件 | 说明 |
|:---|:---|:---|
| 原始论文数据集 | [../trainsamples_lane_5_6_7.csv](../trainsamples_lane_5_6_7.csv) | 20,437 行 × 51 列，lane 5/6/7，0~8999 帧（30 fps，300 s） |
| **修订后的相位** | [../../CitySimDataEnhance/l1_out/lane_signal_state.csv](../../CitySimDataEnhance/l1_out/lane_signal_state.csv) | 由 `CitySimDataEnhance/phase_from_tracks.py`（v3，2026-12-15）重提取：9000 帧 × 24 车道，`0=绿含黄，1=红含全红`；lane 5/6/7 共用同一相位时间线 |
| 轨迹切分 | [../../CitySimDataEnhance/IntersectionA-01.csv](../../CitySimDataEnhance/IntersectionA-01.csv) | 仅读 `frameNum,carId,laneId`；按 carId 在帧间隔 >5 帧处切为独立轨迹段 |

修订后 lane 5/6/7 的最终相位区间（写入 `datasets/phase_intervals_lanes567.csv`）：

| 状态 | 帧区间 | 秒区间 | 时长 |
|:---|:---|:---|:---:|
| 红（含全红） | [0, 810) | 0.0–27.0 s | 27.0 s |
| 绿（含黄） | [810, 2733) | 27.0–91.1 s | 64.1 s |
| 红 | [2733, 6452) | 91.1–215.067 s | 123.967 s |
| 绿 | [6452, 8271) | 215.067–275.7 s | 60.633 s |
| 红 | [8271, 9000) | 275.7–300.0 s | 24.3 s |

- 由表内绿灯起点（810、6452）可得周期 5642 帧 = **188.07 s**（原理文档给出共识周期 187.1 s；此处采用最终状态表实测的 5642 帧，保持与逐帧表一致）。
- 300 s 观测窗仅覆盖约 1.6 个周期，因此周期互斥划分只能得到 3 个周期块（见 §4）。

## 2. 与原始数据集的变换

### 2.1 主数据集（可作 `--csv_path` 直接替代原文件）

`datasets/trainsamples_lane_5_6_7_revphase.csv`：**20,437 行，保持原始行序**；前 51 列与原数据集完全同名同序；末尾新增 `row_id`（0..20436，原表行号，用于关联条件/场景/划分文件）。

**唯一变换：`redLightRemainingTime`（单位：帧 @30 fps）**

```
修订相位剩余红灯时间 =
    若该 (lane, frameNum) 处于红灯区间：red_end_rev_frame − frameNum
    若处于绿灯区间：0
其中 red_end_rev_frame = 当前红灯区间的结束帧（下一绿灯首帧），来自 lane_signal_state.csv
```

其余 50 列未改（浮点经 CSV 读写有 ≤4×10⁻¹⁵ 的写出误差，数值等价）。

变换统计（`build_summary.json → phase`）：

| 指标 | 旧 `redLightRemainingTime` | 修订后 |
|:---|:---:|:---:|
| min | 1 | 0（红灯最后帧为 1） |
| 中位数 | 478 | 428 |
| 均值 | 673.57 | 609.25 |
| max | 2826 | 2710 |
| 与旧值相关系数 | — | 0.9989 |
| 修订−旧（帧） | — | mean −64.3，median −50，范围 [−116, 0] |

- 18,290 / 20,437 行的值发生变化；2,147 行恰好相同；1,329 行为绿灯（由原正值改为 0）；19,108 行为红灯。
- 修订后剩余红灯时间系统性小于旧值（旧值由"队首由停→动"检测，通常晚于真实绿灯起点），**不会更大**。

### 2.2 过滤后样本

按训练代码现有过滤条件（`queued_vehicles>5 or ==0`、`time_to_vanish>900`、`time_to_vanish<redLightRemainingTime`）过滤：

| 数据集 | 过滤后行数 |
|:---|:---:|
| 原始（旧 red 值） | 7,816 |
| 修订后（新 red 值） | **7,907** |

- 新增保留 91 行；**原保留的 7,816 行无一行被剔除**（`kept_both=7,816`，`removed_by_revision=0`）。
- 原因：修订剩余红灯 ≤ 旧值，`time_to_vanish < redLightRemainingTime` 条件更宽松；修订后的过滤仅剔除 2,147 行（全部原本也已被旧口径剔除）。

文件：`datasets/trainsamples_lane_5_6_7_revphase_filtered.csv`（7,907 行，列同主数据集含 `row_id`）。

### 2.3 新增相位特征表（不改动训练输入，供分析/新特征使用）

- `datasets/phase_features_lanes567.csv`：27,000 行（9000 帧 × 3 车道），列：
  `frameNum, lane, is_red, elapsed_frames, remaining_frames, cur_segment_frames, cycle_frames, cycle_id, red_future_1s..red_future_10s`
  - `remaining_frames` 与主数据集 `redLightRemainingTime` 同口径（帧）；
  - `red_future_ts` = 帧 `f+30t` 的真实红灯状态（0/1），用于 R3.8/R1.1 的"已知未来 1~10 s 配时"分析。
- `datasets/phase_intervals_lanes567.csv`：每条车道红/绿区间表。

## 3. 回复审稿意见用数据集

所有补充文件的 `row_id` 均指向 **原始 `trainsamples_lane_5_6_7.csv` 的行号**（0-based）。

### 3.1 条件分层与划分元数据：`datasets/sample_conditions.csv`（20,437 行）

列：`row_id, carID, lane, frameNum, trajectory_id, cycle_id, cycle_frames, trajectory_frame_span, queue_len, queue_len_bin, main_car_position_m, main_position_bin, target_position_bin, revised_is_red, remaining_red_frames, remaining_red_s, remaining_red_bin, in_orig_filtered, in_rev_filtered, split_trajectory, split_cycle, undetected_count`

- `trajectory_id`：由 `IntersectionA-01.csv` 按 carId 在帧间隔 >5 帧切段；样本中 20,437 行全部命中，共 **26 条样本轨迹**。
- `queue_len`：按训练代码 bug 修补后的位置计算的主车前方排队车辆数；分布 `{0:10690, 1:3422, 2:2025, 3:1720, 4:1720, 5:860}`。
- `cycle_id`：由修订相位表绿灯起点定义，`-1 / 0 / 1` 三块；行数 `{-1: 10747, 0: 6898, 1: 2792}`。
- 条件分箱（供 R1.5 细分评估）：
  - `queue_len_bin`：0 / 1 / 2 / 3 / 4+（4+ 含 4 与 5）
  - `target_position_bin`：`<10m` / `10-20m` / `20-30m` / `30-40m` / `>=40m`（`main_car_position_m` 为主车距车道起点）
  - `remaining_red_bin`：`0(green)` / `(0,5]s` / `(5,10]s` / `(10,20]s` / `>20s`
  - `undetected_count`：基础数据集为 0；场景文件见 §3.3
- `in_orig_filtered` / `in_rev_filtered`：是否通过旧/新过滤（1/0）。

### 3.2 互斥划分

| 文件 | 划分方式 | 行数分布 |
|:---|:---|:---|
| `datasets/split_trajectory_disjoint.csv` + `sample_conditions.csv:split_trajectory` | 26 条轨迹按 70/15/15 分组，**同一轨迹不同时出现在 train/val/test** | train 18 条轨/12,697 行；val 4 条轨/5,024 行；test 4 条轨/2,716 行 |
| `datasets/split_signalcycle_disjoint.csv` + `sample_conditions.csv:split_cycle` | 按 `cycle_id` 互斥：train=cycle 0，val=cycle -1，test=cycle 1（及其后） | train 6,898 行；val 10,747 行；test 2,792 行 |

注意：
- 单交叉口（只有 IntersectionA-01）无法做 intersection-disjoint 划分；`IntersectionA-02.csv`、`IntersectionA-09.csv` 在 CitySimDataEnhance 中存在，但尚无同口径修订相位表，需后续补做。
- 300 s 仅 1.6 个周期，周期互斥划分块较粗（cycle -1 为 0–27 s 片段）；建议汇报时说明这一限制。

### 3.3 感知丢失场景数据集（R1.1、R1.3、R2.5）

均在**修订后主数据集**的槽位数组上做删除（删除的槽位左侧补位、尾部补 `-1`，与训练代码 `remove_onevehicle_slot` 的数组语义一致），并保证删除后**前方至少还剩 1 辆排队车**。每文件列 = 原始 51 列 + `row_id, scenario, undetected_count`。

| 文件 | 场景定义 | 行数 | 平均删后排队数 |
|:---|:---|---:|---:|
| `miss_rand1.csv` | 从主车前方排队车中**随机删除 1 辆**（baseline 随机漏检） | 6,325 | 2.224 |
| `miss_rand2.csv` | 随机删除 2 辆（要求原 `queue_len>=3`） | 4,300 | 1.800 |
| `miss_consec2.csv` | 队列中**相邻 2 辆**连续丢失（要求 `queue_len>=3`） | 4,300 | 1.800 |
| `miss_density.csv` | 遮挡/密度相关：删除队尾连续 `ceil(queue_len/2)` 辆（至少保留 1 辆） | 6,325 | 1.408 |
| `miss_persistent.csv` | 持续性丢失：同一轨迹各帧持续丢失同一队列秩（rank=0，最靠近主车前方的第 1 辆） | 6,325 | 2.224 |

说明：这些是**可复现的人工感知失效场景**；`miss_rand1` 对应当前代码 `trainvalmode=1` 的随机删 1 车语义，`miss_rand2` 对应随机删 2 车；`miss_consec2 / miss_density / miss_persistent` 为 R1.1 要求的"连续、相关、持续性、队列密度/遮挡相关"扩展场景。场景文件只包含满足删除条件的样本，故行数不同；`row_id` 可回溯到原始行并与 `sample_conditions.csv` 连接。

## 4. 与审稿意见的对应

| 审稿点 | 数据集支撑 |
|:---|:---|
| R1.1 / R2.6 感知失效场景更真实 | §3.3 五个场景文件 |
| R1.1 数据泄漏排查 / 互斥测试 | §3.2 轨迹互斥、信号周期互斥划分；§3.1 给出 `trajectory_id/cycle_id` 便于核查 |
| R1.1 / R2.5 重复训练与统计 | 所有文件含固定 `row_id`，各次训练可使用同一划分；场景文件固定 seed |
| R1.3 / R2.5 消融 | 场景数据 + 基础/过滤数据；区域/条件字段可用于分组误差 |
| R1.4 / R2.4 可复现性 | `build_revise_datasets.py` + `build_summary.json`；样本量/分布见 §3.1 |
| R1.5 运行条件细分 | §3.1 分箱：`queue_len_bin`、`target_position_bin`、`remaining_red_bin`（以及场景文件的 `undetected_count`） |
| R2.1 / R3.3 相位口径 | §1 修订相位（V2X 真值表）与 §2 变换；`phase_features_lanes567.csv` 提供未来 1~10 s 状态 |
| R4.Q1 4 类→5 类 | 基础数据集不变，`num_types` 作为训练参数可做 3/4/5 类对照（无需改数据） |

## 5. 复现与使用

```bash
cd paperMajorReviseCode
python build_revise_datasets.py

# 用修订相位数据集训练（示例：修改 --csv_path）
python ../model9idmRTlost.py --csv_path datasets/trainsamples_lane_5_6_7_revphase.csv \
    --model 0 --trainvalmode 0 --nC 0 --epochs 300 ...
```

路径可用环境变量覆盖：`ORIG_CSV`、`STATE_CSV`、`RAW_CSV`。

## 6. 局限

1. 仅基于 IntersectionA-01（单交叉口、300 s、26 条样本轨迹），**无法真正做 intersection-disjoint**；跨路口外部验证需先用 `IntersectionA-02/09.csv` 走同套相位提取 + 样本流水线。
2. 修订相位是 `phase_from_tracks.py` 从轨迹反演的配时表（论文口径：车路协同已知配时）；其"未来状态"仅为该表内的真值，不含实时预测误差。
3. 感知丢失场景是人工构造（随机/连续/持续/密度遮挡），不能替代真实感知失效数据；应按 R1.6 在论文中明确这一限制。
4. 轨迹互斥划分的 test/val 轨迹数较少（4/4），多次训练统计应配合多种子重复（R1.1）。

---

# 7. 增加其他直行车道的排队样本（22/23/24）

生成脚本：[build_straight_lane_augment.py](build_straight_lane_augment.py)；统计：[augment_summary.json](augment_summary.json)

## 7.1 车道选择（只取纯直行）

| 车道 | 方向/类型 | 长度 | 是否加入 | 原因 |
|:---|:---|:---:|:---:|:---|
| 5, 6, 7 | 西进口直行 | 48.8–49.3 m | 已有 | 原论文数据集 |
| **22, 23, 24** | **东进口直行** | **50.1–50.4 m** | **新增** | 纯直行、长度 ≥20 m，满足 CitySimDataEnhance / `lane_roles.py` 排队提取规则 |
| 14, 15, 31, 32, 33 | 南北向直行入口 | ~12 m | 排除 | 车道长度 < `MIN_QUEUE_LEN_M=20`，按人工规则不提取排队 |
| 16 | 直行+右转混合 | 13.5 m | 排除 | 不是纯直行 |
| 其余（12/13、17–21、25–30、34） | 左/右转 | — | 排除 | 不是直行 |

所以新增直行车道只有 **22/23/24**。

## 7.2 新样本生成口径（与原项目对齐）

数据源：`CitySimDataEnhance/IntersectionA-01.csv`（轨迹） + `CitySimDataEnhance/l1_out/lane_signal_state.csv`（修订相位） + `output_lane_map/lanes_summary.csv`（车道几何）。

- **红灯帧**：仅取修订相位 `lane_signal_state.csv` 中该车道状态=1 的帧；不再使用旧的"队首由停→动"检测。
  - 22/23/24 修订相位：红 [0,13)、[1648,5557)、[7135,8164)、[8316,9000)；绿 [13,1648)、[5557,7135)、[8164,8316)。
  - 与 5/6/7（红 [0,810)、[2733,6452)、[8271,9000)）为对向互补相位。
- **`redLightRemainingTime`** = 当前红灯区间结束帧 − `frameNum`（帧 @30fps；与 §2 同公式）。
- **位置口径**：`car_position`、`car_position_i` = 距停止线的距离（米，沿车道行驶方向，越小越靠近停止线），按升序写入 `car_position_0..19`、`car_speed_0..19`，空槽 -1，最多 20 辆。
- **`time_to_vanish`** = 该车在本车道最后出现帧 − 当前帧（与原始 test1/test2 相同；已验证流水线同口径）。
- **`min_speed`** = 该车在本车道的最小速度（m/s）。
- **车道特征**（复刻 test1 原公式，而非 pipeline 的整车道统计）：
  - `laneMaxSpeed` = 各车 maxSpeed 的 95 分位
  - `laneAvgSpeed` = 各车 avgSpeed 的 50 分位
  - `maxAcceleration` = 各车 max(diff(speed)/diff(frameNum)) 的 95 分位
- 生成后再用**本项目训练过滤条件**筛选（`queued_vehicles ∈ [1,5]`、`time_to_vanish ≤ 900`、`time_to_vanish ≥ redLightRemainingTime`；`lost=0`）。

## 7.3 新样本数量与过滤结果

| 指标 | lane 22 | lane 23 | lane 24 | 合计 |
|:---|---:|---:|---:|---:|
| 红灯帧内原始样本（过滤前） | 13,196 | 15,306 | 12,525 | **41,027** |
| 通过项目限制（过滤后） | 2,514 | 3,343 | 2,456 | **8,313** |

- 过滤前 `queued_vehicles` 分布：`{0:12178, 1:10179, 2:7821, 3:5134, 4:4391, 5:1324}`
- 过滤后 `queued_vehicles` 分布：`{1:2302, 2:2033, 3:1823, 4:1622, 5:533}`（全部在项目允许的 1..5 内）
- 过滤后 `time_to_vanish` 范围：[86, 900] 帧；全部满足 `time_to_vanish ≥ redLightRemainingTime`。
- 过滤后新样本总耗时/样本结构：每帧最多 20 车槽、无缺失。

新车道特征值（原始公式）：

| 车道 | laneMaxSpeed (m/s) | laneAvgSpeed (m/s) | maxAcceleration (m/s/frame) |
|:---:|:---:|:---:|:---:|
| 22 | 17.174 | 8.059 | 0.2483 |
| 23 | 16.851 | 9.950 | 0.2097 |
| 24 | 15.134 | 8.367 | 0.2566 |
| 5/6/7（原） | 19.47–22.43 | 12.96–15.48 | 0.1816–0.2044 |

## 7.4 输出文件

| 文件 | 行数 | 说明 |
|:---|---:|:---|
| `datasets/straight_lanes_22_24_revphase.csv` | 41,027 | 仅新直行车道 22/23/24，原始 51 列 + `row_id` + `data_source` |
| `datasets/straight_lanes_22_24_revphase_filtered.csv` | 8,313 | 上述通过本项目样本限制的样本 |
| `datasets/trainsamples_straight_all_revphase.csv` | 61,464 | 原 5/6/7 修订相位（20,437）+ 新增 22/23/24（41,027），51 列 + `row_id` + `data_source` |
| `datasets/trainsamples_straight_all_revphase_filtered.csv` | 16,220 | 原 5/6/7 修订过滤（7,907）+ 新增过滤（8,313）；**可直接作 `--csv_path`** |
| `datasets/sample_conditions_augmented.csv` | 61,464 | 合并后的条件/轨迹/周期/分箱元数据 |
| `datasets/split_trajectory_disjoint_augmented.csv` | — | 合并轨迹的 70/15/15 互斥划分表 |

（`row_id` 规则：0–20436 为原 5/6/7 修订相位表；20437–61463 为新增 22/23/24 全量顺序；`data_source` 为 `orig_5_6_7_revphase` / `new_22_23_24_revphase`。）

## 7.5 与原始数据集的差异汇总

| 项目 | 原始 `trainsamples_lane_5_6_7.csv` | 修订+新增训练集（filtered） |
|:---|:---:|:---:|
| 车道数 | 3（5/6/7） | **6（5/6/7/22/23/24）** |
| 全量样本行数 | 20,437 | 61,464 |
| 通过项目过滤后行数 | 7,816（旧 red 口径） | **16,220**（5/6/7 修订 7,907 + 22/23/24 8,313） |
| 相位来源 | 旧"队首停→动"时间（按车道 5/6/7 共用） | **修订相位表** `lane_signal_state.csv`；东西向互补（22/23/24 与 5/6/7 相序相反） |
| `redLightRemainingTime` | 最大值 2826，均值 673.6 | 5/6/7 修订：均值 609.3；22/23/24 按 22–24 红灯区间 |
| 进入过滤后的纬度 | 只含西进口直行 | 西进口 + **东进口直行**；覆盖两种相反相位/不同流量特征 |
| 车道动力学特征 | laneMaxSpeed 19.47–22.43；laneAvgSpeed 12.96–15.48 | 新增 22–24 车道 laneMaxSpeed 15.13–17.17、laneAvgSpeed 8.06–9.95（数值更低），与原车道的差异提供了跨进口泛化测试样本 |
| 数据列 | 51 列（`carID`…`min_speed`） | 原 51 列 + `row_id` + `data_source`（模型只取显式特征列，兼容） |
| 新增样本合规 | — | 过滤后全部满足 `queued 1..5`、`ttv ≤ 900`、`ttv ≥ redTime`，无 NaN，槽位排序合法 |

## 7.6 训练前的必要代码映射

新车道 22/23/24 未在原 `model9*RTlost.py` 的 `LANE_POS_MAP` 中，直接加载时 `intersection_pos` 会是 NaN。以下为**手动修改建议**（本次未自动改代码）：

```python
LANE_POS_MAP = {5: 53.05, 6: 53.13, 7: 53.30,
                22: 50.15, 23: 50.10, 24: 50.44}
```

三个文件（`model9idmRTlost.py` / `model9w99RTlost.py` / `model9fvdmRTlost.py`）及 `modelsLostReg.py` 中同名映射都需同步（取值取自 `lanes_summary.csv` 的 `length_m`，使 `intersection_pos − car_position` 得到距车道起点位置，保证排队判断与生成口径一致）。

## 7.7 使用方式

```bash
# 直接加载已经过项目过滤的合并训练集（推荐）
python ../model9idmRTlost.py \
  --csv_path datasets/trainsamples_straight_all_revphase_filtered.csv \
  --model 0 --trainvalmode 0 --nC 0 --epochs 300 ...
```

说明：`--csv_path` 需写成相对当前模型脚本可访问的路径（上例假设在 paperMajorReviseCode 目录执行或在同目录调整相对路径）。
