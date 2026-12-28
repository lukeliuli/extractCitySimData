# -*- coding: utf-8 -*-
"""从远程 1660Ti 取回运行结果到本机：2+运行结果_RUN/run_0X/{models,logs,analysis}。

用法：
    python collect_remote_results.py            # 取回当前所有已完成的运行
    python collect_remote_results.py --watch    # 持续轮询，完成后自动取回
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "2+运行结果_RUN"
ENHANCE = Path(r"E:\myCodes\CitySimDataEnhance")
sys.path.insert(0, str(ENHANCE))
import pc_exec  # noqa: E402

BS = "\\"
REMOTE_BASE = "C:" + BS.join(["", "myCode", "extractCitySimData", "paperMajorReviseCode"])

RUNS = [
    {"idx": 1, "label": "resnetMlp_567", "model": "ResNet-MLP", "dataset": "trainsamples_lane_5_6_7_revphase_filtered.csv", "log": "tmpModes/full_mlp_567_stdout.log", "script": "model9idmRTlost.py"},
    {"idx": 2, "label": "resnetMlp_straight", "model": "ResNet-MLP", "dataset": "trainsamples_straight_all_revphase_filtered.csv", "log": "tmpModes/full_mlp_straight_stdout.log", "script": "model9idmRTlost.py"},
    {"idx": 3, "label": "idm_567", "model": "IDM", "dataset": "trainsamples_lane_5_6_7_revphase_filtered.csv", "log": "tmpModes/full_idm_567_stdout.log", "script": "model9idmRTlost.py"},
    {"idx": 4, "label": "idm_straight", "model": "IDM", "dataset": "trainsamples_straight_all_revphase_filtered.csv", "log": "tmpModes/full_idm_straight_stdout.log", "script": "model9idmRTlost.py"},
    {"idx": 5, "label": "fvdm_567", "model": "FVDM", "dataset": "trainsamples_lane_5_6_7_revphase_filtered.csv", "log": "tmpModes/full_fvdm_567_stdout.log", "script": "model9fvdmRTlost.py"},
    {"idx": 6, "label": "fvdm_straight", "model": "FVDM", "dataset": "trainsamples_straight_all_revphase_filtered.csv", "log": "tmpModes/full_fvdm_straight_stdout.log", "script": "model9fvdmRTlost.py"},
]


def run_dir(run):
    return OUT_ROOT / ("run_%02d" % run["idx"])


def parse_config(text):
    m = re.search(r"Namespace\((.*?)\)", text)
    if not m:
        return {}
    cfg = {}
    for k in ["csv_path", "epochs", "patience", "batch_size", "lr", "unit", "layNum", "dt", "model", "trainvalmode", "fixdata", "nC", "goffset"]:
        mm = re.search(k + r"=([^,\)]+)", m.group(1))
        if mm:
            v = mm.group(1).strip().strip("'")
            try:
                v = float(v) if "." in v else int(v)
            except ValueError:
                pass
            cfg[k] = v
    return cfg


def parse_metrics(text, run):
    out = {"run": run["idx"], "label": run["label"], "model": run["model"], "dataset": run["dataset"]}
    out["config"] = parse_config(text)
    m = re.search(r"过滤前:\s*(\d+)\s*个,\s*过滤后:\s*(\d+)\s*个", text)
    if m:
        out["rows_before_filter"], out["rows_after_filter"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"训练集:\s*(\d+)\s*样本,\s*验证集:\s*(\d+)\s*样本(?:,\s*测试集:\s*(\d+)\s*样本)?", text)
    if m:
        out["n_train"], out["n_val"] = int(m.group(1)), int(m.group(2))
        if m.group(3):
            out["n_test"] = int(m.group(3))

    def grab(label):
        # e.g. Training Set - MAE: 0.8626, MSE: 1.3829, RMSE: 1.1758
        m = re.search(label + r"\s*-\s*MAE:\s*([\d.eE+-]+),\s*MSE:\s*([\d.eE+-]+),\s*RMSE:\s*([\d.eE+-]+)", text)
        return ({"mae": float(m.group(1)), "mse": float(m.group(2)), "rmse": float(m.group(3))} if m else None)

    # MLP direct regression final metrics
    tr, va, te = grab("Training Set"), grab("Validation Set"), grab("Test Set")
    if te:
        out["test"] = te
    if tr:
        out["train"] = tr
    if va:
        out["val"] = va
    # Hybrid final test metric line (Test Results - RMSE: ..., MAE: ..., MSE: ...)
    m = re.search(r"Test Results\s*-\s*RMSE:\s*([\d.eE+-]+),\s*MAE:\s*([\d.eE+-]+),\s*MSE:\s*([\d.eE+-]+)", text)
    if m and "test" not in out:
        out["test"] = {"rmse": float(m.group(1)), "mae": float(m.group(2)), "mse": float(m.group(3))}
    vals = [(int(a), float(b)) for a, b in re.findall(r"Validation Results\s*-\s*RMSE:\s*[\d.eE+-]+,\s*MAE:\s*([\d.eE+-]+)", text)] if False else []
    # last validation MAE in hybrid logs
    vm = re.findall(r"Validation Results\s*-\s*RMSE:\s*[\d.eE+-]+,\s*MAE:\s*([\d.eE+-]+)", text)
    if vm and "val" not in out:
        out["val"] = {"mae": float(vm[-1])}
    # early stopping / best epoch
    m = re.search(r"Restored best validation weights from epoch\s*(\d+)\s*\(val MAE\s*([\d.eE+-]+)\)", text)
    if m:
        out["best_epoch"], out["best_val_mae"] = int(m.group(1)), float(m.group(2))
    m = re.search(r"Early stopping: validation MAE has not improved for\s*(\d+)\s*epochs.*best epoch\s*(\d+),\s*best val MAE\s*([\d.eE+-]+)", text)
    if m:
        out["early_stopped"] = True
        out["patience"] = int(m.group(1))
        out["best_epoch"], out["best_val_mae"] = int(m.group(2)), float(m.group(3))
    m = re.search(r"Restoring model weights from the end of the best epoch:\s*(\d+)", text)
    if m:
        out["best_epoch"] = int(m.group(1))
    m = re.search(r"Epoch\s*(\d+):\s*early stopping", text)
    if m:
        out["early_stopped"] = True
        out["stopped_epoch"] = int(m.group(1))
    if out.get("best_val_mae") is None and "val" in out and out["val"].get("mae") is not None:
        out["best_val_mae"] = out["val"]["mae"]
    # hybrid 日志没有单独的 "Epoch N: early stopping" 行，这里从最后一个 Epoch N/M 提取实际停止 epoch
    if out.get("stopped_epoch") is None:
        eps = re.findall(r"Epoch\s+(\d+)/(\d+)", text)
        if eps:
            out["stopped_epoch"] = int(eps[-1][0])
    # hybrid 最终恢复最佳验证权重；若未提供最佳 val 的 MSE/RMSE，则 val 以最佳 val MAE 为准
    if out.get("best_val_mae") is not None and "val" in out and out["val"].get("mse") is None:
        out["val"] = {"mae": out["best_val_mae"]}
    if "early_stopped" not in out:
        out["early_stopped"] = False
        epochs = re.findall(r"Epoch\s*(\d+)/(\d+)", text)
        if epochs:
            out["stopped_epoch"] = int(epochs[-1][0])
    # 耗时分析：日志起止时间、总耗时、实际 epoch、平均每 epoch 耗时
    stamps = re.findall(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", text, flags=re.M)
    if stamps:
        from datetime import datetime
        try:
            t0 = datetime.strptime(stamps[0], "%Y-%m-%d %H:%M:%S")
            t1 = datetime.strptime(stamps[-1], "%Y-%m-%d %H:%M:%S")
            dur = max(0.0, (t1 - t0).total_seconds())
            out["start_time"], out["end_time"] = stamps[0], stamps[-1]
            out["duration_seconds"] = round(dur, 1)
            h, rem = divmod(int(dur), 3600); m, sec = divmod(rem, 60)
            out["duration_hms"] = ("%dh%02dm%02ds" % (h, m, sec)) if h else ("%dm%02ds" % (m, sec))
            actual_ep = out.get("stopped_epoch")
            if actual_ep is None:
                eps = re.findall(r"Epoch\s+(\d+)/(\d+)", text)
                actual_ep = int(eps[-1][0]) if eps else cfg_epochs_hint(out)
            out["actual_epochs"] = actual_ep
            if actual_ep:
                out["seconds_per_epoch"] = round(dur / actual_ep, 2)
                total_ep = out.get("config", {}).get("epochs")
                if total_ep:
                    out["estimated_full_seconds"] = round(out["seconds_per_epoch"] * int(total_ep), 1)
        except Exception:
            pass
    # final saved model path
    saves = re.findall(r"Model\s+[01]\s+saved to:\s*\./tmpModes/([^\s\r\n]+\.keras)", text)
    if saves:
        out["final_model_file"] = saves[-1]
    out["completed"] = bool(re.search(r"训练流程完成", text) and (out.get("test") or out.get("val")))
    return out


def cfg_epochs_hint(out):
    return out.get("config", {}).get("epochs")


def parse_curve(text):
    """提取 (epoch, val_mae) 训练曲线；兼容 MLP 与 hybrid 日志。"""
    rows = {}
    cur = None
    for ln in text.splitlines():
        m = re.match(r"Epoch\s+(\d+)/", ln.strip())
        if m:
            cur = int(m.group(1))
            continue
        if cur is None:
            continue
        m = re.search(r"val_mae:\s*([0-9.eE+-]+)", ln)
        if m:
            rows[cur] = float(m.group(1))
        m = re.search(r"Validation Results\s*-\s*RMSE:\s*[0-9.eE+-]+,\s*MAE:\s*([0-9.eE+-]+)", ln)
        if m:
            rows[cur] = float(m.group(1))
    return sorted(rows.items())


def write_analysis(run, metrics, curve, log_path, model_path):
    adir = run_dir(run) / "analysis"
    adir.mkdir(parents=True, exist_ok=True)
    metrics["log_file"] = str(log_path.relative_to(ROOT)) if log_path else None
    metrics["model_file"] = str(model_path.relative_to(ROOT)) if model_path else None
    (adir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(adir / "training_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["epoch", "val_mae"])
        for e, v in curve:
            w.writerow([e, v])
    cfg = metrics.get("config", {})
    lines = [
        "# 运行结果分析（run_%02d）" % run["idx"],
        "",
        "- 模型：%s" % run["model"],
        "- 数据集：`%s`" % run["dataset"],
        "- 脚本：`%s`" % run["script"],
        "- 日志：%s" % metrics.get("log_file"),
        "- 最终模型：%s" % metrics.get("model_file"),
        "",
        "## 配置",
        "",
        "```json",
        json.dumps(cfg, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 数据划分",
        "",
        "- 过滤前/后：%s / %s" % (metrics.get("rows_before_filter"), metrics.get("rows_after_filter")),
        "- 训练/验证/测试：%s / %s / %s" % (metrics.get("n_train"), metrics.get("n_val"), metrics.get("n_test")),
        "",
        "## 评估结果",
        "",
    ]
    for key, title in [("train", "训练集"), ("val", "验证集"), ("test", "测试集")]:
        if key in metrics:
            mm = metrics[key]
            lines.append("- %s：MAE=%s，MSE=%s，RMSE=%s" % (title, mm.get("mae"), mm.get("mse"), mm.get("rmse")))
    lines += ["", "## 早停 / 最佳 epoch", "",
              "- best_epoch：%s；best_val_mae：%s；stopped_epoch：%s；early_stopped：%s" % (
                  metrics.get("best_epoch"), metrics.get("best_val_mae"), metrics.get("stopped_epoch"), metrics.get("early_stopped")),
              "",
              "## 耗时分析", "",
              "- 开始时间：%s" % metrics.get("start_time"),
              "- 结束时间：%s" % metrics.get("end_time"),
              "- 总耗时：%s（%s 秒）" % (metrics.get("duration_hms"), metrics.get("duration_seconds")),
              "- 实际训练 epoch：%s / %s" % (metrics.get("actual_epochs"), cfg.get("epochs")),
              "- 平均每 epoch 耗时：%s 秒/epoch（含编译、验证与最终测试开销）" % metrics.get("seconds_per_epoch"),
              "- 按该平均速度跑满 %s epoch 的估计耗时：%s 秒（约 %s 小时）" % (
                  cfg.get("epochs"), metrics.get("estimated_full_seconds"),
                  round(metrics.get("estimated_full_seconds", 0) / 3600.0, 2) if metrics.get("estimated_full_seconds") else None),
              "- 早停前实际节省的 epoch 数：%s" % (
                  (cfg.get("epochs") - metrics.get("actual_epochs")) if (cfg.get("epochs") and metrics.get("actual_epochs")) else None),
              "",
              "## 备注", "",
              "- 本目录由 `collect_remote_results.py` 从远程 1660Ti 自动取回并解析日志生成。",
              "- 测试集为 60/20/20 随机划分的独立 20%（seed=42）；训练/验证用于早停，测试集仅在最后评估。"]
    (adir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_run(client, run, force=False):
    rd = run_dir(run)
    for sub in ["models", "logs", "analysis"]:
        (rd / sub).mkdir(parents=True, exist_ok=True)
    metrics_file = rd / "analysis" / "metrics.json"
    if metrics_file.exists() and not force:
        old = json.loads(metrics_file.read_text(encoding="utf-8"))
        if old.get("completed"):
            return "已完成（本地已有）"
    rlog = REMOTE_BASE + BS + run["log"].replace("/", BS)
    rc, text = pc_exec.run('if exist "' + rlog + '" (type "' + rlog + '") else (echo __NOFILE__)', 60, client)
    if "__NOFILE__" in text or not text.strip():
        return "尚未生成日志"
    if "训练流程完成" not in text:
        return "运行中/未完成"
    metrics = parse_metrics(text, run)
    if not metrics.get("completed"):
        return "日志未含完整评估结果"
    local_log = rd / "logs" / (Path(run["log"]).name)
    pc_exec.get(client, rlog, str(local_log))
    model_path = None
    mf = metrics.get("final_model_file")
    if mf:
        rmodel = REMOTE_BASE + BS + "tmpModes" + BS + mf
        rrc, _ = pc_exec.run('if exist "' + rmodel + '" (echo OK) else (echo NO)', 30, client)
        if "OK" in _:
            local_model = rd / "models" / mf
            if not (local_model.exists() and local_model.stat().st_size > 0):
                pc_exec.get(client, rmodel, str(local_model))
            model_path = local_model
    curve = parse_curve(text)
    write_analysis(run, metrics, curve, local_log, model_path)
    return "已取回：模型=%s，日志=%s" % (bool(model_path), local_log.name)


def write_status_table(client=None):
    rows = []
    for run in RUNS:
        mf = run_dir(run) / "analysis" / "metrics.json"
        if mf.exists():
            m = json.loads(mf.read_text(encoding="utf-8"))
            if m.get("completed"):
                t = m.get("test", {})
                perf = "%s / %s ep / %s s/ep" % (m.get("duration_hms"), m.get("actual_epochs"), m.get("seconds_per_epoch"))
                rows.append("| run_%02d | %s | %s | 已完成 | MAE=%s, RMSE=%s | %s | %s |" % (
                    run["idx"], run["model"], run["dataset"], t.get("mae"), t.get("rmse"), perf, m.get("final_model_file")))
                continue
        rows.append("| run_%02d | %s | %s | 未取回/未完成 | - | - | - |" % (run["idx"], run["model"], run["dataset"]))
    text = "\n".join([
        "# 2+运行结果_RUN（远程 1660Ti 运行结果集中目录）",
        "",
        "> 运行标记：`RUN`；子文件夹 `run_01`~`run_06` 对应本次 6 个训练任务（32 residual blocks / 128 hidden units，按次数编号）。",
        "> 旧架构（layNum=128/unit=256）已完成结果保存在 `_archive_laynum128_unit256_20261226/`。",
        "> 每个运行目录包含：`models/` 最终模型、`logs/` 原始训练日志、`analysis/` 结果分析（`summary.md`、`metrics.json`、`training_curve.csv`）。",
        "> 远程脚本：[run_full_6.bat](../run_full_6.bat)；取回脚本：[collect_remote_results.py](../collect_remote_results.py)。",
        "",
        "| 运行次数 | 模型 | 数据集 | 状态 | 测试结果 | 耗时/实际epoch/每epoch | 最终模型文件 |",
        "|:---|:---|:---|:---|:---|:---|:---|",
        *rows,
        "",
        "说明：训练配置统一为 `epochs=2000, lr=1e-4, patience=50 epochs, 60/20/20 random split (seed=42), batch=1300, unit=128, layNum=32, dt=0.1, trainvalmode=0`；数据集使用 A01 相位 v4（`lane_signal_state_v4.csv`）重生成并加入 `redLightRemainingTime>0` 过滤；即 32 个残差块、每块 2 个 Dense(128)（论文口径 32 residual blocks / 128 hidden units）；转弯数据集不参与本次训练/测试。",
    ]) + "\n"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "README.md").write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true", help="持续轮询直到全部取回")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            c = pc_exec.connect()
        except Exception as e:
            print("SSH 连接失败：%s: %s" % (type(e).__name__, e), flush=True)
            write_status_table()
            if not args.watch:
                break
            time.sleep(args.interval)
            continue
        try:
            for run in RUNS:
                try:
                    status = collect_run(c, run, force=args.force)
                    print("run_%02d %s: %s" % (run["idx"], run["label"], status), flush=True)
                except Exception as e:
                    print("run_%02d %s: 错误 %s" % (run["idx"], run["label"], e), flush=True)
        finally:
            try:
                c.close()
            except Exception:
                pass
        write_status_table()
        if not args.watch:
            break
        done = all((run_dir(r) / "analysis" / "metrics.json").exists() for r in RUNS)
        if done:
            print("全部 6 个运行已取回。", flush=True)
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
