# -*- coding: utf-8 -*-
"""远程 1660Ti GPU 自动巡检脚本（尽量不消耗 token）。

用法：
    python monitor_remote_gpu.py              # 检查一次并退出
    python monitor_remote_gpu.py --watch 180  # 每 180 秒检查一次（Ctrl+C 退出）
    python monitor_remote_gpu.py --json       # 输出 JSON（给定时任务/脚本用）

依赖：E:\\myCodes\\CitySimDataEnhance\\pc_exec.py（复用其中连接与 SSH 执行函数）。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

_THIS = Path(__file__).resolve()
for _p in [_THIS.parents[2] / 'CitySimDataEnhance', Path('E:/myCodes/CitySimDataEnhance')]:
    if (_p / 'pc_exec.py').exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
        break

try:
    import pc_exec
except Exception as e:  # pragma: no cover
    print(f'[FATAL] 无法导入 pc_exec.py: {e}')
    raise SystemExit(2)

REMOTE_DIR = r'C:\myCode\extractCitySimData\paperMajorReviseCode'
REMOTE_TMP = REMOTE_DIR + r'\tmpModes'

# 论文 Table 2（无漏检场景，旧划分）参考值，仅作分析提示
PAPER_REF = {
    'IDM': {'mae': 0.75, 'rmse': 0.91},
    'FVDM': {'mae': 1.34, 'rmse': 1.59},
    'MLP': {'mae': 1.04, 'rmse': 1.36},
}


def _ps(client, script: str, timeout: int = 40) -> str:
    """通过 PowerShell -EncodedCommand 执行脚本，避免多层引号问题。"""
    # 关闭 PowerShell 进度流（否则 SSH 管道会混入 CLIXML，破坏 JSON 解析）
    script = ("$ProgressPreference='SilentlyContinue';"
              "[Console]::OutputEncoding=[System.Text.Encoding]::GetEncoding(936);\n") + script
    enc = base64.b64encode(script.encode('utf-16le')).decode('ascii')
    _, out = pc_exec.run(f'powershell -NoProfile -EncodedCommand {enc}', timeout, client)
    return out.strip()


def _parse_json_maybe(text: str):
    text = (text or '').strip()
    if not text:
        return None
    # PowerShell 前几行可能带噪声，截取 JSON 起止
    for s in ('[', '{'):
        i = text.find(s)
        if i >= 0:
            try:
                return json.loads(text[i:])
            except Exception:
                continue
    return None


def _parse_nvidia(text: str) -> dict | None:
    line = next((ln.strip() for ln in (text or '').splitlines() if ln.strip()), '')
    if not line:
        return None
    parts = [p.strip() for p in line.split(',')]
    if len(parts) < 4:
        return None
    try:
        gpu = {
            'name': parts[0],
            'mem_used_mib': int(float(parts[1].split()[0])),
            'mem_total_mib': int(float(parts[2].split()[0])),
            'util_pct': int(float(parts[3].split()[0])),
        }
        if len(parts) > 4 and parts[4]:
            gpu['temp_c'] = int(float(parts[4].split()[0]))
        return gpu
    except Exception:
        return None


def _get_remote_time(client) -> datetime | None:
    out = _ps(client, "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'")
    try:
        return datetime.strptime(out.strip().splitlines()[-1].strip(), '%Y-%m-%d %H:%M:%S')
    except Exception:
        return None


def _get_processes(client) -> list[dict]:
    script = r'''
$list = @()
try {
  $list = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ForEach-Object {
    $ct = $_.CreationDate
    try {
      if ($ct -is [datetime]) { $ct = $ct.ToString('yyyy-MM-dd HH:mm:ss') }
      elseif ($ct) { $ct = [Management.ManagementDateTimeConverter]::ToDateTime($ct).ToString('yyyy-MM-dd HH:mm:ss') }
    } catch {}
    [pscustomobject]@{pid=$_.ProcessId; start=$ct; ws_mb=[math]::Round($_.WorkingSetSize/1MB,1); cmd=$_.CommandLine}
  }
} catch {}
if ($null -eq $list) { $list = @() }
@($list) | ConvertTo-Json -Compress -Depth 3
'''
    data = _parse_json_maybe(_ps(client, script, 40))
    if data is None:
        return []
    if isinstance(data, dict):
        return [data]
    return data if isinstance(data, list) else []


def _get_latest_log(client, tail_n: int = 160) -> dict | None:
    script = rf'''
$d = '{REMOTE_TMP}'
$files = Get-ChildItem -LiteralPath $d -File -ErrorAction SilentlyContinue |
  Where-Object {{ $_.Extension -in '.log','.txt','.out' }} |
  Sort-Object LastWriteTime -Descending
$f = $files | Select-Object -First 1
if ($null -eq $f) {{ '{{}}'; exit 0 }}
$head = Get-Content -LiteralPath $f.FullName -TotalCount 35 -ErrorAction SilentlyContinue
$tail = Get-Content -LiteralPath $f.FullName -Tail {tail_n} -ErrorAction SilentlyContinue
$recent = $files | Select-Object -First 6 | ForEach-Object {{
  [pscustomobject]@{{name=$_.Name; size=$_.Length; mtime=$_.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss')}}
}}
$hb = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($head -join "`n")))
$tb = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($tail -join "`n")))
[pscustomobject]@{{
  name=$f.Name; size=$f.Length; mtime=$f.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss');
  head_b64=$hb; tail_b64=$tb; recent=@($recent)
}} | ConvertTo-Json -Compress -Depth 4
'''
    raw = _ps(client, script, 50)
    data = _parse_json_maybe(raw)
    if isinstance(data, dict) and data.get('name'):
        for k in ('head', 'tail'):
            b = data.pop(k + '_b64', '')
            try:
                data[k] = base64.b64decode(b).decode('utf-8', 'replace') if b else ''
            except Exception:
                data[k] = ''
        return data
    return None


def _parse_args_from_text(text: str) -> dict:
    args = {}
    cmdline = ''
    m = re.search(r'Namespace\((.*?)\)', text, re.S)
    if m:
        cmdline = m.group(1)
        for k, v in re.findall(r'(\w+)=([^,]+)', cmdline):
            args[k] = v.strip().strip("'\"")
    for k, v in re.findall(r'--(\w+)\s+([^\s"\']+)', text):
        args.setdefault(k, v)
    return args


def _model_label(model_id: str | None, script_name: str = '') -> str:
    sid = str(model_id or '')
    low = (script_name or '').lower()
    if sid == '1':
        return 'MLP'
    if 'fvdm' in low:
        return 'FVDM'
    if 'idm' in low:
        return 'IDM'
    if sid == '0':
        return 'IDM/FVDM'
    return '未知'


def _extract_metrics(text: str) -> dict:
    """从日志中提取最后一组训练/验证/测试指标。"""
    res = {}
    patterns = [
        ('test', r'Test Results?\s*-\s*(?:RMSE:\s*([\d.]+),\s*MAE:\s*([\d.]+),\s*MSE:\s*([\d.]+)|MAE:\s*([\d.]+),\s*MSE:\s*([\d.]+),\s*RMSE:\s*([\d.]+))'),
        ('val', r'Validation Results?\s*-\s*RMSE:\s*([\d.]+),\s*MAE:\s*([\d.]+),\s*MSE:\s*([\d.]+)'),
        ('val_set', r'Validation Set\s*-\s*MAE:\s*([\d.]+),\s*MSE:\s*([\d.]+),\s*RMSE:\s*([\d.]+)'),
        ('train_set', r'Training Set\s*-\s*MAE:\s*([\d.]+),\s*MSE:\s*([\d.]+),\s*RMSE:\s*([\d.]+)'),
        ('test_set', r'Test Set\s*-\s*MAE:\s*([\d.]+),\s*MSE:\s*([\d.]+),\s*RMSE:\s*([\d.]+)'),
    ]
    for key, pat in patterns:
        ms = list(re.finditer(pat, text))
        if not ms:
            continue
        g = ms[-1].groups()
        if key == 'test':
            if g[0] is not None:
                res[key] = {'rmse': float(g[0]), 'mae': float(g[1]), 'mse': float(g[2])}
            else:
                res[key] = {'mae': float(g[3]), 'mse': float(g[4]), 'rmse': float(g[5])}
        elif key in ('val', 'val_set'):
            res[key] = {'rmse': float(g[2]), 'mae': float(g[1]), 'mse': float(g[0])} if key == 'val' else {'mae': float(g[0]), 'mse': float(g[1]), 'rmse': float(g[2])}
        elif key in ('train_set', 'test_set'):
            res[key] = {'mae': float(g[0]), 'mse': float(g[1]), 'rmse': float(g[2])}
    # 最后出现的 best mae
    best = re.findall(r'(?:mae_|best epoch \d+.*?MAE[:\s]+)([\d.]+)', text, re.I)
    if best:
        try:
            res['best_mae'] = float(best[-1])
        except Exception:
            pass
    return res


def _find_error(text: str) -> str | None:
    lines = [ln.strip() for ln in (text or '').splitlines() if ln.strip()]
    keys = ('Traceback', 'Error:', 'Exception', 'ptxas', 'libdevice', 'ResourceExhausted',
            'OOM', 'OutOfMemory', 'F tensorflow', 'failed', 'FAILED', 'NameError', 'ImportError')
    hits = [ln for ln in lines if any(k in ln for k in keys)]
    return hits[-1][:240] if hits else None


def _tail_summary(tail: str, head: str = '') -> dict:
    text = (head + '\n' + tail) if head else tail
    epochs = [(int(a), int(b)) for a, b in re.findall(r'Epoch\s+(\d+)\s*/\s*(\d+)', text)]
    cur_epoch, total_epochs = (epochs[-1] if epochs else (None, None))
    timestamps = re.findall(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})', text)
    err = _find_error(tail)
    success = any(k in tail for k in ('训练流程完成', 'Test Set - MAE', 'Test Results -', 'Model 0 saved', 'Model 1 saved'))
    early_stop = any(k in tail for k in ('Early stopping', 'EarlyStopping', 'patience'))
    return {
        'cur_epoch': cur_epoch,
        'total_epochs': total_epochs,
        'first_ts': timestamps[0] if timestamps else None,
        'last_ts': timestamps[-1] if timestamps else None,
        'error': err,
        'success': success,
        'early_stop': early_stop,
    }


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return '未知'
    seconds = int(seconds)
    if seconds < 60:
        return f'{seconds}秒'
    if seconds < 3600:
        return f'{seconds // 60}分{seconds % 60}秒'
    if seconds < 86400:
        return f'{seconds // 3600}小时{seconds % 3600 // 60}分'
    return f'{seconds / 86400:.1f}天'


def inspect_once(verbose: bool = False) -> dict:
    client = pc_exec.connect()
    try:
        _, gpu_raw = pc_exec.run(
            'nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits',
            25, client)
        gpu = _parse_nvidia(gpu_raw)
        procs = _get_processes(client)
        log = _get_latest_log(client, tail_n=200)
        remote_now = _get_remote_time(client)
    finally:
        client.close()

    now = remote_now or datetime.now()
    active = bool(procs)
    latest = log or {}
    head, tail = latest.get('head', ''), latest.get('tail', '')
    text = (head + '\n' + tail) if head and tail else tail or head
    args_cmd = ''
    if procs:
        args_cmd = ' '.join(str(p.get('cmd', '')) for p in procs)
    args = _parse_args_from_text(text + '\n' + args_cmd)

    model_label = _model_label(args.get('model'), args_cmd or latest.get('name', ''))
    tail_info = _tail_summary(tail, head)
    metrics = _extract_metrics(text)

    # 当前/最近运行耗时估算
    elapsed = None
    start_dt = None
    if procs:
        starts = []
        for p in procs:
            s = p.get('start')
            if s:
                try:
                    starts.append(datetime.strptime(str(s)[:19], '%Y-%m-%d %H:%M:%S'))
                except Exception:
                    pass
        if starts:
            start_dt = min(starts)
            elapsed = (now - start_dt).total_seconds()
    if elapsed is None and tail_info.get('first_ts') and tail_info.get('last_ts'):
        try:
            t0 = datetime.strptime(tail_info['first_ts'], '%Y-%m-%d %H:%M:%S')
            t1 = datetime.strptime(tail_info['last_ts'], '%Y-%m-%d %H:%M:%S')
            elapsed = (t1 - t0).total_seconds()
        except Exception:
            pass

    cur = tail_info.get('cur_epoch')
    total = tail_info.get('total_epochs')
    if total is None and str(args.get('epochs', '')).isdigit():
        total = int(args['epochs'])
    if cur is None and active and procs:
        active_epoch_text = tail.strip().splitlines()[-1] if tail else ''
        m = re.search(r'Epoch\s+(\d+)', active_epoch_text)
        if m:
            cur = int(m.group(1))

    per_epoch = None
    remaining = None
    if active and elapsed and elapsed > 0 and total:
        done = max(0, (cur or 1) - 1)
        if done >= 1:
            per_epoch = elapsed / done
            remaining = max(0, total - done) * per_epoch
        elif cur and cur >= 1 and elapsed > 15:
            # 第一轮仍在编译/进行中，只给粗糙上界提示
            per_epoch = None
            remaining = None

    # 状态判定
    if active:
        status = '运行中'
    elif tail_info.get('error'):
        status = '已失败/报错'
    elif tail_info.get('success'):
        status = '已完成(最近日志)'
    else:
        status = '空闲(无 python 训练进程)'

    result = {
        'time': now.strftime('%Y-%m-%d %H:%M:%S'),
        'gpu': gpu,
        'processes': procs,
        'active': active,
        'status': status,
        'latest_log': {k: latest.get(k) for k in ('name', 'size', 'mtime', 'recent') if latest.get(k) is not None},
        'args': {k: v for k, v in args.items() if k in ('csv_path', 'model', 'epochs', 'patience', 'batch_size', 'lr', 'unit', 'layNum', 'trainvalmode', 'fixdata', 'nC')},
        'model_label': model_label,
        'epoch': {'current': cur, 'total': total},
        'elapsed_s': elapsed,
        'sec_per_epoch': per_epoch,
        'remaining_s': remaining,
        'tail_info': tail_info,
        'metrics': metrics,
        'tail_last_lines': tail.splitlines()[-8:] if tail else [],
        'error': tail_info.get('error'),
    }
    return result


def print_report(r: dict) -> None:
    g = r.get('gpu') or {}
    print('=' * 62)
    print(f"[巡检时间] {r['time']}    状态: {r['status']}")
    if g:
        print(f"[GPU] {g.get('name')} 显存 {g.get('mem_used_mib')}/{g.get('mem_total_mib')} MiB  "
              f"利用率 {g.get('util_pct')}%  温度 {g.get('temp_c', 'n/a')}°C")
    else:
        print('[GPU] 查询失败')
    procs = r.get('processes') or []
    if procs:
        for p in procs:
            cmd = str(p.get('cmd') or '')
            cmd_short = cmd if len(cmd) <= 170 else cmd[:167] + '...'
            print(f"[进程] PID={p.get('pid')} 启动={p.get('start')} 内存={p.get('ws_mb')}MB")
            print(f"       {cmd_short}")
    else:
        print('[进程] 无 python.exe 进程')

    ll = r.get('latest_log') or {}
    if ll.get('name'):
        print(f"[最新日志] {ll['name']} ({ll.get('size')}B, {ll.get('mtime')})")
        args = r.get('args') or {}
        if args:
            print(f"[参数] 模型={r['model_label']}({args.get('model')})  数据={args.get('csv_path')}  "
                  f"epochs={args.get('epochs')} batch={args.get('batch_size')} patience={args.get('patience')} lr={args.get('lr')}")
        ep = r.get('epoch') or {}
        if ep.get('current') is not None:
            print(f"[进度] Epoch {ep.get('current')}/{ep.get('total') or '?'}")
        if r.get('elapsed_s') is not None:
            print(f"[耗时] 已运行 {_format_duration(r['elapsed_s'])}", end='')
            if r.get('sec_per_epoch'):
                print(f"  平均 {r['sec_per_epoch']:.2f}s/epoch", end='')
            print()
        if r.get('remaining_s') is not None:
            print(f"[预计剩余] {_format_duration(r['remaining_s'])}（按完整 epoch 上限；早停会提前）")
        elif r.get('active'):
            print('[预计剩余] 首轮编译/验证中，暂无稳定速度；等待后续日志再估')
        m = r.get('metrics') or {}
        if m.get('test_set') or m.get('test'):
            mt = m.get('test_set') or m.get('test')
            print(f"[测试指标] MAE={mt.get('mae')}  RMSE={mt.get('rmse')}  MSE={mt.get('mse')}")
            ref = PAPER_REF.get(r.get('model_label'))
            if ref and mt.get('mae') is not None:
                verdict = '优于' if mt['mae'] < ref['mae'] else '未优于'
                print(f"[参考对比] 论文 Table2 无漏检基线 MAE={ref['mae']} RMSE={ref['rmse']} -> 当前{verdict}基线(仅供参考)")
        if m.get('val') or m.get('val_set'):
            mv = m.get('val') or m.get('val_set')
            print(f"[最新验证] MAE={mv.get('mae')}  RMSE={mv.get('rmse')}")
        if m.get('best_mae') is not None:
            print(f"[最佳验证MAE] {m['best_mae']}")
    else:
        print('[最新日志] tmpModes 下未找到 .log/.txt/.out')

    err = r.get('error')
    if err:
        print(f"[报错] {err}")
    tail_lines = r.get('tail_last_lines') or []
    if tail_lines:
        print('[日志末尾]')
        for ln in tail_lines[-5:]:
            print('  ' + ln[:180])
    print('=' * 62)


def main() -> int:
    ap = argparse.ArgumentParser(description='远程 1660Ti GPU 巡检（低 token 自动版）')
    ap.add_argument('--watch', type=int, default=0, help='每隔 N 秒循环巡检（默认 0=只查一次）')
    ap.add_argument('--json', action='store_true', help='输出 JSON')
    args = ap.parse_args()
    while True:
        try:
            r = inspect_once()
            if args.json:
                # 去掉过长的 cmd，保留结构化信息
                print(json.dumps(r, ensure_ascii=False, indent=2))
            else:
                print_report(r)
        except Exception as e:
            if args.json:
                print(json.dumps({'error': f'{type(e).__name__}: {e}'}, ensure_ascii=False))
            else:
                print(f'[错误] 巡检失败: {type(e).__name__}: {e}')
            if not args.watch:
                return 1
        if not args.watch:
            break
        time.sleep(max(1, args.watch))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
