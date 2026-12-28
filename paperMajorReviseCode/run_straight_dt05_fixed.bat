@echo off
rem A01 直行车道 IDM/FVDM mask 修复版队列（mask_pos_valid = ~init_vanished）
rem 配置：dt=0.5, patience=100, batch=1300, lr=1e-4, unit=128, layNum=32；队列日志：tmpModes\queue_dt05fix_straight.log
cd /d C:\myCode\extractCitySimData\paperMajorReviseCode
set PATH=C:\myCode\envs\tf29\Library\bin;C:\myCode\envs\tf29;%PATH%
set TF_FORCE_GPU_ALLOW_GROWTH=true
set PYTHONUNBUFFERED=1
set PY=C:\myCode\envs\tf29\python.exe
set D2=datasets/trainsamples_straight_all_revphase_filtered.csv
echo START > tmpModes\queue_dt05fix_straight.log

echo [1/2] idm straight dt=0.5 maskfix >> tmpModes\queue_dt05fix_straight.log
%PY% -u model9idmRTlost.py --csv_path %D2% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.5 --log_path tmpModes/dt05fix_idm_straight.log > tmpModes\dt05fix_idm_straight_stdout.log 2>&1
echo [1/2] rc=%errorlevel% >> tmpModes\queue_dt05fix_straight.log

echo [2/2] fvdm straight dt=0.5 maskfix >> tmpModes\queue_dt05fix_straight.log
%PY% -u model9fvdmRTlost.py --csv_path %D2% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.5 --log_path tmpModes/dt05fix_fvdm_straight.log > tmpModes\dt05fix_fvdm_straight_stdout.log 2>&1
echo [2/2] rc=%errorlevel% >> tmpModes\queue_dt05fix_straight.log

echo ALL_END >> tmpModes\queue_dt05fix_straight.log
