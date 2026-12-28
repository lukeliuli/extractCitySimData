@echo off
rem A01 四个任务队列：IDM/FVDM x (5/6/7, 直行合并)，dt=0.5, patience=100, mask 修复前/后见具体版本
rem 队列日志：tmpModes\queue_dt05_idm_fvdm.log；单任务 stdout：tmpModes\dt05_*_stdout.log
cd /d C:\myCode\extractCitySimData\paperMajorReviseCode
set PATH=C:\myCode\envs\tf29\Library\bin;C:\myCode\envs\tf29;%PATH%
set TF_FORCE_GPU_ALLOW_GROWTH=true
set PYTHONUNBUFFERED=1
set PY=C:\myCode\envs\tf29\python.exe
set D1=datasets/trainsamples_lane_5_6_7_revphase_filtered.csv
set D2=datasets/trainsamples_straight_all_revphase_filtered.csv
echo START > tmpModes\queue_dt05_idm_fvdm.log

echo [1/4] idm 567 dt=0.5 >> tmpModes\queue_dt05_idm_fvdm.log
%PY% -u model9idmRTlost.py --csv_path %D1% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.5 --log_path tmpModes/dt05_idm_567.log > tmpModes\dt05_idm_567_stdout.log 2>&1
echo [1/4] rc=%errorlevel% >> tmpModes\queue_dt05_idm_fvdm.log

echo [2/4] idm straight dt=0.5 >> tmpModes\queue_dt05_idm_fvdm.log
%PY% -u model9idmRTlost.py --csv_path %D2% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.5 --log_path tmpModes/dt05_idm_straight.log > tmpModes\dt05_idm_straight_stdout.log 2>&1
echo [2/4] rc=%errorlevel% >> tmpModes\queue_dt05_idm_fvdm.log

echo [3/4] fvdm 567 dt=0.5 >> tmpModes\queue_dt05_idm_fvdm.log
%PY% -u model9fvdmRTlost.py --csv_path %D1% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.5 --log_path tmpModes/dt05_fvdm_567.log > tmpModes\dt05_fvdm_567_stdout.log 2>&1
echo [3/4] rc=%errorlevel% >> tmpModes\queue_dt05_idm_fvdm.log

echo [4/4] fvdm straight dt=0.5 >> tmpModes\queue_dt05_idm_fvdm.log
%PY% -u model9fvdmRTlost.py --csv_path %D2% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.5 --log_path tmpModes/dt05_fvdm_straight.log > tmpModes\dt05_fvdm_straight_stdout.log 2>&1
echo [4/4] rc=%errorlevel% >> tmpModes\queue_dt05_idm_fvdm.log

echo ALL_END >> tmpModes\queue_dt05_idm_fvdm.log
