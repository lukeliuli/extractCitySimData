@echo off
cd /d C:\myCode\extractCitySimData\paperMajorReviseCode
set PATH=C:\myCode\envs\tf29\Library\bin;C:\myCode\envs\tf29;%PATH%
set TF_FORCE_GPU_ALLOW_GROWTH=true
set PYTHONUNBUFFERED=1
set PY=C:\myCode\envs\tf29\python.exe
set D1=datasets/trainsamples_lane_5_6_7_revphase_filtered.csv
set D2=datasets/trainsamples_straight_all_revphase_filtered.csv
echo START > tmpModes\queue_full6.log

echo [1/6] resnetMlp 567 >> tmpModes\queue_full6.log
%PY% -u model9idmRTlost.py --csv_path %D1% --model 1 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.1 --log_path tmpModes/full_mlp_567.log > tmpModes\full_mlp_567_stdout.log 2>&1
echo [1/6] rc=%errorlevel% >> tmpModes\queue_full6.log

echo [2/6] resnetMlp straight >> tmpModes\queue_full6.log
%PY% -u model9idmRTlost.py --csv_path %D2% --model 1 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.1 --log_path tmpModes/full_mlp_straight.log > tmpModes\full_mlp_straight_stdout.log 2>&1
echo [2/6] rc=%errorlevel% >> tmpModes\queue_full6.log

echo [3/6] idm 567 >> tmpModes\queue_full6.log
%PY% -u model9idmRTlost.py --csv_path %D1% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.1 --log_path tmpModes/full_idm_567.log > tmpModes\full_idm_567_stdout.log 2>&1
echo [3/6] rc=%errorlevel% >> tmpModes\queue_full6.log

echo [4/6] idm straight >> tmpModes\queue_full6.log
%PY% -u model9idmRTlost.py --csv_path %D2% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.1 --log_path tmpModes/full_idm_straight.log > tmpModes\full_idm_straight_stdout.log 2>&1
echo [4/6] rc=%errorlevel% >> tmpModes\queue_full6.log

echo [5/6] fvdm 567 >> tmpModes\queue_full6.log
%PY% -u model9fvdmRTlost.py --csv_path %D1% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.1 --log_path tmpModes/full_fvdm_567.log > tmpModes\full_fvdm_567_stdout.log 2>&1
echo [5/6] rc=%errorlevel% >> tmpModes\queue_full6.log

echo [6/6] fvdm straight >> tmpModes\queue_full6.log
%PY% -u model9fvdmRTlost.py --csv_path %D2% --model 0 --trainvalmode 0 --fixdata 0 --nC 0 --goffset 1 --unit 128 --layNum 32 --batch_size 1300 --lr 1e-4 --epochs 2000 --patience 100 --dt 0.1 --log_path tmpModes/full_fvdm_straight.log > tmpModes\full_fvdm_straight_stdout.log 2>&1
echo [6/6] rc=%errorlevel% >> tmpModes\queue_full6.log

echo ALL_END >> tmpModes\queue_full6.log
