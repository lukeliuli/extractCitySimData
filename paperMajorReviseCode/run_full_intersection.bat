@echo off
rem 全量多站数据库（A01-A12，直行 6 车道）intersection 互斥划分重训队列
rem 顺序：IDM -> FVDM -> ResNet-MLP；dt=0.5, patience=100, batch=1300, lr=1e-4, unit=128, layNum=32
rem 输出：tmpModes\full_runs\<tag>\{final_model.keras,metrics.json,test_predictions.csv}；队列日志：tmpModes\full_runs\queue_intersection.log
cd /d C:\myCode\extractCitySimData\paperMajorReviseCode
set PATH=C:\myCode\envs\tf29\Library\bin;C:\myCode\envs\tf29;%PATH%
set PYTHONUNBUFFERED=1
set PY=C:\myCode\envs\tf29\python.exe
if not exist tmpModes\full_runs mkdir tmpModes\full_runs
echo START > tmpModes\full_runs\queue_intersection.log

echo [1/3] IDM intersection split >> tmpModes\full_runs\queue_intersection.log
%PY% -u train_full_multisite.py --model idm --split_scheme intersection --epochs 2000 --patience 100 --batch_size 1300 --lr 1e-4 --unit 128 --layNum 32 --dt 0.5 --run_tag full_inter_idm > tmpModes\full_runs\full_inter_idm.log 2>&1
echo [1/3] rc=%errorlevel% >> tmpModes\full_runs\queue_intersection.log

echo [2/3] FVDM intersection split >> tmpModes\full_runs\queue_intersection.log
%PY% -u train_full_multisite.py --model fvdm --split_scheme intersection --epochs 2000 --patience 100 --batch_size 1300 --lr 1e-4 --unit 128 --layNum 32 --dt 0.5 --run_tag full_inter_fvdm > tmpModes\full_runs\full_inter_fvdm.log 2>&1
echo [2/3] rc=%errorlevel% >> tmpModes\full_runs\queue_intersection.log

echo [3/3] ResNet-MLP intersection split >> tmpModes\full_runs\queue_intersection.log
%PY% -u train_full_multisite.py --model resnet --split_scheme intersection --epochs 2000 --patience 100 --batch_size 1300 --lr 1e-4 --unit 128 --layNum 32 --dt 0.5 --run_tag full_inter_resnet > tmpModes\full_runs\full_inter_resnet.log 2>&1
echo [3/3] rc=%errorlevel% >> tmpModes\full_runs\queue_intersection.log

echo ALL_END >> tmpModes\full_runs\queue_intersection.log
