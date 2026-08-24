@echo off
setlocal

REM === srtgen python ������·��������װλ���޸ģ�===
set "PY=D:\lib\miniconda3\envs\srtgen\python.exe"

REM === ���ھ�������ģ�ͣ������ɾ�������У�===
if not defined HF_ENDPOINT set "HF_ENDPOINT=https://hf-mirror.com"
if not defined HF_HUB_ENDPOINT set "HF_HUB_ENDPOINT=https://hf-mirror.com"

REM === ģ�ͻ���� D �̣�����ռ C �� ===
if not exist "D:\hf_cache" mkdir "D:\hf_cache"
set "HF_HOME=D:\hf_cache"
set "HF_HUB_CACHE=D:\hf_cache\hub"

REM === ���� CUDA �Դ���Ƭ�����ⳤ��Ƶ OOM ===
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

REM === ��ʱĿ¼�� D �̣����� C ��ɱ�����ļ���������ʧ�� ===
if not exist "D:\tmp" mkdir "D:\tmp"
set "TEMP=D:\tmp"
set "TMP=D:\tmp"

REM === NVIDIA CUDA ���뻺���ض��� D �̣��������� C:\Users\...\NVIDIA��===
if not exist "D:\nvidia_cache" mkdir "D:\nvidia_cache"
set "CUDA_CACHE_PATH=D:\nvidia_cache"
set "CUDA_CACHE_MAXSIZE=2147483648"

REM === ǿ�� Python ʹ�� UTF-8 ������� ===
set "PYTHONUTF8=1"

if not exist "%PY%" (
    echo [ERROR] �Ҳ��� Python ������: %PY%
    echo ��༭���ű������� PY ������ָ����� srtgen ���� python.exe
    pause
    exit /b 1
)

REM ��ק�����ű����ļ��У����ļ�����Ŀ¼����Ϊ����Ŀ¼��ֱ��˫�����ڽű�����Ŀ¼����
if not "%~1"=="" (
    set "TARGET=%~1"
) else (
    set "TARGET=%~dp0"
)

"%PY%" "%~dp0run_all.py" --dir "%TARGET%" --no-aligner --chunk-seconds 30 %2 %3 %4 %5 %6 %7 %8 %9
pause
