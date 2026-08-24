@echo off
setlocal

REM === srtgen python 解释器路径（按安装位置修改）===
set "PY=D:\lib\miniconda3\envs\srtgen\python.exe"

REM === 国内镜像下载模型（国外可删下面两行）===
set "HF_ENDPOINT=https://hf-mirror.com"
set "HF_HUB_ENDPOINT=https://hf-mirror.com"

REM === 模型缓存放 D 盘，避免占 C 盘 ===
if not exist "D:\hf_cache" mkdir "D:\hf_cache"
set "HF_HOME=D:\hf_cache"
set "HF_HUB_CACHE=D:\hf_cache\hub"

REM === 临时目录放 D 盘，避免 C 盘杀软锁文件导致清理失败 ===
if not exist "D:\tmp" mkdir "D:\tmp"
set "TEMP=D:\tmp"
set "TMP=D:\tmp"

REM === NVIDIA CUDA 编译缓存重定向到 D 盘（否则会堆在 C:\Users\...\NVIDIA）===
if not exist "D:\nvidia_cache" mkdir "D:\nvidia_cache"
set "CUDA_CACHE_PATH=D:\nvidia_cache"
set "CUDA_CACHE_MAXSIZE=2147483648"

REM === 强制 Python 使用 UTF-8 输入输出 ===
set "PYTHONUTF8=1"

if not exist "%PY%" (
    echo [ERROR] 找不到 Python 解释器: %PY%
    echo 请编辑本脚本顶部的 PY 变量，指向你的 srtgen 环境 python.exe
    pause
    exit /b 1
)

REM 拖拽到本脚本的文件夹（或文件所在目录）作为处理目录；直接双击则在脚本所在目录处理
if not "%~1"=="" (
    set "TARGET=%~1"
) else (
    set "TARGET=%~dp0"
)

"%PY%" "%~dp0translate_all.py" --dir "%TARGET%" %2 %3 %4 %5 %6 %7 %8 %9
pause
