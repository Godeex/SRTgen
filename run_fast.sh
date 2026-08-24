#!/usr/bin/env bash
# SRTgen 快速模式（Linux / 服务器版）：内部按 120s 切片、关闭强制对齐器（近似时间轴，保证整段覆盖）。
# 用法:
#   ./run_fast.sh /path/to/videos [额外参数]
# 说明: 内部 120s 切片，避免长视频整段一次识别时尾部被 token/音频长度上限截断；时间轴为近似。
#       如需更高精度（逐词时间戳）请用 run.sh。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SRTGEN_PYTHON:-python3}"
TARGET="${1:?用法: ./run_fast.sh <视频目录> [额外参数]}"
shift
# 国内镜像：如需，运行前设 HF_ENDPOINT=https://hf-mirror.com（海外服务器可不设，走官方源）
if [ -n "${HF_ENDPOINT:-}" ]; then
  export HF_HUB_ENDPOINT="$HF_ENDPOINT"
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export SRTGEN_TMP="${SRTGEN_TMP:-/tmp}"
"$PY" "$SCRIPT_DIR/run_all.py" --dir "$TARGET" --backend qwen3asr --no-aligner --chunk-seconds 30 "$@"
