#!/usr/bin/env bash
# SRTgen NeMo 后端模式（Linux / 服务器版）：用 NeMo 模型识别（功能备选，速度通常慢于 Qwen3-ASR）。
# 用法:
#   ./run_nemo.sh /path/to/videos [额外参数]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SRTGEN_PYTHON:-python3}"
TARGET="${1:?用法: ./run_nemo.sh <视频目录> [额外参数]}"
shift
# 国内镜像：如需，运行前设 HF_ENDPOINT=https://hf-mirror.com（海外服务器可不设，走官方源）
if [ -n "${HF_ENDPOINT:-}" ]; then
  export HF_HUB_ENDPOINT="$HF_ENDPOINT"
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export SRTGEN_TMP="${SRTGEN_TMP:-/tmp}"
"$PY" "$SCRIPT_DIR/run_all.py" --dir "$TARGET" --backend nemo "$@"
