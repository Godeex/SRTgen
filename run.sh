#!/usr/bin/env bash
# SRTgen 一键识别 + 翻译（Linux / 服务器版）
# 用法:
#   ./run.sh /path/to/videos [额外参数]
# 环境变量(可选):
#   SRTGEN_PYTHON   Python 解释器 (默认 python3，需已激活含 srtgen 依赖的环境)
#   HF_ENDPOINT     HF 镜像 (默认 https://hf-mirror.com；服务器在海外可设 HF_ENDPOINT= 关闭)
#   HF_HOME         模型缓存目录 (默认 $HOME/.cache/huggingface)
#   SRTGEN_TMP      临时目录 (默认 /tmp)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SRTGEN_PYTHON:-python3}"
TARGET="${1:?用法: ./run.sh <视频目录> [额外参数]}"
shift
# 国内镜像：如需，运行前设 HF_ENDPOINT=https://hf-mirror.com（海外服务器可不设，走官方源）
if [ -n "${HF_ENDPOINT:-}" ]; then
  export HF_HUB_ENDPOINT="$HF_ENDPOINT"
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export SRTGEN_TMP="${SRTGEN_TMP:-/tmp}"
"$PY" "$SCRIPT_DIR/run_all.py" --dir "$TARGET" --backend qwen3asr "$@"
