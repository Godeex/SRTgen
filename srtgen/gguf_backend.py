"""GGUF 后端：通过 crispasr 运行 cstr/parakeet-ctc-1.1b-ja-GGUF（轻量量化版）。

crispasr 仓库: https://github.com/CrispStrobe/CrispASR
本后端为实验性，输出解析依赖于 crispasr 的词级时间戳打印格式（-ml 1）。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess

DEFAULT_MODEL = "cstr/parakeet-ctc-1.1b-ja-GGUF"

_LINE_RE = re.compile(
    r"^\s*\[?\s*([\d.]+)\s*[,\t\-:]+\s*([\d.]+)\s*\]?\s*(.*)$"
)


def _find_crispasr(explicit: str | None) -> str:
    if explicit:
        return explicit
    path = shutil.which("crispasr")
    if path is None:
        raise RuntimeError(
            "未找到 crispasr 可执行文件。请从 https://github.com/CrispStrobe/CrispASR "
            "获取，并加入 PATH，或用 --crispasr 指定路径。"
        )
    return path


def _parse_output(text: str) -> list[dict]:
    """解析 crispasr 的词级时间戳输出。

    支持两种格式：
      - 整段为 JSON（数组或 {"segments": [...]}）
      - 逐行 `start end word`（空白或逗号分隔，可带方括号）
    """
    text = text.strip()
    if not text:
        return []
    # 尝试整体 JSON
    try:
        data = json.loads(text)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("segments") or data.get("words") or []
        else:
            items = []
        tokens: list[dict] = []
        for it in items:
            if isinstance(it, dict):
                tokens.append(
                    {
                        "text": str(it.get("word") or it.get("text") or ""),
                        "start": float(it.get("start", 0.0)),
                        "end": float(it.get("end", 0.0)),
                    }
                )
        if tokens:
            return tokens
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # 逐行解析
    tokens = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        start, end, word = m.group(1), m.group(2), m.group(3)
        tokens.append(
            {"text": word.strip(), "start": float(start), "end": float(end)}
        )
    return tokens


def transcribe(
    wav_path: str,
    model_name: str = DEFAULT_MODEL,
    crispasr_path: str | None = None,
    _device: str = "cuda",
) -> list[dict]:
    """使用 crispasr 对 WAV 做识别并解析词级时间戳。"""
    exe = _find_crispasr(crispasr_path)
    cmd = [exe, "-m", model_name, "-f", wav_path, "-ml", "1"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"crispasr 运行失败 (returncode={proc.returncode}):\n{proc.stderr}"
        )
    return _parse_output(proc.stdout)
