"""音频工具：使用 ffmpeg 将输入文件统一转码为 16kHz 单声道 WAV。"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile


def check_ffmpeg() -> str:
    """返回 ffmpeg 可执行文件路径，找不到则抛错。"""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "未找到 ffmpeg，请先安装 FFmpeg 并确保其在 PATH 中。"
            "下载地址: https://ffmpeg.org/download.html"
        )
    return ffmpeg


def to_wav_16k_mono(input_path: str, workdir: str | None = None) -> str:
    """将任意音频/视频文件转码为 16kHz 单声道 WAV，返回临时 WAV 路径。

    调用方负责在不再需要时删除该临时文件。
    """
    ffmpeg = check_ffmpeg()
    if workdir is None:
        workdir = tempfile.gettempdir()
    os.makedirs(workdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(workdir, f"{base}.16k.wav")

    cmd = [
        ffmpeg,
        "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        "-vn",            # 丢弃视频流
        "-f", "wav",
        out_path,
    ]
    # 静音输出，避免刷屏
    proc = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(
            f"ffmpeg 转码失败 (returncode={proc.returncode})，输入文件: {input_path}"
        )
    return out_path
