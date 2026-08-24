"""命令行入口：日语音频/视频 -> SRT 字幕。"""

from __future__ import annotations

import argparse
import os
import sys

from . import audio_utils, srt_writer
from .transcriber import DEFAULT_MODEL as NEMO_MODEL
from .transcriber import DEFAULT_QWEN_MODEL
from .gguf_backend import DEFAULT_MODEL as GGUF_MODEL


def _default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="srtgen",
        description="日语语音识别字幕生成器（Qwen3-ASR 领域微调版）",
    )
    p.add_argument("input", help="输入文件 (.mp4 / .mp3 / .wav)")
    p.add_argument(
        "-o",
        "--output",
        default=None,
        help="输出 SRT 路径（默认：与输入同名的 .srt）",
    )
    p.add_argument(
        "--backend",
        choices=["qwen3asr", "nemo", "gguf"],
        default="qwen3asr",
        help="识别后端（默认 qwen3asr）",
    )
    p.add_argument("--model", default=None, help="覆盖默认模型名 / GGUF 路径")
    p.add_argument(
        "--device",
        default=None,
        help="推理设备 cuda / cpu（默认自动检测）",
    )
    p.add_argument(
        "--chunk-seconds",
        type=float,
        default=120.0,
        help="长音频切片秒数（默认 120）",
    )
    p.add_argument(
        "--no-aligner",
        action="store_true",
        help="关闭强制对齐器：跳过逐词时间戳，用近似时间轴，速度更快",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=448,
        help="ASR 单次生成 token 上限（整段识别不切片时需调大以防截断）",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=40,
        help="每段字幕最多字符数（默认 40）",
    )
    p.add_argument(
        "--max-duration",
        type=float,
        default=6.0,
        help="每段字幕最长时长/秒（默认 6.0）",
    )
    p.add_argument(
        "--crispasr",
        default=None,
        help="GGUF 后端使用的 crispasr 可执行文件路径",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "translate":
        from . import translator

        return translator.translate_cli(argv[1:])

    args = parse_args(argv)

    if not os.path.isfile(args.input):
        print(f"[错误] 找不到输入文件: {args.input}", file=sys.stderr)
        return 1

    output = args.output or (os.path.splitext(args.input)[0] + ".srt")
    device = args.device or _default_device()

    # 1. 抽取音频为 16k 单声道 WAV
    print("[1/3] 抽取音频 (ffmpeg -> 16k mono wav) ...")
    wav_path = audio_utils.to_wav_16k_mono(args.input)
    try:
        # 2. 语音识别
        print(f"[2/3] 语音识别 (backend={args.backend}, device={device}) ...")
        if args.backend == "qwen3asr":
            from . import transcriber

            model = args.model or DEFAULT_QWEN_MODEL
            tokens = transcriber.transcribe(
                wav_path,
                model_name=model,
                backend="qwen3asr",
                device=device,
                chunk_seconds=args.chunk_seconds,
                use_aligner=not args.no_aligner,
                max_new_tokens=args.max_new_tokens,
            )
        elif args.backend == "nemo":
            from . import transcriber

            model = args.model or NEMO_MODEL
            tokens = transcriber.transcribe(
                wav_path,
                model_name=model,
                backend="nemo",
                device=device,
                chunk_seconds=args.chunk_seconds,
            )
        else:
            from . import gguf_backend

            model = args.model or GGUF_MODEL
            tokens = gguf_backend.transcribe(
                wav_path, model_name=model, crispasr_path=args.crispasr
            )

        # 3. 生成 SRT
        print("[3/3] 生成字幕分段 ...")
        segments = srt_writer.build_segments(
            tokens, max_chars=args.max_chars, max_duration=args.max_duration
        )
        if not segments:
            print("[警告] 未识别到任何内容，未写出字幕。", file=sys.stderr)
            return 1
        srt_writer.write_srt(segments, output)
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass

    print(f"完成。已写出 {len(segments)} 条字幕 -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
