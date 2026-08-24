"""批量将目录下的音视频文件转为 SRT 字幕（带进度显示）。

默认处理脚本所在目录下的 mp4/mp3/wav 文件。
用法：
    python run_all.py                 # 处理脚本所在目录
    python run_all.py --dir /data/videos # 处理指定目录
     python run_all.py --backend gguf  # 使用 GGUF 后端
     python run_all.py --backend nemo  # 使用 NeMo Parakeet 兜底后端
 （默认后端为 qwen3asr：Qwen3-ASR 领域微调版）
 """

from __future__ import annotations

import argparse
import os
import sys
import time
import threading

# ---- 让脚本无论在哪个目录都能找到 srtgen 包 ----
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand in (_SCRIPT_DIR, r"D:\code\SRTgen"):
    if os.path.isdir(os.path.join(_cand, "srtgen")):
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
        break

from srtgen.audio_utils import to_wav_16k_mono, check_ffmpeg  # noqa: E402
from srtgen.srt_writer import build_segments, write_srt  # noqa: E402
from srtgen.transcriber import DEFAULT_MODEL as NEMO_MODEL  # noqa: E402
from srtgen.transcriber import DEFAULT_QWEN_MODEL  # noqa: E402
from srtgen.gguf_backend import DEFAULT_MODEL as GGUF_MODEL  # noqa: E402


MEDIA_EXTS = ("mp4", "mp3", "wav")


def _spinner(text: str, stop_event: threading.Event):
    """在后台线程打印旋转光标，直到 stop_event 被置位。"""
    chars = "|/-\\"
    i = 0
    while not stop_event.is_set():
        sys.stdout.write(f"\r  {text}  {chars[i % len(chars)]} ")
        sys.stdout.flush()
        i += 1
        time.sleep(0.1)
    sys.stdout.write("\r" + " " * (len(text) + 4) + "\r")
    sys.stdout.flush()


def _audio_duration(path: str) -> float | None:
    """用 ffprobe 取音频时长（失败返回 None）。"""
    import shutil
    import subprocess

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            timeout=30,
        )
        return float(out.stdout.strip())
    except Exception:
        return None


def process_file(path: str, args) -> str:
    """处理单个文件，返回状态信息字符串。"""
    wav = to_wav_16k_mono(path)
    try:
        dur = _audio_duration(wav)
        dur_txt = f"(时长 {dur:.1f}s) " if dur else ""
        print(f"  -> 抽取音频完成 {dur_txt}| 开始语音识别...")

        stop = threading.Event()
        spin = threading.Thread(target=_spinner, args=("识别中（这可能需要几分钟）", stop))
        spin.start()
        t0 = time.time()
        try:
            if args.backend == "qwen3asr":
                from srtgen import transcriber

                tokens = transcriber.transcribe(
                    wav,
                    model_name=args.model or DEFAULT_QWEN_MODEL,
                    backend="qwen3asr",
                    device=args.device,
                    chunk_seconds=args.chunk_seconds,
                    use_aligner=not args.no_aligner,
                    max_new_tokens=args.max_new_tokens,
                )
            elif args.backend == "nemo":
                from srtgen import transcriber

                tokens = transcriber.transcribe(
                    wav, model_name=args.model or NEMO_MODEL, device=args.device,
                    chunk_seconds=args.chunk_seconds,
                )
            else:
                from srtgen import gguf_backend

                tokens = gguf_backend.transcribe(
                    wav, model_name=args.model or GGUF_MODEL,
                    crispasr_path=args.crispasr,
                )
        finally:
            stop.set()
            spin.join()

        elapsed = time.time() - t0
        if not tokens:
            return "失败: 未识别到内容"
        segs = build_segments(
            tokens, max_chars=args.max_chars, max_duration=args.max_duration
        )
        out = os.path.splitext(path)[0] + ".srt"
        write_srt(segs, out)
        msg = f"完成: 写出 {len(segs)} 条字幕 -> {os.path.basename(out)} ({elapsed:.1f}s)"

        if args.translate:
            from srtgen import translator

            zh = os.path.splitext(out)[0] + ".zh.srt"
            try:
                n = translator.translate_srt(
                    out,
                    zh,
                    backend=args.translate_backend,
                    device=args.device or "cpu",
                    batch_size=args.translate_batch_size,
                    api_key=args.deepseek_key,
                )
                msg += f"；中文版 {n} 条 -> {os.path.basename(zh)}"
            except Exception as e:
                msg += f"；中文翻译失败: {type(e).__name__}: {e}"
        return msg
    finally:
        try:
            os.remove(wav)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(description="批量 mp4/mp3/wav -> srt 字幕")
    ap.add_argument("--dir", default=_SCRIPT_DIR, help="待处理目录（默认脚本所在目录）")
    ap.add_argument("--backend", choices=["qwen3asr", "nemo", "gguf"], default="qwen3asr")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None, help="cuda / cpu（默认自动）")
    ap.add_argument("--ext", default=",".join(MEDIA_EXTS),
                    help="要处理的扩展名，逗号分隔")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的 srt")
    ap.add_argument("--max-chars", type=int, default=40)
    ap.add_argument("--max-duration", type=float, default=6.0)
    ap.add_argument("--chunk-seconds", type=float, default=120.0,
                    help="长音频分块时长(秒)，用于限制显存占用")
    ap.add_argument("--no-aligner", action="store_true",
                    help="关闭强制对齐器：跳过逐词时间戳，用近似时间轴，速度更快")
    ap.add_argument("--max-new-tokens", type=int, default=448,
                    help="ASR 单次生成 token 上限（整段识别不切片时需调大以防截断）")
    ap.add_argument("--translate", action="store_true",
                    help="同时生成中文翻译版 .zh.srt")
    ap.add_argument("--translate-backend", choices=["nllb", "deepseek"], default="deepseek")
    ap.add_argument("--translate-batch-size", type=int, default=10)
    ap.add_argument("--deepseek-key", default=None, help="DeepSeek API key（或环境变量 DEEPSEEK_API_KEY）")
    ap.add_argument("--crispasr", default=None)
    args = ap.parse_args()

    # 允许把“文件”当作目录参数（取其所在文件夹）
    if os.path.isfile(args.dir):
        args.dir = os.path.dirname(os.path.abspath(args.dir))
    if not os.path.isdir(args.dir):
        print(f"[错误] 目录不存在: {args.dir}")
        return 1

    try:
        check_ffmpeg()
    except RuntimeError as e:
        print(f"[错误] {e}")
        return 1

    exts = [e.strip().lower().lstrip(".") for e in args.ext.split(",") if e.strip()]
    files = []
    for root, _, names in os.walk(args.dir):
        for n in sorted(names):
            if n.lower().split(".", 1)[-1] in exts:
                files.append(os.path.join(root, n))

    if not files:
        print(f"在目录中未发现可处理的文件: {args.dir}")
        print(f"（扩展名: {', '.join('.' + e for e in exts)}）")
        return 0

    print(f"找到 {len(files)} 个媒体文件，后端={args.backend}")
    print("=" * 60)

    ok = fail = 0
    for i, fp in enumerate(files, 1):
        srt_path = os.path.splitext(fp)[0] + ".srt"
        if os.path.exists(srt_path) and not args.overwrite:
            print(f"[{i}/{len(files)}] {os.path.basename(fp)} -> 跳过（srt 已存在）")
            ok += 1
            continue
        print(f"[{i}/{len(files)}] {os.path.basename(fp)}")
        try:
            msg = process_file(fp, args)
            if msg.startswith("失败"):
                fail += 1
                print(f"  {msg}")
            else:
                ok += 1
                print(f"  {msg}")
        except Exception as e:  # 单文件失败不影响整体
            fail += 1
            print(f"  [异常] {type(e).__name__}: {e}")

    print("=" * 60)
    print(f"全部处理完毕。成功 {ok} / 失败 {fail} / 共 {len(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
