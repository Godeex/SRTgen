"""批量将目录下的日文 SRT 翻译为中文 SRT（带进度显示）。

用法：
    python translate_all.py                 # 处理脚本所在目录下的 .srt
    python translate_all.py --dir /data/videos # 处理指定目录
    python translate_all.py --overwrite      # 覆盖已存在的中文版
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import threading

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand in (_SCRIPT_DIR, r"D:\code\SRTgen"):
    if os.path.isdir(os.path.join(_cand, "srtgen")):
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
        break

from srtgen.translator import translate_srt  # noqa: E402


def _spinner(text: str, stop_event: threading.Event):
    chars = "|/-\\"
    i = 0
    while not stop_event.is_set():
        sys.stdout.write(f"\r  {text}  {chars[i % len(chars)]} ")
        sys.stdout.flush()
        i += 1
        time.sleep(0.1)
    sys.stdout.write("\r" + " " * (len(text) + 4) + "\r")
    sys.stdout.flush()


def process_file(path: str, args) -> str:
    zh = os.path.splitext(path)[0] + ".zh.srt"
    stop = threading.Event()
    spin = threading.Thread(target=_spinner, args=("翻译中", stop))
    spin.start()
    t0 = time.time()
    try:
        n = translate_srt(
            path,
            zh,
            backend=args.backend,
            device=args.device or "cpu",
            batch_size=args.batch_size,
            api_key=args.api_key,
            api_base=args.api_base,
        )
    finally:
        stop.set()
        spin.join()
    elapsed = time.time() - t0
    return f"完成: 写出 {n} 条中文字幕 -> {os.path.basename(zh)} ({elapsed:.1f}s)"


def main():
    ap = argparse.ArgumentParser(description="批量 srt(日文) -> zh.srt(中文)")
    ap.add_argument("--dir", default=_SCRIPT_DIR, help="待处理目录（默认脚本所在目录）")
    ap.add_argument("--backend", choices=["nllb", "deepseek"], default="deepseek")
    ap.add_argument("--device", default=None, help="cuda / cpu（默认自动；本地模型用 cpu 最稳）")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的中文版")
    ap.add_argument("--batch-size", type=int, default=10, help="deepseek 每次提交条数")
    ap.add_argument("--api-key", default=None, help="DeepSeek API key（或环境变量 DEEPSEEK_API_KEY）")
    ap.add_argument("--api-base", default="https://api.deepseek.com/v1/chat/completions")
    args = ap.parse_args()

    if os.path.isfile(args.dir):
        args.dir = os.path.dirname(os.path.abspath(args.dir))
    if not os.path.isdir(args.dir):
        print(f"[错误] 目录不存在: {args.dir}")
        return 1

    files = []
    for root, _, names in os.walk(args.dir):
        for n in sorted(names):
            if n.lower().endswith(".srt") and not n.lower().endswith(".zh.srt"):
                files.append(os.path.join(root, n))

    if not files:
        print(f"在目录中未发现可翻译的 SRT 文件: {args.dir}")
        return 0

    print(f"找到 {len(files)} 个 SRT 文件，后端={args.backend}")
    print("=" * 60)

    ok = fail = 0
    for i, fp in enumerate(files, 1):
        zh = os.path.splitext(fp)[0] + ".zh.srt"
        if os.path.exists(zh) and not args.overwrite:
            print(f"[{i}/{len(files)}] {os.path.basename(fp)} -> 跳过（中文版已存在）")
            ok += 1
            continue
        print(f"[{i}/{len(files)}] {os.path.basename(fp)}")
        try:
            msg = process_file(fp, args)
            ok += 1
            print(f"  {msg}")
        except Exception as e:
            fail += 1
            print(f"  [异常] {type(e).__name__}: {e}")

    print("=" * 60)
    print(f"全部处理完毕。成功 {ok} / 失败 {fail} / 共 {len(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
