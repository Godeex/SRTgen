"""SRT 生成：将带时间戳的字符/词序列合并为字幕段并写出 SRT。"""

from __future__ import annotations

# 句末断句标点（中日英通用）
BREAK_PUNCTS = set("。！？.!?…\n")


def format_srt_time(seconds: float) -> str:
    """将秒数格式化为 SRT 时间字符串 HH:MM:SS,mmm。"""
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_segments(
    tokens: list[dict],
    max_chars: int = 40,
    max_duration: float = 6.0,
) -> list[tuple[float, float, str]]:
    """将字符/词级时间戳合并为字幕段。

    `tokens` 中每个元素形如 {"text": "あ", "start": 0.12, "end": 0.34}。
    分段规则（满足其一即断句）：
      - 遇到句末标点（且该段已有内容）
      - 当前段时长 >= max_duration
      - 当前段字符数 >= max_chars
    """
    segments: list[tuple[float, float, str]] = []
    cur_text = ""
    cur_start: float | None = None
    cur_end: float | None = None

    for tok in tokens:
        text = tok.get("text", "")
        start = tok.get("start")
        end = tok.get("end")
        if start is None or end is None:
            # 没有时间戳的 token（例如静音标记）直接跳过
            continue
        if not text:
            continue
        if cur_start is None:
            cur_start = start
        cur_end = end
        cur_text += text

        too_long = (cur_end - cur_start) >= max_duration
        too_many = len(cur_text) >= max_chars
        # 句末标点可能独立成 token，也可能附着在词尾（如「です。」），两种都断句
        has_content = len(cur_text.strip()) > 0
        is_break = has_content and (
            text in BREAK_PUNCTS or (text and text[-1:] in BREAK_PUNCTS)
        )

        if too_long or too_many or is_break:
            segments.append((cur_start, cur_end, cur_text.strip()))
            cur_text = ""
            cur_start = None
            cur_end = None

    if cur_text.strip() and cur_start is not None and cur_end is not None:
        segments.append((cur_start, cur_end, cur_text.strip()))

    # 去除时间轴重叠 / 合并退化残段：
    # 强制对齐器产出的词级时间戳在真实语音中常出现重叠，这里保证后一条字幕的开始不早于前一条的结束；
    # 同时把时长过小（<= MIN_SEG）或零/负时长的残段并入上一条，避免出现 1ms 的残缺字幕
    # （无对齐器模式下，整段比例分配也可能产生近零时长的句子）。
    MIN_SEG = 0.2
    fixed: list[tuple[float, float, str]] = []
    prev_end = 0.0
    for s, e, t in segments:
        if s < prev_end:
            s = prev_end
        dur = e - s
        if dur <= 0 or dur < MIN_SEG:
            if fixed:
                ps, pe, pt = fixed[-1]
                fixed[-1] = (ps, max(pe, e), (pt + t) if pt else t)
                prev_end = max(pe, e)
            else:
                fixed.append((s, e, t))
                prev_end = e
            continue
        fixed.append((s, e, t))
        prev_end = e
    return fixed


def write_srt(
    segments: list[tuple[float, float, str]],
    out_path: str,
) -> None:
    """将字幕段写出为 SRT 文件。"""
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, (start, end, text) in enumerate(segments, start=1):
            f.write(f"{idx}\n")
            f.write(f"{format_srt_time(start)} --> {format_srt_time(end)}\n")
            f.write(f"{text}\n\n")
