"""SRT 日文 -> 中文翻译。

默认后端 nllb：使用 facebook/nllb-200-distilled-600M（支持日<->中，本地离线、
走已配置的 HF 镜像下载，无需联网翻译 API）。模型缓存到 D:\\hf_cache。
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request

DEFAULT_TRANS_MODEL = "facebook/nllb-200-distilled-600M"
SRC_LANG = "jpn_Jpan"
TGT_LANG = "zho_Hans"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_API_BASE = "https://api.deepseek.com/v1/chat/completions"

_SRT_TS = re.compile(
    r"^\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})"
)

_pipe = None  # (tokenizer, model, device)


def parse_srt(path: str) -> list[dict]:
    """解析 SRT，返回 [{"index","start","end","text"}]。"""
    with open(path, encoding="utf-8") as f:
        content = f.read()
    blocks = re.split(r"\n\s*\n", content.strip())
    subs = []
    for b in blocks:
        lines = b.split("\n")
        ts_idx = None
        for i, ln in enumerate(lines):
            if _SRT_TS.match(ln.strip()):
                ts_idx = i
                break
        if ts_idx is None:
            continue
        start, end = _SRT_TS.match(lines[ts_idx].strip()).groups()
        text = "\n".join(lines[ts_idx + 1 :]).strip()
        subs.append(
            {
                "index": lines[0].strip() if ts_idx > 0 else "",
                "start": start,
                "end": end,
                "text": text,
            }
        )
    return subs


def write_srt(subs: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(subs, 1):
            f.write(f"{i}\n{s['start']} --> {s['end']}\n{s['text']}\n\n")


def _cuda_ok() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _load_nllb(model: str = DEFAULT_TRANS_MODEL, device: str = "cuda"):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dev = "cuda" if (device == "cuda" and _cuda_ok()) else "cpu"
    # 优先用本地缓存（避免在国内无法直连 huggingface.co 时卡在元数据校验）
    try:
        tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(model, local_files_only=True)
    except (OSError, ValueError):
        tok = AutoTokenizer.from_pretrained(model)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(model)
    if dev == "cuda":
        mdl = mdl.cuda()
    mdl.eval()
    return tok, mdl, dev


def _translate_batch(tok, mdl, dev, texts: list[str], batch_size: int) -> list[str]:
    import torch

    out = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        inputs = tok(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
            src_lang=SRC_LANG,
        )
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            gen = mdl.generate(
                **inputs,
                forced_bos_token_id=tok.convert_tokens_to_ids(TGT_LANG),
                max_new_tokens=200,
                num_beams=1,
                early_stopping=True,
            )
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return [o.strip() for o in out]


def _call_deepseek(api_key: str, api_base: str, model: str, system: str, user: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.3,
        "max_tokens": 2048,
    }
    req = urllib.request.Request(
        api_base,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"DeepSeek API {e.code}: {body}") from e
    return data["choices"][0]["message"]["content"]


def _translate_deepseek(
    texts: list[str],
    api_key: str | None = None,
    model: str = DEFAULT_DEEPSEEK_MODEL,
    api_base: str = DEEPSEEK_API_BASE,
    batch_size: int = 10,
) -> list[str]:
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("未提供 DeepSeek API key（用 --api-key 或环境变量 DEEPSEEK_API_KEY）")

    system = (
        "你是专业的日语字幕翻译。把用户给出的每条编号日语字幕翻译成"
        "自然流畅的简体中文，保持原意，不要添加解释或额外内容。"
    )

    nonempty = [(i, t) for i, t in enumerate(texts) if t.strip()]
    translated = list(texts)  # 保留原顺序，空行保持空

    for b in range(0, len(nonempty), batch_size):
        chunk = nonempty[b : b + batch_size]
        user = "\n".join(f"{idx + 1}. {t}" for idx, (_, t) in enumerate(chunk))
        user += "\n请按相同编号逐行返回中文翻译。"
        resp = _call_deepseek(api_key, api_base, model, system, user)
        parsed = {}
        for ln in resp.strip().split("\n"):
            m = re.match(r"^\s*(\d+)\.\s*(.*)$", ln)
            if m:
                parsed[int(m.group(1))] = m.group(2).strip()
        for j, (orig_i, _) in enumerate(chunk):
            got = parsed.get(j + 1)
            if got:
                translated[orig_i] = got
    return translated


def translate_texts(
    texts: list[str],
    backend: str = "nllb",
    model: str | None = None,
    device: str = "cpu",
    batch_size: int = 16,
    api_key: str | None = None,
    api_base: str = DEEPSEEK_API_BASE,
) -> list[str]:
    if backend == "nllb":
        global _pipe
        model = model or DEFAULT_TRANS_MODEL
        if _pipe is None:
            _pipe = _load_nllb(model, device)
        tok, mdl, dev = _pipe
        nonempty = [t for t in texts if t.strip()]
        translated = _translate_batch(tok, mdl, dev, nonempty, batch_size)
        it = iter(translated)
        return [next(it) if t.strip() else "" for t in texts]
    elif backend == "deepseek":
        model = model or DEFAULT_DEEPSEEK_MODEL
        return _translate_deepseek(
            texts, api_key=api_key, model=model, api_base=api_base, batch_size=batch_size
        )
    else:
        raise ValueError(f"未知翻译后端: {backend}")


def translate_srt(
    src: str,
    dst: str,
    backend: str = "nllb",
    device: str = "cpu",
    batch_size: int = 16,
    api_key: str | None = None,
    api_base: str = DEEPSEEK_API_BASE,
    model: str | None = None,
) -> int:
    subs = parse_srt(src)
    texts = [s["text"] for s in subs]
    translated = translate_texts(
        texts,
        backend=backend,
        model=model,
        device=device,
        batch_size=batch_size,
        api_key=api_key,
        api_base=api_base,
    )
    for s, t in zip(subs, translated):
        s["text"] = t
    write_srt(subs, dst)
    return len(subs)


def translate_cli(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="srtgen translate", description="将日文 SRT 翻译为中文 SRT"
    )
    p.add_argument("input", help="输入 SRT 文件 (.srt)")
    p.add_argument("-o", "--output", default=None, help="输出 SRT（默认 <名>.zh.srt）")
    p.add_argument("--backend", choices=["nllb", "deepseek"], default="deepseek")
    p.add_argument("--model", default=None, help="覆盖翻译模型（deepseek 用 deepseek-chat）")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=10, help="deepseek 每次提交的条数")
    p.add_argument("--api-key", default=None, help="DeepSeek API key（也可用环境变量 DEEPSEEK_API_KEY）")
    p.add_argument("--api-base", default=DEEPSEEK_API_BASE)
    args = p.parse_args(argv)

    if not os.path.isfile(args.input):
        print(f"[错误] 找不到输入文件: {args.input}", file=sys.stderr)
        return 1

    base, _ = os.path.splitext(args.input)
    output = args.output or (base + ".zh.srt")
    if os.path.abspath(output) == os.path.abspath(args.input):
        output = base + ".zh.srt"

    device = args.device or "cpu"
    print(f"[翻译] {args.input} -> {output} (backend={args.backend})")
    n = translate_srt(
        args.input,
        output,
        backend=args.backend,
        device=device,
        batch_size=args.batch_size,
        api_key=args.api_key,
        api_base=args.api_base,
    )
    print(f"完成。已写出 {n} 条中文字幕 -> {output}")
    return 0
