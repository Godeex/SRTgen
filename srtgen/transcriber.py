"""语音识别后端。

- qwen3asr（默认）：使用 jaykwok/Qwen3-ASR-0.6B-JA-Anime-Galgame（领域微调的 Qwen3-ASR），
  配合 Qwen/Qwen3-ForcedAligner-0.6B 强制对齐产出词级时间戳，再由 srt_writer 断句成字幕。
- nemo（兜底）：使用 grider-transwithai/parakeet-ctc-1.1b-ja（NeMo Parakeet CTC）。
"""

from __future__ import annotations

import os
import re
import tempfile

import torch

# Windows 上 NeMo 的 transcribe 在退出临时目录时，会因 manifest.json 句柄未释放
# 而抛 PermissionError（WinError 32），导致已完成的转录结果丢失。
# 让临时目录清理忽略此类错误（结果照常返回，仅残留空目录）。
_orig_td_init = tempfile.TemporaryDirectory.__init__


def _patched_td_init(self, *args, **kwargs):
    kwargs["ignore_cleanup_errors"] = True
    _orig_td_init(self, *args, **kwargs)


tempfile.TemporaryDirectory.__init__ = _patched_td_init

# ---- NeMo 后端（兜底） ----
DEFAULT_MODEL = "grider-transwithai/parakeet-ctc-1.1b-ja::parakeet-ja-gal.nemo"

# ---- Qwen3-ASR 后端（默认，领域微调版） ----
DEFAULT_QWEN_MODEL = "jaykwok/Qwen3-ASR-0.6B-JA-Anime-Galgame"
QWEN_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
QWEN_LANGUAGE = "Japanese"

_asr_model = None
_loaded_model_name: str | None = None
_qwen_model = None
_qwen_loaded_sig: tuple | None = None


# --------------------------------------------------------------------------
# NeMo 后端
# --------------------------------------------------------------------------
def _resolve_nemo_path(model_name: str) -> str | None:
    """解析模型名为本地 .nemo 文件路径。

    返回 None 表示应使用 from_pretrained（普通模型名）。
    """
    if model_name.endswith(".nemo") and os.path.isfile(model_name):
        return model_name
    if "::" in model_name:
        repo, file = model_name.split("::", 1)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo, filename=file)
    return None


def _load_model(model_name: str, device: str):
    import nemo.collections.asr as nemo_asr

    local = _resolve_nemo_path(model_name)
    if local is None:
        asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name)
    else:
        asr_model = nemo_asr.models.ASRModel.restore_from(restore_path=local)
    if device == "cuda" and torch.cuda.is_available():
        asr_model = asr_model.cuda()
        # 半精度推理：RTX 4060 等 8GB 显存显卡必须，否则长音频会 OOM
        asr_model = asr_model.half()
    asr_model.eval()
    return asr_model


def _transcribe_one_nemo(asr_model, wav_path: str, base: float = 0.0) -> list[dict]:
    hypotheses = asr_model.transcribe([wav_path], timestamps=True)
    hyp = hypotheses[0]

    tokens: list[dict] = []
    char_stamps = hyp.timestamp.get("char") if hasattr(hyp, "timestamp") else None
    if char_stamps:
        for item in char_stamps:
            tokens.append(
                {
                    "text": item.get("char", ""),
                    "start": (item.get("start") or 0.0) + base,
                    "end": (item.get("end") or 0.0) + base,
                }
            )
    else:
        # 兜底：没有字符时间戳时退化为整段
        tokens.append({"text": hyp.text, "start": base, "end": base})
    return tokens


def _transcribe_nemo(
    wav_path: str,
    model_name: str,
    device: str,
    chunk_seconds: float,
) -> list[dict]:
    global _asr_model, _loaded_model_name
    if _asr_model is None or _loaded_model_name != model_name:
        _asr_model = _load_model(model_name, device)
        _loaded_model_name = model_name

    import soundfile as sf

    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = data[:, 0]
    sr = int(sr)
    total = len(data) / sr
    chunk_samples = int(chunk_seconds * sr)

    if total <= chunk_seconds:
        return _transcribe_one_nemo(_asr_model, wav_path, base=0.0)

    tokens: list[dict] = []
    for s in range(0, len(data), chunk_samples):
        e = min(s + chunk_samples, len(data))
        base = s / sr
        tmp = os.path.join(tempfile.gettempdir(), f"srtgen_chunk_{s}.wav")
        sf.write(tmp, data[s:e], sr)
        try:
            tokens.extend(_transcribe_one_nemo(_asr_model, tmp, base=base))
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return tokens


# --------------------------------------------------------------------------
# Qwen3-ASR 后端（默认）
# --------------------------------------------------------------------------
def _load_qwen(model_name: str, device: str, max_new_tokens: int, use_aligner: bool):
    from qwen_asr import Qwen3ASRModel

    dm = "cuda:0" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    kwargs = dict(
        dtype=torch.bfloat16,
        device_map=dm,
        max_new_tokens=max_new_tokens,
    )
    if use_aligner:
        # 强制对齐器：产出词级时间戳（慢，主要在 CPU 做日语分词）
        kwargs["forced_aligner"] = QWEN_ALIGNER
        kwargs["forced_aligner_kwargs"] = dict(dtype=torch.bfloat16, device_map=dm)
    return Qwen3ASRModel.from_pretrained(model_name, **kwargs)


def _split_chunk_text_proportional(
    text: str, base: float, duration: float, max_chars: int = 40
) -> list[dict]:
    """无对齐器时：把整段文本按句末标点切句，再按字符数比例把时间轴铺到各句上。

    这是近似时间戳（非逐词对齐），但能给出自然的分句与大致时间位置。
    """
    # 先按句末标点断句（保留标点）
    pieces = re.split(r"(?<=[。！？!?…])", text)
    pieces = [p for p in pieces if p.strip()]
    # 超长句再按 max_chars 硬切
    final: list[str] = []
    for p in pieces:
        while len(p) > max_chars:
            final.append(p[:max_chars])
            p = p[max_chars:]
        if p:
            final.append(p)
    total_chars = sum(len(p) for p in final) or 1
    toks: list[dict] = []
    t = base
    for p in final:
        dur_p = duration * len(p) / total_chars
        toks.append({"text": p, "start": t, "end": t + dur_p})
        t += dur_p
    return toks


def _transcribe_one_qwen(
    model,
    wav_path: str,
    base: float,
    language: str,
    duration: float,
    use_aligner: bool = True,
    max_chars: int = 40,
) -> list[dict]:
    if use_aligner:
        results = model.transcribe(
            audio=wav_path, language=language, return_time_stamps=True
        )
        r = results[0]
        tokens: list[dict] = []
        ts = getattr(r, "time_stamps", None)
        if ts:
            for w in ts:
                tokens.append(
                    {
                        "text": w.text,
                        "start": base + float(w.start_time),
                        "end": base + float(w.end_time),
                    }
                )
        else:
            text = getattr(r, "text", "") or ""
            if text:
                tokens.append({"text": text, "start": base, "end": base + duration})
        return tokens
    else:
        # 不加载强制对齐器：直接出文本，按字符比例分配近似时间轴（快）
        results = model.transcribe(
            audio=wav_path, language=language, return_time_stamps=False
        )
        text = getattr(results[0], "text", "") or ""
        if not text:
            return []
        return _split_chunk_text_proportional(text, base, duration, max_chars)


def _transcribe_qwen(
    wav_path: str,
    model_name: str,
    device: str,
    chunk_seconds: float,
    language: str,
    max_new_tokens: int,
    use_aligner: bool = True,
) -> list[dict]:
    sig = (model_name, use_aligner, max_new_tokens)
    global _qwen_model, _qwen_loaded_sig
    if _qwen_model is None or _qwen_loaded_sig != sig:
        _qwen_model = _load_qwen(model_name, device, max_new_tokens, use_aligner)
        _qwen_loaded_sig = sig

    import soundfile as sf

    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = data[:, 0]
    sr = int(sr)
    total = len(data) / sr
    chunk_samples = int(chunk_seconds * sr)

    if total <= chunk_seconds:
        return _transcribe_one_qwen(
            _qwen_model, wav_path, base=0.0, language=language, duration=total,
            use_aligner=use_aligner,
        )

    tokens: list[dict] = []
    for s in range(0, len(data), chunk_samples):
        e = min(s + chunk_samples, len(data))
        base = s / sr
        dur = (e - s) / sr
        tmp = os.path.join(tempfile.gettempdir(), f"srtgen_qw_{s}.wav")
        sf.write(tmp, data[s:e], sr)
        try:
            tokens.extend(
                _transcribe_one_qwen(
                    _qwen_model, tmp, base=base, language=language, duration=dur,
                    use_aligner=use_aligner,
                )
            )
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return tokens


# --------------------------------------------------------------------------
# 统一入口
# --------------------------------------------------------------------------
def transcribe(
    wav_path: str,
    model_name: str | None = None,
    backend: str = "qwen3asr",
    device: str = "cuda",
    chunk_seconds: float = 120.0,
    language: str = QWEN_LANGUAGE,
    max_new_tokens: int = 448,
    use_aligner: bool = True,
) -> list[dict]:
    """对 16k 单声道 WAV 做识别，返回 tokens: list[{"text","start","end"}]。

    - use_aligner=True（默认）：用强制对齐器产出词级时间戳，再由 srt_writer 断句。
      精度高但较慢（对齐器的日语分词在 CPU 上跑）。
    - use_aligner=False：不加载对齐器，模型直接出文本并按字符比例分配近似时间轴。
      速度快，时间轴为近似（非逐词对齐）。
    """
    if backend == "nemo":
        return _transcribe_nemo(
            wav_path,
            model_name or DEFAULT_MODEL,
            device,
            chunk_seconds,
        )
    elif backend == "qwen3asr":
        # 无对齐器时仍需足够 token 数避免长片段文本被截断；768 在 120s 片段下足够且不会拖慢生成
        mnt = max_new_tokens if use_aligner else max(max_new_tokens, 768)
        return _transcribe_qwen(
            wav_path,
            model_name or DEFAULT_QWEN_MODEL,
            device,
            chunk_seconds,
            language,
            mnt,
            use_aligner,
        )
    else:
        raise ValueError(f"未知识别后端: {backend}")
