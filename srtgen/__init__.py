"""SRTgen: 日语语音识别字幕生成器。"""

__version__ = "0.1.0"

import os
import tempfile

# 把本项目的临时文件（ffmpeg 抽取音频、NeMo 解压 .nemo 等）统一锁到指定目录。
# Windows 默认 D 盘以避免占 C 盘；Linux/服务器不改系统临时目录，除非显式设置 SRTGEN_TMP。
_DTMP = os.environ.get("SRTGEN_TMP")
if _DTMP is None and os.name == "nt":
    _DTMP = r"D:\tmp"
if _DTMP:
    try:
        os.makedirs(_DTMP, exist_ok=True)
        os.environ["TEMP"] = _DTMP
        os.environ["TMP"] = _DTMP
        tempfile.tempdir = _DTMP
    except OSError:
        pass
