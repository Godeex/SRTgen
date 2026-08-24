# SRTgen

把日语动画 / galgame 的音频或视频，**一键转换成日语字幕（.srt）+ 中文翻译字幕（.zh.srt）**。

- 语音识别（ASR）基于 **Qwen3-ASR 的领域微调模型** `jaykwok/Qwen3-ASR-0.6B-JA-Anime-Galgame`，针对日语动画 / galgame 口音与语料做了微调，比通用日语 ASR 更准。
- 中文翻译默认调用 **DeepSeek API**（`deepseek-chat`），也支持完全离线的 **NLLB** 本地模型。
- 提供两种时间轴模式：**精确**（强制对齐器，词级时间戳）与 **快速**（近似，按比例铺时间，速度更快）。
- 支持 Windows 双击脚本与 Linux / 服务器脚本，跨平台。

---

## 特性

- 🎯 领域微调 ASR：动画 / galgame 日语识别更稳。
- ⏱️ 双时间轴模式：精确（词级） / 快速（近似）。
- 🌐 中文翻译：DeepSeek API（默认）或离线 NLLB。
- 📁 目录批量处理，自动遍历 `mp4/mp3/wav/mkv` 等常见音视频。
- 💻 跨平台：Windows `.bat` 与 Linux `.sh` 一键脚本，临时目录 / 模型缓存均可配置。

---

## 环境要求

- Python **3.11**
- NVIDIA GPU + CUDA（推荐；CPU 也能跑，但很慢）
- 系统已安装 **ffmpeg**（用于抽取音频）
- 中文翻译用 DeepSeek：需要 `DEEPSEEK_API_KEY`（也可改用离线 NLLB，无需联网）

---

## 安装

```bash
git clone <本仓库地址>
cd SRTgen

# 建议使用虚拟环境
python -m venv .venv && source .venv/bin/activate   # Linux / macOS
# Windows:  .venv\Scripts\activate

# 1) 先安装与服务器 CUDA 版本匹配的 torch（下面以 cu124 为例）
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 2) 安装其余依赖
pip install -r requirements.txt
```

设置 DeepSeek API Key（翻译用；不设置则只能识别、或改用 NLLB 离线翻译）：

```bash
# Linux / macOS
export DEEPSEEK_API_KEY=sk-xxxxxxxx

# Windows (PowerShell)
$env:DEEPSEEK_API_KEY="sk-xxxxxxxx"
# 或永久写入：  setx DEEPSEEK_API_KEY sk-xxxxxxxx
```

也可以运行时用 `--api-key` / `--deepseek-key` 传入，无需提前设置环境变量。

---

## 模型说明

| 用途 | 模型 | 说明 |
| --- | --- | --- |
| 语音识别（默认） | `jaykwok/Qwen3-ASR-0.6B-JA-Anime-Galgame` | HF 自动下载，约 1.2 GB |
| 强制对齐器（精确模式） | `Qwen/Qwen3-ForcedAligner-0.6B` | 仅精确模式需要，用于生成词级时间戳 |
| 中文翻译（默认） | `deepseek-chat`（DeepSeek API） | 需要 API Key |
| 中文翻译（离线） | NLLB（本地模型） | `--translate-backend nllb`，无需联网 |

模型权重首次运行时会通过 HuggingFace 下载并缓存到 `HF_HOME`（默认 `~/.cache/huggingface`，Windows 下脚本设为 `D:\hf_cache`）。

---

## 快速开始

### Windows（双击脚本）

把**包含视频/音频的文件夹**拖到脚本上，或把脚本放到视频目录里双击：

| 脚本 | 作用 |
| --- | --- |
| `run.bat` | 精确识别（带强制对齐器），输出日语 `.srt` |
| `run_fast.bat` | 快速近似识别（内部 30s 切片、无对齐器），输出日语 `.srt` |
| `run_nemo.bat` | 用 NeMo 后端识别（备选） |
| `translate.bat` | 把目录里的 `.srt` 翻译成中文 `.zh.srt`（需 DeepSeek Key） |

> 识别与翻译是两个独立步骤。若想「识别 + 翻译一步完成」，在 `run.bat` / `run_fast.bat` 末尾加 `--translate`，或改用命令行 `run_all.py --translate`。

### Linux / 服务器

```bash
chmod +x run.sh run_fast.sh run_nemo.sh

./run.sh /data/videos          # 精确识别 + 翻译（需 DEEPSEEK_API_KEY）
./run_fast.sh /data/videos     # 快速近似识别 + 翻译
./run_nemo.sh /data/videos     # NeMo 后端
```

脚本会把后面的参数透传给 `run_all.py`，例如：

```bash
./run.sh /data/videos --no-translate            # 只识别，不翻译
./run.sh /data/videos --deepseek-key sk-xxx     # 运行时传 Key
./run_fast.sh /data/videos --translate-backend nllb   # 离线 NLLB 翻译
```

> Linux 脚本**不会强制**使用国内镜像；若服务器在国内，运行前设 `HF_ENDPOINT=https://hf-mirror.com` 再执行。海外服务器可不设，走官方源。

### 手动命令行

单文件识别：

```bash
python -m srtgen video.mp4 -o out.srt                       # 精确模式
python -m srtgen video.mp4 --no-aligner -o out.srt          # 快速近似
python -m srtgen video.mp4 --backend nemo -o out.srt        # NeMo
```

目录批量识别：

```bash
python run_all.py --dir /data/videos
python run_all.py --dir /data/videos --no-aligner
python run_all.py --dir /data/videos --translate --deepseek-key sk-xxx
```

只翻译已有字幕：

```bash
python -m srtgen translate subtitle.ja.srt -o subtitle.zh.srt
python translate_all.py --dir /data/videos
```

---

## 参数说明

`python -m srtgen`（单文件识别）：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `input` | 必填 | 输入音视频文件 |
| `-o, --output` | 同名 `.srt` | 输出 SRT 路径 |
| `--backend` | `qwen3asr` | 识别后端：`qwen3asr` / `nemo` / `gguf` |
| `--model` | 默认模型 | 覆盖模型名或 GGUF 路径 |
| `--device` | 自动 | `cuda` / `cpu` |
| `--chunk-seconds` | `120` | 长音频切片秒数（防止截断） |
| `--no-aligner` | 关 | 关闭强制对齐器，使用近似时间轴（更快） |
| `--max-new-tokens` | `448` | 单次生成 token 上限（整段识别时调大防截断） |
| `--max-chars` | `40` | 每段字幕最多字符数 |
| `--max-duration` | `6.0` | 每段字幕最长秒数 |
| `--crispasr` | 无 | GGUF 后端用的 crispasr 可执行文件路径 |

`python run_all.py`（目录批处理）额外支持：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--dir` | 脚本所在目录 | 待处理目录 |
| `--ext` | 常见音视频后缀 | 处理的文件后缀 |
| `--overwrite` | 关 | 覆盖已存在的 `.srt` |
| `--translate` | 关 | 识别后顺便翻译成中文 |
| `--translate-backend` | `deepseek` | 翻译后端：`deepseek` / `nllb` |
| `--translate-batch-size` | `10` | DeepSeek 每次提交条数 |
| `--deepseek-key` | 环境变量 | DeepSeek API Key |
| `--api-base` | DeepSeek 地址 | 自定义翻译 API 地址 |

`python -m srtgen translate <srt>`（仅翻译）：`--backend`（deepseek/nllb）、`--api-key`、`--batch-size`、`--api-base`、`-o`。

---

## 时间轴模式：精确 vs 快速

- **精确模式（默认，带强制对齐器）**：模型先输出词序列，再由 `Qwen/Qwen3-ForcedAligner-0.6B` 对齐到音频，得到**词级精确时间戳**。时间轴最准，速度稍慢。
- **快速模式（`--no-aligner`，`run_fast`）**：模型直接输出整段文本，再按字符比例把时间轴铺到各句上，得到**近似时间戳**，速度更快。长视频内部按 30s 切片，避免整段识别时尾部被截断 / 产生近零时长的退化段。
- 建议：需要准确时间轴（如正式字幕）请用**精确模式**；仅要快速草稿可用快速模式。

---

## 翻译

- **DeepSeek（默认）**：需要 `DEEPSEEK_API_KEY`。按批次提交字幕（默认 10 条/次），输出 `<原名>.zh.srt`。
- **NLLB（离线）**：`--translate-backend nllb`，使用本地 NLLB 模型翻译，完全无需联网，但质量/速度不及 DeepSeek。

---

## 国内镜像 / 海外服务器

模型权重通过 HuggingFace 下载：

- **国内**：设 `HF_ENDPOINT=https://hf-mirror.com`。Windows 脚本已默认设置（可用环境变量 `HF_ENDPOINT` 覆盖）；Linux 脚本默认不设，需运行前自行 `export`。
- **海外服务器**：不设 `HF_ENDPOINT`，直接走官方源即可。

---

## 服务器部署（跨平台要点）

- 代码已跨平台：临时目录 Windows 默认 `D:\tmp`、Linux 用系统 `/tmp`，均可用环境变量 `SRTGEN_TMP` 覆盖。
- 模型缓存：首次经镜像下载到 `HF_HOME`（默认 `~/.cache/huggingface`），或把本机 `D:\hf_cache` 整目录拷到服务器的 `HF_HOME` 实现离线。
- 依赖：见 `requirements.txt`，注意**先装与服务器 CUDA 匹配的 torch**。
- 提速说明：48G 显存是「容量」，0.6B 模型用不满；真正提速来自服务器 GPU 算力。若要进一步加速，可接入 vLLM 后端（连续批处理）。

---

## 常见问题（FAQ）

**Q: 生成的字幕最后几分钟没内容？**
A: 旧版「整段不切片」模式对长视频会触发生成 / 音频长度上限导致尾部截断。现 `run_fast` 已改为内部 30s 切片；如需更长视频的完整覆盖，请用默认切片（120s）或精确模式。

**Q: 出现时长 1ms 的残段 / 时间轴跳跃？**
A: 同样是整段比例分配导致极短句子被钳成 1ms。`build_segments` 现已把 ≤0.2s 的退化段合并进上一条；使用切片模式（默认）即可避免。

**Q: 日志里很多 `Setting pad_token_id to eos_token_id`？**
A: 这是 transformers 的正常信息日志，可忽略。想静音可设 `TRANSFORMERS_VERBOSITY=error`。

**Q: 显存不足（OOM）？**
A: 减小 `--chunk-seconds`（如 60）；或设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。0.6B 模型本身很小，一般不易 OOM。

**Q: 识别很慢？**
A: 确认模型确实跑在 GPU 上（`nvidia-smi` 查看）。若回退到 CPU 会慢 5–10 倍。切换后端、关对齐器（`--no-aligner`）也能提速。

---

## 目录结构

```
SRTgen/
├── srtgen/                 # 核心包
│   ├── __init__.py         # 跨平台临时目录设置
│   ├── main.py             # 命令行入口（识别 / 翻译子命令）
│   ├── transcriber.py      # ASR 后端（qwen3asr / nemo / gguf）
│   ├── translator.py       # 翻译后端（deepseek / nllb）
│   ├── srt_writer.py       # 时间戳合并与 SRT 写出
│   └── audio_utils.py      # ffmpeg 抽取音频
├── run_all.py              # 目录批量识别（+翻译）
├── translate_all.py        # 目录批量翻译
├── run.bat / run_fast.bat / run_nemo.bat   # Windows 一键脚本
├── run.sh  / run_fast.sh  / run_nemo.sh    # Linux / 服务器脚本
├── requirements.txt
└── README.md
```

---

## 许可证

本项目以 **MIT License** 开源。模型权重请遵循其各自的许可证（Qwen / DeepSeek / NLLB）。

> 注意：本工具用于生成字幕；翻译内容由第三方模型产生，请遵守相关服务条款与版权规定。
