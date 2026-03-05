# Whisper Web Service

基于 Faster-Whisper 的高性能语音识别 Web 服务。

## 环境要求

- Python 3.10 - 3.12
- CUDA 11.8+ (GPU 模式) 或 CPU
- FFmpeg (系统依赖)

## 快速开始

### 1. 安装 uv (如果尚未安装)

```powershell
# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh