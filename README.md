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

### 2. 下载 Whisper 模型

本项目使用 Faster-Whisper，模型可以从 ModelScope 下载，速度更快。

#### 使用 ModelScope 下载模型

```bash
# 安装 ModelScope
pip install modelscope

# 下载 faster-whisper-large-v3-turbo 模型到指定目录
# 注意：请将模型下载到项目根目录下的 dir 文件夹，与代码中的默认路径保持一致
modelscope download --model pengzhendong/faster-whisper-large-v3-turbo --local_dir ./dir
```

ModelScope 下载的模型会自动保存到指定目录，默认缓存路径为 `~/.cache/modelscope/hub` 。如需修改默认缓存路径，可以设置环境变量 `MODELSCOPE_CACHE` 。

#### 可用的模型选项

- `pengzhendong/faster-whisper-large-v3-turbo` - 推荐，速度与精度平衡
- `pengzhendong/faster-whisper-large-v3` - 高精度，适合对精度要求高的场景
- `pengzhendong/faster-whisper-small` - 轻量级，适合 CPU 或低配置环境

下载完成后，确保模型文件保存在 `./dir` 目录下，目录结构应包含 `model.bin`、`config.json` 等文件 。

### 3. PyTorch 与 CUDA 版本选择指南

Faster-Whisper 依赖 PyTorch，正确选择版本对 GPU 加速至关重要。

#### 检查你的 GPU 和驱动

首先查看你的 NVIDIA 驱动支持的最高 CUDA 版本 ：

```bash
nvidia-smi
```

输出示例：
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 525.147.05   Driver Version: 525.147.05   CUDA Version: 12.0     |
+-----------------------------------------------------------------------------+
```

右上角的 `CUDA Version` 表示驱动支持的最高 CUDA 运行时版本，不是实际安装的 CUDA Toolkit 版本 。

#### PyTorch 版本选择原则

1. **PyTorch 的 CUDA 版本 ≤ 驱动支持的 CUDA 版本** 
2. 选择与 PyTorch 匹配的 torchvision、torchaudio（版本三元组对齐）
3. 生产环境优先选择稳定版 

#### PyTorch 安装命令示例

根据你的 CUDA 驱动版本选择对应的 PyTorch 安装命令：

| 驱动支持的 CUDA | 推荐 PyTorch CUDA 版本 | 安装命令 |
|----------------|------------------------|----------|
| ≥ 12.4 | cu124 | `pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124` |
| ≥ 12.1 | cu121 | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`  |
| ≥ 11.8 | cu118 | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`  |
| 无 GPU 或仅 CPU | cpu | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu`  |

#### 使用 conda 安装（推荐新手）

conda 会自动管理 cudatoolkit，减少系统依赖冲突 ：

```bash
# CUDA 11.8
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# CUDA 12.1
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

#### 验证 PyTorch 安装

安装完成后，验证 GPU 是否可用 ：

```python
import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
```

如果 `CUDA available` 返回 `False`，常见原因 ：
- 安装了 CPU 版本的 PyTorch
- CUDA 驱动版本过低
- GPU 架构太老（如 Maxwell 架构可能不支持 float16）

### 4. 安装项目依赖

```bash
# 使用 uv 安装依赖（推荐）
uv pip install -e .

# 或使用 pip
pip install -e .
```

### 5. 启动服务

```bash
python main.py
```

服务默认运行在 `http://localhost:8000`

## CPU 模式

本项目支持 CPU 模式运行，适用于没有 GPU 的环境或需要节省 GPU 资源的场景。

### CPU 模式特点

- **计算类型**：使用 int8 量化，在 CPU 上获得最佳性能
- **自动检测**：系统会自动检测并显示可用的 CPU 核心数
- **性能优化**：针对 CPU 进行了专门优化，处理速度取决于 CPU 性能

### 使用 CPU 模式

在 `app.py` 中，`get_model_config()` 函数已配置为强制使用 CPU 模式。配置如下：

```python
def get_model_config():
    """强制使用CPU模式"""
    model_path = os.getenv("WHISPER_MODEL", "./dir")
    
    print("⚙️ 强制使用 CPU 模式（int8量化）")
    print("   - 设备: CPU")
    print("   - 计算类型: int8 (量化)")
    print(f"   - CPU核心数: {os.cpu_count()}")
    
    return {
        "model_path": model_path,
        "device": "cpu",
        "compute_type": "int8"  # CPU使用int8以获得最佳性能
    }
```

### 性能建议

- **多核 CPU**：使用多核 CPU 可显著提升处理速度
- **模型选择**：CPU 模式推荐使用 `faster-whisper-small` 模型，速度更快
- **内存要求**：建议至少 8GB 系统内存

## GPU 加速注意事项

### 硬件兼容性

- **NVIDIA Maxwell 架构 (GTX 9xx 系列及更早)**：不支持 float16 计算类型，需要设置 `compute_type="int8"` 或使用 CPU 模式 
- **Pascal 架构 (GTX 10xx 系列) 及更新**：完全支持 float16 加速

### 计算类型选择

在 `main.py` 中，`get_model_config()` 函数会自动检测 GPU 并选择最优配置。如需手动指定，可以设置环境变量：

```bash
# 强制使用 CPU
export WHISPER_DEVICE=cpu

# 强制使用 GPU（默认）
export WHISPER_DEVICE=cuda
```

## 常见问题

### Q: 模型下载失败怎么办？
A: 可以使用 ModelScope 的 SDK 手动下载 ：

```python
from modelscope.hub.snapshot_download import snapshot_download
model_dir = snapshot_download('pengzhendong/faster-whisper-large-v3-turbo', cache_dir='./dir')
```

### Q: torch.cuda.is_available() 返回 False
A: 检查 ：
1. 确认安装了 GPU 版 PyTorch（`pip list | findstr torch` 查看版本号是否包含 `+cu`）
2. 确认驱动版本满足要求（`nvidia-smi`）
3. 尝试重装匹配 CUDA 版本的 PyTorch

### Q: 出现 "no kernel image is available" 错误
A: 通常是 PyTorch 构建未覆盖你的 GPU 计算能力 。尝试：
- 升级到更新的 PyTorch 版本
- 使用 conda 安装（包含更多 CUDA 架构支持）
- 降级到与你 GPU 匹配的旧版 PyTorch

## 项目配置

主要配置文件在 `main.py` 中，关键参数：

- `MAX_FILE_SIZE`: 最大上传文件大小（默认 500MB）
- `ALLOWED_EXTENSIONS`: 支持的音频/视频格式
- 模型路径: `F:\project\py\asr\dir`（可通过环境变量 `WHISPER_MODEL` 修改）

## 许可证

MIT
```

### 主要补充内容说明

1. **ModelScope 模型下载**：添加了详细的 modelscope 命令，说明如何下载 faster-whisper-large-v3-turbo 模型到指定目录 

2. **PyTorch 版本选择指南**：
   - 如何检查 GPU 驱动支持的 CUDA 版本 
   - PyTorch CUDA 版本选择原则 
   - 各种 CUDA 版本的安装命令示例 
   - conda 安装方式（推荐新手）

3. **验证方法**：添加了 PyTorch 安装验证代码 

4. **常见问题**：包含 torch.cuda.is_available() 为 False 的排查步骤 

5. **硬件兼容性提醒**：特别说明 Maxwell 架构显卡的限制 

这样补充后，用户可以清晰地了解如何从 ModelScope 下载模型，以及如何根据自己的 GPU 和 CUDA 驱动版本正确选择 PyTorch 安装方式。