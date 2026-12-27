# video-tools

极简视频字幕擦除工具：基于 STTN-AUTO 的视频硬字幕去除命令行脚本。

## 功能

- 固定字幕区域（`ymin=370, ymax=700, xmin=534, xmax=1388`），无需字幕检测
- 仅使用 STTN-AUTO 模型对固定区域进行修复
- 按 50 帧分块处理，自动选择加速设备（DirectML / CUDA / MPS / CPU）
- 输出视频保留原音频（需要系统安装 `ffmpeg`）

## 环境要求

- Python 3.12
- `ffmpeg`（推荐；未安装时回退为 OpenCV 编码，输出无音频）
- 模型文件 `infer_model.pth` 放在 `erase.py` 同目录（随仓库提供）

## 安装

使用 [uv](https://docs.astral.sh/uv/)（推荐）：

```bash
uv sync
```

或在已有 Python 3.12 环境中手动安装依赖：

```bash
pip install numpy==2.2.5 opencv-python==4.11.0.86 torch==2.4.1 torchvision==0.19.1
# Windows 非 NVIDIA 显卡（DirectML 加速）额外安装：
pip install torch-directml==0.2.5.dev240914
```

## 使用

```bash
uv run python erase.py <输入视频路径>
```

例如：

```bash
uv run python erase.py test.mp4
# 输出: test_no_sub.mp4（与输入视频同目录）
```

处理过程中会打印输出路径、固定字幕区域、设备信息与帧进度。

## 设备选择顺序

`erase.py` 启动时按以下顺序自动选择推理设备：

1. DirectML（`torch_directml`，Windows / WSL）
2. CUDA（NVIDIA GPU）
3. MPS（Apple Silicon）
4. CPU

## 常量参数

均定义在 `erase.py` 顶部，可按需修改：

| 常量 | 默认值 | 说明 |
| --- | --- | --- |
| `SUBTITLE_AREA` | `(370, 700, 534, 1388)` | 固定字幕区域 `(ymin, ymax, xmin, xmax)` |
| `MASK_PADDING` | `10` | 字幕区域向外扩展的像素 |
| `MODEL_INPUT_WIDTH` / `MODEL_INPUT_HEIGHT` | `640` / `120` | 模型输入尺寸 |
| `NEIGHBOR_STRIDE` / `REFERENCE_LENGTH` | `5` / `10` | STTN 邻域步长 / 参考帧步长 |
| `CHUNK_SIZE` | `50` | 每次处理的帧数 |

## 目录结构

```
.
├── erase.py          # 字幕擦除 CLI
├── infer_model.pth   # STTN-AUTO 模型权重
├── pyproject.toml    # 项目依赖
├── uv.lock           # 锁定依赖版本
└── README.md
```

## 注意事项

- 固定字幕区域需落在视频画面内，否则会报错退出。
- 模型权重与视频编解码依赖硬件环境，跨平台时请重新安装对应平台的 `torch`。
