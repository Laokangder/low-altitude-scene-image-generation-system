# Low Altitude Maritime Rescue Image Synthesis System

面向低空领域的图像数据合成系统 - 利用生成式 AI 自动化生成海域搜救训练数据

## 项目概述

本项目旨在解决低空经济（如无人机海域搜救）场景下真实图像数据稀缺的问题。通过整合大语言模型（Prompt Engineering）、Stable Diffusion、ControlNet 和 LoRA 技术，自动化生成高质量、具备低空专属视角的"海域搜救"场景图像，用于无人机 CV 模型训练。

### 核心特性

- **Prompt Engineering**: 基于模板 + LLM API 自动化生成多样化场景描述
- **可控生成**: Stable Diffusion + ControlNet 实现精准视角/构图控制
- **风格调优**: LoRA 支持自定义低空视角风格
- **真实感模拟**: 后处理模块模拟真实无人机摄像头的物理缺陷和环境质感
- **规模化生产**: 支持批量生成 1000+ 张高质量训练数据

## 项目结构

```
low-altitude-image-synthesis/
├── configs/                    # 配置文件
│   └── settings.yaml          # 全局参数配置
├── assets/
│   ├── controlnet_ref/        # ControlNet 参考图
│   └── lora_weights/          # LoRA 权重文件
├── src/
│   ├── prompt_engineering/    # 提示词工程
│   ├── image_generation/      # 图像合成
│   ├── post_processing/      # 后处理
│   ├── dataset/              # 数据集管理
│   └── utils/                # 工具模块
├── scripts/
│   ├── generate_dataset.py    # 主入口脚本
│   └── test_generation.py    # 测试脚本
├── output/                   # 生成结果
├── .env.example              # 环境变量模板
└── .gitignore               # Git 忽略配置
```

## 快速开始

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd low-altitude-image-synthesis
```

### 2. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填写你的 API Key
nano .env
```

`.env.example` 文件包含以下配置项：

| 变量名 | 说明 | 示例值 |
|--------|------|--------|
| `LLM_API_KEY` | LLM API 密钥 | `sk-xxx` |
| `LLM_BASE_URL` | API 基础地址（可选） | `https://api.deepseek.com` |
| `LLM_MODEL_NAME` | 模型名称 | `gpt-4o` |
| `SD_MODEL_PATH` | SD 基础模型 | `stabilityai/stable-diffusion-xl-base-1.0` |
| `CONTROLNET_ID` | ControlNet 模型 | `diffusers/controlnet-canny-sdxl-1.0` |
| `LORA_PATH` | LoRA 权重路径（可选） | `assets/lora_weights/drone.safetensors` |

### 3. 安装依赖

```bash
# 推荐：创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 4. 准备资源（可选）

```bash
# 放置 ControlNet 参考图
cp your_control_image.png assets/controlnet_ref/control_canny.png

# 放置 LoRA 权重（如果有）
cp your_lora.safetensors assets/lora_weights/
```

### 5. 运行测试

```bash
# 测试单张生成
python scripts/test_generation.py
```

### 6. 批量生成数据集

```bash
# 生成 1000 张图像（默认）
python scripts/generate_dataset.py

# 生成指定数量
python scripts/generate_dataset.py --num 100

# 断点续传（中断后继续）
python scripts/generate_dataset.py --resume

# 不使用 LLM API（纯模板，速度快）
python scripts/generate_dataset.py --no-llm

# 调整后处理强度
python scripts/generate_dataset.py --intensity 0.3
```

## 配置说明

编辑 `configs/settings.yaml` 可调整以下参数：

```yaml
# 生成参数
generation:
  target_count: 1000      # 目标生成数量
  width: 1024             # 图像宽度
  height: 768             # 图像高度
  batch_size: 4           # 批处理大小
  num_inference_steps: 30 # 采样步数
  guidance_scale: 7.5     # 引导系数

# 输出配置
output:
  images_dir: "output/images"
  metadata_dir: "output/metadata"
```

## 模块说明

| 模块 | 文件 | 功能 |
|------|------|------|
| Prompt Engineering | `prompt_generator.py` | 场景提示词生成 |
| Image Synthesis | `image_synthesizer.py` | SD + ControlNet + LoRA 图像生成 |
| Post-Processing | `image_enhancer.py` | 无人机摄像头效果模拟 |
| Dataset | `metadata_manager.py` | 元数据管理与保存 |

## 技术栈

- **深度学习**: PyTorch, Diffusers, Transformers, PEFT
- **图像处理**: OpenCV, Pillow, NumPy
- **API 调用**: OpenAI SDK, Anthropic SDK
- **配置管理**: PyYAML, python-dotenv

## 硬件要求

- **最低配置**: 8GB 显存（RTX 3060 及以上）
- **推荐配置**: 12GB+ 显存（RTX 3080/4090）
- **存储**: 至少 50GB 可用空间（模型 + 生成数据）

## 注意事项

1. **API 密钥**: 请勿将 `.env` 文件提交到 Git
2. **模型下载**: 首次运行会自动下载模型（约 10-20GB）
3. **显存优化**: 代码已内置多种优化策略，如遇 OOM 可减小 `batch_size`

## License

MIT License
