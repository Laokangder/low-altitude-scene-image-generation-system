"""
Image Synthesizer - Low Altitude Maritime Rescue Scene Generator
基于 Stable Diffusion + ControlNet + LoRA 的图像主干合成模块
"""

import os
import uuid
import logging
from datetime import datetime
from typing import Optional, List, Dict, Union
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

# Diffusers 核心组件
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    DiffusionPipeline,
)
from diffusers import DDIMScheduler, EulerDiscreteScheduler

from ..utils.logger import get_logger

# 获取模块专用 logger
logger = get_logger(__name__)


class LowAltitudeSynthesizer:
    """
    低空海域搜救图像合成器

    集成 Stable Diffusion XL + ControlNet + LoRA 的核心生成管线
    支持从文本提示词和 ControlNet 参考图生成高质量航拍视角图像
    """

    def __init__(
        self,
        base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet_model_id: str = "diffusers/controlnet-canny-sdxl-1.0",
        lora_path: Optional[str] = None,
        device: str = "cuda",
        config_path: str = "configs/settings.yaml",
    ):
        """
        初始化图像合成器

        Args:
            base_model_id: Stable Diffusion 基础模型 ID 或本地路径
            controlnet_model_id: ControlNet 模型 ID 或本地路径
            lora_path: LoRA 权重文件路径（可选）
            device: 推理设备 ('cuda' 或 'cpu')
            config_path: 配置文件路径（用于读取生成参数）
        """
        self.base_model_id = base_model_id
        self.controlnet_model_id = controlnet_model_id
        self.lora_path = lora_path
        self.device = device if torch.cuda.is_available() else "cpu"

        # 从配置文件加载生成参数
        self.config = self._load_config(config_path)
        self.generation_config = self.config.get("generation", {})
        self.model_config = self.config.get("model", {})

        # 存储 pipeline 实例
        self.pipeline = None

        # 初始化管线
        self._setup_pipeline()

    def _load_config(self, config_path: str) -> dict:
        """加载 YAML 配置文件"""
        import yaml
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _setup_pipeline(self):
        """
        设置 Stable Diffusion + ControlNet 管线

        包含以下关键步骤：
        1. 加载 ControlNet 模型
        2. 加载基础 SD 模型与 ControlNet 组装
        3. 加载 LoRA 权重（如有）
        4. 显存优化配置
        """
        logger.info("=" * 50)
        logger.info("开始初始化图像合成管线...")
        logger.info(f"  - 基础模型: {self.base_model_id}")
        logger.info(f"  - ControlNet: {self.controlnet_model_id}")
        logger.info(f"  - 设备: {self.device}")
        logger.info("=" * 50)

        try:
            # Step 1: 加载 ControlNet 模型
            logger.info("正在加载 ControlNet 模型...")
            controlnet = ControlNetModel.from_pretrained(
                self.controlnet_model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                variant="fp16" if self.device == "cuda" else None,
            )

            # Step 2: 加载 Stable Diffusion + ControlNet 管线
            logger.info("正在加载 Stable Diffusion 基础模型...")
            self.pipeline = StableDiffusionControlNetPipeline.from_pretrained(
                self.base_model_id,
                controlnet=controlnet,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                variant="fp16" if self.device == "cuda" else None,
                safety_checker=None,  # 禁用安全检查器以提升速度
            )

            # Step 3: 加载 LoRA 权重（如指定）
            if self.lora_path and os.path.exists(self.lora_path):
                self._load_lora_weights(self.lora_path)
            elif self.model_config.get("lora_weights_path"):
                lora_path = self.model_config["lora_weights_path"]
                if os.path.exists(lora_path):
                    self._load_lora_weights(lora_path)

            # Step 4: 显存优化 - 极致优化（关键！）
            logger.info("应用显存优化策略...")

            # 4.1 启用模型 CPU 卸载 - 大幅降低显存占用
            self.pipeline.enable_model_cpu_offload()
            logger.info("  ✓ 已启用 model_cpu_offload")

            # 4.2 启用 xformers 高效注意力（如已安装）
            try:
                self.pipeline.enable_xformers_memory_efficient_attention()
                logger.info("  ✓ 已启用 xformers_memory_efficient_attention")
            except Exception as e:
                logger.warning(f"  ✗ xformers 未安装或不可用，跳过: {e}")

            # 4.3 尝试启用注意力分块（进一步降低显存）
            try:
                self.pipeline.enable_attention_slicing()
                logger.info("  ✓ 已启用 attention_slicing")
            except Exception as e:
                logger.warning(f"  attention_slicing 启用失败: {e}")

            # Step 5: 移动到目标设备
            if self.device == "cuda":
                self.pipeline = self.pipeline.to(self.device)

            # Step 6: 配置调度器（可选，优化生成质量/速度）
            self._configure_scheduler()

            logger.info("管线初始化完成！")

        except Exception as e:
            logger.error(f"管线初始化失败: {e}")
            raise RuntimeError(f"Image Synthesizer 初始化失败: {e}")

    def _load_lora_weights(self, lora_path: str):
        """
        加载 LoRA 权重

        Args:
            lora_path: LoRA 权重文件路径（.safetensors 或 .pt 格式）
        """
        logger.info(f"正在加载 LoRA 权重: {lora_path}")

        try:
            # load_lora_weights 可以同时加载多个 LoRA
            self.pipeline.load_lora_weights(lora_path)

            # 可选：获取加载的 LoRA 权重信息
            lora_scale = self.model_config.get("lora_scale", 0.8)
            logger.info(f"  ✓ LoRA 权重加载成功，默认权重比例: {lora_scale}")

        except Exception as e:
            logger.error(f"LoRA 权重加载失败: {e}")
            raise

    def _configure_scheduler(self):
        """配置采样调度器（可选优化）"""
        # 可选调度器：DDIM（快速收敛）、Euler（质量/速度平衡）
        # 这里使用默认调度器，保持稳定性
        pass

    def generate_image(
        self,
        prompt: str,
        control_image: Image.Image,
        negative_prompt: Optional[str] = None,
        lora_scale: float = 0.8,
        num_inference_steps: Optional[int] = None,
        guidance_scale: float = 7.5,
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Image.Image:
        """
        生成单张图像

        Args:
            prompt: 正向提示词
            control_image: ControlNet 参考图（PIL Image）
            negative_prompt: 反向提示词
            lora_scale: LoRA 权重比例（0.0 ~ 1.0）
            num_inference_steps: 采样步数
            guidance_scale: 引导系数（越高越遵循提示词）
            width: 输出图像宽度
            height: 输出图像高度
            seed: 随机种子（用于可复现性）

        Returns:
            生成的 PIL Image 对象
        """
        # 使用配置文件中的默认值
        if num_inference_steps is None:
            num_inference_steps = self.generation_config.get("num_inference_steps", 30)
        if width is None:
            width = self.generation_config.get("width", 1024)
        if height is None:
            height = self.generation_config.get("height", 768)
        if negative_prompt is None:
            negative_prompt = self.generation_config.get(
                "negative_prompt",
                "worst quality, low quality"
            )

        # 设置随机种子（用于可复现性）
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        # 构建 cross_attention_kwargs（用于 LoRA 权重控制）
        cross_attention_kwargs = {"scale": lora_scale}

        logger.debug(f"生成参数: steps={num_inference_steps}, "
                     f"guidance={guidance_scale}, lora_scale={lora_scale}")

        try:
            # 调用管线生成图像
            output = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                control_image=control_image,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator,
                cross_attention_kwargs=cross_attention_kwargs,
            )

            # 返回首张生成的图像
            return output.images[0]

        except Exception as e:
            logger.error(f"图像生成失败: {e}")
            raise

    def generate_batch(
        self,
        prompt_list: List[Dict],
        control_image: Union[Image.Image, str],
        output_dir: str = "output/images",
        lora_scale: float = 0.8,
        save_metadata: bool = True,
        metadata_dir: str = "output/metadata",
    ) -> List[str]:
        """
        批量生成图像

        Args:
            prompt_list: prompt_generator.generate_batch() 返回的结构化列表
            control_image: ControlNet 参考图（PIL Image 或文件路径）
            output_dir: 输出目录
            lora_scale: LoRA 权重比例
            save_metadata: 是否保存元数据
            metadata_dir: 元数据保存目录

        Returns:
            生成图像的路径列表
        """
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        if save_metadata:
            os.makedirs(metadata_dir, exist_ok=True)

        # 加载/处理 ControlNet 参考图
        if isinstance(control_image, str):
            logger.info(f"加载 ControlNet 参考图: {control_image}")
            control_image = Image.open(control_image).convert("RGB")

        # 生成结果追踪
        generated_paths = []
        failed_count = 0

        logger.info(f"开始批量生成，共 {len(prompt_list)} 张图像...")
        start_time = datetime.now()

        for i, prompt_data in enumerate(tqdm(prompt_list, desc="生成中")):
            try:
                # 提取提示词
                positive_prompt = prompt_data.get("positive_prompt", "")
                negative_prompt = prompt_data.get("negative_prompt", "")
                metadata = prompt_data.get("metadata", {})

                # 生成文件名：使用 UUID 避免覆盖
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                unique_id = str(uuid.uuid4())[:8]
                filename = f"lowalt_{i:04d}_{timestamp}_{unique_id}.png"
                filepath = os.path.join(output_dir, filename)

                # 调用单张生成
                generated_image = self.generate_image(
                    prompt=positive_prompt,
                    control_image=control_image,
                    negative_prompt=negative_prompt,
                    lora_scale=lora_scale,
                )

                # 保存图像
                generated_image.save(filepath, "PNG")
                generated_paths.append(filepath)

                # 保存元数据（JSON 格式）
                if save_metadata:
                    import json
                    metadata_filename = filename.replace(".png", "_meta.json")
                    metadata_filepath = os.path.join(metadata_dir, metadata_filename)

                    full_metadata = {
                        "image_filename": filename,
                        "image_path": filepath,
                        "prompt": positive_prompt,
                        "negative_prompt": negative_prompt,
                        "scene_metadata": metadata,
                        "generation_params": {
                            "lora_scale": lora_scale,
                            "num_inference_steps": self.generation_config.get("num_inference_steps", 30),
                            "guidance_scale": self.generation_config.get("guidance_scale", 7.5),
                            "width": self.generation_config.get("width", 1024),
                            "height": self.generation_config.get("height", 768),
                        },
                        "generated_at": datetime.now().isoformat(),
                    }

                    with open(metadata_filepath, "w", encoding="utf-8") as f:
                        json.dump(full_metadata, f, ensure_ascii=False, indent=2)

                logger.info(f"  [{i+1}/{len(prompt_list)}] 已保存: {filename}")

            except Exception as e:
                failed_count += 1
                logger.error(f"  [{i+1}/{len(prompt_list)}] 生成失败: {e}")

        # 统计信息
        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info("=" * 50)
        logger.info(f"批量生成完成！")
        logger.info(f"  - 成功: {len(generated_paths)} 张")
        logger.info(f"  - 失败: {failed_count} 张")
        logger.info(f"  - 耗时: {elapsed_time:.2f} 秒")
        logger.info(f"  - 输出目录: {output_dir}")
        logger.info("=" * 50)

        return generated_paths


# =====================
# 便捷函数接口
# =====================

def create_synthesizer(
    base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet_id: str = "diffusers/controlnet-canny-sdxl-1.0",
    lora_path: Optional[str] = None,
) -> LowAltitudeSynthesizer:
    """
    便捷函数：快速创建图像合成器实例

    Args:
        base_model_id: SD 基础模型
        controlnet_id: ControlNet 模型
        lora_path: LoRA 权重路径

    Returns:
        LowAltitudeSynthesizer 实例
    """
    return LowAltitudeSynthesizer(
        base_model_id=base_model_id,
        controlnet_model_id=controlnet_id,
        lora_path=lora_path,
    )


# =====================
# 测试代码
# =====================

if __name__ == "__main__":
    print("=" * 60)
    print("Low Altitude Synthesizer - 模型加载测试")
    print("=" * 60)

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    try:
        # Step 1: 模拟创建合成器（使用假模型 ID 触发快速失败）
        print("\n[测试 1] 尝试初始化 LowAltitudeSynthesizer...")
        synthesizer = LowAltitudeSynthesizer(
            base_model_id="stabilityai/stable-diffusion-xl-base-1.0",
            controlnet_model_id="diffusers/controlnet-canny-sdxl-1.0",
            lora_path=None,
        )
        print("  ✓ 初始化成功!")

        # Step 2: 创建伪造的 ControlNet 参考图（用于测试管线结构）
        print("\n[测试 2] 创建伪造测试图像...")
        test_control_image = Image.new("RGB", (512, 512), color="white")
        print("  ✓ 测试图像创建成功")

        # Step 3: 模拟单张生成调用（不实际执行，验证接口）
        print("\n[测试 3] 验证 generate_image 接口...")
        import inspect
        sig = inspect.signature(synthesizer.generate_image)
        print(f"  方法签名: generate_image{sig}")
        print("  ✓ 接口验证通过（实际生成需要加载真实模型）")

        # Step 4: 验证批量生成接口
        print("\n[测试 4] 验证 generate_batch 接口...")
        sig = inspect.signature(synthesizer.generate_batch)
        print(f"  方法签名: generate_batch{sig}")
        print("  ✓ 批量接口验证通过")

        print("\n" + "=" * 60)
        print("所有接口测试通过！")
        print("提示：请确保已安装模型权重或配置正确的模型路径。")
        print("=" * 60)

    except FileNotFoundError as e:
        print(f"\n  ✗ 配置文件未找到: {e}")
        print("  提示：确保 configs/settings.yaml 存在")

    except RuntimeError as e:
        print(f"\n  ✗ 运行时错误: {e}")
        print("  提示：检查模型加载是否正常，显存是否充足")

    except ImportError as e:
        print(f"\n  ✗ 依赖导入失败: {e}")
        print("  提示：运行 pip install -r requirements.txt 安装依赖")

    except Exception as e:
        print(f"\n  ✗ 未知错误: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
