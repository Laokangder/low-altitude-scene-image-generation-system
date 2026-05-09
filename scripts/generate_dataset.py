"""
Low Altitude Maritime Rescue Dataset Generator
低空海域搜救图像数据集生成器 - 主入口脚本

整合所有模块，打通完整流水线：
1. Prompt Engineering - 生成场景提示词
2. Image Synthesis - SD + ControlNet + LoRA 图像生成
3. Post-Processing - 无人机摄像头效果模拟
4. Dataset Management - 元数据管理与保存

Usage:
    python scripts/generate_dataset.py
    python scripts/generate_dataset.py --num 100 --resume
"""

import os
import sys
import argparse
import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Optional
from PIL import Image
import yaml

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tqdm import tqdm

# 导入项目模块
from src.prompt_engineering import RescuePromptGenerator
from src.image_generation import LowAltitudeSynthesizer
from src.post_processing import DroneCameraSimulator, enhance_drone_image
from src.dataset import DatasetManager, create_dataset_manager
from src.utils import setup_root_logger


class DatasetGenerator:
    """
    数据集生成器主类

    整合所有模块，实现端到端的图像数据集生成
    支持断点续传、错误恢复、进度追踪
    """

    def __init__(self, config_path: str = "configs/settings.yaml"):
        """
        初始化生成器

        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config = self._load_config(config_path)
        self._setup_logging()

        # 初始化各组件
        self._init_components()

        # 生成统计
        self.stats = {
            "total": 0,
            "success": 0,
            "failed": 0,
            "skipped": 0,
            "start_time": None,
            "end_time": None,
        }

    def _load_config(self, config_path: str) -> dict:
        """加载配置文件"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # 解析环境变量占位符
        config = self._resolve_env_vars(config)
        return config

    def _resolve_env_vars(self, obj):
        """递归解析环境变量占位符 ${VAR_NAME}"""
        if isinstance(obj, dict):
            return {k: self._resolve_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._resolve_env_vars(item) for item in obj]
        elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
            env_var = obj[2:-1]
            return os.getenv(env_var, "")
        return obj

    def _setup_logging(self):
        """配置日志"""
        log_config = self.config.get("logging", {})
        log_dir = log_config.get("log_dir", "logs")
        log_file = log_config.get("log_file", "generation.log")
        log_level = getattr(logging, log_config.get("level", "INFO"))

        self.logger = setup_root_logger(level=log_level, log_dir=log_dir)
        self.logger.info("=" * 60)
        self.logger.info("低空海域搜救图像数据集生成器启动")
        self.logger.info("=" * 60)

    def _init_components(self):
        """初始化各个组件"""
        self.logger.info("初始化组件...")

        # 1. Prompt 生成器
        self.logger.info("  [1/4] 初始化 Prompt 生成器...")
        try:
            self.prompt_generator = RescuePromptGenerator(config_path="configs/settings.yaml")
            self.logger.info("      ✓ Prompt 生成器初始化成功")
        except Exception as e:
            self.logger.warning(f"      ⚠ Prompt 生成器初始化失败: {e}")
            self.prompt_generator = None

        # 2. 图像合成器
        self.logger.info("  [2/4] 初始化图像合成器...")
        try:
            model_config = self.config.get("model", {})
            self.synthesizer = LowAltitudeSynthesizer(
                base_model_id=model_config.get("sd_model_id", "stabilityai/stable-diffusion-xl-base-1.0"),
                controlnet_model_id=model_config.get("controlnet_model_id"),
                lora_path=model_config.get("lora_weights_path"),
                config_path="configs/settings.yaml",
            )
            self.logger.info("      ✓ 图像合成器初始化成功")
        except Exception as e:
            self.logger.error(f"      ✗ 图像合成器初始化失败: {e}")
            raise RuntimeError(f"图像合成器初始化失败: {e}")

        # 3. 后处理模拟器
        self.logger.info("  [3/4] 初始化后处理模拟器...")
        self.camera_simulator = DroneCameraSimulator()
        self.logger.info("      ✓ 后处理模拟器初始化成功")

        # 4. 数据集管理器
        self.logger.info("  [4/4] 初始化数据集管理器...")
        self.dataset_manager = create_dataset_manager(self.config)
        self.logger.info("      ✓ 数据集管理器初始化成功")

        # 加载控制图像
        self.control_image = self._load_control_image()

        self.logger.info("所有组件初始化完成！\n")

    def _load_control_image(self) -> Optional[Image.Image]:
        """加载 ControlNet 参考图"""
        assets_config = self.config.get("assets", {})
        controlnet_ref_dir = assets_config.get("controlnet_ref_dir", "assets/controlnet_ref")

        # 查找可用的控制图像
        controlnet_type = self.config.get("model", {}).get("controlnet_type", "canny")

        possible_files = [
            os.path.join(controlnet_ref_dir, f"control_{controlnet_type}.png"),
            os.path.join(controlnet_ref_dir, f"{controlnet_type}.png"),
            os.path.join(controlnet_ref_dir, "default.png"),
        ]

        for path in possible_files:
            if os.path.exists(path):
                self.logger.info(f"加载 ControlNet 参考图: {path}")
                return Image.open(path).convert("RGB")

        # 如果没有找到，创建一个简单的渐变图作为占位符
        self.logger.warning("未找到 ControlNet 参考图，使用默认渐变图")
        return Image.new("RGB", (1024, 768), color=(128, 128, 128))

    def generate_single(
        self,
        index: int,
        use_llm: bool = False,
        post_process_intensity: float = 0.5,
        seed: Optional[int] = None,
    ) -> bool:
        """
        生成单张图像

        Args:
            index: 生成索引
            use_llm: 是否使用 LLM 增强提示词
            post_process_intensity: 后处理强度
            seed: 随机种子

        Returns:
            是否成功
        """
        try:
            # 步骤 1: 生成提示词
            if self.prompt_generator:
                if use_llm:
                    prompt_data = self.prompt_generator.generate_with_llm()
                else:
                    prompt_data = self.prompt_generator.generate_from_template()
                prompt_data["metadata"]["prompt_index"] = index
            else:
                # 备用：简单的硬编码提示词
                prompt_data = {
                    "positive_prompt": "maritime rescue scene, drone aerial view, person in water",
                    "negative_prompt": "worst quality, low quality",
                    "metadata": {
                        "weather": "clear",
                        "time_of_day": "noon",
                        "subject": "person in distress",
                    },
                }

            # 步骤 2: 生成原始图像
            generated_image = self.synthesizer.generate_image(
                prompt=prompt_data["positive_prompt"],
                control_image=self.control_image,
                negative_prompt=prompt_data["negative_prompt"],
                lora_scale=self.config.get("model", {}).get("lora_scale", 0.8),
                seed=seed,
            )

            # 步骤 3: 后处理
            enhanced_image = self.camera_simulator.enhance(
                generated_image,
                intensity=post_process_intensity,
                enable_compression=random.random() > 0.7,  # 30% 概率添加压缩伪影
            )

            # 记录后处理参数
            prompt_data["post_processing"] = {
                "intensity": post_process_intensity,
                "applied": True,
            }

            # 步骤 4: 保存
            result = self.dataset_manager.save_image(enhanced_image, prompt_data)

            self.logger.debug(f"  [{index}] 生成成功: {result['filename']}")
            return True

        except Exception as e:
            self.logger.error(f"  [{index}] 生成失败: {type(e).__name__}: {e}")
            return False

    def generate_batch(
        self,
        target_count: int = 1000,
        use_llm: bool = False,
        post_process_intensity: float = 0.5,
        resume: bool = True,
        batch_size: int = 10,
    ):
        """
        批量生成图像

        Args:
            target_count: 目标生成数量
            use_llm: 是否使用 LLM 增强提示词
            post_process_intensity: 后处理强度
            resume: 是否从上次中断处继续
            batch_size: 批次大小（用于日志输出）
        """
        self.stats["total"] = target_count
        self.stats["start_time"] = datetime.now()

        # 获取起始索引
        if resume:
            current_index = self.dataset_manager._current_index
            already_generated = current_index - 1
            remaining = target_count - already_generated

            if already_generated > 0:
                self.logger.info(f"检测到已有 {already_generated} 张图像，将从第 {current_index} 张继续...")
                start_index = current_index
                target_count = remaining
            else:
                start_index = 1
        else:
            start_index = 1

        self.logger.info(f"开始批量生成，目标数量: {target_count}")
        self.logger.info(f"  - 后处理强度: {post_process_intensity}")
        self.logger.info(f"  - 使用 LLM 增强: {use_llm}")
        self.logger.info("-" * 40)

        # 主循环
        failed_indices = []

        with tqdm(total=target_count, desc="生成进度", unit="张") as pbar:
            for i in range(target_count):
                index = start_index + i
                seed = index * 42  # 可复现的种子

                success = self.generate_single(
                    index=index,
                    use_llm=use_llm,
                    post_process_intensity=post_process_intensity,
                    seed=seed,
                )

                if success:
                    self.stats["success"] += 1
                else:
                    self.stats["failed"] += 1
                    failed_indices.append(index)

                # 更新进度条
                pbar.update(1)

                # 定期输出统计
                if (i + 1) % batch_size == 0:
                    pbar.set_postfix({
                        "成功": self.stats["success"],
                        "失败": self.stats["failed"],
                    })

        # 结束统计
        self.stats["end_time"] = datetime.now()
        self._print_summary(failed_indices)

    def _print_summary(self, failed_indices: list):
        """输出生成摘要"""
        elapsed = (self.stats["end_time"] - self.stats["start_time"]).total_seconds()

        self.logger.info("=" * 60)
        self.logger.info("批量生成完成！")
        self.logger.info("=" * 60)
        self.logger.info(f"  总耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
        self.logger.info(f"  成功: {self.stats['success']} 张")
        self.logger.info(f"  失败: {self.stats['failed']} 张")
        self.logger.info(f"  平均速度: {self.stats['success'] / elapsed * 60:.2f} 张/分钟")

        # 数据集统计
        stats = self.dataset_manager.get_statistics()
        self.logger.info(f"\n数据集统计:")
        self.logger.info(f"  图像目录: {stats['images_dir']}")
        self.logger.info(f"  元数据目录: {stats['metadata_dir']}")
        self.logger.info(f"  天气分布: {stats['weather_distribution']}")

        if failed_indices:
            self.logger.warning(f"\n失败索引: {failed_indices[:20]}...")
            # 保存失败索引到文件
            failure_file = "output/failed_indices.txt"
            with open(failure_file, "w") as f:
                f.write("\n".join(map(str, failed_indices)))
            self.logger.info(f"失败索引已保存到: {failure_file}")

        self.logger.info("=" * 60)


# =====================
# 命令行入口
# =====================

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="低空海域搜救图像数据集生成器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/generate_dataset.py                    # 生成 1000 张
  python scripts/generate_dataset.py --num 100         # 生成 100 张
  python scripts/generate_dataset.py --resume          # 从断点继续
  python scripts/generate_dataset.py --no-llm          # 不使用 LLM 增强
  python scripts/generate_dataset.py --intensity 0.3   # 低后处理强度
        """
    )

    parser.add_argument(
        "-n", "--num",
        type=int,
        default=None,
        help="目标生成数量（默认从配置文件读取）"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从上次中断处继续"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用 LLM API 增强提示词（使用模板生成）"
    )
    parser.add_argument(
        "--intensity",
        type=float,
        default=0.5,
        help="后处理强度 0.0~1.0（默认 0.5）"
    )
    parser.add_argument(
        "-c", "--config",
        default="configs/settings.yaml",
        help="配置文件路径"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅测试流程，不实际生成图像"
    )

    return parser.parse_args()


def main():
    """主入口函数"""
    args = parse_args()

    # 加载配置
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 确定目标数量
    target_count = args.num or config.get("generation", {}).get("target_count", 1000)

    if args.dry_run:
        print("=" * 60)
        print("Dry Run 模式 - 仅显示配置，不生成图像")
        print("=" * 60)
        print(f"配置文件: {args.config}")
        print(f"目标数量: {target_count}")
        print(f"后处理强度: {args.intensity}")
        print(f"使用 LLM: {not args.no_llm}")
        print(f"断点续传: {args.resume}")
        print("=" * 60)
        return

    try:
        # 创建生成器
        generator = DatasetGenerator(config_path=args.config)

        # 执行批量生成
        generator.generate_batch(
            target_count=target_count,
            use_llm=not args.no_llm,
            post_process_intensity=args.intensity,
            resume=args.resume,
        )

    except KeyboardInterrupt:
        print("\n\n用户中断操作")
        print("进度已保存，可使用 --resume 继续")

    except Exception as e:
        print(f"\n\n发生错误: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
