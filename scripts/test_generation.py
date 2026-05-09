"""
Single Image Generation Test Script
单张图像生成测试脚本

用于快速测试整个流水线
Usage:
    python scripts/test_generation.py
"""

import sys
import os
from pathlib import Path

# 添加项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
import yaml

from src.prompt_engineering import RescuePromptGenerator
from src.image_generation import LowAltitudeSynthesizer
from src.post_processing import DroneCameraSimulator


def test_pipeline():
    """测试完整流水线"""
    print("=" * 60)
    print("Pipeline Test - 单张图像生成测试")
    print("=" * 60)

    # 1. 测试 Prompt 生成
    print("\n[Step 1] Prompt 生成测试...")
    try:
        generator = RescuePromptGenerator()
        prompt_data = generator.generate_from_template()
        print(f"  ✓ Prompt 生成成功")
        print(f"  Prompt: {prompt_data['positive_prompt'][:80]}...")
    except Exception as e:
        print(f"  ✗ Prompt 生成失败: {e}")
        prompt_data = {
            "positive_prompt": "maritime rescue, drone aerial view, person in water",
            "negative_prompt": "worst quality, low quality",
            "metadata": {"weather": "clear"},
        }

    # 2. 测试图像合成器（可选，需要模型）
    print("\n[Step 2] 图像合成器测试...")
    use_real_synthesis = input("是否加载真实模型进行图像生成? (y/N): ").lower() == 'y'

    if use_real_synthesis:
        try:
            print("  正在加载模型（可能需要几分钟）...")
            synthesizer = LowAltitudeSynthesizer(
                base_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                controlnet_model_id="diffusers/controlnet-canny-sdxl-1.0",
            )

            # 创建测试 ControlNet 图像
            control_img = Image.new("RGB", (1024, 768), color=(100, 100, 100))

            print("  正在生成图像（GPU 推理中）...")
            generated = synthesizer.generate_image(
                prompt=prompt_data["positive_prompt"],
                control_image=control_img,
                negative_prompt=prompt_data["negative_prompt"],
                num_inference_steps=20,  # 减少步数加速测试
            )
            print("  ✓ 图像生成成功")

        except Exception as e:
            print(f"  ✗ 图像生成失败: {e}")
            print("  使用模拟图像继续测试...")
            generated = Image.new("RGB", (1024, 768), color=(70, 130, 180))
    else:
        # 使用模拟图像
        print("  使用模拟图像继续...")
        generated = Image.new("RGB", (1024, 768), color=(70, 130, 180))

    # 3. 测试后处理
    print("\n[Step 3] 后处理测试...")
    try:
        simulator = DroneCameraSimulator(seed=42)

        # 低强度
        low_enhanced = simulator.enhance(generated.copy(), intensity=0.3)
        print("  ✓ 低强度后处理完成")

        # 高强度
        high_enhanced = simulator.enhance(generated.copy(), intensity=0.7)
        print("  ✓ 高强度后处理完成")

    except Exception as e:
        print(f"  ✗ 后处理失败: {e}")
        low_enhanced = generated
        high_enhanced = generated

    # 4. 保存测试结果
    print("\n[Step 4] 保存测试结果...")
    output_dir = Path("output/test")
    output_dir.mkdir(parents=True, exist_ok=True)

    generated.save(output_dir / "01_generated.png")
    low_enhanced.save(output_dir / "02_enhanced_low.png")
    high_enhanced.save(output_dir / "03_enhanced_high.png")
    print(f"  ✓ 图像已保存到 {output_dir}/")

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    test_pipeline()
