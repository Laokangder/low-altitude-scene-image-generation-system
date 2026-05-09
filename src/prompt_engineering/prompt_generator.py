"""
Rescue Scene Prompt Generator
基于模板和 LLM API 的海域搜救场景提示词生成器
"""

import os
import random
import yaml
from datetime import datetime
from typing import List, Dict, Optional
from dotenv import load_dotenv

# 尝试导入 API 客户端（可选依赖）
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

from .prompt_templates import (
    WEATHER_OPTIONS,
    TIME_OPTIONS,
    SUBJECT_OPTIONS,
    CAMERA_ANGLE_OPTIONS,
    WATER_CONDITIONS,
    SCENE_ELEMENTS,
    BASE_POSITIVE,
    BASE_NEGATIVE,
    SCENE_TEMPLATES,
    METADATA_KEYS,
)


class RescuePromptGenerator:
    """海域搜救场景提示词生成器"""

    def __init__(self, config_path: str = "configs/settings.yaml"):
        """
        初始化生成器

        Args:
            config_path: 配置文件路径
        """
        load_dotenv()  # 加载 .env 文件中的环境变量
        self.config = self._load_config(config_path)
        self.api_config = self.config.get("api", {})
        self.generation_config = self.config.get("generation", {})

        # 初始化 API 客户端
        self._init_api_clients()

    def _load_config(self, config_path: str) -> dict:
        """加载 YAML 配置文件"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # 处理环境变量占位符
        config = self._resolve_env_vars(config)
        return config

    def _resolve_env_vars(self, obj):
        """递归解析配置中的环境变量占位符 ${VAR_NAME}"""
        if isinstance(obj, dict):
            return {k: self._resolve_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._resolve_env_vars(item) for item in obj]
        elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
            env_var = obj[2:-1]
            return os.getenv(env_var, "")
        return obj

    def _init_api_clients(self):
        """初始化 API 客户端"""
        self.openai_client = None
        self.anthropic_client = None

        provider = self.api_config.get("provider", "openai")

        if provider == "openai" and OPENAI_AVAILABLE:
            api_key = self.api_config.get("api_key", "")
            if api_key:
                self.openai_client = OpenAI(api_key=api_key)

        elif provider == "anthropic" and ANTHROPIC_AVAILABLE:
            api_key = self.api_config.get("api_key", "")
            if api_key:
                self.anthropic_client = anthropic.Anthropic(api_key=api_key)

    def _random_sample(self, options: list, count: int = 1) -> List[str]:
        """随机采样"""
        if count == 1:
            return random.choice(options)
        return random.sample(options, min(count, len(options)))

    def _generate_base_negative(self) -> str:
        """生成反向提示词"""
        base_negative = self.generation_config.get(
            "negative_prompt", ", ".join(BASE_NEGATIVE[:10])
        )
        return base_negative

    def generate_from_template(self) -> Dict:
        """
        基于模板随机组合生成提示词

        Returns:
            包含 positive_prompt, negative_prompt, metadata 的字典
        """
        # 随机采样各维度元素
        weather = self._random_sample(WEATHER_OPTIONS)
        time_of_day = self._random_sample(TIME_OPTIONS)
        subject = self._random_sample(SUBJECT_OPTIONS)
        camera_angle = self._random_sample(CAMERA_ANGLE_OPTIONS)
        water_condition = self._random_sample(WATER_CONDITIONS)
        scene_elements = self._random_sample(SCENE_ELEMENTS)

        # 随机选择部分基础正向提示词
        num_positive = random.randint(5, 8)
        base_positive_str = ", ".join(
            self._random_sample(BASE_POSITIVE, count=num_positive)
        )

        # 构建正向提示词
        positive_parts = [
            subject,
            camera_angle,
            f"{time_of_day}",
            f"{weather}",
            water_condition,
            scene_elements,
            base_positive_str,
        ]
        positive_prompt = ", ".join(positive_parts)

        # 生成元数据
        metadata = {
            "weather": weather,
            "time_of_day": time_of_day,
            "subject": subject,
            "camera_angle": camera_angle,
            "water_condition": water_condition,
            "scene_elements": scene_elements,
            "generated_at": datetime.now().isoformat(),
            "generation_method": "template_random",
        }

        return {
            "positive_prompt": positive_prompt,
            "negative_prompt": self._generate_base_negative(),
            "metadata": metadata,
        }

    def _call_openai_api(self, prompt: str) -> str:
        """调用 OpenAI API 优化提示词"""
        if not self.openai_client:
            raise RuntimeError("OpenAI 客户端未初始化")

        system_prompt = """You are a professional prompt engineer for AI image generation.
Generate a detailed, vivid English prompt for a low-altitude maritime rescue scene.
Focus on: drone/aerial perspectives, realistic ocean conditions, rescue subjects.
Keep the prompt concise but descriptive (50-100 words).
Start directly with the scene description, no preamble."""

        response = self.openai_client.chat.completions.create(
            model=self.api_config.get("model", "gpt-4o"),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=self.api_config.get("temperature", 0.8),
            max_tokens=self.api_config.get("max_tokens", 500),
        )

        return response.choices[0].message.content.strip()

    def _call_anthropic_api(self, prompt: str) -> str:
        """调用 Anthropic API 优化提示词"""
        if not self.anthropic_client:
            raise RuntimeError("Anthropic 客户端未初始化")

        system_prompt = """You are a professional prompt engineer for AI image generation.
Generate a detailed, vivid English prompt for a low-altitude maritime rescue scene.
Focus on: drone/aerial perspectives, realistic ocean conditions, rescue subjects.
Keep the prompt concise but descriptive (50-100 words).
Start directly with the scene description, no preamble."""

        response = self.anthropic_client.messages.create(
            model=self.api_config.get("model", "claude-3-5-sonnet-20241022"),
            system=system_prompt,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=self.api_config.get("temperature", 0.8),
            max_tokens=self.api_config.get("max_tokens", 500),
        )

        return response.content[0].text.strip()

    def generate_with_llm(self) -> Dict:
        """
        调用 LLM API 生成更丰富的提示词

        Returns:
            包含 positive_prompt, negative_prompt, metadata 的字典
        """
        # 先用模板生成基础结构
        template_result = self.generate_from_template()

        # 构建给 LLM 的提示词
        llm_prompt = f"""Create an enhanced version of this maritime rescue scene prompt:

Base elements:
- Subject: {template_result['metadata']['subject']}
- Weather: {template_result['metadata']['weather']}
- Time: {template_result['metadata']['time_of_day']}
- Camera: {template_result['metadata']['camera_angle']}
- Water: {template_result['metadata']['water_condition']}

Expand this into a vivid, cinematic description suitable for Stable Diffusion.
Include lighting details, atmosphere, and visual storytelling."""

        # 根据配置选择 API
        provider = self.api_config.get("provider", "openai")

        try:
            if provider == "openai" and self.openai_client:
                enhanced_prompt = self._call_openai_api(llm_prompt)
            elif provider == "anthropic" and self.anthropic_client:
                enhanced_prompt = self._call_anthropic_api(llm_prompt)
            else:
                # API 不可用，降级到模板生成
                enhanced_prompt = template_result["positive_prompt"]
        except Exception as e:
            print(f"LLM API 调用失败，降级到模板生成: {e}")
            enhanced_prompt = template_result["positive_prompt"]

        # 更新元数据
        template_result["metadata"]["generation_method"] = "llm_enhanced"
        template_result["metadata"]["llm_provider"] = provider

        return {
            "positive_prompt": enhanced_prompt,
            "negative_prompt": self._generate_base_negative(),
            "metadata": template_result["metadata"],
        }

    def generate_batch(
        self,
        num_prompts: int,
        use_llm: bool = False,
        seed: Optional[int] = None,
    ) -> List[Dict]:
        """
        批量生成提示词

        Args:
            num_prompts: 生成数量
            use_llm: 是否使用 LLM API 增强（默认 False，使用模板）
            seed: 随机种子（可选）

        Returns:
            提示词列表，每个元素包含 positive_prompt, negative_prompt, metadata
        """
        if seed is not None:
            random.seed(seed)

        results = []
        for i in range(num_prompts):
            if use_llm:
                result = self.generate_with_llm()
            else:
                result = self.generate_from_template()

            # 添加索引
            result["metadata"]["prompt_index"] = i
            results.append(result)

            # 添加批次追踪信息
            result["metadata"]["batch_size"] = num_prompts

        return results


def main():
    """测试代码"""
    print("=" * 60)
    print("Rescue Scene Prompt Generator - 测试样例")
    print("=" * 60)

    try:
        # 初始化生成器
        generator = RescuePromptGenerator()

        # 测试模板生成
        print("\n【样例 1】模板随机生成:")
        print("-" * 40)
        sample1 = generator.generate_from_template()
        print(f"Positive Prompt:\n{sample1['positive_prompt']}")
        print(f"\nNegative Prompt:\n{sample1['negative_prompt']}")
        print(f"\nMetadata:")
        for key, value in sample1["metadata"].items():
            print(f"  {key}: {value}")

        print("\n" + "=" * 60)

        # 测试批量生成（不使用 LLM，仅模板）
        print("\n【样例 2】批量生成（模板模式）:")
        print("-" * 40)
        batch = generator.generate_batch(num_prompts=2, use_llm=False, seed=42)
        for i, item in enumerate(batch):
            print(f"\n--- Prompt {i + 1} ---")
            print(f"Positive: {item['positive_prompt'][:100]}...")

        print("\n" + "=" * 60)
        print("测试完成!")

    except FileNotFoundError as e:
        print(f"配置文件未找到: {e}")
        print("将使用默认配置进行测试...")

        # 使用默认配置测试
        generator = RescuePromptGenerator.__new__(RescuePromptGenerator)
        generator.generation_config = {"negative_prompt": ", ".join(BASE_NEGATIVE[:10])}

        sample = generator.generate_from_template()
        print(f"\nPositive Prompt:\n{sample['positive_prompt']}")
        print(f"\nNegative Prompt:\n{sample['negative_prompt']}")


if __name__ == "__main__":
    main()
