"""
Prompt Engineering Module
提示词工程模块 - 海域搜救场景图像生成
"""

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

from .prompt_generator import RescuePromptGenerator

__all__ = [
    "RescuePromptGenerator",
    "WEATHER_OPTIONS",
    "TIME_OPTIONS",
    "SUBJECT_OPTIONS",
    "CAMERA_ANGLE_OPTIONS",
    "WATER_CONDITIONS",
    "SCENE_ELEMENTS",
    "BASE_POSITIVE",
    "BASE_NEGATIVE",
    "SCENE_TEMPLATES",
    "METADATA_KEYS",
]
