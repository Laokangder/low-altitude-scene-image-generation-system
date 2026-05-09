"""
Data Augmentation Module
数据增强模块 - 用于扩充训练数据集
"""

import random
import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
from typing import List, Tuple, Optional


class DatasetAugmenter:
    """
    数据增强器

    提供多种几何变换和颜色变换，用于扩充训练数据集
    """

    def __init__(self, seed: Optional[int] = None):
        """
        初始化增强器

        Args:
            seed: 随机种子
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.seed = seed

    def random_flip(self, image: Image.Image, horizontal: bool = True, vertical: bool = False) -> Image.Image:
        """
        随机翻转

        Args:
            image: 输入图像
            horizontal: 水平翻转
            vertical: 垂直翻转

        Returns:
            翻转后的图像
        """
        if horizontal and random.random() > 0.5:
            image = ImageOps.mirror(image)
        if vertical and random.random() > 0.5:
            image = ImageOps.flip(image)
        return image

    def random_rotation(self, image: Image.Image, max_angle: int = 15) -> Image.Image:
        """
        随机旋转

        Args:
            image: 输入图像
            max_angle: 最大旋转角度

        Returns:
            旋转后的图像
        """
        angle = random.uniform(-max_angle, max_angle)
        return image.rotate(angle, resample=Image.BICUBIC, expand=False)

    def random_crop(self, image: Image.Image, scale_range: Tuple[float, float] = (0.8, 1.0)) -> Image.Image:
        """
        随机裁剪

        Args:
            image: 输入图像
            scale_range: 裁剪比例范围

        Returns:
            裁剪后的图像（调整回原尺寸）
        """
        scale = random.uniform(*scale_range)
        w, h = image.size
        new_w, new_h = int(w * scale), int(h * scale)

        # 随机位置裁剪
        left = random.randint(0, w - new_w)
        top = random.randint(0, h - new_h)
        right = left + new_w
        bottom = top + new_h

        cropped = image.crop((left, top, right, bottom))
        return cropped.resize((w, h), Image.BICUBIC)

    def random_brightness(self, image: Image.Image, factor_range: Tuple[float, float] = (0.7, 1.3)) -> Image.Image:
        """
        随机亮度调整

        Args:
            image: 输入图像
            factor_range: 亮度因子范围

        Returns:
            调整后的图像
        """
        factor = random.uniform(*factor_range)
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)

    def random_contrast(self, image: Image.Image, factor_range: Tuple[float, float] = (0.7, 1.3)) -> Image.Image:
        """
        随机对比度调整

        Args:
            image: 输入图像
            factor_range: 对比度因子范围

        Returns:
            调整后的图像
        """
        factor = random.uniform(*factor_range)
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(factor)

    def random_saturation(self, image: Image.Image, factor_range: Tuple[float, float] = (0.6, 1.4)) -> Image.Image:
        """
        随机饱和度调整

        Args:
            image: 输入图像
            factor_range: 饱和度因子范围

        Returns:
            调整后的图像
        """
        factor = random.uniform(*factor_range)
        enhancer = ImageEnhance.Color(image)
        return enhancer.enhance(factor)

    def random_blur(self, image: Image.Image, probability: float = 0.3) -> Image.Image:
        """
        随机模糊

        Args:
            image: 输入图像
            probability: 应用模糊的概率

        Returns:
            模糊后的图像
        """
        if random.random() < probability:
            radius = random.uniform(0.5, 2.0)
            return image.filter(ImageFilter.GaussianBlur(radius=radius))
        return image

    def augment(
        self,
        image: Image.Image,
        enable_geometric: bool = True,
        enable_color: bool = True,
    ) -> Image.Image:
        """
        应用数据增强

        Args:
            image: 输入图像
            enable_geometric: 启用几何变换
            enable_color: 启用颜色变换

        Returns:
            增强后的图像
        """
        result = image.copy()

        if enable_geometric:
            result = self.random_flip(result)
            result = self.random_rotation(result, max_angle=10)
            result = self.random_crop(result)

        if enable_color:
            result = self.random_brightness(result)
            result = self.random_contrast(result)
            result = self.random_saturation(result)

        return result

    def augment_batch(
        self,
        images: List[Image.Image],
        num_variants: int = 2,
    ) -> List[Image.Image]:
        """
        批量增强

        Args:
            images: 图像列表
            num_variants: 每个图像生成多少变体

        Returns:
            增强后的图像列表
        """
        results = []
        for img in images:
            results.append(img)  # 保留原图
            for _ in range(num_variants):
                results.append(self.augment(img.copy()))
        return results


def augment_drone_image(image: Image.Image, intensity: str = "medium") -> Image.Image:
    """
    便捷函数：应用标准增强

    Args:
        image: 输入图像
        intensity: 增强强度 ('light', 'medium', 'heavy')

    Returns:
        增强后的图像
    """
    configs = {
        "light": {
            "geometric": True,
            "color": True,
        },
        "medium": {
            "geometric": True,
            "color": True,
        },
        "heavy": {
            "geometric": True,
            "color": True,
        },
    }

    augmenter = DatasetAugmenter()
    return augmenter.augment(image, **configs.get(intensity, configs["medium"]))
