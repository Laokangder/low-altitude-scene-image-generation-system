"""
Image Post-Processing Module
图像后处理模块 - 模拟真实无人机摄像头特性

核心创新点：打破虚拟与真实的壁垒
- 模拟无人机高空/暗光环境下的传感器噪点
- 添加色彩偏差（海面冷色调 / 落日暖色调）
- 运动模糊与镜头暗角
- 使 SD 生成图像更接近真实 CV 训练数据
"""

import random
import numpy as np
from typing import Optional, Tuple, List
from PIL import Image, ImageEnhance, ImageFilter
import cv2


class DroneCameraSimulator:
    """
    无人机摄像头效果模拟器

    模拟真实无人机摄像头的物理缺陷和环境质感，包括：
    - 传感器噪点（高ISO、暗光环境）
    - 色彩偏差（色温、色调）
    - 运动模糊（飞行震动）
    - 镜头暗角（光学缺陷）
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        default_intensity: float = 0.5,
    ):
        """
        初始化模拟器

        Args:
            seed: 随机种子（用于可复现性）
            default_intensity: 默认特效强度 (0.0 ~ 1.0)
        """
        self.seed = seed
        self.default_intensity = default_intensity

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def _pil_to_cv2(self, image: Image.Image) -> np.ndarray:
        """
        将 PIL Image 转换为 OpenCV 格式 (BGR)

        Args:
            image: PIL Image 对象

        Returns:
            NumPy 数组 (HxWx3)，BGR 格式
        """
        # RGB -> BGR
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    def _cv2_to_pil(self, image: np.ndarray) -> Image.Image:
        """
        将 OpenCV 数组转换回 PIL Image (RGB)

        Args:
            image: NumPy 数组 (HxWx3)，BGR 格式

        Returns:
            PIL Image 对象
        """
        # BGR -> RGB
        if len(image.shape) == 2:
            # 灰度图
            return Image.fromarray(image)
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    # =====================
    # 特效方法
    # =====================

    def add_sensor_noise(
        self,
        image: Image.Image,
        intensity: float = 0.3,
        noise_type: str = "gaussian",
    ) -> Image.Image:
        """
        添加传感器噪点

        模拟高ISO或暗光环境下的图像噪点，增强真实感

        Args:
            image: 输入图像
            intensity: 噪点强度 (0.0 ~ 1.0)
            noise_type: 噪点类型 ('gaussian', 'poisson', 'salt_pepper')

        Returns:
            添加噪点后的图像
        """
        img_array = np.array(image).astype(np.float32)
        h, w, c = img_array.shape

        if noise_type == "gaussian":
            # 高斯噪声：模拟传感器热噪声
            # 标准差根据强度计算
            sigma = intensity * 25  # 最大标准差约25
            noise = np.random.normal(0, sigma, (h, w, c))
            noisy_img = img_array + noise

        elif noise_type == "poisson":
            # 泊松噪声：模拟光子 Shot Noise
            # 缩放因子
            scale = max(1, intensity * 100)
            # 生成泊松噪声
            stats = np.random.poisson(img_array / scale * 255) * scale
            noisy_img = stats

        elif noise_type == "salt_pepper":
            # 盐椒噪声：模拟传感器坏点
            noisy_img = img_array.copy()
            prob = intensity * 0.05  # 噪点概率

            # 随机生成噪点位置
            random_matrix = np.random.random((h, w, c))
            noisy_img[random_matrix < prob / 2] = 0  # 盐点 (白)
            noisy_img[random_matrix > 1 - prob / 2] = 255  # 椒点 (黑)

        else:
            noisy_img = img_array

        # 裁剪到有效范围并转换
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_img)

    def apply_color_grading(
        self,
        image: Image.Image,
        intensity: float = 0.5,
        color_mode: str = "auto",
    ) -> Image.Image:
        """
        应用色彩调整

        模拟不同光照条件下的色彩偏差：
        - 冷色调（海面/阴天）- 青色/蓝色偏移
        - 暖色调（落日/黄昏）- 黄色/橙色偏移
        - 自动模式：随机选择

        Args:
            image: 输入图像
            intensity: 调整强度 (0.0 ~ 1.0)
            color_mode: 色彩模式 ('cold', 'warm', 'auto')

        Returns:
            色彩调整后的图像
        """
        # 确定色彩模式
        if color_mode == "auto":
            color_mode = random.choice(["cold", "warm"])

        img_array = np.array(image).astype(np.float32)

        if color_mode == "cold":
            # 冷色调：海面、阴天、水下
            # 降低红色、增加蓝色
            # 转换到 HSV 调整饱和度
            img_hsv = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            img_hsv[:, :, 1] = img_hsv[:, :, 1] * (1 + intensity * 0.3)  # 提高饱和度
            img_hsv[:, :, 0] = img_hsv[:, :, 0] - intensity * 10  # 蓝色偏移
            img_hsv = np.clip(img_hsv, [0, 0, 0], [180, 255, 255]).astype(np.uint8)
            img_array = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB).astype(np.float32)

            # 额外：降低色温（偏蓝）
            img_array[:, :, 0] = img_array[:, :, 0] * (1 - intensity * 0.15)  # R * 0.85
            img_array[:, :, 2] = img_array[:, :, 2] * (1 + intensity * 0.1)   # B * 1.10

        elif color_mode == "warm":
            # 暖色调：落日、黄昏、霞光
            img_array[:, :, 0] = img_array[:, :, 0] * (1 + intensity * 0.2)   # R * 1.20
            img_array[:, :, 1] = img_array[:, :, 1] * (1 + intensity * 0.1)   # G * 1.10
            img_array[:, :, 2] = img_array[:, :, 2] * (1 - intensity * 0.2)   # B * 0.80

        # 调整对比度
        contrast_factor = 1 + intensity * 0.3
        mean = img_array.mean()
        img_array = mean + (img_array - mean) * contrast_factor

        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)

    def add_motion_blur(
        self,
        image: Image.Image,
        intensity: float = 0.3,
        blur_direction: str = "random",
    ) -> Image.Image:
        """
        添加运动模糊

        模拟无人机飞行时的震动或移动造成的模糊效果

        Args:
            image: 输入图像
            intensity: 模糊强度 (0.0 ~ 1.0)
            blur_direction: 模糊方向 ('horizontal', 'vertical', 'diagonal', 'random')

        Returns:
            添加运动模糊后的图像
        """
        if intensity < 0.05:
            return image

        img_array = np.array(image)

        # 根据强度计算核大小
        kernel_size = int(5 + intensity * 20)  # 5 ~ 25
        if kernel_size % 2 == 0:
            kernel_size += 1  # 确保为奇数

        # 确定模糊方向
        if blur_direction == "random":
            blur_direction = random.choice(["horizontal", "vertical", "diagonal"])

        if blur_direction == "horizontal":
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[int(kernel_size // 2), :] = np.ones(kernel_size)  # 水平线
        elif blur_direction == "vertical":
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[:, int(kernel_size // 2)] = np.ones(kernel_size)  # 垂直线
        elif blur_direction == "diagonal":
            # 对角线模糊
            kernel = np.eye(kernel_size)
        else:
            # 标准均值模糊
            kernel = np.ones((kernel_size, kernel_size)) / (kernel_size * kernel_size)

        # 归一化
        kernel = kernel / kernel.sum()

        # 应用模糊（分别处理每个通道）
        if len(img_array.shape) == 3:
            channels = cv2.split(img_array)
            blurred_channels = [
                cv2.filter2D(ch, -1, kernel) for ch in channels
            ]
            result = cv2.merge(blurred_channels)
        else:
            result = cv2.filter2D(img_array, -1, kernel)

        return Image.fromarray(result)

    def add_vignetting(
        self,
        image: Image.Image,
        intensity: float = 0.4,
    ) -> Image.Image:
        """
        添加镜头暗角

        模拟物理镜头边缘光线衰减造成的暗角效果

        Args:
            image: 输入图像
            intensity: 暗角强度 (0.0 ~ 1.0)

        Returns:
            添加暗角后的图像
        """
        if intensity < 0.05:
            return image

        img_array = np.array(image).astype(np.float32)
        h, w = img_array.shape[:2]

        # 创建暗角遮罩
        # 使用径向渐变：从中心(亮)到边缘(暗)
        center_x, center_y = w // 2, h // 2

        # 创建坐标网格
        y, x = np.ogrid[:h, :w]
        x = x.astype(np.float32)
        y = y.astype(np.float32)

        # 计算到中心的距离（归一化）
        max_dist = np.sqrt((w / 2) ** 2 + (h / 2) ** 2)
        distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2) / max_dist

        # 暗角曲线：使用余弦函数创建平滑边缘
        # intensity=0 时无效果，intensity=1 时边缘几乎全黑
        vignette = 1 - intensity * np.power(distance, 1.5)
        vignette = np.clip(vignette, 0, 1)

        # 应用暗角（扩展到通道维度）
        if len(img_array.shape) == 3:
            vignette = vignette[:, :, np.newaxis]

        img_array = img_array * vignette
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def add_compression_artifacts(
        self,
        image: Image.Image,
        intensity: float = 0.2,
    ) -> Image.Image:
        """
        添加压缩伪影

        模拟 JPEG/视频编码压缩造成的块状伪影和细节损失

        Args:
            image: 输入图像
            intensity: 伪影强度 (0.0 ~ 1.0)

        Returns:
            添加压缩伪影后的图像
        """
        if intensity < 0.05:
            return image

        # 将图像转换为 JPEG 格式（有损压缩）
        # quality 根据强度调整：强度越高，quality 越低
        quality = int(95 - intensity * 60)  # 95 ~ 35

        import io
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
        buffer.seek(0)
        compressed = Image.open(buffer)

        return compressed

    # =====================
    # 统一接口
    # =====================

    def enhance(
        self,
        image: Image.Image,
        intensity: float = None,
        enable_noise: bool = True,
        enable_color_grading: bool = True,
        enable_motion_blur: bool = True,
        enable_vignetting: bool = True,
        enable_compression: bool = False,
        random_seed: Optional[int] = None,
    ) -> Image.Image:
        """
        统一增强接口

        通过参数控制叠加多种摄像头效果，返回处理后的图像

        Args:
            image: 输入图像 (PIL Image)
            intensity: 全局特效强度 (0.0 ~ 1.0)，覆盖默认值
            enable_noise: 启用传感器噪点
            enable_color_grading: 启用色彩调整
            enable_motion_blur: 启用运动模糊
            enable_vignetting: 启用镜头暗角
            enable_compression: 启用压缩伪影
            random_seed: 本次处理的随机种子

        Returns:
            处理后的 PIL Image
        """
        if intensity is None:
            intensity = self.default_intensity

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

        result = image.copy()

        # 1. 传感器噪点（高ISO/暗光环境）
        if enable_noise:
            noise_intensity = intensity * random.uniform(0.5, 1.0)
            noise_type = random.choice(["gaussian", "poisson", "salt_pepper"])
            result = self.add_sensor_noise(result, intensity=noise_intensity, noise_type=noise_type)

        # 2. 色彩调整（海面冷色调 / 落日暖色调）
        if enable_color_grading:
            color_intensity = intensity * random.uniform(0.6, 1.0)
            color_mode = random.choice(["cold", "warm"])
            result = self.apply_color_grading(result, intensity=color_intensity, color_mode=color_mode)

        # 3. 运动模糊（飞行震动）
        if enable_motion_blur:
            blur_intensity = intensity * random.uniform(0.3, 0.7)
            blur_direction = random.choice(["horizontal", "vertical", "diagonal", "random"])
            result = self.add_motion_blur(result, intensity=blur_intensity, blur_direction=blur_direction)

        # 4. 镜头暗角
        if enable_vignetting:
            vignette_intensity = intensity * random.uniform(0.4, 0.8)
            result = self.add_vignetting(result, intensity=vignette_intensity)

        # 5. 压缩伪影（可选，增强真实感）
        if enable_compression:
            compress_intensity = intensity * 0.5
            result = self.add_compression_artifacts(result, intensity=compress_intensity)

        return result


# =====================
# 便捷函数
# =====================

def enhance_drone_image(
    image: Image.Image,
    intensity: float = 0.5,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    便捷函数：对图像应用无人机摄像头效果

    Args:
        image: 输入图像
        intensity: 特效强度
        seed: 随机种子

    Returns:
        处理后的图像
    """
    simulator = DroneCameraSimulator(seed=seed, default_intensity=intensity)
    return simulator.enhance(image)


# =====================
# 测试代码
# =====================

if __name__ == "__main__":
    import os

    print("=" * 60)
    print("DroneCameraSimulator - 后处理模块测试")
    print("=" * 60)

    # 创建输出目录
    output_dir = "output/post_processing_test"
    os.makedirs(output_dir, exist_ok=True)

    # 1. 创建测试图像：渐变色 + 几何图形
    print("\n[测试 1] 创建测试图像...")
    test_image = Image.new("RGB", (800, 600))

    # 创建渐变背景
    img_array = np.zeros((600, 800, 3), dtype=np.uint8)
    for i in range(600):
        for j in range(800):
            # 蓝到橙渐变
            img_array[i, j] = [
                int(255 * (i / 600)),  # R
                int(100 * (j / 800)),  # G
                int(255 * (1 - i / 600))  # B
            ]

    # 添加一些几何图形模拟场景元素
    cv2.rectangle(img_array, (200, 150), (400, 350), (255, 100, 50), -1)  # 橙色方块（落水者）
    cv2.circle(img_array, (550, 400), 60, (50, 150, 200), -1)  # 蓝色圆（救生圈）

    test_image = Image.fromarray(img_array)
    test_image.save(os.path.join(output_dir, "00_original.png"))
    print("  ✓ 原始图像已保存")

    # 2. 初始化模拟器
    print("\n[测试 2] 初始化 DroneCameraSimulator...")
    simulator = DroneCameraSimulator(seed=42, default_intensity=0.5)
    print("  ✓ 模拟器初始化成功")

    # 3. 测试各独立特效
    print("\n[测试 3] 测试各独立特效...")

    # 3.1 高斯噪点
    noisy = simulator.add_sensor_noise(test_image.copy(), intensity=0.4, noise_type="gaussian")
    noisy.save(os.path.join(output_dir, "01_noise_gaussian.png"))
    print("  ✓ 高斯噪点测试完成")

    # 3.2 泊松噪点
    poisson = simulator.add_sensor_noise(test_image.copy(), intensity=0.4, noise_type="poisson")
    poisson.save(os.path.join(output_dir, "02_noise_poisson.png"))
    print("  ✓ 泊松噪点测试完成")

    # 3.3 冷色调
    cold = simulator.apply_color_grading(test_image.copy(), intensity=0.6, color_mode="cold")
    cold.save(os.path.join(output_dir, "03_color_cold.png"))
    print("  ✓ 冷色调测试完成")

    # 3.4 暖色调
    warm = simulator.apply_color_grading(test_image.copy(), intensity=0.6, color_mode="warm")
    warm.save(os.path.join(output_dir, "04_color_warm.png"))
    print("  ✓ 暖色调测试完成")

    # 3.5 运动模糊
    blur = simulator.add_motion_blur(test_image.copy(), intensity=0.4, blur_direction="diagonal")
    blur.save(os.path.join(output_dir, "05_motion_blur.png"))
    print("  ✓ 运动模糊测试完成")

    # 3.6 镜头暗角
    vignette = simulator.add_vignetting(test_image.copy(), intensity=0.5)
    vignette.save(os.path.join(output_dir, "06_vignette.png"))
    print("  ✓ 镜头暗角测试完成")

    # 3.7 压缩伪影
    compressed = simulator.add_compression_artifacts(test_image.copy(), intensity=0.3)
    compressed.save(os.path.join(output_dir, "07_compression.png"))
    print("  ✓ 压缩伪影测试完成")

    # 4. 测试统一接口 enhance()
    print("\n[测试 4] 测试统一接口 enhance()...")

    # 低强度（轻度处理）
    enhanced_low = simulator.enhance(
        test_image.copy(),
        intensity=0.3,
        enable_compression=False,
    )
    enhanced_low.save(os.path.join(output_dir, "08_enhanced_low.png"))
    print("  ✓ 低强度增强完成")

    # 中强度（标准处理）
    enhanced_mid = simulator.enhance(
        test_image.copy(),
        intensity=0.6,
        enable_compression=False,
    )
    enhanced_mid.save(os.path.join(output_dir, "09_enhanced_mid.png"))
    print("  ✓ 中强度增强完成")

    # 高强度（重度处理）
    enhanced_high = simulator.enhance(
        test_image.copy(),
        intensity=0.9,
        enable_compression=True,
    )
    enhanced_high.save(os.path.join(output_dir, "10_enhanced_high.png"))
    print("  ✓ 高强度增强完成")

    # 5. 测试便捷函数
    print("\n[测试 5] 测试便捷函数 enhance_drone_image()...")
    quick_enhanced = enhance_drone_image(test_image, intensity=0.5, seed=123)
    quick_enhanced.save(os.path.join(output_dir, "11_quick_enhanced.png"))
    print("  ✓ 便捷函数测试完成")

    print("\n" + "=" * 60)
    print(f"所有测试完成！图像已保存到: {output_dir}/")
    print("=" * 60)

    # 输出文件列表
    print("\n生成的文件:")
    for f in sorted(os.listdir(output_dir)):
        print(f"  - {f}")
