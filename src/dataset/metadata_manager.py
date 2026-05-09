"""
Dataset Metadata Manager
数据集元数据管理器

负责：
1. 图像文件的统一保存与管理
2. 全局元数据 JSONL/JSON 维护
3. 数据集统计与分析
"""

import os
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from PIL import Image
from threading import Lock


class DatasetManager:
    """
    数据集管理器

    统一管理生成图像的保存和元数据记录
    支持断点续传、多进程安全写入
    """

    def __init__(
        self,
        images_dir: str = "output/images",
        metadata_dir: str = "output/metadata",
        filename_pattern: str = "rescue_{index:04d}",
        metadata_format: str = "jsonl",
    ):
        """
        初始化数据集管理器

        Args:
            images_dir: 图像保存目录
            metadata_dir: 元数据保存目录
            filename_pattern: 文件名模式，支持 {index}, {timestamp}, {uuid}
            metadata_format: 元数据格式 ('jsonl' 或 'json')
        """
        self.images_dir = Path(images_dir)
        self.metadata_dir = Path(metadata_dir)
        self.filename_pattern = filename_pattern
        self.metadata_format = metadata_format

        # 线程安全锁
        self._lock = Lock()

        # 索引计数器（支持断点续传）
        self._current_index = self._get_next_index()

        # 创建目录
        self._ensure_directories()

        # 加载已有元数据
        self._metadata_records: List[Dict] = []
        self._load_existing_metadata()

    def _ensure_directories(self):
        """确保目录存在"""
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def _get_next_index(self) -> int:
        """
        获取下一个可用索引

        扫描已有文件，找到最大索引值并+1，支持断点续传
        """
        if not self.images_dir.exists():
            return 1

        max_index = 0
        for f in self.images_dir.glob("*.png"):
            # 尝试从文件名提取索引
            name = f.stem
            # 匹配模式：rescue_0001, lowalt_0001_20240510_abc123
            parts = name.split("_")
            for part in parts:
                if part.isdigit():
                    max_index = max(max_index, int(part))
                    break

        return max_index + 1

    def _load_existing_metadata(self):
        """加载已有的元数据记录"""
        if self.metadata_format == "jsonl":
            metadata_file = self.metadata_dir / "dataset.jsonl"
            if metadata_file.exists():
                with open(metadata_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            self._metadata_records.append(json.loads(line))
        else:
            metadata_file = self.metadata_dir / "dataset.json"
            if metadata_file.exists():
                with open(metadata_file, "r", encoding="utf-8") as f:
                    self._metadata_records = json.load(f)

    def _generate_filename(self, index: int) -> str:
        """生成文件名"""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        unique_id = str(uuid.uuid4())[:8]

        filename = self.filename_pattern.format(
            index=index,
            timestamp=timestamp,
            uuid=unique_id,
        )
        return f"{filename}_{unique_id}.png"

    def save_image(
        self,
        image: Image.Image,
        metadata: Dict,
    ) -> Dict:
        """
        保存图像并记录元数据

        Args:
            image: PIL Image 对象
            metadata: 包含 prompt、场景参数等的元数据字典

        Returns:
            保存结果的详细信息
        """
        with self._lock:  # 线程安全
            # 生成文件名
            index = self._current_index
            filename = self._generate_filename(index)
            filepath = self.images_dir / filename

            # 保存图像
            image.save(filepath, "PNG")

            # 构建完整元数据记录
            record = {
                "index": index,
                "filename": filename,
                "filepath": str(filepath),
                "timestamp": datetime.now().isoformat(),
                "prompt": metadata.get("positive_prompt", ""),
                "negative_prompt": metadata.get("negative_prompt", ""),
                "scene_metadata": metadata.get("metadata", {}),
                "post_processing": metadata.get("post_processing", {}),
                "generation_params": metadata.get("generation_params", {}),
            }

            # 更新索引
            self._current_index += 1

            # 写入元数据文件
            self._append_metadata(record)
            self._metadata_records.append(record)

            return {
                "success": True,
                "index": index,
                "filename": filename,
                "filepath": str(filepath),
            }

    def _append_metadata(self, record: Dict):
        """追加元数据到文件"""
        if self.metadata_format == "jsonl":
            # JSONL 格式：每行一个 JSON 对象
            metadata_file = self.metadata_dir / "dataset.jsonl"
            with open(metadata_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        else:
            # JSON 格式：整个数组
            metadata_file = self.metadata_dir / "dataset.json"
            with open(metadata_file, "w", encoding="utf-8") as f:
                json.dump(self._metadata_records, f, ensure_ascii=False, indent=2)

    def get_statistics(self) -> Dict:
        """
        获取数据集统计信息

        Returns:
            统计信息字典
        """
        total = len(self._metadata_records)

        # 按场景类型统计
        scene_stats = {}
        weather_stats = {}
        time_stats = {}

        for record in self._metadata_records:
            # 场景类型
            subject = record.get("scene_metadata", {}).get("subject", "unknown")
            scene_stats[subject] = scene_stats.get(subject, 0) + 1

            # 天气
            weather = record.get("scene_metadata", {}).get("weather", "unknown")
            weather_stats[weather] = weather_stats.get(weather, 0) + 1

            # 时间
            time = record.get("scene_metadata", {}).get("time_of_day", "unknown")
            time_stats[time] = time_stats.get(time, 0) + 1

        return {
            "total_images": total,
            "scene_distribution": scene_stats,
            "weather_distribution": weather_stats,
            "time_distribution": time_stats,
            "images_dir": str(self.images_dir),
            "metadata_dir": str(self.metadata_dir),
        }

    def export_to_coco_format(self, output_path: Optional[str] = None) -> Dict:
        """
        导出为 COCO 格式（用于目标检测训练）

        Args:
            output_path: 输出文件路径

        Returns:
            COCO 格式的字典
        """
        coco_data = {
            "info": {
                "description": "Low Altitude Maritime Rescue Dataset",
                "version": "1.0",
                "date_created": datetime.now().isoformat(),
            },
            "images": [],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "person_in_distress", "supercategory": "rescue"},
                {"id": 2, "name": "life_raft", "supercategory": "equipment"},
                {"id": 3, "name": "life_jacket", "supercategory": "equipment"},
                {"id": 4, "name": "rescue_boat", "supercategory": "vehicle"},
                {"id": 5, "name": "drone", "supercategory": "vehicle"},
            ],
        }

        for i, record in enumerate(self._metadata_records):
            image_info = {
                "id": record["index"],
                "file_name": record["filename"],
                "width": 1024,  # TODO: 从实际图像读取
                "height": 768,
                "caption": record["prompt"],
            }
            coco_data["images"].append(image_info)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(coco_data, f, ensure_ascii=False, indent=2)

        return coco_data


# =====================
# 便捷函数
# =====================

def create_dataset_manager(config: Dict) -> DatasetManager:
    """
    从配置字典创建 DatasetManager

    Args:
        config: 配置字典（从 settings.yaml 读取）

    Returns:
        DatasetManager 实例
    """
    output_config = config.get("output", {})
    return DatasetManager(
        images_dir=output_config.get("images_dir", "output/images"),
        metadata_dir=output_config.get("metadata_dir", "output/metadata"),
        filename_pattern=output_config.get("filename_pattern", "rescue_{index:04d}"),
        metadata_format=output_config.get("metadata_format", "jsonl"),
    )


# =====================
# 测试代码
# =====================

if __name__ == "__main__":
    from PIL import Image

    print("=" * 60)
    print("DatasetManager - 测试")
    print("=" * 60)

    # 创建测试管理器
    manager = DatasetManager(
        images_dir="output/test_images",
        metadata_dir="output/test_metadata",
    )

    # 创建测试图像
    test_image = Image.new("RGB", (800, 600), color=(70, 130, 180))

    # 测试保存
    print("\n[测试 1] 保存图像...")
    metadata = {
        "positive_prompt": "person wearing orange life jacket, top-down drone view",
        "negative_prompt": "worst quality, low quality",
        "metadata": {
            "weather": "stormy",
            "time_of_day": "dusk",
            "subject": "person in water",
        },
        "post_processing": {
            "noise_intensity": 0.4,
            "color_mode": "cold",
        },
        "generation_params": {
            "lora_scale": 0.8,
            "guidance_scale": 7.5,
        },
    }

    result = manager.save_image(test_image, metadata)
    print(f"  ✓ 保存成功: {result['filename']}")

    # 保存第二条
    test_image2 = Image.new("RGB", (800, 600), color=(255, 165, 0))
    result2 = manager.save_image(test_image2, {**metadata, "metadata": {"weather": "clear"}})
    print(f"  ✓ 保存成功: {result2['filename']}")

    # 统计信息
    print("\n[测试 2] 统计信息...")
    stats = manager.get_statistics()
    print(f"  总图像数: {stats['total_images']}")
    print(f"  天气分布: {stats['weather_distribution']}")

    print("\n" + "=" * 60)
    print("DatasetManager 测试完成!")
    print("=" * 60)
