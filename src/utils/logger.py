"""
Logging Utilities
日志工具模块
"""

import os
import logging
from datetime import datetime
from pathlib import Path


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_dir: str = "logs",
    log_file: str = None,
) -> logging.Logger:
    """
    获取配置好的 Logger 实例

    Args:
        name: Logger 名称（通常使用 __name__）
        level: 日志级别
        log_dir: 日志文件目录
        log_file: 日志文件名（可选）

    Returns:
        配置好的 Logger 实例
    """
    logger = logging.getLogger(name)

    # 避免重复配置
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S"
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # 文件处理器（可选）
    if log_file:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, log_file)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_format = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


def setup_root_logger(
    level: int = logging.INFO,
    log_dir: str = "logs",
) -> logging.Logger:
    """
    配置根 Logger

    Args:
        level: 日志级别
        log_dir: 日志目录

    Returns:
        根 Logger 实例
    """
    log_file = f"generation_{datetime.now().strftime('%Y%m%d')}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if not root_logger.handlers:
        # 控制台
        console = logging.StreamHandler()
        console.setLevel(level)
        console.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )
        root_logger.addHandler(console)

        # 文件
        os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(
            os.path.join(log_dir, log_file),
            encoding="utf-8"
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
        )
        root_logger.addHandler(file_handler)

    return root_logger
