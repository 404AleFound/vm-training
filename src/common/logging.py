"""Project-wide logging without modifying the root logger."""

import logging
from datetime import datetime
from pathlib import Path

_logger = logging.getLogger("vm_training")  # 项目专用日志记录器
_logger.propagate = False                  # 禁止向根记录器传播


def setup_logging(
    log_path: str | Path | None = None,
    level: str | int = "INFO",
) -> logging.Logger:
    """初始化日志。"""
    shutdown_logging()
    _logger.setLevel(level)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    _logger.addHandler(logging.StreamHandler())

    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        _logger.addHandler(logging.FileHandler(log_path, encoding="utf-8"))

    for handler in _logger.handlers:
        handler.setFormatter(formatter)

    return _logger


def shutdown_logging() -> None:
    """清理日志处理器，释放文件资源。"""
    for handler in _logger.handlers[:]:
        _logger.removeHandler(handler)
        handler.close()
