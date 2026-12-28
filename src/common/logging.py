"""配置项目日志并清理未完成的实验目录。

author: Ale
date: 2026-12-28
"""

import logging
import re
import shutil
from pathlib import Path

_TIMESTAMP = re.compile(r"\d{8}-\d{6}-\d{6}")
_logger = logging.getLogger("vm_training")  # 项目专用日志记录器
_logger.propagate = False  # 禁止向根记录器传播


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


def finish_logging(finish_marker: str) -> None:
    """实验成功结束后写入完成标记。"""
    _logger.info(finish_marker)


def shutdown_logging() -> None:
    """关闭日志处理器并释放文件资源。"""
    for handler in _logger.handlers[:]:
        _logger.removeHandler(handler)
        handler.close()


def clean_logs(
    experiment_dir: str | Path, finish_marker: str, *legacy_markers: str
) -> None:
    """删除 run.log 中既无当前结束标记也无历史标记的时间戳目录。"""
    markers = {finish_marker, *legacy_markers}
    for path in Path(experiment_dir).glob("*/run.log"):
        if not _TIMESTAMP.fullmatch(path.parent.name):
            continue
        with path.open(encoding="utf-8") as stream:
            finished = any(
                line.rstrip().split(" | ", 2)[-1] in markers for line in stream
            )
        if not finished:
            shutil.rmtree(path.parent)
