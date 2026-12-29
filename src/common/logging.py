"""配置项目日志并清理未完成的实验目录。

author: Ale
date: 2026-12-28
"""

import logging
import re
import shutil
from pathlib import Path

from filelock import FileLock, Timeout

_run_lock: FileLock | None = None

_TIMESTAMP = re.compile(r"\d{8}-\d{6}-\d{6}")
_logger = logging.getLogger("vm_training")  # 项目专用日志记录器
_logger.propagate = False  # 禁止向根记录器传播


def setup_logging(
    log_path: str | Path | None = None,
    level: str | int = "INFO",
    *,
    finish_marker: str | None = None,
) -> logging.Logger:
    """初始化日志；指定结束标记时清理同一实验下未完成的历史运行。"""
    global _run_lock
    shutdown_logging()
    _logger.setLevel(level)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    # 进度条已展示的轮次摘要仍需写入日志文件。
    console.addFilter(lambda record: not getattr(record, "shown_in_progress", False))
    _logger.addHandler(console)

    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if (
                finish_marker
                and path.name == "run.log"
                and _TIMESTAMP.fullmatch(path.parent.name)
            ):
                # 先加锁再创建日志，避免并发启动时被其他进程当作失败实验。
                lock = FileLock(path.parent / ".run.lock", timeout=0)
                lock.acquire()
                _run_lock = lock
                clean_logs(path.parent.parent, finish_marker)
            _logger.addHandler(logging.FileHandler(path, encoding="utf-8"))
        except Exception:
            shutdown_logging()
            raise

    for handler in _logger.handlers:
        handler.setFormatter(formatter)

    return _logger


def finish_logging(finish_marker: str) -> None:
    """实验成功结束后写入完成标记。"""
    _logger.info(finish_marker)


def shutdown_logging() -> None:
    """关闭日志处理器并释放文件资源。"""
    global _run_lock
    for handler in _logger.handlers[:]:
        _logger.removeHandler(handler)
        handler.close()
    if _run_lock is not None:
        _run_lock.release(force=True)
        _run_lock = None


def clean_logs(
    experiment_dir: str | Path, finish_marker: str, *legacy_markers: str
) -> None:
    """删除 run.log 中既无当前结束标记也无历史标记的时间戳目录。"""
    markers = {finish_marker, *legacy_markers}
    for path in Path(experiment_dir).glob("*/run.log"):
        run_dir = path.parent
        if (
            not _TIMESTAMP.fullmatch(run_dir.name)
            or run_dir.is_symlink()
            or path.is_symlink()
        ):
            continue
        try:
            lock_path = run_dir / ".run.lock"
            if lock_path.is_symlink() or not path.is_file():
                continue
            with FileLock(lock_path, timeout=0), path.open(encoding="utf-8") as stream:
                finished = any(
                    line.rstrip().split(" | ", 2)[-1] in markers for line in stream
                )
            # Windows 下须先关闭目录内的锁文件才能删除目录。
            if not finished:
                shutil.rmtree(run_dir)
        except (Timeout, FileNotFoundError):
            continue
        except (OSError, UnicodeError) as exc:
            _logger.warning("Could not clean run %s: %s", run_dir, exc)
