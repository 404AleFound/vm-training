"""Project-wide logging without modifying the root logger."""

import logging
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

if os.name == "posix":
    import fcntl

__all__ = ["RUN_END", "clear_logs", "get_logger", "setup_logging", "shutdown_logging", "start_run"]

RUN_END = "[TRAINING_COMPLETE]"
_RUN_FORMAT = "%Y%m%d-%H%M%S-%f"
_LOGGER_NAME = "vm_training"
_CONSOLE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-32s | %(message)s"
_FILE_FORMAT = (
    "%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s | "
    "%(filename)s:%(lineno)d | %(message)s"
)
_project = logging.getLogger(_LOGGER_NAME)
_project.propagate = False
_handlers: list[logging.Handler] = []


def get_logger(name: str) -> logging.Logger:
    """Get a module logger, even before the experiment configures its handlers."""
    return _project.getChild(name)


def setup_logging(
    log_dir: str | Path | None = None,
    *,
    filename: str = "train.log",
    console_level: str | int = "INFO",
    file_level: str | int = "DEBUG",
) -> None:
    """Configure console and optional UTF-8 file output for the current experiment.

    Call once at startup or again to switch runs in a notebook. Invalid settings
    leave the previous handlers in place.
    """
    console = logging.StreamHandler()
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT, datefmt="%H:%M:%S"))
    handlers: list[logging.Handler] = [console]

    if log_dir is not None:
        if not filename or Path(filename).name != filename:
            raise ValueError("filename must be a file name without directory components")
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(directory / filename, encoding="utf-8")
        if os.name == "posix":
            fcntl.flock(file.stream, fcntl.LOCK_SH)
        file.setLevel(file_level)
        file.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        handlers.append(file)

    shutdown_logging()
    _project.setLevel(logging.DEBUG)
    for handler in handlers:
        _project.addHandler(handler)
    _handlers.extend(handlers)


def clear_logs(output_dir: str | Path) -> None:
    """Remove entire timestamped runs whose closed train.log lacks RUN_END."""
    root = Path(output_dir).resolve()
    marker = RUN_END.encode()
    for path in root.glob("*/train.log"):
        run_dir = path.parent
        if not re.fullmatch(r"\d{8}-\d{6}-\d{6}", run_dir.name):
            continue
        if run_dir.resolve() != run_dir or path.is_symlink() or not path.is_file():
            continue
        try:
            with path.open("rb") as stream:
                if os.name == "posix":
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if any(line.rstrip().rsplit(b" | ", 1)[-1] == marker for line in stream):
                    continue
            # Claim the log first. Windows refuses this while a trainer holds it
            # open, so no other artifacts in an active run can be removed.
            path.unlink()
        except (BlockingIOError, FileNotFoundError):
            continue
        except PermissionError as exc:
            if getattr(exc, "winerror", None) != 32:
                raise
            continue
        shutil.rmtree(run_dir)


def start_run(output_dir: str | Path) -> tuple[Path, logging.Logger]:
    """Clean up interrupted runs of this experiment before opening a new log."""
    shutdown_logging()
    clear_logs(output_dir)
    directory = Path(output_dir) / datetime.now().strftime(_RUN_FORMAT)
    directory.mkdir(parents=True, exist_ok=False)
    setup_logging(directory)
    logger = get_logger(directory.parent.name)
    logger.info("试验目录 %s", directory.resolve())
    return directory, logger


def shutdown_logging() -> None:
    """Detach and close only the handlers created by setup_logging()."""
    for handler in _handlers:
        _project.removeHandler(handler)
        handler.close()
    _handlers.clear()
