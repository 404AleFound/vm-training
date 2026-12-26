"""UTF-8 YAML configuration files."""

from pathlib import Path
from typing import Any

import yaml

__all__ = ["load_yaml_file", "save_yaml_file"]


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Read a mapping without constructing arbitrary Python objects."""
    with Path(path).open(encoding="utf-8-sig") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def save_yaml_file(path: str | Path, data: dict[str, Any]) -> None:
    """Preserve key order and Unicode in a human-readable YAML file."""
    content = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    Path(path).write_text(content, encoding="utf-8")
