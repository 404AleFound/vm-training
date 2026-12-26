"""UTF-8 JSON file helpers."""

import json
from pathlib import Path
from typing import Any

__all__ = ["read_json", "write_json"]


def read_json(path: str | Path) -> Any:
    """Read UTF-8 JSON with or without a byte order mark."""
    with Path(path).open(encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path: str | Path, data: Any) -> None:
    """Serialize before writing so invalid values cannot truncate an existing file."""
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    Path(path).write_text(content + "\n", encoding="utf-8")
