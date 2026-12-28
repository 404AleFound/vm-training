"""Read YAML, JSON and RGB images from local files.

author: Ale
date: 2026-12-28
"""

import json
from pathlib import Path

import yaml
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from src.common.types import Img

__all__ = ["load_img", "load_json", "load_yaml"]


def load_yaml(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8-sig") as stream:
        return yaml.safe_load(stream)


def load_json(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def load_img(path: str | Path) -> Img:
    """保留原图尺寸，返回 RGB uint8 [3, H, W]。"""
    with Image.open(path) as image:
        return Img(pil_to_tensor(image.convert("RGB")))
