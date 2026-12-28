"""Pair dataset files and load original images and annotations.

author: Ale
date: 2026-12-28
"""

from collections.abc import Sequence
from logging import Logger
from pathlib import Path
from random import Random

from src.common.labelme import (
    load_as_labelme,
    parse_cls_ann,
    parse_det_ann,
    parse_keypoint_ann,
    parse_sseg_ann,
)
from src.common.types import Ann, Smpl, SmplPth
from src.common.utils import load_img, load_yaml

__all__ = [
    "discover_samples",
    "load_ann",
    "load_dataset_config",
    "load_sample",
    "load_samples",
]

_PARSERS = {
    "cls": parse_cls_ann,
    "det": parse_det_ann,
    "keypoint": parse_keypoint_ann,
    "sseg": parse_sseg_ann,
}


def load_dataset_config(path: str | Path) -> dict:
    """按 YAML 所在目录解析相对根目录，建立双向类别映射。"""
    path = Path(path)
    config = load_yaml(path)
    if not isinstance(config, dict) or not config:
        raise ValueError(f"{path}: YAML 顶层必须为非空字典")

    for key in ("root", "images", "annotations"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path}: 缺少有效路径 {key}")
    config["root"] = (path.parent / config["root"]).resolve()

    task = config.get("task")
    if task == "seg":
        task = "sseg"
    if task not in _PARSERS:
        raise ValueError(f"{path}: 不支持的 task: {task}")
    config["task"] = task

    allowed_sources = ("flags", "shapes") if task == "cls" else ("shapes",)
    source = config.get("label_source", allowed_sources[0])
    if source not in allowed_sources:
        raise ValueError(f"{path}: {task} 不支持 label_source={source}")
    if source == "shapes":
        shape_type = {"det": "rectangle", "keypoint": "point"}.get(task, "polygon")
        if config.get("shape_type", shape_type) != shape_type:
            raise ValueError(f"{path}: {task} 的 shape_type 应为 {shape_type}")
    if config.get("annotation_format", "labelme") != "labelme":
        raise ValueError(f"{path}: 目前仅支持 Labelme")

    raw_classes = config.get("classes")
    if (
        not isinstance(raw_classes, dict)
        or not raw_classes
        or not all(str(i).isdecimal() for i in raw_classes)
    ):
        raise ValueError(f"{path}: classes 必须为类别 ID 到名称的映射")

    classes = {int(i): name for i, name in raw_classes.items()}
    valid_ids = set(classes) == set(range(len(raw_classes)))
    valid_names = all(
        isinstance(name, str) and name.strip() for name in classes.values()
    )
    if not valid_ids or not valid_names:
        raise ValueError(f"{path}: classes 应从 0 连续编号且名称非空")

    class_ids = {name: i for i, name in classes.items()}
    if len(class_ids) != len(classes):
        raise ValueError(f"{path}: classes 名称重复")
    if config.get("positive_labels") and 1 not in classes:
        raise ValueError(f"{path}: positive_labels 需要类别 1")

    config["classes"] = dict(sorted(classes.items()))
    config["class_ids"] = class_ids
    return config


def discover_samples(config: dict) -> list[SmplPth]:
    """按相对路径配对，保持跨子目录的稳定顺序，不解码文件。"""
    images = config["root"] / config["images"]
    annotations = config["root"] / config["annotations"]
    extensions = {
        ext.lower() for ext in config.get("image_extensions", (".jpg", ".jpeg", ".png"))
    }
    suffix = config.get("annotation_extension", ".json")
    pattern = "**/*" if config.get("use_subdirs") else "*"
    pairs: dict[str, SmplPth] = {}
    for subdir in config.get("subdirs") or ["."]:
        directory = images / subdir
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for image in directory.glob(pattern):
            if image.suffix.lower() not in extensions or not image.is_file():
                continue
            relative = image.relative_to(images)
            sample_id = relative.with_suffix("").as_posix()
            if sample_id in pairs:
                raise ValueError(f"重复样本 ID: {sample_id}")
            annotation = annotations / relative.with_suffix(suffix)
            if not annotation.is_file():
                raise FileNotFoundError(annotation)
            pairs[sample_id] = SmplPth(sample_id, image, annotation)
    if not pairs:
        raise ValueError(f"{images}: 未找到图像")
    return [pairs[key] for key in sorted(pairs)]


def _read_annotation(path: str | Path, config: dict) -> tuple[Ann | None, dict]:
    # 连同元数据一起返回，核对图像尺寸时无需再次读取 JSON。
    try:
        data = load_as_labelme(path)
        return _PARSERS[config["task"]](data, config), data
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_ann(path: str | Path, config: dict) -> Ann | None:
    """读取任务标注，仅在命中过滤条件时返回 None。"""
    ann, _ = _read_annotation(path, config)
    return ann


def load_sample(path: SmplPth, config: dict) -> Smpl | None:
    """先过滤标注，再解码图像并核对尺寸。"""
    try:
        ann, data = _read_annotation(path.anno_path, config)
    except ValueError as exc:
        raise ValueError(f"{path.id}: {exc}") from exc
    if ann is None:
        return None
    img = load_img(path.img_path)
    height, width = img.data.shape[-2:]
    if (
        data.get("imageHeight", height) != height
        or data.get("imageWidth", width) != width
    ):
        raise ValueError(
            f"{path.id}: {path.anno_path} 标注尺寸与图像 {width}×{height} 不符"
        )
    return Smpl(path.id, img, ann)


def load_samples(
    paths: Sequence[SmplPth],
    config: dict,
    *,
    max_samples: int | None = None,
    seed: int = 6666,
    logger: Logger | None = None,
) -> list[Smpl]:
    """默认按序加载；指定上限时随机遍历，收满有效样本即停止。"""
    total = len(paths)
    limit = total
    if max_samples is not None:
        if type(max_samples) is not int or max_samples < 1:
            raise ValueError("max_samples 必须为正整数或 None")
        if max_samples < total:
            paths = Random(seed).sample(paths, total)
            limit = max_samples

    samples: list[Smpl] = []
    for index, path in enumerate(paths, start=1):
        sample = load_sample(path, config)
        if sample is not None:
            samples.append(sample)
        done = len(samples) == limit or index == total
        if logger is not None and (index % 50 == 0 or done):
            logger.debug(
                "Loading samples: %d/%d | checked=%d/%d",
                len(samples),
                limit,
                index,
                total,
            )
        if done:
            break
    if not samples:
        raise ValueError("没有有效样本")
    return samples
