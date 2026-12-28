"""Read Labelme files and convert flags and shapes into raw annotations.

author: Ale
date: 2026-12-28
"""

from math import isfinite
from pathlib import Path

from src.common.types import BBox, ClsAnn, DetAnn, KeypointAnn, Plgn, Pt, SSegAnn
from src.common.utils import load_json

__all__ = [
    "load_as_labelme",
    "parse_cls_ann",
    "parse_det_ann",
    "parse_keypoint_ann",
    "parse_sseg_ann",
]


def load_as_labelme(path: str | Path) -> dict:
    """读取 Labelme 标注，要求至少包含 flags 或 shapes 之一。"""
    data = load_json(path)
    if not isinstance(data, dict) or ("flags" not in data and "shapes" not in data):
        raise ValueError("缺少 Labelme flags 或 shapes")

    flags = data.get("flags", {})
    if not isinstance(flags, dict) or not all(
        isinstance(value, bool) for value in flags.values()
    ):
        raise ValueError("flags 必须是布尔标志字典")

    shapes = data.get("shapes", [])
    if not isinstance(shapes, list):
        raise TypeError("shapes 必须是列表")

    return data


def _shapes(data: dict, kind: str) -> list[tuple[str, list[Pt]]]:
    shapes: list[tuple[str, list[Pt]]] = []
    for shape in data["shapes"]:
        if not isinstance(shape, dict) or not isinstance(shape.get("label"), str):
            raise TypeError("无效的 Labelme shape 或 label")
        label = shape["label"]
        if shape.get("shape_type", "polygon") != kind:
            raise ValueError(f"{label}: 需要 {kind} 标注")
        points = [Pt(float(x), float(y)) for x, y in shape["points"]]
        if not all(isfinite(p.x) and isfinite(p.y) for p in points):
            raise ValueError(f"{label}: 坐标必须为有限数")
        if kind == "polygon" and len(set(points)) < 3:
            raise ValueError(f"{label}: 多边形至少需要三个不同顶点")
        if kind == "point" and len(points) != 1:
            raise ValueError(f"{label}: 关键点只能有一组坐标")
        shapes.append((label, points))

    return shapes


def parse_cls_ann(data: dict, config: dict) -> ClsAnn | None:
    """由明确的类别标志或正类多边形推导单标签分类。"""
    flags = {name for name, enabled in data.get("flags", {}).items() if enabled}
    if flags.intersection(config.get("ignore", ())):
        return None
    ids = config["class_ids"]
    labels = {ids[name] for name in flags if name in ids}
    if config.get("label_source", "flags") == "shapes":
        for name, _ in _shapes(data, "polygon"):
            if name in config.get("positive_labels", ()):
                labels.add(1)
            elif name in ids and ids[name] != 0:
                labels.add(ids[name])
        # 无前景不等于负样本；负类必须由 flags 显式确认。
    if not labels and config.get("skip_empty"):
        return None
    if len(labels) != 1:
        raise ValueError(f"需要唯一分类标签，实际为 {sorted(labels)}")
    return ClsAnn(labels.pop())


def parse_det_ann(data: dict, config: dict) -> DetAnn | None:
    labels, boxes = [], []
    for name, points in _shapes(data, "rectangle"):
        if name in config.get("ignore", ()):
            continue
        a, b = points
        if a.x == b.x or a.y == b.y:
            raise ValueError(f"{name}: 边界框面积为零")
        labels.append(config["class_ids"][name])
        boxes.append(
            BBox(Pt(min(a.x, b.x), min(a.y, b.y)), Pt(max(a.x, b.x), max(a.y, b.y)))
        )
    if not boxes and config.get("skip_empty"):
        return None
    return DetAnn(labels, boxes)


def parse_keypoint_ann(data: dict, config: dict) -> KeypointAnn | None:
    flags = data.get("flags", {})
    required = config.get("required_flag")
    if required and not flags.get(required):
        return None
    if any(flags.get(name) for name in config.get("ignore", ())):
        return None
    labels, points = [], []
    for name, coords in _shapes(data, "point"):
        if name in config.get("ignore", ()):
            continue
        labels.append(config["class_ids"][name])
        points.append(coords[0])
    if not points and config.get("skip_empty"):
        return None
    return KeypointAnn(labels, points)


def parse_sseg_ann(data: dict, config: dict) -> SSegAnn | None:
    """保留原图多边形，忽略区域由数据集生成掩码时最后绘制。"""
    labels, polygons, ignored = [], [], []
    for name, points in _shapes(data, "polygon"):
        polygon = Plgn(points)
        if name in config.get("ignore", ()):
            ignored.append(polygon)
            continue
        label = (
            1
            if name in config.get("positive_labels", ())
            else config["class_ids"][name]
        )
        labels.append(label)
        polygons.append(polygon)
    if not polygons and config.get("skip_empty"):
        return None
    return SSegAnn(labels, polygons, ignored)
