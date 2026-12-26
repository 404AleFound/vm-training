"""Translate Labelme flags and shapes into task annotations."""

from collections.abc import Iterator, Sequence
from math import isfinite
from typing import Any, overload

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.common.types import (
    ClsAnnotation,
    DatasetConfig,
    DetAnnotation,
    KeypointAnnotation,
    PolygonMask,
    SegAnnotation,
)

__all__ = [
    "PolygonMasks",
    "parse_cls_annotation",
    "parse_det_annotation",
    "parse_keypoint_annotation",
    "parse_polygons",
    "parse_seg_annotation",
]


def _flags(annotation: dict[str, Any]) -> set[str]:
    flags = annotation.get("flags", {})
    if not isinstance(flags, dict) or any(type(v) is not bool for v in flags.values()):
        raise ValueError("Expected boolean Labelme flags")
    return {key for key, enabled in flags.items() if enabled}


def _shapes(
    annotation: dict[str, Any], config: DatasetConfig, default_type: str,
) -> Iterator[tuple[str, list[tuple[float, float]]]]:
    shapes = annotation.get("shapes")
    if not isinstance(shapes, list):
        raise ValueError("Expected a Labelme shapes list")
    kind = config.shape_type or default_type
    for shape in shapes:
        if not isinstance(shape, dict) or not isinstance(shape.get("label"), str):
            raise ValueError("Expected a labeled shape")
        label = shape["label"]
        if shape.get("shape_type", "polygon") != kind:
            if label in config.class_names or label in config.positive_labels:
                raise ValueError(f"Expected {kind} for {label}")
            continue
        points = [(float(x), float(y)) for x, y in shape["points"]]
        if not all(isfinite(x) and isfinite(y) for x, y in points):
            raise ValueError("Non-finite coordinates")
        if kind == "polygon" and len(points) < 3:
            raise ValueError("A polygon requires at least three points")
        if kind in ("point", "rectangle") and len(points) != (1 if kind == "point" else 2):
            raise ValueError(f"Invalid number of points for {kind}")
        yield label, points


def parse_cls_annotation(annotation: dict[str, Any], config: DatasetConfig) -> ClsAnnotation | None:
    """Read one explicit class or derive a binary label from verified shapes."""
    flags = _flags(annotation)
    if flags.intersection(config.ignore):
        return None
    if config.label_source == "flags":
        labels = [i for i, name in config.classes.items() if name in flags]
        if not labels and config.skip_empty:
            return None
        if len(labels) != 1:
            raise ValueError(f"Expected one active class flag, got {sorted(flags)}")
        label = labels[0]
    else:
        positive = any(name in config.positive_labels for name, _ in _shapes(annotation, config, "polygon"))
        negative = config.classes[0] in flags
        if positive and negative:
            raise ValueError("Positive shape conflicts with a verified negative flag")
        if not positive and not negative:
            return None
        label = int(positive)
    return ClsAnnotation(labels=torch.tensor([label], dtype=torch.long))


def parse_det_annotation(annotation: dict[str, Any], config: DatasetConfig) -> DetAnnotation | None:
    """Convert rectangles or polygons to pixel-space XYXY boxes."""
    boxes, labels = [], []
    for name, points in _shapes(annotation, config, "rectangle"):
        if name in config.ignore:
            continue
        xs, ys = zip(*points)
        if min(xs) == max(xs) or min(ys) == max(ys):
            raise ValueError("Empty detection box")
        boxes.append([min(xs), min(ys), max(xs), max(ys)])
        labels.append(config.class_names.index(name))
    if not labels and config.skip_empty:
        return None
    return DetAnnotation(
        boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        labels=torch.tensor(labels, dtype=torch.long),
    )


def parse_keypoint_annotation(
    annotation: dict[str, Any], config: DatasetConfig,
) -> KeypointAnnotation | None:
    flags = _flags(annotation)
    if flags.intersection(config.ignore) or (config.required_flag and config.required_flag not in flags):
        return None
    points, labels = [], []
    for name, coords in _shapes(annotation, config, "point"):
        if name in config.ignore:
            continue
        points.append(coords[0])
        labels.append(config.class_names.index(name))
    if not points and config.skip_empty:
        return None
    return KeypointAnnotation(
        points=torch.tensor(points, dtype=torch.float32).reshape(-1, 2),
        labels=torch.tensor(labels, dtype=torch.long),
    )


def parse_polygons(annotation: dict[str, Any], config: DatasetConfig) -> PolygonMask | None:
    """Keep polygon coordinates until an individual mask is requested."""
    polygons, ignored = [], []
    for name, points in _shapes(annotation, config, "polygon"):
        if name in config.ignore:
            ignored.append((config.ignore_index, points))
        elif name in config.positive_labels:
            polygons.append((1, points))
        else:
            polygons.append((config.class_names.index(name), points))
    if config.skip_empty and not polygons:
        return None
    width, height = annotation["imageWidth"], annotation["imageHeight"]
    if not all(type(n) is int and n > 0 for n in (width, height)):
        raise ValueError("Invalid Labelme image dimensions")
    return PolygonMask(size=(width, height), polygons=polygons, ignored=ignored)


def _rasterize(source: PolygonMask) -> SegAnnotation:
    canvas = Image.new("I", source.size, 0)
    draw = ImageDraw.Draw(canvas)
    for label, points in (*source.polygons, *source.ignored):
        draw.polygon(points, fill=label)
    return SegAnnotation(
        mask=torch.from_numpy(np.array(canvas, dtype=np.int64)),
        labels=torch.tensor([label for label, _ in source.polygons], dtype=torch.long),
    )


def parse_seg_annotation(annotation: dict[str, Any], config: DatasetConfig) -> SegAnnotation | None:
    source = parse_polygons(annotation, config)
    return None if source is None else _rasterize(source)


class PolygonMasks(Sequence[SegAnnotation]):
    """Avoid keeping a full-resolution int64 mask per sample in memory."""

    def __init__(self, sources: Sequence[PolygonMask]) -> None:
        self.sources = sources

    def __len__(self) -> int:
        return len(self.sources)

    def subset(self, indices: Sequence[int]) -> "PolygonMasks":
        return PolygonMasks([self.sources[i] for i in indices])

    @overload
    def __getitem__(self, index: int) -> SegAnnotation: ...

    @overload
    def __getitem__(self, index: slice) -> list[SegAnnotation]: ...

    def __getitem__(self, index: int | slice) -> SegAnnotation | list[SegAnnotation]:
        if isinstance(index, slice):
            return [_rasterize(source) for source in self.sources[index]]
        return _rasterize(self.sources[index])
