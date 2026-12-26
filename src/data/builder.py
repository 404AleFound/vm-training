"""Load a task YAML and pair images with annotations using their relative paths."""

import os
from pathlib import Path
from random import Random

from src.common.json import read_json
from src.common.types import Annotation, DatasetConfig, PolygonMask
from src.common.yaml import load_yaml_file
from src.data.dataset import ClsDataset, DetDataset, ImageDataset, ImageFiles, KeypointDataset, SegDataset
from src.data.labelme import (
    PolygonMasks,
    parse_cls_annotation,
    parse_det_annotation,
    parse_keypoint_annotation,
    parse_polygons,
)

__all__ = ["build_dataset", "discover_pairs", "load_dataset_config"]


def load_dataset_config(path: str | Path) -> DatasetConfig:
    """Resolve a relative root from the YAML file, independently of the working directory."""
    path = Path(path)
    data = load_yaml_file(path)
    for key in ("root", "images", "annotations"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"{path} requires a nonempty {key} path")
        data[key] = Path(data[key])
    data["root"] = (path.parent / data["root"]).resolve()
    for key in ("subdirs", "image_extensions", "ignore", "positive_labels"):
        if key not in data or (key == "subdirs" and data[key] is None):
            continue
        values = data[key]
        if not isinstance(values, list) or not all(isinstance(x, str) and x.strip() for x in values):
            raise ValueError(f"{key} must be a list of nonempty strings")
        data[key] = tuple(values)
    return DatasetConfig(**data)


def _files(folder: Path, recursive: bool, extensions: set[str]) -> list[Path]:
    """Use directory entries to avoid a separate stat call for every OneDrive file."""
    files = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if recursive and entry.is_dir(follow_symlinks=False):
                files.extend(_files(Path(entry.path), True, extensions))
            elif entry.is_file() and Path(entry.name).suffix.lower() in extensions:
                files.append(Path(entry.path))
    return files


def discover_pairs(config: DatasetConfig) -> list[tuple[Path, Path]]:
    """Return ordered absolute paths without decoding images or parsing annotations.

    Flat mode reads only files directly under images. Subdirectory mode skips
    those files and recursively scans all or selected directories instead.
    """
    images = config.root / config.images
    annotations = config.root / config.annotations
    for directory in (images, annotations):
        if not directory.is_dir():
            raise FileNotFoundError(directory)

    if not config.use_subdirs:
        folders = [images]
    elif config.subdirs is None:
        folders = sorted(p for p in images.iterdir() if p.is_dir())
    else:
        folders = [images / name for name in config.subdirs]
        for folder in folders:
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            if not folder.resolve().is_relative_to(images.resolve()):
                raise ValueError(f"Selected folder is outside the images directory: {folder}")

    extensions = {ext.lower() for ext in config.image_extensions}
    pairs = []
    seen = set()
    for folder in folders:
        for image in sorted(_files(folder, config.use_subdirs, extensions)):
            relative = image.relative_to(images).with_suffix(config.annotation_extension)
            if relative in seen:
                raise ValueError(f"Ambiguous image or overlapping subdirectories: {relative}")
            seen.add(relative)
            pairs.append((image, annotations / relative))
    if not pairs:
        raise ValueError(f"No images matched the configured directories under {images}")

    roots = [annotations / name for name in config.subdirs] if config.subdirs else [annotations]
    annotation_extensions = {config.annotation_extension.lower()}
    missing = seen.difference(
        p.relative_to(annotations)
        for root in roots
        for p in _files(root, config.use_subdirs, annotation_extensions)
    )
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing annotations, e.g. {annotations / min(missing)}")
    return pairs


def build_dataset(
    yaml_path: str | Path | DatasetConfig,
    *,
    max_samples: int | None = None,
    seed: int = 6666,
) -> ImageDataset:
    """Build a lazy image dataset. The limit counts accepted samples before splitting.

    A finite limit visits pairs in reproducibly shuffled order and stops parsing
    as soon as enough annotations pass the filters. None keeps directory order.
    """
    if max_samples is not None and (type(max_samples) is not int or max_samples <= 0):
        raise ValueError("max_samples must be a positive integer or None")
    config = yaml_path if isinstance(yaml_path, DatasetConfig) else load_dataset_config(yaml_path)
    pairs = discover_pairs(config)
    if max_samples is not None:
        Random(seed).shuffle(pairs)

    dataset_type, parse = {
        "cls": (ClsDataset, parse_cls_annotation),
        "det": (DetDataset, parse_det_annotation),
        "keypoint": (KeypointDataset, parse_keypoint_annotation),
        "seg": (SegDataset, parse_polygons),
    }[config.task]
    images: list[Path] = []
    paths: list[Path] = []
    annotations: list[Annotation] = []
    polygons: list[PolygonMask] = []
    for image, path in pairs:
        try:
            data = read_json(path)
            if not isinstance(data, dict):
                raise ValueError("Expected a Labelme object")
            ann = parse(data, config)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid annotation {path}: {exc}") from exc
        if ann is None:
            continue
        if isinstance(ann, PolygonMask):
            polygons.append(ann)
        else:
            annotations.append(ann)
        images.append(image)
        paths.append(path)
        if len(images) == max_samples:
            break
    if not images:
        raise ValueError(f"No valid samples for {config.name} under {config.root}")

    dataset = dataset_type(ImageFiles(images), PolygonMasks(polygons) if polygons else annotations)
    if isinstance(dataset, SegDataset):
        dataset.ignore_index = config.ignore_index
    dataset.name = config.name
    dataset.classes = config.class_names
    image_root = config.root / config.images
    dataset.sample_ids = tuple(p.relative_to(image_root).with_suffix("").as_posix() for p in images)
    dataset.image_paths = tuple(p.relative_to(config.root).as_posix() for p in images)
    dataset.annotation_paths = tuple(p.relative_to(config.root).as_posix() for p in paths)
    return dataset
