"""Image transforms selected by experiments. Only training uses random operations."""

from collections.abc import Sequence
from math import isfinite

import torch
from torchvision.transforms import v2

__all__ = ["INPUT_SIZE", "build_preprocess", "classification_transform", "segmentation_transform"]

INPUT_SIZE = 224


def build_preprocess(
    *,
    size: int | tuple[int, int] | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> v2.Compose:
    """Scale to float RGB, optionally resize and normalize, and unwrap TV tensors."""
    transforms: list[v2.Transform] = [v2.ToDtype(torch.float32, scale=True)]
    if size is not None:
        if isinstance(size, int):
            size = (size, size)
        if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
            raise ValueError("Expected a positive size or (height, width) pair.")
        transforms.append(v2.Resize(size, antialias=True))
    if (mean is None) != (std is None):
        raise ValueError("Provide mean and std together.")
    if mean is not None and std is not None:
        if len(mean) != 3 or len(std) != 3 or not all(map(isfinite, (*mean, *std))) or min(std) <= 0:
            raise ValueError("Expected three RGB means and three positive standard deviations.")
        transforms.append(v2.Normalize(mean, std))
    transforms.append(v2.ToPureTensor())
    return v2.Compose(transforms)


def classification_transform(size: int = INPUT_SIZE, training: bool = True) -> v2.Compose:
    """Horizontal flips for training and ImageNet normalization for every split."""
    preprocess = build_preprocess(
        size=size,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    if not training:
        return preprocess
    return v2.Compose([v2.RandomHorizontalFlip(p=0.5), preprocess])


def segmentation_transform(size: int = INPUT_SIZE, training: bool = True) -> v2.Compose:
    """Apply the same random geometry to the image and its mask."""
    if not training:
        return build_preprocess(size=size)
    shape = (size, size)
    return v2.Compose([
        v2.Resize(shape, antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.RandomApply([v2.ColorJitter(0.2, 0.2, 0.15, 0.02)], p=0.8),
        v2.RandomApply([v2.GaussianBlur(3, sigma=(0.2, 0.8))], p=0.2),
        v2.RandomAutocontrast(p=0.1),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomApply([
            v2.RandomResizedCrop(shape, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
        ], p=0.6),
        v2.RandomApply([
            v2.RandomRotation(5, interpolation=v2.InterpolationMode.BILINEAR),
        ], p=0.2),
        v2.ToPureTensor(),
    ])
