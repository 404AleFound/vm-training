"""Image transforms selected by experiments. Only training uses random operations."""

import torch
from torchvision.transforms import v2

__all__ = [
    "cls_augment",
    "preprocess",
    "seg_augment",
]

# 通用预处理
preprocess = v2.Compose(
    [
        v2.Resize((224, 224), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
    ]
)

# 分类增广
cls_augment = v2.Compose(
    [
        v2.RandomHorizontalFlip(p=0.5),
        v2.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ]
)

# 分割增广
seg_augment = v2.Compose(
    [
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomApply([v2.ColorJitter(0.2, 0.2, 0.15, 0.02)], p=0.8),
        v2.RandomApply([v2.GaussianBlur(3, sigma=(0.2, 0.8))], p=0.2),
        v2.RandomAutocontrast(p=0.1),
        v2.RandomApply(
            [
                v2.RandomResizedCrop(
                    (224, 224),
                    scale=(0.8, 1.0),
                    ratio=(0.9, 1.1),
                    antialias=True,
                ),
            ],
            p=0.6,
        ),
        v2.RandomApply(
            [
                v2.RandomRotation(
                    degrees=(-5, 5), interpolation=v2.InterpolationMode.BILINEAR
                ),
            ],
            p=0.2,
        ),
    ]
)
