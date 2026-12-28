"""Image datasets for classification, detection, keypoints and segmentation.

author: Ale
date: 2026-12-25
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import copy
from typing import Generic, TypeVar

import torch
from PIL import Image, ImageDraw
from torch import Generator, Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor

from src.common.types import (
    ClsAnn,
    ClsTgt,
    DetAnn,
    DetTgt,
    Img,
    KeypointAnn,
    KeypointTgt,
    Smpl,
    SSegAnn,
    SSegTgt,
    Tgt,
)
from src.data.augment import preprocess

__all__ = [
    "ClsDataset",
    "DetDataset",
    "ImageDataset",
    "KeypointDataset",
    "SSegDataset",
    "build_loaders",
    "collate_fn",
]


_T = TypeVar("_T", bound=Tgt)


class ImageDataset(Dataset, ABC, Generic[_T]):
    """缓存未增广的图像与训练目标。"""

    def __init__(self, samples: Sequence[Smpl]) -> None:
        self.sample_ids = tuple(sample.id for sample in samples)
        self.items: list[tuple[Img, _T]] = []
        self.classes: tuple[str, ...] = ()
        self.transform: v2.Transform | None = None

    def __len__(self) -> int:
        return len(self.items)

    @abstractmethod
    def __getitem__(self, index: int) -> tuple[Img, _T]:
        """返回图像和任务目标。"""

    @abstractmethod
    def task(self) -> str:
        """返回任务标识。"""


class ClsDataset(ImageDataset[ClsTgt]):
    """图像分类。"""

    def __init__(self, samples: Sequence[Smpl]) -> None:
        super().__init__(samples)
        for sample in samples:
            ann = sample.anno
            if not isinstance(ann, ClsAnn):
                raise TypeError(
                    f"{sample.id}: expected ClsAnn, got {type(ann).__name__}"
                )
            tgt = ClsTgt(torch.tensor(ann.label, dtype=torch.long))
            self.items.append((sample.img, tgt))

    def __getitem__(self, index: int) -> tuple[Img, ClsTgt]:
        img, tgt = self.items[index]
        if self.transform is not None:
            img = Img(self.transform(img.data))
        return img, tgt

    def task(self) -> str:
        return "cls"


class DetDataset(ImageDataset[DetTgt]):
    """目标检测，边界框采用 XYXY 像素坐标。"""

    def __init__(self, samples: Sequence[Smpl]) -> None:
        super().__init__(samples)
        for sample in samples:
            ann = sample.anno
            if not isinstance(ann, DetAnn):
                raise TypeError(
                    f"{sample.id}: expected DetAnn, got {type(ann).__name__}"
                )
            labels = torch.tensor(ann.labels, dtype=torch.long)
            boxes = torch.tensor(
                [
                    [b.top_left.x, b.top_left.y, b.bottom_right.x, b.bottom_right.y]
                    for b in ann.boxes
                ],
                dtype=torch.float32,
            ).reshape(-1, 4)
            keep = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            self.items.append((sample.img, DetTgt(labels[keep], boxes[keep])))

    def __getitem__(self, index: int) -> tuple[Img, DetTgt]:
        img, tgt = self.items[index]
        if self.transform is None:
            return img, tgt
        height, width = img.data.shape[-2:]
        boxes = tv_tensors.BoundingBoxes(  # pyright: ignore[reportCallIssue]
            tgt.boxes, format="XYXY", canvas_size=(height, width)
        )
        data, boxes = self.transform(tv_tensors.Image(img.data), boxes)
        keep = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        return Img(data), DetTgt(tgt.labels[keep], boxes[keep])

    def task(self) -> str:
        return "det"


class KeypointDataset(ImageDataset[KeypointTgt]):
    """关键点与图像同步变换。"""

    def __init__(self, samples: Sequence[Smpl]) -> None:
        super().__init__(samples)
        for sample in samples:
            ann = sample.anno
            if not isinstance(ann, KeypointAnn):
                raise TypeError(
                    f"{sample.id}: expected KeypointAnn, got {type(ann).__name__}"
                )
            labels = torch.tensor(ann.labels, dtype=torch.long)
            points = torch.tensor(
                [(p.x, p.y) for p in ann.points], dtype=torch.float32
            ).reshape(-1, 2)
            self.items.append((sample.img, KeypointTgt(labels, points)))

    def __getitem__(self, index: int) -> tuple[Img, KeypointTgt]:
        img, tgt = self.items[index]
        if self.transform is None:
            return img, tgt
        # torchvision 0.16 没有 KeyPoints，用零面积框同步变换坐标。
        height, width = img.data.shape[-2:]
        boxes = tv_tensors.BoundingBoxes(  # pyright: ignore[reportCallIssue]
            tgt.points.repeat(1, 2), format="XYXY", canvas_size=(height, width)
        )
        data, boxes = self.transform(tv_tensors.Image(img.data), boxes)
        return Img(data), KeypointTgt(tgt.labels, boxes[:, :2])

    def task(self) -> str:
        return "keypoint"


class SSegDataset(ImageDataset[SSegTgt]):
    """语义分割，忽略区域优先于类别区域。"""

    def __init__(self, samples: Sequence[Smpl], ignore_index: int = -100) -> None:
        super().__init__(samples)
        self.ignore_index = ignore_index
        for sample in samples:
            ann = sample.anno
            if not isinstance(ann, SSegAnn):
                raise TypeError(
                    f"{sample.id}: expected SSegAnn, got {type(ann).__name__}"
                )
            height, width = sample.img.data.shape[-2:]
            canvas = Image.new("I", (width, height))
            draw = ImageDraw.Draw(canvas)
            for polygon, label in zip(ann.polygons, ann.labels, strict=True):
                draw.polygon([(p.x, p.y) for p in polygon.points], fill=label)
            for polygon in ann.ignored:
                draw.polygon([(p.x, p.y) for p in polygon.points], fill=ignore_index)
            tgt = SSegTgt(pil_to_tensor(canvas)[0].long())
            self.items.append((sample.img, tgt))

    def __getitem__(self, index: int) -> tuple[Img, SSegTgt]:
        img, tgt = self.items[index]
        if self.transform is None:
            return img, tgt
        data, mask = self.transform(
            tv_tensors.Image(img.data), tv_tensors.Mask(tgt.mask)
        )
        return Img(data), SSegTgt(mask.long())

    def task(self) -> str:
        return "sseg"


def collate_fn(
    batch: Sequence[tuple[Img, Tgt]],
) -> tuple[Tensor, Tensor] | tuple[list[Tensor], tuple[Tgt, ...]]:
    """按目标类型组批，检测和关键点保留每张图的变长目标。"""
    imgs, tgts = zip(*batch, strict=True)
    images = [img.data for img in imgs]
    if isinstance(tgts[0], ClsTgt):
        return torch.stack(images), torch.stack([tgt.label for tgt in tgts])
    if isinstance(tgts[0], SSegTgt):
        return torch.stack(images), torch.stack([tgt.mask for tgt in tgts])
    return images, tgts


def build_loaders(
    datasets: Mapping[str, ImageDataset],
    *,
    batch_size: int,
    num_workers: int = 0,
    train_transform: v2.Transform = preprocess,
    eval_transform: v2.Transform = preprocess,
    generator: Generator | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train, val, test = (copy(datasets[name]) for name in ("train", "val", "test"))
    train.transform = train_transform
    val.transform = test.transform = eval_transform
    return (
        DataLoader(
            train,
            batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
            collate_fn=collate_fn,
        ),
        DataLoader(val, batch_size, num_workers=num_workers, collate_fn=collate_fn),
        DataLoader(test, batch_size, num_workers=num_workers, collate_fn=collate_fn),
    )
