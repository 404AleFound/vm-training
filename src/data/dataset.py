"""Image datasets for classification, detection, keypoints and segmentation.

author: Ale
date: 2026-12-25
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from pathlib import Path
from typing import Self, cast, overload

from PIL import Image as PILImage
from torch import Generator, Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor

from src.common.types import (
    Annotation,
    ClsAnnotation,
    DetAnnotation,
    Image,
    IndexSplit,
    KeypointAnnotation,
    Sample,
    SegAnnotation,
    SegTarget,
    Target,
)
from src.data.augment import INPUT_SIZE, build_preprocess
from src.data.labelme import PolygonMasks

__all__ = [
    'ClsDataset',
    'DetDataset',
    'ImageDataset',
    'ImageFiles',
    'KeypointDataset',
    'SegDataset',
    'build_loaders',
]


# -----------------------------------------------------------------------------------------
# Dataset classes
# -----------------------------------------------------------------------------------------

class ImageFiles(Sequence[Image]):
    """Read RGB tensors on demand in the supplied path order."""

    def __init__(self, paths: Sequence[str | Path]) -> None:
        self.paths = tuple(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def subset(self, indices: Sequence[int]) -> "ImageFiles":
        """Select paths in index order without decoding the images."""
        return ImageFiles([self.paths[i] for i in indices])

    @overload
    def __getitem__(self, index: int) -> Image: ...

    @overload
    def __getitem__(self, index: slice) -> list[Image]: ...

    def __getitem__(self, index: int | slice) -> Image | list[Image]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        with PILImage.open(self.paths[index]) as image:
            return pil_to_tensor(image.convert("RGB"))


def _xyxy_boxes(boxes: Tensor, img: Image) -> tv_tensors.BoundingBoxes:
    height, width = img.shape[-2:]
    # torchvision accepts these keywords in __new__, but Tensor.__init__ omits them.
    return tv_tensors.BoundingBoxes(  # pyright: ignore[reportCallIssue]
        boxes, format="XYXY", canvas_size=(height, width)
    )


class ImageDataset(Dataset, ABC):
    """Pair a sequence of RGB tensors with its annotations."""

    def __init__(
        self,
        imgs: Sequence[Image],
        anns: Sequence[Annotation],
        *,
        size: tuple[int, int] | None = None,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ) -> None:
        if len(imgs) != len(anns):
            raise ValueError("Expected one annotation per image.")
        self.img = imgs
        self.anns = anns
        self.name = type(self).__name__
        self.classes: tuple[str, ...] = ()
        self.sample_ids = tuple(f"{i + 1:06d}" for i in range(len(imgs)))
        self.image_paths: tuple[str, ...] = ()
        self.annotation_paths: tuple[str, ...] = ()

        self.transform = build_preprocess(size=size, mean=mean, std=std)

    def __len__(self) -> int:
        return len(self.img)

    def subset(self, indices: Sequence[int]) -> Self:
        """Keep the original IDs and paths, even after reordering."""
        dataset = copy(self)
        if isinstance(self.img, ImageFiles):
            dataset.img = self.img.subset(indices)
        else:
            dataset.img = [self.img[i] for i in indices]
        if isinstance(self.anns, PolygonMasks):
            dataset.anns = self.anns.subset(indices)
        else:
            dataset.anns = [self.anns[i] for i in indices]
        dataset.sample_ids = tuple(self.sample_ids[i] for i in indices)
        if self.image_paths:
            dataset.image_paths = tuple(self.image_paths[i] for i in indices)
            dataset.annotation_paths = tuple(self.annotation_paths[i] for i in indices)
        return dataset

    def subsets(self, splits: IndexSplit) -> dict[str, Self]:
        """Build the named subsets expected by build_loaders without decoding samples."""
        return {
            name: self.subset(indices)
            for name, indices in zip(("train", "val", "test"), splits, strict=True)
        }

    def summary(self) -> str:
        """Summarize metadata without decoding any images."""
        return f"{self.name} | {self.task()} | {len(self)} images | classes={self.classes}"

    def with_transform(self, transform: v2.Transform) -> Self:
        """Share samples and prepend augmentation without changing the original dataset."""
        dataset = copy(self)
        dataset.transform = v2.Compose([transform, self.transform])
        return dataset

    def _read(self, index: int) -> Sample:
        return self.img[index], self.anns[index]

    @abstractmethod
    def __getitem__(self, index: int) -> tuple[Tensor, Target]:
        """Return the image and a target dictionary with labels and optional boxes."""

    @abstractmethod
    def task(self) -> str:
        """Return the dataset task code."""


class ClsDataset(ImageDataset):
    """Image classification dataset."""

    @property
    def labels(self) -> list[int]:
        """Return one integer per image for single-label stratification."""
        return [int(ann["labels"].item()) for ann in self.anns]

    def __getitem__(self, index: int) -> tuple[Tensor, Target]:
        img, ann = self._read(index)
        img, cls = self.transform(tv_tensors.Image(img), cast(ClsAnnotation, ann).copy())
        return img, {"labels": cls["labels"]}

    def task(self) -> str:
        return "cls"


class DetDataset(ImageDataset):
    """Object detection dataset with pixel-space XYXY boxes."""

    def __getitem__(self, index: int) -> tuple[Tensor, Target]:
        img, ann = self._read(index)
        det = cast(DetAnnotation, ann).copy()
        det["boxes"] = _xyxy_boxes(det["boxes"], img)
        img, det = self.transform(tv_tensors.Image(img), det)
        return img, {"boxes": det["boxes"], "labels": det["labels"]}

    def task(self) -> str:
        return "det"


class KeypointDataset(ImageDataset):
    """Transform pixel coordinates with the same v2 geometry as the image."""

    def __getitem__(self, index: int) -> tuple[Tensor, Target]:
        img, ann = self._read(index)
        keypoints = cast(KeypointAnnotation, ann).copy()
        # torchvision 0.16 has no KeyPoints tensor. A zero-area box tracks XY.
        boxes = _xyxy_boxes(keypoints["points"].repeat(1, 2), img)
        img, boxes = self.transform(tv_tensors.Image(img), boxes)
        keypoints["points"] = boxes[:, :2]
        return img, keypoints

    def task(self) -> str:
        return "keypoint"


class SegDataset(ImageDataset):
    """Image segmentation dataset."""

    ignore_index: int = -100

    def __getitem__(self, index: int) -> tuple[Tensor, Target]:
        img, ann = self._read(index)
        seg = cast(SegAnnotation, ann).copy()
        seg["mask"] = tv_tensors.Mask(seg["mask"])
        if "boxes" in seg:
            seg["boxes"] = _xyxy_boxes(seg["boxes"], img)
        img, seg = self.transform(tv_tensors.Image(img), seg)
        mask = seg["mask"].long()
        target: SegTarget = {"labels": mask.masked_fill(mask == 255, self.ignore_index)}
        return img, target

    def task(self) -> str:
        return "seg"


def build_loaders(
    datasets: Mapping[str, ImageDataset],
    *,
    batch_size: int,
    num_workers: int = 0,
    size: int | tuple[int, int] | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    train_transform: v2.Transform | None = None,
    transform: Callable[[int, bool], v2.Transform] | None = None,
    generator: Generator | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build the selected transform for training and for shared validation/test use.

    Without a preset, train_transform is prepended to the shared preprocessing.
    Shallow copies keep the original datasets unchanged for sample previews.
    """
    train, val, test = (copy(datasets[name]) for name in ("train", "val", "test"))
    if transform is not None:
        if size is None:
            size = INPUT_SIZE
        if type(size) is not int or size < 1:
            raise ValueError("A transform preset requires a positive image size")
        if mean is not None or std is not None or train_transform is not None:
            raise ValueError("The transform preset already defines normalization and augmentation")
        train.transform = transform(size, True)
        val.transform = test.transform = transform(size, False)
    else:
        if size is not None or mean is not None or std is not None:
            preprocess = build_preprocess(size=size, mean=mean, std=std)
            train.transform = val.transform = test.transform = preprocess
        if train_transform is not None:
            train = train.with_transform(train_transform)
    return (
        DataLoader(train, batch_size=batch_size, num_workers=num_workers, shuffle=True, generator=generator),
        DataLoader(val, batch_size=batch_size, num_workers=num_workers),
        DataLoader(test, batch_size=batch_size, num_workers=num_workers),
    )
