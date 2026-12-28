"""Split cached image datasets into reproducible train, validation and test subsets.

author: Ale
date: 2026-12-28
"""

import math
from copy import copy
from typing import TypeVar, cast

from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from src.data.dataset import (
    ClsDataset,
    DetDataset,
    ImageDataset,
    KeypointDataset,
    SSegDataset,
)

__all__ = ["split_dataset"]

_D = TypeVar("_D", bound=ImageDataset)


def split_dataset(
    dataset: _D,
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 6666,
    max_samples: int | None = None,
    stratify: bool = True,
) -> dict[str, _D]:
    """先按总量无放回采样，再划分共享缓存的训练、验证和测试集。"""
    if len(ratios) != 3 or min(ratios) <= 0 or not math.isclose(sum(ratios), 1.0):
        raise ValueError("划分比例必须为三个正数且总和为 1")
    if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
        raise ValueError("max_samples 必须为正整数或 None")
    if len(set(dataset.sample_ids)) != len(dataset):
        raise ValueError("样本 ID 重复或数量与数据集不符")

    labels: list[int] | None = None
    if stratify:
        if isinstance(dataset, ClsDataset):
            labels = [int(tgt.label.item()) for _, tgt in dataset.items]
        elif isinstance(dataset, (DetDataset, KeypointDataset)):
            labels = [int(len(tgt.labels) > 0) for _, tgt in dataset.items]
        elif isinstance(dataset, SSegDataset):
            labels = [
                int(((tgt.mask != 0) & (tgt.mask != dataset.ignore_index)).any().item())
                for _, tgt in dataset.items
            ]
        else:
            raise TypeError(f"{type(dataset).__name__} 不支持自动分层")

    indices = list(range(len(dataset)))
    if max_samples is not None and max_samples < len(indices):
        indices = cast(
            list[int],
            resample(
                indices,
                replace=False,
                n_samples=max_samples,
                random_state=seed,
                stratify=labels,
            ),
        )

    _, val_ratio, test_ratio = ratios
    held_ratio = val_ratio + test_ratio
    # 消除浮点误差，避免 0.2 + 0.1 使留出集多取一个样本。
    held_count = math.ceil(round(len(indices) * held_ratio, 10))
    test_count = math.ceil(round(held_count * test_ratio / held_ratio, 10))
    train, held = train_test_split(
        indices,
        test_size=held_count,
        random_state=seed,
        stratify=[labels[i] for i in indices] if labels is not None else None,
    )
    val, test = train_test_split(
        held,
        test_size=test_count,
        random_state=seed,
        stratify=[labels[i] for i in held] if labels is not None else None,
    )

    parts: dict[str, _D] = {}
    for name, selected in zip(
        ("train", "val", "test"), (train, val, test), strict=True
    ):
        if labels is not None and {labels[i] for i in selected} != set(labels):
            raise ValueError(f"{name} 无法覆盖全部分层类别，请调整样本上限或划分比例")
        part = copy(dataset)
        part.items = [dataset.items[i] for i in selected]
        part.sample_ids = tuple(dataset.sample_ids[i] for i in selected)
        parts[name] = part
    return parts
