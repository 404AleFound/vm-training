"""Reproducible dataset splits and their CSV manifests."""

import math
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from itertools import repeat
from pathlib import Path
from random import Random

from sklearn.model_selection import train_test_split

from src.common.csv import write_csv
from src.common.types import IndexSplit
from src.data.dataset import ClsDataset, ImageDataset, SegDataset
from src.data.labelme import PolygonMasks

__all__ = ["sample_indices", "save_split_csv", "split_indices", "split_segmentation_dataset"]


def sample_indices(
    indices: Sequence[int],
    *,
    max_samples: int | None = None,
    labels: Sequence[int] | None = None,
    seed: int | Random = 6666,
) -> list[int]:
    """Sample without replacement. Labels are indexed by the original sample IDs.

    With labels, reserve at least one sample per observed class. A shared Random
    instance lets multiple subsets draw from the same reproducible stream.
    """
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")
    if max_samples is None or max_samples >= len(indices):
        return list(indices)
    rng = seed if isinstance(seed, Random) else Random(seed)
    if labels is None:
        return rng.sample(indices, max_samples)

    buckets: dict[int, list[int]] = defaultdict(list)
    for index in indices:
        buckets[labels[index]].append(index)
    if max_samples < len(buckets):
        raise ValueError("max_samples must cover every class")

    selected = []
    remaining = len(indices)
    for i, label in enumerate(sorted(buckets)):
        pool = buckets[label]
        slots = max_samples - len(selected)
        # Reserve one slot per remaining class and enough draws to fill the budget.
        minimum = max(1, slots - (remaining - len(pool)))
        maximum = min(len(pool), slots - (len(buckets) - i - 1))
        count = min(maximum, max(minimum, round(slots * len(pool) / remaining)))
        selected.extend(rng.sample(pool, count))
        remaining -= len(pool)
    rng.shuffle(selected)
    return selected


def split_indices(
    num_samples: int,
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    labels: Sequence[int] | None = None,
    groups: Sequence[int] | None = None,
    max_samples: int | None = None,
    seed: int = 6666,
) -> IndexSplit:
    """Return train, validation and test indices in the original dataset.

    Ratios apply to groups when supplied. Stratified groups must each have
    one label. The optional total sample cap is applied after splitting, so
    changing it cannot move a group from one subset to another.
    """
    if len(ratios) != 3 or min(ratios) <= 0 or not math.isclose(sum(ratios), 1.0):
        raise ValueError("Expected three positive split ratios summing to one")
    if labels is not None and len(labels) != num_samples:
        raise ValueError("Expected one label per sample")
    if groups is None:
        groups = range(num_samples)
    if len(groups) != num_samples:
        raise ValueError("Expected one group per sample")

    units = sorted(set(groups))
    unit_labels = {}
    if labels is not None:
        for group, label in zip(groups, labels):
            if unit_labels.setdefault(group, label) != label:
                raise ValueError(f"Stratification requires a single label for group {group}")

    _, val_ratio, test_ratio = ratios
    # Avoid rounding an exact number of groups up because e.g. 0.2 + 0.1 > 0.3.
    held_ratio = val_ratio + test_ratio
    held_count = math.ceil(round(len(units) * held_ratio, 10))
    test_count = math.ceil(round(held_count * test_ratio / held_ratio, 10))
    train, held = train_test_split(
        units, test_size=held_count, random_state=seed,
        stratify=[unit_labels[g] for g in units] if labels is not None else None,
    )
    val, test = train_test_split(
        held, test_size=test_count, random_state=seed,
        stratify=[unit_labels[g] for g in held] if labels is not None else None,
    )

    limits: list[int | None] = [None, None, None]
    if max_samples is not None and max_samples < num_samples:
        val_limit = int(max_samples * val_ratio)
        test_limit = int(max_samples * test_ratio)
        limits = [max_samples - val_limit - test_limit, val_limit, test_limit]

    rng = Random(seed)
    parts = []
    for subset, limit in zip((train, val, test), limits):
        selected = set(subset)
        indices = [i for i, group in enumerate(groups) if group in selected]
        parts.append(sample_indices(indices, max_samples=limit, labels=labels, seed=rng))
    return parts[0], parts[1], parts[2]


def split_segmentation_dataset(
    dataset: ImageDataset,
    *,
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, SegDataset]:
    """Stratify by polygon presence without rasterizing masks or reading images."""
    if not isinstance(dataset, SegDataset) or not isinstance(dataset.anns, PolygonMasks):
        raise ValueError("Expected a segmentation dataset with Labelme polygons")
    # Keeping stratification even for one label preserves the seeded split.
    labels = [int(bool(source.polygons)) for source in dataset.anns.sources]
    splits = split_indices(len(dataset), labels=labels, ratios=ratios, seed=seed)
    return dataset.subsets(splits)


def _split_rows(datasets: Mapping[str, ImageDataset]) -> Iterator[dict[str, str | int]]:
    for name, part in datasets.items():
        labels = part.labels if isinstance(part, ClsDataset) else repeat(None, len(part))
        for image, annotation, label in zip(part.image_paths, part.annotation_paths, labels, strict=True):
            row: dict[str, str | int] = {"split": name, "image": image, "annotation": annotation}
            if label is not None:
                row["label"] = label
            yield row


def save_split_csv(datasets: Mapping[str, ImageDataset], path: str | Path) -> None:
    """Write relative paths in subset order, including class IDs for classification."""
    write_csv(path, _split_rows(datasets))
