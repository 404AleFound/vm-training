"""Summarize class distributions in image dataset splits.

author: Ale
date: 2026-12-28
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from logging import Logger

from src.data.dataset import ClsDataset

__all__ = ["class_distribution", "summarize_distribution"]


def class_distribution(labels: Iterable[int]) -> dict[int, tuple[int, float]]:
    """统计类别数量和占比。"""
    counts = Counter(labels)
    total = counts.total()
    return {label: (count, count / total) for label, count in sorted(counts.items())}


def summarize_distribution(
    datasets: Mapping[str, ClsDataset],
    logger: Logger,
) -> dict[str, dict[int, tuple[int, float]]]:
    """从缓存目标统计子集类别分布，不触发增广。"""
    distribution = {}
    for name, part in datasets.items():
        stats = class_distribution(int(tgt.label.item()) for _, tgt in part.items)
        if not stats or (part.classes and set(stats) != set(range(len(part.classes)))):
            raise ValueError(f"{name} 类别覆盖不完整，实际类别 ID：{list(stats)}")
        distribution[name] = stats
        summary = " | ".join(
            f"{part.classes[i] if part.classes else i}={count} ({ratio:.1%})"
            for i, (count, ratio) in stats.items()
        )
        logger.info("%-5s | %d images | %s", name, len(part), summary)
    return distribution
