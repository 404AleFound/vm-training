"""Dataset statistics."""

from collections import Counter
from collections.abc import Iterable, Sequence
from logging import Logger

from src.common.types import ClassStats, IndexSplit

__all__ = ["class_distribution", "summarize_distribution"]


def class_distribution(labels: Iterable[int]) -> dict[int, ClassStats]:
    """Return the count and fraction of samples for every observed class."""
    counts = Counter(labels)
    total = counts.total()
    return {label: ClassStats(count, count / total) for label, count in sorted(counts.items())}


def summarize_distribution(
    labels: Sequence[int],
    splits: IndexSplit,
    classes: Sequence[str],
    logger: Logger,
) -> dict[str, dict[int, ClassStats]]:
    """Check class coverage and log counts and ratios for each split."""
    distribution = {}
    for name, indices in zip(("train", "val", "test"), splits):
        stats = class_distribution(labels[i] for i in indices)
        if set(stats) != set(range(len(classes))):
            raise ValueError(f"{name} expected classes {list(classes)}, found IDs {list(stats)}")
        distribution[name] = stats
        summary = " | ".join(
            f"{classes[i]}={s.count} ({s.ratio:.1%})" for i, s in stats.items()
        )
        logger.info("%-5s | %d images | %s", name, len(indices), summary)
    return distribution
