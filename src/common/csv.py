"""CSV files with named columns and UTF-8 BOM support."""

import csv
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

__all__ = ["read_csv", "write_csv"]


def read_csv(path: str | Path) -> Iterator[dict[str, str]]:
    """Stream rows in file order, leaving field conversion to the caller."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, object]],
    *,
    fieldnames: Sequence[str] | None = None,
) -> None:
    """Write mappings in the first row's key order, or use explicit columns."""
    iterator = iter(rows)
    first = next(iterator, None)
    if fieldnames is None:
        if first is None:
            raise ValueError("Supply fieldnames to write an empty CSV")
        fieldnames = list(first)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
        writer.writerows(iterator)
