"""Visualize images, annotated samples and datasets."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from torch import Tensor

from src.common.types import ClsTgt, DetTgt, ISegTgt, KeypointTgt, SSegTgt, Tgt

from .dataset import ImageDataset

__all__ = [
    "plot_annotated_sample",
    "plot_sample",
    "plot_waterfall",
    "save_figure",
]


# -----------------------------------------------------------------------------------------
# Common utilities
# -----------------------------------------------------------------------------------------

_COLORS = colormaps["tab20"]


def _class_color(label_id: int) -> tuple[float, float, float]:
    """Map a label ID to an RGB color in the shared cyclic palette."""
    return _COLORS(label_id % _COLORS.N)[:3]


# -----------------------------------------------------------------------------------------
# Annotation drawing
# -----------------------------------------------------------------------------------------


def _draw_cls_ann(ax: Axes, tgt: ClsTgt) -> None:
    """Draw the numeric label ID on the image."""
    ax.text(
        0.02,
        0.97,
        str(tgt.label.item()),
        transform=ax.transAxes,
        va="top",
        color="white",
        bbox={"facecolor": "black", "alpha": 0.7, "edgecolor": "none"},
    )


def _draw_det_ann(ax: Axes, boxes: Tensor, labels: Tensor) -> None:
    """Draw each XYXY detection box with its numeric label ID."""
    for box, label in zip(boxes.tolist(), labels.tolist()):
        x1, y1, x2, y2 = box
        color = _class_color(label)
        ax.add_patch(
            Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1.5
            )
        )
        ax.text(
            x1,
            y1,
            str(label),
            va="top",
            color="white",
            clip_on=True,
            bbox={"facecolor": "black", "edgecolor": color, "pad": 1},
        )


def _draw_seg_ann(
    ax: Axes,
    tgt: SSegTgt | ISegTgt,
    *,
    alpha: float = 0.5,
) -> None:
    """Overlay foreground pixels and optional boxes, leaving ignored pixels clear."""
    if isinstance(tgt, SSegTgt):
        mask = tgt.mask.detach().cpu().numpy()
        regions = (
            (int(k), mask == k) for k in np.unique(mask) if k not in (0, 255, -100)
        )
    else:
        mask = tgt.masks.detach().cpu().numpy()
        regions = zip(tgt.labels.tolist(), mask)
    height, width = mask.shape[-2:]
    if (height, width) != ax.images[-1].get_size():
        raise ValueError("The mask and image must have the same size.")

    overlay = np.zeros((height, width, 4), dtype=np.float32)
    for label, region in regions:
        color = _class_color(label)
        overlay[region] = (*color, alpha)
        if min(height, width) > 1:
            edge = ax.contour(
                region, levels=[0.5], colors=[color], linewidths=0.8, origin="lower"
            )
            edge.set_path_effects([withStroke(linewidth=1.7, foreground="#102034aa")])

    ax.imshow(overlay, extent=(0, width, height, 0), interpolation="nearest")
    if isinstance(tgt, ISegTgt) and tgt.boxes is not None:
        _draw_det_ann(ax, tgt.boxes, tgt.labels)


# -----------------------------------------------------------------------------------------
# Sample visualization
# -----------------------------------------------------------------------------------------


def plot_sample(
    img: Tensor,
    *,
    ax: Axes | None = None,
    title: str | None = None,
) -> Figure:
    """Plot a single RGB image and return the containing figure."""
    if ax is None:
        _, ax = plt.subplots()
    rgb = img.detach().cpu().permute(1, 2, 0).numpy()
    height, width = rgb.shape[:2]
    ax.imshow(rgb, extent=(0, width, height, 0))
    ax.set_autoscale_on(False)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    figure = ax.get_figure(root=True)
    if figure is None:
        raise ValueError("The axes must belong to a figure.")
    return figure


def plot_annotated_sample(
    sample: tuple[Tensor, Tgt],
    *,
    ax: Axes | None = None,
    title: str | None = None,
    alpha: float = 0.5,
) -> Figure:
    """Plot the original sample annotations and return the containing figure."""
    img, tgt = sample
    if ax is None:
        _, ax = plt.subplots()
    fig = plot_sample(img, ax=ax, title=title)
    if isinstance(tgt, ClsTgt):
        _draw_cls_ann(ax, tgt)
    elif isinstance(tgt, DetTgt):
        _draw_det_ann(ax, tgt.boxes, tgt.labels)
    elif isinstance(tgt, (SSegTgt, ISegTgt)):
        _draw_seg_ann(ax, tgt, alpha=alpha)
    elif isinstance(tgt, KeypointTgt):
        x, y = tgt.points.detach().cpu().numpy().T
        ax.scatter(x, y, marker="+", s=120, color="yellow")
    return fig


# -----------------------------------------------------------------------------------------
# Waterfall visualization
# -----------------------------------------------------------------------------------------


def plot_waterfall(
    dataset: ImageDataset,
    *,
    indices: Sequence[int] | None = None,
    columns: int = 4,
    annotated: bool = True,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Place each sample in the shortest column and draw its original annotation."""
    if indices is None:
        indices = range(len(dataset.items))
    columns = min(columns, len(indices))
    if columns < 1:
        raise ValueError("Select at least one sample and one column.")

    # Measure each tile in units of one column width.
    gap = 0.012
    heights = [0.0] * columns
    tiles = []
    for i in indices:
        image, tgt = dataset.items[i]
        img = image.data
        tile_height = img.shape[1] / img.shape[2]
        column = heights.index(min(heights))
        tiles.append((img, tgt, column, heights[column], tile_height))
        heights[column] += tile_height + gap

    width = columns + (columns - 1) * gap
    height = max(heights) - gap
    fig = plt.figure(figsize=figsize or (3 * width, 3 * height))
    fig_w, fig_h = fig.get_size_inches()
    scale = min(fig_w / width, fig_h / height)
    unit_x, unit_y = scale / fig_w, scale / fig_h
    x0, y0 = (1 - width * unit_x) / 2, (1 - height * unit_y) / 2
    for img, tgt, column, top, h in tiles:
        left = x0 + column * (1 + gap) * unit_x
        bottom = 1 - y0 - (top + h) * unit_y
        ax = fig.add_axes((left, bottom, unit_x, h * unit_y))
        if annotated:
            plot_annotated_sample((img, tgt), ax=ax)
        else:
            plot_sample(img, ax=ax)
    return fig


def save_figure(fig: Figure, path: str | Path, *, dpi: int = 150) -> None:
    """Save the plotted images without extra margins."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
