"""Save training curves, classification reports and segmentation previews."""

import logging
import math
import shutil
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import ConfusionMatrixDisplay
from torch import Tensor, nn
from torchview import draw_graph
from torchinfo import summary

from src.common.types import EvlEpSmry, TrnEpSmry
from src.data.dataset import ClsDataset, ImageDataset
from src.data.visualize import plot_sample, plot_waterfall, save_figure

__all__ = [
    "save_class_preview",
    "save_classification_plots",
    "save_model_graph",
    "save_model_summary",
    "save_sample_preview",
    "save_segmentation_plots",
    "save_training_curves",
]


def save_model_graph(model: nn.Module, inputs: Tensor, path: Path) -> None:
    """将模型计算图渲染为 PNG，未安装 Graphviz 时跳过。"""

    if shutil.which("dot") is None:
        logging.getLogger("vm_training").warning(
            "Skipping %s: Graphviz 'dot' is not on PATH.", path.name
        )
        return
    graph = draw_graph(
        model, input_data=inputs, device=inputs.device, mode="eval", depth=3
    )
    graph.visual_graph.render(
        filename=path.stem, directory=str(path.parent), format="png", cleanup=True
    )


def save_model_summary(model: nn.Module, inputs: Tensor, path: Path) -> None:
    """保存网络层级、输入输出尺寸、参数量和计算量估算。"""

    stats = summary(
        model,
        input_data=inputs,
        mode="eval",
        verbose=0,
        col_names=("input_size", "output_size", "num_params", "mult_adds"),
    )
    path.write_text(str(stats), encoding="utf-8")


def _save_plot(fig: Figure, path: Path) -> None:
    try:
        save_figure(fig, path)
    finally:
        plt.close(fig)


def save_class_preview(dataset: ClsDataset, path: Path, per_class: int = 4) -> None:
    """Preview the first few original images for each class."""
    by_class: dict[int, list[int]] = {}
    for i, (_, tgt) in enumerate(dataset.items):
        group = by_class.setdefault(int(tgt.label.item()), [])
        if len(group) < per_class:
            group.append(i)
    indices = [i for label in sorted(by_class) for i in by_class[label]]
    fig = plot_waterfall(dataset, indices=indices, columns=per_class)
    _save_plot(fig, path)


def save_sample_preview(
    dataset: ImageDataset, path: Path, *, limit: int = 9, columns: int = 3
) -> None:
    """Save a preview of the first annotated samples before augmentation."""
    indices = range(min(limit, len(dataset.items)))
    _save_plot(plot_waterfall(dataset, indices=indices, columns=columns), path)


def save_training_curves(
    history: Sequence[tuple[TrnEpSmry, EvlEpSmry]], path: Path
) -> None:
    """Show loss, scalar validation metrics and learning rate by epoch."""
    epochs = [train.epoch for train, _ in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    axes[0].plot(epochs, [train.loss for train, _ in history], ".-", label="train")
    axes[0].plot(epochs, [val.loss for _, val in history], ".-", label="validation")
    axes[0].legend()
    for name, value in vars(history[0][1].metrics).items():
        if isinstance(value, (float, int)):
            values = [getattr(val.metrics, name) for _, val in history]
            axes[1].plot(epochs, values, ".-", label=name)
    axes[1].legend(fontsize=8)
    axes[2].plot(epochs, [train.lr for train, _ in history], ".-")
    for ax, title in zip(axes, ("Loss", "Validation", "Learning rate")):
        ax.set(title=title, xlabel="Epoch")
        if len(epochs) == 1:
            ax.set_xticks(epochs)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
    _save_plot(fig, path)


def save_classification_plots(
    probabilities: Tensor, dataset: ClsDataset, run_dir: Path
) -> None:
    """Use original images in the same order as the unshuffled evaluation loader."""
    classes = dataset.classes
    truth = torch.stack([tgt.label for _, tgt in dataset.items])
    confidence, pred = probabilities.cpu().max(1)
    matrix = ConfusionMatrixDisplay.from_predictions(
        truth.numpy(),
        pred.numpy(),
        labels=list(range(len(classes))),
        display_labels=list(classes),
        cmap="Blues",
        colorbar=False,
    )
    _save_plot(matrix.figure_, run_dir / "confusion_matrix.png")

    wrong = torch.where(pred != truth)[0]
    if not len(wrong):
        return

    indices = wrong[confidence[wrong].argsort(descending=True)[:8]].tolist()
    columns = min(4, len(indices))
    rows = math.ceil(len(indices) / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.6 * columns, 3.6 * rows),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, i in zip(axes.flat, indices):
        title = (
            f"{classes[int(truth[i])]} → {classes[int(pred[i])]} ({confidence[i]:.1%})"
        )
        plot_sample(dataset.items[i][0].data, ax=ax, title=title)
    _save_plot(fig, run_dir / "errors.png")


def save_segmentation_plots(
    matrix: list[list[int]],
    classes: Sequence[str],
    images: Tensor,
    masks: Tensor,
    predictions: Tensor,
    run_dir: Path,
) -> None:
    """Show ignored pixels in gray and keep the same palette for both masks."""
    display = ConfusionMatrixDisplay(np.asarray(matrix), display_labels=list(classes))
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set_title("Test Pixel Confusion Matrix")
    _save_plot(display.figure_, run_dir / "test_confusion_matrix.png")

    rows = min(6, len(images))
    fig, axes = plt.subplots(
        rows, 3, figsize=(9, 3 * rows), squeeze=False, layout="constrained"
    )
    colors = plt.get_cmap("viridis", len(classes)).with_extremes(
        under="gray", over="gray"
    )
    for i, (image, truth, pred) in enumerate(axes):
        plot_sample(images[i], ax=image)
        for ax, mask in ((truth, masks[i]), (pred, predictions[i])):
            ax.imshow(
                mask,
                cmap=colors,
                vmin=0,
                vmax=len(classes) - 1,
                interpolation="nearest",
            )
            ax.set_axis_off()
    for ax, title in zip(axes[0], ("Image", "Target", "Prediction"), strict=True):
        ax.set_title(title)
    _save_plot(fig, run_dir / "test_predictions.png")
