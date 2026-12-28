"""Save training curves, classification reports and segmentation previews."""

import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import ConfusionMatrixDisplay
from torch import Tensor

from src.common.types import ClassificationResult, ClsTgt, FitResult
from src.data.dataset import ClsDataset, ImageDataset
from src.data.visualize import plot_sample, plot_waterfall, save_figure

__all__ = [
    "save_class_preview",
    "save_classification_plots",
    "save_sample_preview",
    "save_segmentation_plots",
    "save_training_curves",
]


def _save_plot(fig: Figure, path: Path) -> None:
    try:
        save_figure(fig, path)
    finally:
        plt.close(fig)


def save_class_preview(dataset: ClsDataset, path: Path, per_class: int = 4) -> None:
    """Preview the first few original images for each class."""
    by_class: dict[int, list[int]] = {}
    for i, (_, tgt) in enumerate(dataset.items):
        if not isinstance(tgt, ClsTgt):
            raise TypeError(f"Expected ClsTgt, got {type(tgt).__name__}")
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


def save_training_curves(result: FitResult, path: Path) -> None:
    """Show loss, validation metrics and learning rate at the start of each epoch."""
    history = result.history
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    axes[0].plot(epochs, [r["train_loss"] for r in history], ".-", label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in history], ".-", label="validation")
    axes[0].legend()
    for metric in history[0]["val_metrics"]:
        values = [r["val_metrics"][metric] for r in history]
        axes[1].plot(epochs, values, ".-", label=metric.split(".")[-1])
    axes[1].legend(fontsize=8)
    axes[2].plot(epochs, [r["lr"] for r in history], ".-")
    for ax, title in zip(axes, ("Loss", "Validation", "Learning rate")):
        ax.axvline(result.best_epoch, color="0.45", ls="--", lw=1)
        ax.set(title=title, xlabel="Epoch")
        if len(epochs) == 1:
            ax.set_xticks(epochs)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
    _save_plot(fig, path)


def save_classification_plots(
    result: ClassificationResult, dataset: ClsDataset, classes: Sequence[str], run_dir: Path
) -> None:
    """Use original images in the same order as the unshuffled evaluation loader."""
    truth, pred = result.targets, result.predictions
    matrix = ConfusionMatrixDisplay.from_predictions(
        truth.numpy(), pred.numpy(), labels=list(range(len(classes))),
        display_labels=list(classes), cmap="Blues", colorbar=False,
    )
    _save_plot(matrix.figure_, run_dir / "confusion_matrix.png")

    wrong = torch.where(pred != truth)[0]
    if not len(wrong):
        return
    confidence = result.probabilities.max(1).values
    indices = wrong[confidence[wrong].argsort(descending=True)[:8]].tolist()
    columns = min(4, len(indices))
    rows = math.ceil(len(indices) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(3.6 * columns, 3.6 * rows), squeeze=False, layout="constrained"
    )
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, i in zip(axes.flat, indices):
        title = f"{classes[int(truth[i])]} → {classes[int(pred[i])]} ({confidence[i]:.1%})"
        plot_sample(dataset.img[i], ax=ax, title=title)
    _save_plot(fig, run_dir / "errors.png")


def save_segmentation_plots(
    matrix: Tensor,
    classes: Sequence[str],
    images: Tensor,
    masks: Tensor,
    predictions: Tensor,
    run_dir: Path,
) -> None:
    """Show ignored pixels in gray and keep the same palette for both masks."""
    display = ConfusionMatrixDisplay(matrix.numpy(), display_labels=list(classes))
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set_title("Test Pixel Confusion Matrix")
    _save_plot(display.figure_, run_dir / "test_confusion_matrix.png")

    rows = min(6, len(images))
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows), squeeze=False, layout="constrained")
    colors = plt.get_cmap("viridis", len(classes)).with_extremes(under="gray", over="gray")
    for i, (image, truth, pred) in enumerate(axes):
        plot_sample(images[i], ax=image)
        for ax, mask in ((truth, masks[i]), (pred, predictions[i])):
            ax.imshow(mask, cmap=colors, vmin=0, vmax=len(classes) - 1, interpolation="nearest")
            ax.set_axis_off()
    for ax, title in zip(axes[0], ("Image", "Target", "Prediction"), strict=True):
        ax.set_title(title)
    _save_plot(fig, run_dir / "test_predictions.png")
