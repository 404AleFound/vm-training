"""Training loops with interchangeable batch, loss and evaluation strategies."""

import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from src.common.json import write_json
from src.common.logging import get_logger
from src.common.types import (
    BatchResult,
    BatchStep,
    EpochRecord,
    EpochResult,
    Evaluator,
    FitResult,
    LossFunction,
    MetricFunction,
    SchedulerStep,
)
from src.common.utils import has_duplicates
from src.training.checkpoint import save_checkpoint
from src.training.eval import evaluate


def _tensor_step(
    model: nn.Module, images: Tensor, labels: Tensor, criterion: LossFunction
) -> BatchResult:
    logits = model(images)
    return BatchResult(criterion(logits, labels), logits.detach(), labels, len(images))


def cls_batch_step(
    model: nn.Module, batch: Any, criterion: LossFunction, device: torch.device
) -> BatchResult:
    """Single-label classification with one class ID per image."""
    imgs, targets = batch
    labels = targets["labels"].to(device).reshape(len(imgs))
    return _tensor_step(model, imgs.to(device), labels, criterion)


def seg_batch_step(
    model: nn.Module, batch: Any, criterion: LossFunction, device: torch.device
) -> BatchResult:
    """Semantic segmentation with per-pixel class IDs."""
    imgs, targets = batch
    return _tensor_step(model, imgs.to(device), targets["labels"].to(device), criterion)


def det_batch_step(
    model: nn.Module, batch: Any, criterion: LossFunction, device: torch.device
) -> BatchResult:
    """Detection with a collate function that keeps one target dict per image."""
    imgs, targets = batch
    imgs = [img.to(device) for img in imgs]
    targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
    predictions = model(imgs)
    loss = criterion(predictions, targets)
    return BatchResult(loss, predictions, targets, len(imgs))


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable,
    optimizer: Optimizer,
    criterion: LossFunction,
    device: torch.device,
    *,
    batch_step: BatchStep,
    scheduler: LRScheduler | None = None,
    scheduler_step: SchedulerStep = "epoch",
) -> EpochResult:
    """Train once over the loader. The caller places the model on the device.

    The loss must be a batch mean. Step metric-based schedulers after validation.
    """
    if isinstance(scheduler, ReduceLROnPlateau):
        raise TypeError("Call ReduceLROnPlateau.step(val_loss) after validation.")
    if scheduler_step not in ("batch", "epoch"):
        raise ValueError("Expected scheduler_step to be 'batch' or 'epoch'.")

    model.train()
    total_loss = 0.0
    num_samples = 0
    num_batches = 0

    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        result = batch_step(model, batch, criterion, device)
        result.loss.backward()
        optimizer.step()

        if scheduler is not None and scheduler_step == "batch":
            scheduler.step()

        total_loss += result.loss.item() * result.batch_size
        num_samples += result.batch_size
        num_batches += 1

    if num_samples == 0:
        raise ValueError("The dataloader produced no samples.")
    if scheduler is not None and scheduler_step == "epoch":
        scheduler.step()

    return EpochResult(
        loss=total_loss / num_samples,
        metrics={},
        num_samples=num_samples,
        num_batches=num_batches,
    )


def fit(
    model: nn.Module,
    train_loader: Iterable,
    val_loader: Iterable,
    *,
    epochs: int,
    device: torch.device,
    optimizer: Optimizer,
    criterion: LossFunction,
    batch_step: BatchStep,
    evaluator: Evaluator,
    metrics: Sequence[MetricFunction],
    monitor: str,
    run_dir: Path,
    scheduler: LRScheduler | ReduceLROnPlateau | None = None,
    scheduler_step: SchedulerStep = "epoch",
    early_stop_patience: int | None = None,
) -> FitResult:
    """Maximize a validation metric, breaking ties by lower validation loss.

    The caller places the model and loss on the device. The model retains the
    last epoch's weights. Load the returned checkpoint for final evaluation.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if early_stop_patience is not None and early_stop_patience < 1:
        raise ValueError("early_stop_patience must be positive")
    names = [metric.get_name() for metric in metrics]
    if monitor not in names or has_duplicates(names):
        raise ValueError(f"Expected unique metrics including {monitor!r}, got {names}")
    plateau = isinstance(scheduler, ReduceLROnPlateau)
    if plateau and scheduler_step != "epoch":
        raise ValueError("ReduceLROnPlateau requires validation at the end of each epoch")

    run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("fit")
    best_path = run_dir / "best.pth"
    best_key = (-math.inf, -math.inf)
    best_epoch = 0
    history: list[EpochRecord] = []
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            batch_step=batch_step,
            scheduler=None if plateau else scheduler,
            scheduler_step=scheduler_step,
        )
        val = evaluate(
            model, val_loader, device, evaluator=evaluator, metrics=metrics, criterion=criterion
        )
        if val.loss is None or not all(map(math.isfinite, (train.loss, val.loss, *val.metrics.values()))):
            raise ValueError(f"Non-finite or missing loss or metric at epoch {epoch}")
        if plateau:
            scheduler.step(val.loss)

        score = val.metrics[monitor]
        key = (score, -val.loss)
        if key > best_key:
            best_key, best_epoch = key, epoch
            save_checkpoint(model, best_path)
        history.append({
            "epoch": epoch, "lr": lr, "train_loss": train.loss, "val_loss": val.loss,
            "val_metrics": val.metrics,
        })
        write_json(run_dir / "history.json", history)
        logger.info(
            "%d/%d | lr %.2e | train %.4f | val %.4f | %s %.4f | best %d",
            epoch, epochs, lr, train.loss, val.loss, monitor, score, best_epoch,
        )
        if early_stop_patience is not None and epoch - best_epoch >= early_stop_patience:
            logger.info("Early stopping after %d epochs without improvement", early_stop_patience)
            break
    return FitResult(history, best_epoch, best_path)
