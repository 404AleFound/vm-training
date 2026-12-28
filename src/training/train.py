"""Train classification and semantic segmentation models on tensor batches."""

import logging
import math
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from src.common.types import ClsMtrcs, EvlEpSmry, SSegMtrcs, TrnEpSmry

from .checkpoint import save_checkpoint
from .eval import evaluate


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    epoch: int = 1,
) -> TrnEpSmry:
    """按实际图像数加权汇总各批次平均损失。"""
    model.train()
    lr = optimizer.param_groups[0]["lr"]
    total_loss = 0.0
    count = batches = 0
    for images, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(images.to(device))
        loss = criterion(logits, targets.to(device))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
        count += len(images)
        batches += 1
    if not count:
        raise ValueError("Empty training loader")
    return TrnEpSmry(epoch, lr, total_loss / count, count, batches)


def fit(
    model: nn.Module,
    train_loader: Iterable[tuple[Tensor, Tensor]],
    val_loader: Iterable[tuple[Tensor, Tensor]],
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    epochs: int,
    output_dir: str | Path,
    scheduler: LRScheduler | ReduceLROnPlateau | None = None,
    patience: int | None = None,
    ignore_index: int = -100,
) -> list[tuple[TrnEpSmry, EvlEpSmry]]:
    """按分类宏 F1 或分割前景 IoU 选优，同分时优先较低验证损失。"""
    if epochs < 1 or (patience is not None and patience < 1):
        raise ValueError("epochs and patience must be positive")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("vm_training.fit")
    history: list[tuple[TrnEpSmry, EvlEpSmry]] = []
    best_key = (-math.inf, -math.inf)
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        train = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch=epoch)
        val = evaluate(model, val_loader, device, criterion, ignore_index=ignore_index)
        if isinstance(val.metrics, ClsMtrcs):
            score = val.metrics.macro_f1
        elif isinstance(val.metrics, SSegMtrcs):
            score = val.metrics.foreground_iou
        else:
            raise TypeError(type(val.metrics).__name__)
        if val.loss is None or not all(map(math.isfinite, (train.loss, val.loss, score))):
            raise ValueError(f"Invalid loss or selection metric at epoch {epoch}")
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val.loss)
        elif scheduler is not None:
            scheduler.step()

        key = (score, -val.loss)
        if key > best_key:
            best_key, best_epoch = key, epoch
            save_checkpoint(model, directory / "best.pt")
        save_checkpoint(model, directory / "last.pt")
        history.append((train, val))
        logger.info(
            "%d/%d | lr %.2e | train %.4f | val %.4f | score %.4f | best %d",
            epoch, epochs, train.lr, train.loss, val.loss, score, best_epoch,
        )
        if patience is not None and epoch - best_epoch >= patience:
            break
    return history
