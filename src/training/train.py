"""Train and evaluate image classification and semantic segmentation models.

author: Ale
date: 2026-12-26
"""

import logging
import math
from collections.abc import Callable, Iterable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from src.common.types import EvlEpSmry, TrnEpSmry

from .metrics import ClsMetrics, SSegMetrics


@torch.inference_mode()
def eval_one_epoch(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device,
    *,
    metric_cls: Callable[[], ClsMetrics | SSegMetrics],
) -> EvlEpSmry:
    """验证一轮，逐批传递预测和目标，按样本数汇总损失。"""
    model.eval()
    metrics = metric_cls()
    total_loss = 0.0
    count = batches = 0

    for images, targets in loader:
        targets = targets.to(device)
        outputs = model(images.to(device))
        loss = criterion(outputs, targets)
        metrics.update(model.postprocess(outputs), targets)

        total_loss += loss.item() * len(images)
        count += len(images)
        batches += 1

    return EvlEpSmry(
        loss=total_loss / count,
        metrics=metrics.compute(),
        num_samples=count,
        num_batches=batches,
    )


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
    step_losses: list[float] = []
    count = 0

    for images, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images.to(device))
        loss = criterion(outputs, targets.to(device))
        loss.backward()
        optimizer.step()

        # 单步损失统计
        step_loss = loss.item()
        total_loss += step_loss * len(images)
        step_losses.append(step_loss)
        count += len(images)

    return TrnEpSmry(
        epoch=epoch,
        lr=lr,
        loss=total_loss / count,
        step_losses=step_losses,
        num_samples=count,
        num_batches=len(step_losses),
    )


def fit(
    model: nn.Module,
    train_loader: Iterable[tuple[Tensor, Tensor]],
    val_loader: Iterable[tuple[Tensor, Tensor]],
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    epochs: int,
    monitor: str,
    metric_cls: Callable[[], ClsMetrics | SSegMetrics],
    output_dir: Path,
    scheduler: LRScheduler | ReduceLROnPlateau | None = None,
    patience: int | None = None,
) -> list[tuple[TrnEpSmry, EvlEpSmry]]:
    """按指定指标最大值选优，同分时保留较早轮次。"""
    if epochs < 1 or (patience is not None and patience < 1):
        raise ValueError("epochs and patience must be positive")

    logger = logging.getLogger("vm_training.fit")
    history: list[tuple[TrnEpSmry, EvlEpSmry]] = []
    best_score = -math.inf
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        # 一轮训练与验证
        train = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch=epoch
        )
        val = eval_one_epoch(
            model, val_loader, criterion, device, metric_cls=metric_cls
        )
        score = getattr(val.metrics, monitor)

        # 判断训练结果是否异常
        if val.loss is None or not all(
            map(math.isfinite, (train.loss, val.loss, score))
        ):
            raise ValueError(f"Invalid loss or selection metric at epoch {epoch}")

        # 更新学习率
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val.loss)
        elif scheduler is not None:
            scheduler.step()

        # 判断是否需要保存模型权重
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), output_dir / "best.pt")

        history.append((train, val))

        # 日志打印
        logger.info(
            "%d/%d | lr %.2e | train %.4f | val %.4f | score %.4f | best %d",
            epoch,
            epochs,
            train.lr,
            train.loss,
            val.loss,
            score,
            best_epoch,
        )

        # 判断早停
        if patience is not None and epoch - best_epoch >= patience:
            break

    torch.save(model.state_dict(), output_dir / "last.pt")
    return history
