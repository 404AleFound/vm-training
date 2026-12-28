"""Evaluate classification and semantic segmentation over a full dataset."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn

from src.common.types import EvlEpSmry

from .metrics import cls_metrics, sseg_metrics


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: Iterable[tuple[Tensor, Tensor]],
    device: torch.device,
    criterion: nn.Module | None = None,
    *,
    ignore_index: int = -100,
) -> EvlEpSmry:
    """分类收集全量分数，语义分割只累计有效像素的混淆矩阵。"""
    modes = [(module, module.training) for module in model.modules()]
    scores: list[Tensor] = []
    labels: list[Tensor] = []
    matrix = None
    total_loss = 0.0
    count = batches = 0
    model.eval()
    try:
        for images, targets in loader:
            logits = model(images.to(device))
            targets = targets.to(device)
            if criterion is not None:
                total_loss += criterion(logits, targets).item() * len(images)
            count += len(images)
            batches += 1
            if targets.ndim == 1:
                scores.append(logits.cpu())
                labels.append(targets.cpu())
            elif targets.ndim == 3:
                classes = logits.size(1)
                valid = targets != ignore_index
                indices = targets[valid] * classes + logits.argmax(1)[valid]
                if matrix is None:
                    matrix = targets.new_zeros((classes, classes))
                matrix += torch.bincount(indices, minlength=classes**2).reshape(classes, classes)
            else:
                raise ValueError("Expected class IDs [B] or masks [B,H,W]")
    finally:
        for module, training in modes:
            module.training = training

    if not count:
        raise ValueError("Empty evaluation loader")
    metrics = sseg_metrics(matrix) if matrix is not None else cls_metrics(torch.cat(scores), torch.cat(labels))
    return EvlEpSmry(total_loss / count if criterion is not None else None, metrics, count, batches)
