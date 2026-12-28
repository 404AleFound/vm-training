"""Compute dataset-level classification, semantic segmentation and detection metrics.

author: Ale
date: 2026-12-26
"""

from collections.abc import Sequence

import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torchvision.ops import box_iou

from src.common.types import (
    ClsMtrcs,
    ClsPred,
    ClsTgt,
    DetMtrcs,
    DetPred,
    DetTgt,
    SSegMtrcs,
    SSegPred,
    SSegTgt,
)

__all__ = ["ClsMetrics", "DetMetrics", "SSegMetrics"]


def _confusion_matrix(preds: Tensor, targets: Tensor, num_classes: int) -> Tensor:
    indices = targets.flatten() * num_classes + preds.flatten()
    return torch.bincount(indices, minlength=num_classes**2).reshape(
        num_classes, num_classes
    )


def _macro(numerator: Tensor, denominator: Tensor, support: Tensor) -> float:
    scores = numerator / denominator.clamp_min(1)
    return scores[support > 0].mean().item()


def _mean_ap(predicted: Tensor, overlaps: Tensor, actual: Tensor) -> Tensor:
    """Return class-averaged AP for each IoU threshold."""
    thresholds = overlaps.size(1)
    if not actual.numel():
        return overlaps.new_full((thresholds,), float("nan"))

    points = torch.arange(101, device=overlaps.device) / 100
    points = points.expand(thresholds, -1).contiguous()
    averages = []
    labels, counts = actual.unique(return_counts=True)
    for label, count in zip(labels, counts, strict=True):
        hits = overlaps[predicted == label].T > 0
        tp = hits.cumsum(dim=1)
        recall = tp / count
        precision = tp / torch.arange(1, hits.size(1) + 1, device=hits.device)
        # The final zero covers unreachable recall levels and classes without detections.
        precision = torch.cat((precision, precision.new_zeros((thresholds, 1))), dim=1)
        envelope = precision.flip(1).cummax(1).values.flip(1)
        indices = torch.searchsorted(recall.contiguous(), points)
        averages.append(envelope.gather(1, indices).mean(1))
    return torch.stack(averages).mean(0)


class ClsMetrics:
    """累计分类混淆矩阵，保留整轮 ROC AUC 所需的概率和标签。"""

    def __init__(self) -> None:
        self.matrix: Tensor | None = None
        self.scores: list[Tensor] = []
        self.labels: list[Tensor] = []

    @torch.no_grad()
    def update(
        self, preds: Sequence[ClsPred], targets: Sequence[ClsTgt] | Tensor
    ) -> None:
        if not isinstance(targets, Tensor):
            targets = torch.stack([t.label for t in targets])
        scores = torch.stack([p.scores for p in preds])
        labels = torch.stack([p.label for p in preds])
        counts = _confusion_matrix(labels, targets, scores.size(1))
        self.matrix = counts if self.matrix is None else self.matrix + counts
        self.scores.append(scores.cpu())
        self.labels.append(targets.cpu())

    def compute(self) -> ClsMtrcs:
        matrix = self.matrix
        if matrix is None:
            raise ValueError("Empty evaluation loader")
        tp, predicted, actual = matrix.diagonal(), matrix.sum(0), matrix.sum(1)
        support = predicted + actual

        auc = float("nan")
        if (actual > 0).all():
            scores = torch.cat(self.scores)
            targets = torch.cat(self.labels)
            if scores.size(1) == 2:
                scores = scores[:, 1]
            auc = float(
                roc_auc_score(targets.numpy(), scores.numpy(), multi_class="ovr")
            )

        return ClsMtrcs(
            accuracy=(tp.sum() / actual.sum()).item(),
            macro_precision=_macro(tp, predicted, support),
            macro_recall=_macro(tp, actual, support),
            macro_f1=_macro(2 * tp, support, support),
            roc_auc=auc,
            confusion_matrix=matrix.tolist(),
        )


class SSegMetrics:
    """只累计有效像素的混淆矩阵，行真值、列预测。"""

    def __init__(self, num_classes: int, ignore_index: int = -100) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix: Tensor | None = None

    @torch.no_grad()
    def update(
        self, preds: Sequence[SSegPred], targets: Sequence[SSegTgt] | Tensor
    ) -> None:
        if not isinstance(targets, Tensor):
            targets = torch.stack([t.mask for t in targets])
        masks = torch.stack([p.mask for p in preds])
        valid = targets != self.ignore_index
        counts = _confusion_matrix(masks[valid], targets[valid], self.num_classes)
        self.matrix = counts if self.matrix is None else self.matrix + counts

    def compute(self) -> SSegMtrcs:
        matrix = self.matrix
        if matrix is None:
            raise ValueError("Empty evaluation loader")
        # Sum before excluding background so foreground mistakes still count.
        tp, predicted, actual = matrix.diagonal(), matrix.sum(0), matrix.sum(1)
        support = predicted + actual
        union = support - tp
        return SSegMtrcs(
            pixel_accuracy=(tp.sum() / actual.sum()).item(),
            mean_iou=_macro(tp, union, union),
            mean_dice=_macro(2 * tp, support, support),
            foreground_iou=_macro(tp[1:], union[1:], union[1:]),
            foreground_precision=_macro(tp[1:], predicted[1:], support[1:]),
            foreground_recall=_macro(tp[1:], actual[1:], support[1:]),
            confusion_matrix=matrix.tolist(),
        )


class DetMetrics:
    """逐图匹配检测框，整轮按置信度计算 AP。"""

    def __init__(self) -> None:
        self.matches: list[Tensor] = []
        self.confidences: list[Tensor] = []
        self.labels: list[Tensor] = []
        self.truths: list[Tensor] = []

    @torch.no_grad()
    def update(self, preds: Sequence[DetPred], targets: Sequence[DetTgt]) -> None:
        thresholds = [i / 100 for i in range(50, 100, 5)]
        for pred, truth in zip(preds, targets, strict=True):
            if pred.scores.shape != pred.labels.shape or pred.scores.ndim != 1:
                raise ValueError("Detection scores and labels must both have shape [N]")
            for data in (pred, truth):
                if data.labels.ndim != 1 or data.boxes.shape != (
                    data.labels.numel(),
                    4,
                ):
                    raise ValueError("Expected XYXY boxes [N, 4] and labels [N]")
            ious = box_iou(pred.boxes.float(), truth.boxes.float())
            same_class = pred.labels[:, None] == truth.labels[None, :]
            ious = ious.masked_fill(~same_class, 0).nan_to_num()
            matched = ious.new_zeros((pred.scores.numel(), len(thresholds)))
            if ious.size(1):
                # Each threshold needs independent one-to-one assignments.
                limits = ious.new_tensor(thresholds)
                rows = torch.arange(len(thresholds), device=ious.device)
                available = torch.ones(
                    (len(thresholds), ious.size(1)),
                    dtype=torch.bool,
                    device=ious.device,
                )
                for index in pred.scores.argsort(descending=True, stable=True).tolist():
                    best, column = (ious[index] * available).max(dim=1)
                    hit = best >= limits
                    matched[index] = best * hit
                    available[rows, column] &= ~hit
            self.matches.append(matched.cpu())
            self.confidences.append(pred.scores.cpu())
            self.labels.append(pred.labels.cpu())
            self.truths.append(truth.labels.cpu())

    def compute(self) -> DetMtrcs:
        if not self.matches:
            raise ValueError("Empty evaluation loader")
        scores = torch.cat(self.confidences)
        order = scores.argsort(descending=True, stable=True)
        predicted = torch.cat(self.labels)[order]
        actual = torch.cat(self.truths)
        overlaps = torch.cat(self.matches)[order]
        matched = overlaps[scores[order] >= 0, 0]
        hits = matched[matched > 0]
        ap = _mean_ap(predicted, overlaps, actual)
        return DetMtrcs(
            precision=hits.numel() / max(matched.numel(), 1),
            recall=hits.numel() / max(actual.numel(), 1),
            mean_iou=hits.mean().item() if hits.numel() else 0.0,
            map50=ap[0].item(),
            map50_95=ap.mean().item(),
        )
