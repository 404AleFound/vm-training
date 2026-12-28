"""Scalar losses for classification, segmentation and matched detection tensors.

author: Ale
date: 2026-12-26
"""

import doctest

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import ops

__all__ = ["ClsLoss", "DetLoss", "SegLoss"]


class _NamedLoss(nn.Module):
    def get_name(self) -> str:
        """Return the task-qualified loss name, e.g. SegLoss.Dice."""
        return type(self).__qualname__


class _SoftmaxFocal(_NamedLoss):
    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        self.gamma = gamma

    def _loss(self, output: Tensor, target: Tensor, ignore_index: int = -100) -> Tensor:
        ce = F.cross_entropy(
            output, target, ignore_index=ignore_index, reduction="none"
        )
        error = (-torch.expm1(-ce)).clamp_min(torch.finfo(ce.dtype).tiny)
        return error.pow(self.gamma) * ce


class _WeightedLoss(_NamedLoss):
    def __init__(self, weight: Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("weight", weight)


class ClsLoss:
    """Classification losses for one prediction per image."""

    class CrossEntropy(_WeightedLoss):
        """Cross-entropy for class logits [B, C] and class IDs [B].

        >>> output = torch.tensor([[2., 1., 0.]])
        >>> target = torch.tensor([0])
        >>> loss = ClsLoss.CrossEntropy()
        >>> round(loss(output, target).item(), 4)
        0.4076
        """

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return F.cross_entropy(output, target, weight=self.weight)

    class BCEWithLogits(_NamedLoss):
        """Binary or multi-label cross-entropy for independent logits.

        >>> output = torch.tensor([[0.], [0.]])
        >>> target = torch.tensor([1, 0])
        >>> loss = ClsLoss.BCEWithLogits()
        >>> round(loss(output, target).item(), 4)
        0.6931
        """

        def __init__(self, pos_weight: Tensor | None = None) -> None:
            super().__init__()
            self.register_buffer("pos_weight", pos_weight)

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            if output.ndim == 2 and output.size(1) == 1 and target.ndim == 1:
                target = target.unsqueeze(1)
            return F.binary_cross_entropy_with_logits(
                output, target.to(output.dtype), pos_weight=self.pos_weight
            )

    class NLL(_WeightedLoss):
        """Negative log-likelihood for log probabilities, not raw logits."""

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return F.nll_loss(output, target, weight=self.weight)

    class Focal(_SoftmaxFocal):
        """Softmax focal loss that downweights easy examples."""

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return self._loss(output, target).mean()

    class LabelSmoothing(_NamedLoss):
        """Mix class IDs with a uniform target distribution."""

        def __init__(self, smoothing: float = 0.1) -> None:
            super().__init__()
            if not 0 <= smoothing <= 1:
                raise ValueError("smoothing must be in [0, 1]")
            self.smoothing = smoothing

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return F.cross_entropy(output, target, label_smoothing=self.smoothing)


class _OverlapLoss(_NamedLoss):
    def __init__(
        self, include_background: bool = False, ignore_index: int = -100
    ) -> None:
        super().__init__()
        self.include_background = include_background
        self.ignore_index = ignore_index

    def _overlap(self, output: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Compute soft TP, FP and FN per image and class over valid pixels."""
        classes = output.size(1)
        if classes < 2:
            raise ValueError("Softmax overlap losses require at least two channels")
        if output.dtype in (torch.float16, torch.bfloat16):
            output = output.float()
        valid = target.ne(self.ignore_index).unsqueeze(1)
        labels = torch.zeros_like(output).scatter_(
            1, target.unsqueeze(1).masked_fill(~valid, 0), 1
        )
        start = 0 if self.include_background else 1
        probabilities = output.softmax(dim=1)[:, start:] * valid
        labels = labels[:, start:] * valid
        tp = (probabilities * labels).sum(dim=(2, 3))
        fp = (probabilities * (1 - labels)).sum(dim=(2, 3))
        fn = ((1 - probabilities) * labels).sum(dim=(2, 3))
        return tp, fp, fn


class SegLoss:
    """Losses for logits [B, C, H, W] and class masks [B, H, W].

    Overlap losses average per-image class scores, excluding class 0 by default.
    """

    class CrossEntropy(_WeightedLoss):
        """Average cross-entropy over valid pixels, optionally weighted by class.

        >>> output = torch.zeros(1, 2, 2, 2)
        >>> target = torch.tensor([[[0, 1], [1, -100]]])
        >>> loss = SegLoss.CrossEntropy()
        >>> round(loss(output, target).item(), 4)
        0.6931
        """

        def __init__(
            self, weight: Tensor | None = None, ignore_index: int = -100
        ) -> None:
            super().__init__(weight)
            self.ignore_index = ignore_index

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            total = F.cross_entropy(
                output,
                target,
                weight=self.weight,
                ignore_index=self.ignore_index,
                reduction="sum",
            )
            valid = target != self.ignore_index
            count = (
                valid.sum() if self.weight is None else self.weight[target[valid]].sum()
            )
            # A fully ignored mask must yield a differentiable zero, not NaN.
            return total / count.masked_fill(count == 0, 1)

    class Focal(_SoftmaxFocal):
        """Softmax focal loss averaged over non-ignored pixels."""

        def __init__(self, gamma: float = 2.0, ignore_index: int = -100) -> None:
            super().__init__(gamma)
            self.ignore_index = ignore_index

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            loss = self._loss(output, target, self.ignore_index)
            return loss.sum() / (target != self.ignore_index).sum().clamp_min(1)

    class Dice(_OverlapLoss):
        """Soft Dice loss for overlap between predictions and masks."""

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            tp, fp, fn = self._overlap(output, target)
            return ((fp + fn) / (2 * tp + fp + fn + 1e-6)).mean()

    class IoU(_OverlapLoss):
        """Soft intersection-over-union loss."""

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            tp, fp, fn = self._overlap(output, target)
            return ((fp + fn) / (tp + fp + fn + 1e-6)).mean()

    class Tversky(_OverlapLoss):
        """Weight false positives by alpha and false negatives by beta."""

        def __init__(
            self,
            alpha: float = 0.5,
            beta: float = 0.5,
            include_background: bool = False,
            ignore_index: int = -100,
        ) -> None:
            super().__init__(include_background, ignore_index)
            if alpha < 0 or beta < 0:
                raise ValueError("alpha and beta must be non-negative")
            self.alpha = alpha
            self.beta = beta

        def _per_class(self, output: Tensor, target: Tensor) -> Tensor:
            tp, fp, fn = self._overlap(output, target)
            error = self.alpha * fp + self.beta * fn
            return error / (tp + error + 1e-6)

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return self._per_class(output, target).mean()

    class FocalTversky(Tversky):
        """Raise each class's Tversky loss to gamma before averaging."""

        def __init__(
            self,
            alpha: float = 0.5,
            beta: float = 0.5,
            gamma: float = 2.0,
            include_background: bool = False,
            ignore_index: int = -100,
        ) -> None:
            super().__init__(alpha, beta, include_background, ignore_index)
            if gamma <= 0:
                raise ValueError("gamma must be positive")
            self.gamma = gamma

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            loss = self._per_class(output, target)
            # Avoid an infinite derivative at zero for fractional exponents.
            zero = loss == 0
            return loss.masked_fill(zero, 1).pow(self.gamma).masked_fill(zero, 0).mean()


class DetLoss:
    """Paired XYXY boxes [N, 4], or same-shaped logits and binary targets for Focal."""

    class L1(_NamedLoss):
        """Mean absolute coordinate error for paired boxes.

        >>> output = torch.tensor([[0., 0., 4., 4.]])
        >>> target = torch.tensor([[0., 0., 2., 2.]])
        >>> loss = DetLoss.L1()
        >>> round(loss(output, target).item(), 4)
        1.0
        """

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return F.l1_loss(output, target)

    class SmoothL1(_NamedLoss):
        """Use quadratic penalties for coordinate errors below beta."""

        def __init__(self, beta: float = 1.0) -> None:
            super().__init__()
            self.beta = beta

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return F.smooth_l1_loss(output, target, beta=self.beta)

    class GIoU(_NamedLoss):
        """Generalized IoU loss for paired boxes."""

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return ops.generalized_box_iou_loss(output, target, reduction="mean")

    class DIoU(_NamedLoss):
        """Distance IoU loss with a box-center penalty."""

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return ops.distance_box_iou_loss(output, target, reduction="mean")

    class CIoU(_NamedLoss):
        """Complete IoU loss with center and aspect-ratio penalties."""

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return ops.complete_box_iou_loss(output, target, reduction="mean")

    class Focal(_NamedLoss):
        """Sigmoid focal loss for independent binary detection logits."""

        def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
            super().__init__()
            if not 0 <= alpha <= 1 or gamma < 0:
                raise ValueError("alpha must be in [0, 1] and gamma non-negative")
            self.alpha = alpha
            self.gamma = gamma

        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return ops.sigmoid_focal_loss(
                output,
                target.to(output.dtype),
                alpha=self.alpha,
                gamma=self.gamma,
                reduction="mean",
            )


if __name__ == "__main__":
    result = doctest.testmod(verbose=True)
    raise SystemExit(1 if result.failed else 0)
