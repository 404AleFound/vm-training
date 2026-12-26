"""Stateless metrics. Pass the entire evaluation set for dataset-level scores."""

import doctest
from collections.abc import Mapping, Sequence

import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn
from torchvision.ops import box_iou

__all__ = ["ClsMetric", "DetMetric", "SegMetric"]


class _NamedMetric(nn.Module):
    def get_name(self) -> str:
        """Return the task-qualified metric name, e.g. SegMetric.MeanIoU."""
        return type(self).__qualname__


# -----------------------------------------------------------------------------------------
# Classification metrics
# -----------------------------------------------------------------------------------------

class ClsMetric:
    """Single-label logits [B, C] and class IDs [B]. Macro scores omit absent classes."""

    class Accuracy(_NamedMetric):
        """Fraction of correctly classified images.

        >>> output = torch.tensor([[2., 1.], [3., 0.]])
        >>> target = torch.tensor([0, 1])
        >>> ClsMetric.Accuracy()(output, target).item()
        0.5
        """

        @torch.no_grad()
        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            return (_class_logits(output, target).argmax(1) == target).float().mean()

    class Precision(_NamedMetric):
        """Macro precision, with zero for a missed class.

        >>> output = torch.tensor([[2., 1.], [3., 0.]])
        >>> target = torch.tensor([0, 1])
        >>> ClsMetric.Precision()(output, target).item()
        0.25
        """

        @torch.no_grad()
        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            tp, predicted, actual = _class_counts(output, target)
            return _macro(tp, predicted, predicted + actual)

    class Recall(_NamedMetric):
        """Macro recall over classes present in predictions or targets.

        >>> output = torch.tensor([[2., 1.], [3., 0.]])
        >>> target = torch.tensor([0, 1])
        >>> ClsMetric.Recall()(output, target).item()
        0.5
        """

        @torch.no_grad()
        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            tp, predicted, actual = _class_counts(output, target)
            return _macro(tp, actual, predicted + actual)

    class F1Score(_NamedMetric):
        """Mean of per-class F1 scores.

        >>> output = torch.tensor([[2., 1.], [3., 0.]])
        >>> target = torch.tensor([0, 1])
        >>> round(ClsMetric.F1Score()(output, target).item(), 4)
        0.3333
        """

        @torch.no_grad()
        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            tp, predicted, actual = _class_counts(output, target)
            return _macro(2 * tp, predicted + actual, predicted + actual)

    class TopKAccuracy(_NamedMetric):
        """Fraction of targets among the k highest logits.

        >>> output = torch.tensor([[3., 2., 1.]])
        >>> target = torch.tensor([1])
        >>> ClsMetric.TopKAccuracy(k=2)(output, target).item()
        1.0
        """

        def __init__(self, k: int = 5) -> None:
            super().__init__()
            self.k = k

        @torch.no_grad()
        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            logits = _class_logits(output, target)
            if not 1 <= self.k <= logits.size(1):
                raise ValueError("k must be between 1 and the number of classes")
            indices = logits.topk(self.k, dim=1).indices
            return (indices == target[:, None]).any(1).float().mean()

    class AUROC(_NamedMetric):
        """Binary or macro one-vs-rest ROC AUC. Missing classes yield NaN.

        >>> output = torch.tensor([[2., 1.], [0., 3.]])
        >>> target = torch.tensor([0, 1])
        >>> ClsMetric.AUROC()(output, target).item()
        1.0
        """

        @torch.no_grad()
        def forward(self, output: Tensor, target: Tensor) -> Tensor:
            logits = _class_logits(output, target)
            if target.unique().numel() != logits.size(1):
                return output.new_tensor(float("nan"), dtype=torch.float32)
            scores = logits.float().softmax(1).cpu().numpy()
            if logits.size(1) == 2:
                scores = scores[:, 1]
            auc = roc_auc_score(target.cpu().numpy(), scores, multi_class="ovr")
            return output.new_tensor(auc, dtype=torch.float32)


# -----------------------------------------------------------------------------------------
# Semantic segmentation metrics
# -----------------------------------------------------------------------------------------

class _MaskMetric(_NamedMetric):
    def __init__(self, include_background: bool = True, ignore_index: int = -100) -> None:
        super().__init__()
        self.include_background = include_background
        self.ignore_index = ignore_index

    @torch.no_grad()
    def forward(self, output: Tensor, target: Tensor) -> Tensor:
        matrix = SegMetric.confusion_matrix(output, target, self.ignore_index)
        return self.from_confusion_matrix(matrix)

    @torch.no_grad()
    def from_confusion_matrix(self, matrix: Tensor) -> Tensor:
        """Score a matrix with target rows and prediction columns."""
        if matrix.ndim != 2 or matrix.size(0) != matrix.size(1):
            raise ValueError("Expected a square confusion matrix")
        start = 0 if self.include_background else 1
        # Sum before dropping background so foreground mistakes are still counted.
        return self._score(matrix.diagonal()[start:], matrix.sum(0)[start:], matrix.sum(1)[start:])

    def _score(self, tp: Tensor, predicted: Tensor, actual: Tensor) -> Tensor:
        raise NotImplementedError


class SegMetric:
    """Hard mask scores. Exclude class 0 via include_background=False; empty means are NaN."""

    @staticmethod
    @torch.no_grad()
    def confusion_matrix(output: Tensor, target: Tensor, ignore_index: int = -100) -> Tensor:
        """Count valid pixels by target row and predicted column."""
        if output.ndim != 4 or target.shape != (output.size(0), *output.shape[2:]):
            raise ValueError("Expected logits [B, C, H, W] and masks [B, H, W]")
        classes = max(output.size(1), 2)
        predicted = (output[:, 0] > 0).long() if output.size(1) == 1 else output.argmax(1)
        valid = target != ignore_index
        labels = target[valid].long()
        if ((labels < 0) | (labels >= classes)).any():
            raise ValueError("Mask class ID outside the prediction range")
        indices = labels * classes + predicted[valid]
        return torch.bincount(indices, minlength=classes**2).reshape(classes, classes)

    class PixelAccuracy(_MaskMetric):
        """Accuracy over valid target pixels.

        >>> output = torch.zeros(1, 2, 1, 3)
        >>> target = torch.tensor([[[0, 1, -100]]])
        >>> SegMetric.PixelAccuracy()(output, target).item()
        0.5
        """

        def _score(self, tp: Tensor, predicted: Tensor, actual: Tensor) -> Tensor:
            return tp.sum() / actual.sum()

    class MeanAccuracy(_MaskMetric):
        """Mean accuracy over classes with labeled pixels.

        >>> output = torch.zeros(1, 2, 1, 3)
        >>> target = torch.tensor([[[0, 0, 1]]])
        >>> SegMetric.MeanAccuracy()(output, target).item()
        0.5
        """

        def _score(self, tp: Tensor, predicted: Tensor, actual: Tensor) -> Tensor:
            return _macro(tp, actual, actual)

    class MeanIoU(_MaskMetric):
        """Mean intersection over union across nonempty classes.

        >>> output = torch.zeros(1, 2, 1, 2)
        >>> target = torch.tensor([[[0, 1]]])
        >>> SegMetric.MeanIoU()(output, target).item()
        0.25
        """

        def _score(self, tp: Tensor, predicted: Tensor, actual: Tensor) -> Tensor:
            union = predicted + actual - tp
            return _macro(tp, union, union)

    class ForegroundIoU(MeanIoU):
        """Mean IoU over foreground classes, excluding the background row."""

        def __init__(self, ignore_index: int = -100) -> None:
            super().__init__(include_background=False, ignore_index=ignore_index)

    class MeanDice(_MaskMetric):
        """Mean hard Dice coefficient across nonempty classes.

        >>> output = torch.zeros(1, 2, 1, 2)
        >>> target = torch.tensor([[[0, 1]]])
        >>> round(SegMetric.MeanDice()(output, target).item(), 4)
        0.3333
        """

        def _score(self, tp: Tensor, predicted: Tensor, actual: Tensor) -> Tensor:
            return _macro(2 * tp, predicted + actual, predicted + actual)

    class Precision(_MaskMetric):
        """Macro pixel precision, counting missed classes as zero.

        >>> output = torch.tensor([[[[2., 0.]], [[1., 3.]]]])
        >>> target = torch.tensor([[[0, 1]]])
        >>> SegMetric.Precision(include_background=False)(output, target).item()
        1.0
        """

        def _score(self, tp: Tensor, predicted: Tensor, actual: Tensor) -> Tensor:
            return _macro(tp, predicted, predicted + actual)

    class Recall(_MaskMetric):
        """Macro pixel recall over classes present in predictions or targets.

        >>> output = torch.zeros(1, 2, 1, 2)
        >>> target = torch.tensor([[[0, 1]]])
        >>> SegMetric.Recall(include_background=False)(output, target).item()
        0.0
        """

        def _score(self, tp: Tensor, predicted: Tensor, actual: Tensor) -> Tensor:
            return _macro(tp, actual, predicted + actual)


# -----------------------------------------------------------------------------------------
# Detection metrics
# -----------------------------------------------------------------------------------------

class _BoxMetric(_NamedMetric):
    def __init__(self, iou_threshold: float = 0.5, score_threshold: float = 0.0) -> None:
        super().__init__()
        if not 0 < iou_threshold <= 1 or not 0 <= score_threshold <= 1:
            raise ValueError("Expected IoU in (0, 1] and score threshold in [0, 1]")
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold

    def _stats(
        self, output: Sequence[Mapping[str, Tensor]], target: Sequence[Mapping[str, Tensor]]
    ) -> tuple[Tensor, int, int]:
        scores, _, overlaps, labels = _match_boxes(output, target, [self.iou_threshold])
        matched = overlaps[scores >= self.score_threshold, 0]
        return matched[matched > 0], matched.numel(), labels.numel()


class DetMetric:
    """One XYXY box dictionary per image. Match by class in descending score order.

    Precision, recall and F1 pool counts across images and classes. AP uses 101 recall
    points and all supplied detections, without COCO crowd flags or area filters.
    """

    class Precision(_BoxMetric):
        """Fraction of predictions matched to distinct ground-truth boxes.

        >>> target = [{'boxes': torch.tensor([[0., 0., 2., 2.]]), 'labels': torch.tensor([1])}]
        >>> output = [dict(target[0], scores=torch.tensor([0.9]))]
        >>> DetMetric.Precision()(output, target).item()
        1.0
        """

        @torch.no_grad()
        def forward(
            self, output: Sequence[Mapping[str, Tensor]], target: Sequence[Mapping[str, Tensor]]
        ) -> Tensor:
            hits, predicted, _ = self._stats(output, target)
            return hits.new_tensor(hits.numel() / max(predicted, 1))

    class Recall(_BoxMetric):
        """Fraction of ground-truth boxes recovered above the score threshold.

        >>> target = [{'boxes': torch.tensor([[0., 0., 2., 2.]]), 'labels': torch.tensor([1])}]
        >>> output = [dict(target[0], scores=torch.tensor([0.3]))]
        >>> DetMetric.Recall(score_threshold=0.5)(output, target).item()
        0.0
        """

        @torch.no_grad()
        def forward(
            self, output: Sequence[Mapping[str, Tensor]], target: Sequence[Mapping[str, Tensor]]
        ) -> Tensor:
            hits, _, actual = self._stats(output, target)
            return hits.new_tensor(hits.numel() / max(actual, 1))

    class F1Score(_BoxMetric):
        """Harmonic mean of detection precision and recall.

        >>> target = [{'boxes': torch.tensor([[0., 0., 2., 2.]]), 'labels': torch.tensor([1])}]
        >>> output = [dict(target[0], scores=torch.tensor([0.9]))]
        >>> DetMetric.F1Score()(output, target).item()
        1.0
        """

        @torch.no_grad()
        def forward(
            self, output: Sequence[Mapping[str, Tensor]], target: Sequence[Mapping[str, Tensor]]
        ) -> Tensor:
            hits, predicted, actual = self._stats(output, target)
            return hits.new_tensor(2 * hits.numel() / max(predicted + actual, 1))

    class MeanIoU(_BoxMetric):
        """Mean IoU of matched pairs, or zero without matches.

        >>> target = [{'boxes': torch.tensor([[0., 0., 2., 2.]]), 'labels': torch.tensor([1])}]
        >>> output = [dict(target[0], boxes=torch.tensor([[0., 0., 1., 2.]]), scores=torch.ones(1))]
        >>> DetMetric.MeanIoU()(output, target).item()
        0.5
        """

        @torch.no_grad()
        def forward(
            self, output: Sequence[Mapping[str, Tensor]], target: Sequence[Mapping[str, Tensor]]
        ) -> Tensor:
            hits, _, _ = self._stats(output, target)
            return hits.mean() if hits.numel() else hits.new_zeros(())

    class MAP50(_NamedMetric):
        """Mean AP at IoU 0.50 over classes with ground truth.

        >>> target = [{'boxes': torch.tensor([[0., 0., 2., 2.]]), 'labels': torch.tensor([1])}]
        >>> output = [dict(target[0], scores=torch.tensor([0.9]))]
        >>> DetMetric.MAP50()(output, target).item()
        1.0
        """

        @torch.no_grad()
        def forward(
            self, output: Sequence[Mapping[str, Tensor]], target: Sequence[Mapping[str, Tensor]]
        ) -> Tensor:
            return _mean_ap(output, target, [0.5])

    class MAP50_95(_NamedMetric):
        """Mean AP over IoU thresholds 0.50, 0.55, ..., 0.95.

        >>> target = [{'boxes': torch.tensor([[0., 0., 2., 2.]]), 'labels': torch.tensor([1])}]
        >>> output = [dict(target[0], boxes=torch.tensor([[0., 0., 1., 2.]]), scores=torch.ones(1))]
        >>> round(DetMetric.MAP50_95()(output, target).item(), 4)
        0.1
        """

        @torch.no_grad()
        def forward(
            self, output: Sequence[Mapping[str, Tensor]], target: Sequence[Mapping[str, Tensor]]
        ) -> Tensor:
            return _mean_ap(output, target, [i / 100 for i in range(50, 100, 5)])


# -----------------------------------------------------------------------------------------
# Classification and mask helpers
# -----------------------------------------------------------------------------------------

def _class_logits(output: Tensor, target: Tensor) -> Tensor:
    if target.ndim != 1 or output.ndim not in (1, 2) or output.size(0) != target.size(0):
        raise ValueError("Expected logits [B] or [B, C] and labels [B]")
    if output.ndim == 1 or output.size(1) == 1:
        binary = output.flatten()
        return torch.stack((torch.zeros_like(binary), binary), dim=1)
    return output


def _class_counts(output: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    logits = _class_logits(output, target)
    classes = logits.size(1)
    predictions = logits.argmax(1)
    actual = torch.bincount(target, minlength=classes)
    if actual.numel() != classes:
        raise ValueError("Target class ID exceeds the number of classes")
    predicted = torch.bincount(predictions, minlength=classes)
    tp = torch.bincount(target[predictions == target], minlength=classes)
    return tp, predicted, actual


def _macro(numerator: Tensor, denominator: Tensor, support: Tensor) -> Tensor:
    scores = numerator / denominator.clamp_min(1)
    return scores[support > 0].mean()


# -----------------------------------------------------------------------------------------
# Detection helpers
# -----------------------------------------------------------------------------------------

def _match_boxes(
    output: Sequence[Mapping[str, Tensor]],
    target: Sequence[Mapping[str, Tensor]],
    thresholds: list[float],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ranked scores, predicted labels, matched IoUs and all target labels."""
    if len(output) != len(target):
        raise ValueError("Expected one prediction and target dictionary per image")
    if not output:
        raise ValueError("At least one image is required")

    matches = []
    for pred, truth in zip(output, target, strict=True):
        scores = pred["scores"]
        if scores.shape != pred["labels"].shape or scores.ndim != 1:
            raise ValueError("Detection scores and labels must both have shape [N]")
        for data in (pred, truth):
            if data["labels"].ndim != 1 or data["boxes"].shape != (data["labels"].numel(), 4):
                raise ValueError("Expected XYXY boxes [N, 4] and labels [N]")
        ious = box_iou(pred["boxes"].float(), truth["boxes"].float())
        same_class = pred["labels"][:, None] == truth["labels"][None, :]
        ious = ious.masked_fill(~same_class, 0).nan_to_num()
        matched = ious.new_zeros((scores.numel(), len(thresholds)))
        if ious.size(1):
            # Each threshold needs independent one-to-one assignments.
            limits = ious.new_tensor(thresholds)
            rows = torch.arange(len(thresholds), device=ious.device)
            available = torch.ones(
                (len(thresholds), ious.size(1)), dtype=torch.bool, device=ious.device
            )
            for index in scores.argsort(descending=True, stable=True).tolist():
                best, column = (ious[index] * available).max(dim=1)
                hit = best >= limits
                matched[index] = best * hit
                available[rows, column] &= ~hit
        matches.append(matched)

    scores = torch.cat([pred["scores"] for pred in output])
    order = scores.argsort(descending=True, stable=True)
    predicted = torch.cat([pred["labels"] for pred in output])
    actual = torch.cat([truth["labels"] for truth in target])
    return scores[order], predicted[order], torch.cat(matches)[order], actual


def _mean_ap(
    output: Sequence[Mapping[str, Tensor]],
    target: Sequence[Mapping[str, Tensor]],
    thresholds: list[float],
) -> Tensor:
    _, predicted, overlaps, actual = _match_boxes(output, target, thresholds)
    if not actual.numel():
        return overlaps.new_tensor(float("nan"))

    points = torch.arange(101, device=overlaps.device) / 100
    averages = []
    labels, counts = actual.unique(return_counts=True)
    for label, count in zip(labels, counts, strict=True):
        hits = overlaps[predicted == label].T > 0
        tp = hits.cumsum(dim=1)
        recall = tp / count
        precision = tp / torch.arange(1, hits.size(1) + 1, device=hits.device)
        # The final zero covers unreachable recall levels and classes without detections.
        precision = torch.cat((precision, precision.new_zeros((len(thresholds), 1))), dim=1)
        envelope = precision.flip(1).cummax(1).values.flip(1)
        indices = torch.searchsorted(recall.contiguous(), points.expand(len(thresholds), -1).contiguous())
        averages.append(envelope.gather(1, indices).mean())
    return torch.stack(averages).mean()


if __name__ == "__main__":
    result = doctest.testmod(verbose=True)
    raise SystemExit(1 if result.failed else 0)
