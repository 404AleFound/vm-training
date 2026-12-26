"""Dataset evaluation with task-specific collection and stateless metrics."""

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from sklearn.metrics import classification_report
from torch import Tensor, nn

from src.common.types import (
    ClassificationResult,
    EvalBatchResult,
    EvalResult,
    Evaluator,
    LossFunction,
    MetricFunction,
)
from src.common.utils import has_duplicates
from src.training.metrics import SegMetric

__all__ = [
    "ClsEvaluator",
    "DetEvaluator",
    "SegEvaluator",
    "evaluate",
    "evaluate_classification",
]


@contextmanager
def _evaluating(model: nn.Module, evaluator: Evaluator) -> Iterator[None]:
    # Frozen submodules can already be in eval mode while their parent trains.
    modes = [(module, module.training) for module in model.modules()]
    evaluator.reset()
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training
        evaluator.reset()


def _scores(metrics: Sequence[MetricFunction], output: Any, target: Any) -> dict[str, float]:
    return {metric.get_name(): metric(output, target).item() for metric in metrics}


class ClsEvaluator:
    """Collect logits and labels on CPU for dataset-wide classification scores.

    >>> from src.training.metrics import ClsMetric
    >>> logits = torch.tensor([[2., 1.], [3., 0.]])
    >>> loader = [(logits, {"labels": torch.tensor([0, 1])})]
    >>> result = evaluate(nn.Identity(), loader, torch.device("cpu"),
    ...                   evaluator=ClsEvaluator(), metrics=[ClsMetric.Accuracy()])
    >>> result.metrics
    {'ClsMetric.Accuracy': 0.5}
    """

    def __init__(self) -> None:
        self._outputs: list[Tensor] = []
        self._targets: list[Tensor] = []

    def reset(self) -> None:
        self._outputs.clear()
        self._targets.clear()

    def step(self, model: nn.Module, batch: Any, device: torch.device) -> EvalBatchResult:
        images, targets = batch
        labels = targets["labels"].to(device).reshape(len(images))
        return EvalBatchResult(model(images.to(device)), labels, len(images))

    def collect(self, result: EvalBatchResult) -> None:
        self._outputs.append(result.predictions.cpu())
        self._targets.append(result.targets.cpu())

    def tensors(self) -> tuple[Tensor, Tensor]:
        if not self._outputs:
            raise ValueError("The dataloader produced no samples")
        return torch.cat(self._outputs), torch.cat(self._targets)

    def compute(self, metrics: Sequence[MetricFunction]) -> dict[str, float]:
        return _scores(metrics, *self.tensors())


@torch.inference_mode()
def evaluate_classification(
    model: nn.Module,
    dataloader: Iterable,
    device: torch.device,
    *,
    classes: Sequence[str],
    criterion: LossFunction,
    metrics: Sequence[MetricFunction],
) -> ClassificationResult:
    """Compute scores and keep ordered CPU predictions in a single pass."""
    evaluator = ClsEvaluator()
    with _evaluating(model, evaluator):
        for batch in dataloader:
            evaluator.collect(evaluator.step(model, batch, device))
        logits, truth = evaluator.tensors()
    if logits.shape != (len(truth), len(classes)):
        raise ValueError("Expected one logit per class per sample")
    pred = logits.argmax(1)
    scores = _scores(metrics, logits, truth)
    report = classification_report(
        truth.numpy(), pred.numpy(), labels=list(range(len(classes))),
        target_names=list(classes), zero_division=0, output_dict=True,
    )
    return ClassificationResult(
        loss=criterion(logits.to(device), truth.to(device)).item(),
        metrics=scores,
        per_class={name: report[name] for name in classes},
        targets=truth,
        predictions=pred,
        probabilities=logits.softmax(1),
    )


# -----------------------------------------------------------------------------------------
# Semantic segmentation evaluation
# -----------------------------------------------------------------------------------------

class SegEvaluator:
    """Keep only a C x C confusion matrix, even for images of different sizes.

    >>> loader = [(torch.zeros(1, 2, 1, 3), {"labels": torch.tensor([[[0, 1, -100]]])})]
    >>> result = evaluate(nn.Identity(), loader, torch.device("cpu"),
    ...                   evaluator=SegEvaluator(num_classes=2), metrics=[SegMetric.MeanIoU()])
    >>> result.metrics
    {'SegMetric.MeanIoU': 0.25}
    """

    def __init__(self, num_classes: int, ignore_index: int = -100) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must include background and at least one foreground class")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self._matrix = torch.zeros((num_classes, num_classes), dtype=torch.long)
        self.last_confusion_matrix: Tensor | None = None

    def reset(self) -> None:
        self._matrix.zero_()

    def step(self, model: nn.Module, batch: Any, device: torch.device) -> EvalBatchResult:
        images, targets = batch
        output = model(images.to(device))
        if output.ndim != 4 or max(output.size(1), 2) != self.num_classes:
            raise ValueError("Model logits do not match the configured segmentation classes")
        return EvalBatchResult(output, targets["labels"].to(device), len(images))

    def collect(self, result: EvalBatchResult) -> None:
        matrix = SegMetric.confusion_matrix(result.predictions, result.targets, self.ignore_index)
        self._matrix.add_(matrix.cpu())

    def compute(self, metrics: Sequence[MetricFunction]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for metric in metrics:
            score = getattr(metric, "from_confusion_matrix", None)
            if not callable(score):
                raise TypeError(f"{metric.get_name()} must implement from_confusion_matrix()")
            value = score(self._matrix)
            if not isinstance(value, Tensor):
                raise TypeError(f"{metric.get_name()} must return a scalar tensor")
            scores[metric.get_name()] = value.item()
        self.last_confusion_matrix = self._matrix.clone()
        return scores


# -----------------------------------------------------------------------------------------
# Object detection evaluation
# -----------------------------------------------------------------------------------------

class DetEvaluator:
    """Collect per-image XYXY detections on CPU, preserving image boundaries.

    >>> from src.training.metrics import DetMetric
    >>> truth = {"boxes": torch.tensor([[0., 0., 2., 2.]]), "labels": torch.tensor([1])}
    >>> pred = dict(truth, scores=torch.tensor([0.9]))
    >>> evaluator = DetEvaluator()
    >>> evaluator.collect(EvalBatchResult([pred], [truth], 1))
    >>> evaluator.compute([DetMetric.MAP50()])
    {'DetMetric.MAP50': 1.0}
    """

    def __init__(self) -> None:
        self._outputs: list[dict[str, Tensor]] = []
        self._targets: list[dict[str, Tensor]] = []

    def reset(self) -> None:
        self._outputs.clear()
        self._targets.clear()

    def step(self, model: nn.Module, batch: Any, device: torch.device) -> EvalBatchResult:
        images, targets = batch
        output = model([image.to(device) for image in images])
        if len(output) != len(images) or len(targets) != len(images):
            raise ValueError("Expected one prediction and target per image")
        labels = [{key: value.to(device) for key, value in item.items()} for item in targets]
        return EvalBatchResult(output, labels, len(images))

    def collect(self, result: EvalBatchResult) -> None:
        for pred, truth in zip(result.predictions, result.targets, strict=True):
            self._outputs.append({key: pred[key].cpu() for key in ("boxes", "labels", "scores")})
            self._targets.append({key: truth[key].cpu() for key in ("boxes", "labels")})

    def compute(self, metrics: Sequence[MetricFunction]) -> dict[str, float]:
        return _scores(metrics, self._outputs, self._targets)


# -----------------------------------------------------------------------------------------
# Evaluation engine
# -----------------------------------------------------------------------------------------

@torch.inference_mode()
def evaluate(
    model: nn.Module,
    dataloader: Iterable,
    device: torch.device,
    *,
    evaluator: Evaluator,
    metrics: Sequence[MetricFunction] = (),
    criterion: LossFunction | None = None,
) -> EvalResult:
    """Evaluate one pass. The caller places the model and criterion on the device.

    Loss is a sample-weighted average of batch means. Detection criteria must accept
    prediction and target lists, not just matched boxes. For segmentation the
    evaluator's ignore_index determines which pixels enter the shared matrix.
    """
    if not metrics and criterion is None:
        raise ValueError("Provide at least one metric or a criterion")
    if has_duplicates(metric.get_name() for metric in metrics):
        raise ValueError("Metric names must be unique within an evaluation")

    total_loss = 0.0
    num_samples = 0
    num_batches = 0
    with _evaluating(model, evaluator):
        for batch in dataloader:
            result = evaluator.step(model, batch, device)
            if result.batch_size <= 0:
                raise ValueError("The dataloader produced an empty batch")
            if criterion is not None:
                loss = criterion(result.predictions, result.targets)
                total_loss += loss.item() * result.batch_size
            if metrics:
                evaluator.collect(result)
            num_samples += result.batch_size
            num_batches += 1
            del result

        if not num_samples:
            raise ValueError("The dataloader produced no samples")
        return EvalResult(
            loss=total_loss / num_samples if criterion is not None else None,
            metrics=evaluator.compute(metrics) if metrics else {},
            num_samples=num_samples,
            num_batches=num_batches,
        )
