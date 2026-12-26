"""Shared types for datasets and training."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, Protocol, TypeAlias, TypedDict

import torch
from torch import Tensor, nn

from src.common.utils import has_duplicates

__all__ = [
    'Annotation',
    'BatchResult',
    'BatchStep',
    'ClassStats',
    'ClassificationResult',
    'ClsAnnotation',
    'ClsBatchTarget',
    'ClsLogits',
    'ClsMetrics',
    'ClsTarget',
    'DatasetConfig',
    'DetAnnotation',
    'DetMetrics',
    'DetTarget',
    'EpochRecord',
    'EpochResult',
    'EvalBatchResult',
    'EvalResult',
    'Evaluator',
    'FitResult',
    'GlobalConfig',
    'Image',
    'IndexSplit',
    'KeypointAnnotation',
    'KeypointTarget',
    'LossFunction',
    'MetricFunction',
    'Metrics',
    'PolygonMask',
    'Sample',
    'SchedulerStep',
    'SegAnnotation',
    'SegBatchTarget',
    'SegEpochRecord',
    'SegMetrics',
    'SegOutput',
    'SegTarget',
    'SegTrainResult',
    'Target',
    'TrainConfig',
]


# -----------------------------------------------------------------------------------------
# Experiment configuration
# -----------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class DatasetConfig:
    """One task, with image and annotation paths relative to the dataset root."""

    name: str
    task: str
    root: Path
    images: Path
    annotations: Path
    classes: dict[int, str]
    version: str = "1.0"
    description: str = ""
    status: str | None = None
    use_subdirs: bool = False
    subdirs: tuple[str, ...] | None = None
    image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    annotation_extension: str = ".json"
    annotation_format: str = "labelme"
    label_source: str = "flags"
    ignore: tuple[str, ...] = ()
    shape_type: str | None = None
    required_flag: str | None = None
    skip_empty: bool = False
    ignore_index: int = -100
    positive_labels: tuple[str, ...] = ()
    negative_policy: str | None = None

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(self.classes[i] for i in range(len(self.classes)))

    def __post_init__(self) -> None:
        if not isinstance(self.use_subdirs, bool) or not isinstance(self.skip_empty, bool):
            raise ValueError("use_subdirs and skip_empty must be booleans")
        if self.task not in {"cls", "det", "seg", "keypoint"} or self.annotation_format != "labelme":
            raise ValueError(f"Unsupported task or format: {self.task}, {self.annotation_format}")
        if self.label_source not in {"flags", "shapes"} or (self.task != "cls" and self.label_source != "shapes"):
            raise ValueError(f"Invalid label source for {self.task}: {self.label_source}")
        if self.shape_type is not None:
            shapes = {"cls": ("polygon", "rectangle"), "det": ("polygon", "rectangle"),
                      "seg": ("polygon",), "keypoint": ("point",)}
            if self.label_source != "shapes" or self.shape_type not in shapes[self.task]:
                raise ValueError(f"Invalid shape_type for {self.task}: {self.shape_type}")
        if self.subdirs is not None and (not self.use_subdirs or not self.subdirs):
            raise ValueError("subdirs requires use_subdirs=true and a nonempty list")
        for path in (self.images, self.annotations, *map(Path, self.subdirs or ())):
            if path.anchor or not path.parts or ".." in path.parts:
                raise ValueError(f"Expected a relative directory below the root, got {path}")
        if not isinstance(self.classes, dict) or not self.classes:
            raise ValueError("Expected a nonempty mapping from integer IDs to class names")
        if any(type(i) is not int for i in self.classes) or set(self.classes) != set(range(len(self.classes))):
            raise ValueError("Class IDs must start at zero and be consecutive")
        if not all(isinstance(name, str) and name.strip() for name in self.classes.values()):
            raise ValueError("Class names must be nonempty strings")
        names = self.classes.values()
        if has_duplicates(names) or not set(self.ignore).isdisjoint(names):
            raise ValueError("Class names must be unique and distinct from ignored labels")
        if self.task == "cls" and self.label_source == "shapes":
            if len(self.classes) != 2 or not self.positive_labels or self.negative_policy != "verified_only":
                raise ValueError("Shape classification needs two classes, positive_labels and verified_only negatives")
        if self.task == "seg" and (type(self.ignore_index) is not int or self.ignore_index in self.classes):
            raise ValueError("ignore_index must be an integer distinct from class IDs")
        if self.task == "seg" and self.positive_labels and len(self.classes) != 2:
            raise ValueError("Foreground aliases require a binary segmentation dataset")


@dataclass(frozen=True, kw_only=True)
class GlobalConfig:
    """Settings required before reading or splitting the dataset."""

    name: str
    dataset: DatasetConfig
    run_root: Path = Path("run")
    seed: int = 6666
    max_samples: int | None = None
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)

    def __post_init__(self) -> None:
        if self.max_samples is not None and self.max_samples < 1:
            raise ValueError("max_samples must be positive or None")


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    """Model input size, data loading and optimization settings."""

    device: str
    epochs: int = 1
    batch_size: int = 16
    num_workers: int = 0
    size: int = 224
    pretrained: bool = False
    lr: float = 3e-4
    weight_decay: float = 1e-2

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("Image size must be positive")
        if self.epochs < 1 or self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("Invalid epoch, batch or worker count")
        if self.lr < 0 or self.weight_decay < 0:
            raise ValueError("Learning rate and weight decay must be non-negative")


# -----------------------------------------------------------------------------------------
# Dataset classes
# -----------------------------------------------------------------------------------------


Image: TypeAlias = Annotated[Tensor, "RGB [C, H, W], uint8 or floats in [0, 1]"]
IndexSplit: TypeAlias = tuple[list[int], list[int], list[int]]  # train, validation, test


@dataclass(frozen=True)
class ClassStats:
    count: int
    ratio: float


# Classification annotation
class ClsAnnotation(TypedDict):
    labels: Annotated[Tensor, "int64, [N]"]


# Detection annotation
class DetAnnotation(TypedDict):
    boxes: Annotated[Tensor, "float32, [N, 4], XYXY"]
    labels: Annotated[Tensor, "int64, [N]"]


class KeypointAnnotation(TypedDict):
    points: Annotated[Tensor, "float32, [N, 2], XY pixels"]
    labels: Annotated[Tensor, "int64, [N]"]


@dataclass(frozen=True)
class PolygonMask:
    """Polygon vertices in pixel coordinates and the original (width, height)."""

    size: tuple[int, int]
    polygons: list[tuple[int, list[tuple[float, float]]]]
    ignored: list[tuple[int, list[tuple[float, float]]]]


# Semantic segmentation annotation
class SegAnnotation(TypedDict):
    mask: Annotated[Tensor, "int64, [H, W]"]
    labels: Annotated[Tensor, "int64, [N]"]
    boxes: NotRequired[Annotated[Tensor, "float32, [N, 4], XYXY"]]


ClsTarget: TypeAlias = ClsAnnotation
DetTarget: TypeAlias = DetAnnotation
KeypointTarget: TypeAlias = KeypointAnnotation


class SegTarget(TypedDict):
    labels: Annotated[Tensor, "int64, [H, W], default ignore_index=-100"]


Annotation: TypeAlias = ClsAnnotation | DetAnnotation | KeypointAnnotation | SegAnnotation
Sample: TypeAlias = tuple[Image, Annotation]
Target: TypeAlias = ClsTarget | DetTarget | KeypointTarget | SegTarget

# -----------------------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------------------


@dataclass
class BatchResult:
    loss: Tensor
    predictions: Any
    targets: Any
    batch_size: int


@dataclass
class EpochResult:
    loss: float
    metrics: dict[str, float]
    num_samples: int
    num_batches: int


ClsLogits: TypeAlias = Annotated[Tensor, "[B, C] or [B]"]
ClsBatchTarget: TypeAlias = Annotated[Tensor, "class IDs [B] or binary labels [B, C]"]
SegOutput: TypeAlias = Annotated[Tensor, "logits [B, C, H, W]"]
SegBatchTarget: TypeAlias = Annotated[Tensor, "class IDs [B, H, W] or binary masks [B, C, H, W]"]
LossFunction: TypeAlias = Callable[..., Tensor]
BatchStep: TypeAlias = Callable[[nn.Module, Any, LossFunction, torch.device], BatchResult]
SchedulerStep: TypeAlias = Literal["batch", "epoch"]


@dataclass
class EvalBatchResult:
    predictions: Any
    targets: Any
    batch_size: int


@dataclass
class EvalResult:
    loss: float | None
    metrics: dict[str, float]
    num_samples: int
    num_batches: int


class MetricFunction(Protocol):
    def get_name(self) -> str: ...
    def __call__(self, output: Any, target: Any, /) -> Tensor: ...


class Evaluator(Protocol):
    def reset(self) -> None: ...
    def step(self, model: nn.Module, batch: Any, device: torch.device) -> EvalBatchResult: ...
    def collect(self, result: EvalBatchResult) -> None: ...
    def compute(self, metrics: Sequence[MetricFunction]) -> dict[str, float]: ...


# -----------------------------------------------------------------------------------------
# Evaluation and training records
# -----------------------------------------------------------------------------------------

class EpochRecord(TypedDict):
    epoch: int
    lr: float
    train_loss: float
    val_loss: float
    val_metrics: dict[str, float]


@dataclass
class FitResult:
    history: list[EpochRecord]
    best_epoch: int
    best_checkpoint: Path


@dataclass
class ClassificationResult:
    loss: float
    metrics: dict[str, float]
    per_class: dict[str, dict[str, float]]
    targets: Tensor
    predictions: Tensor
    probabilities: Tensor


class Metrics(TypedDict):
    loss: float


class ClsMetrics(Metrics):
    accuracy: float
    precision: float
    recall: float
    macro_f1: float
    roc_auc: float
    per_class_precision: list[float]
    per_class_recall: list[float]
    per_class_f1: list[float]
    confusion_matrix: list[list[int]]


class DetMetrics(Metrics):
    pass


class SegMetrics(Metrics):
    pixel_accuracy: float
    foreground_iou: float
    foreground_dice: float
    foreground_precision: float
    foreground_recall: float
    mean_iou: float
    mean_dice: float
    per_class_iou: list[float]
    per_class_dice: list[float]
    confusion_matrix: list[list[int]]


class SegEpochRecord(TypedDict):
    epoch: int
    lr: float
    train: SegMetrics
    val: SegMetrics


class SegTrainResult(TypedDict):
    history: list[SegEpochRecord]
    best_epoch: int
    best_checkpoint: Path
