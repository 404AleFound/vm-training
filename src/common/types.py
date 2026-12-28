"""项目公共数据结构，按 doc/类型定义.md 的章节顺序排列。"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from torch import Tensor

__all__ = [
    "Ann",
    "BBox",
    "ClsAnn",
    "ClsMtrcs",
    "ClsPred",
    "ClsTgt",
    "DetAnn",
    "DetMtrcs",
    "DetPred",
    "DetTgt",
    "EvlBtchRec",
    "EvlEpSmry",
    "ISegAnn",
    "ISegMtrcs",
    "ISegPred",
    "ISegTgt",
    "Img",
    "KeypointAnn",
    "KeypointTgt",
    "Mtrcs",
    "Plgn",
    "Pred",
    "Pt",
    "SSegAnn",
    "SSegMtrcs",
    "SSegPred",
    "SSegTgt",
    "Smpl",
    "SmplPth",
    "Tgt",
    "TrnBtchRec",
    "TrnEpSmry",
]


# 1. 基础数据类型


@dataclass(frozen=True)
class Img:
    data: Tensor  # RGB [3,H,W]，原图为 uint8 或 [0,1] 浮点数，标准化后可超出该范围


@dataclass(frozen=True)
class Ann:
    pass


@dataclass(frozen=True)
class Tgt:
    pass


@dataclass(frozen=True)
class Pred:
    pass


@dataclass(frozen=True)
class Mtrcs:
    pass


# 2. 样本数据类型


@dataclass(frozen=True)
class SmplPth:
    id: str
    img_path: Path
    anno_path: Path


@dataclass(frozen=True)
class Smpl:
    id: str
    img: Img
    anno: Ann


# 3. 原始标注类型


@dataclass(frozen=True)
class Pt:
    x: float                                        # 横坐标（像素）
    y: float                                        # 纵坐标（像素）


@dataclass(frozen=True)
class BBox:
    top_left: Pt
    bottom_right: Pt


@dataclass(frozen=True)
class Plgn:
    points: Sequence[Pt]                            # 按轮廓顺序排列的顶点


@dataclass(frozen=True)
class ClsAnn(Ann):
    label: int


@dataclass(frozen=True)
class DetAnn(Ann):
    labels: Sequence[int]
    boxes: Sequence[BBox]                           # 与类别一一对应的边界框


@dataclass(frozen=True)
class SSegAnn(Ann):
    labels: Sequence[int]                           # 各多边形的类别 ID
    polygons: Sequence[Plgn]
    ignored: Sequence[Plgn] = ()


@dataclass(frozen=True)
class ISegAnn(Ann):
    labels: Sequence[int]                           # 各实例的类别 ID
    polygons: Sequence[Sequence[Plgn]]              # 按实例分组的多边形
    ignored: Sequence[Plgn] = ()


@dataclass(frozen=True)
class KeypointAnn(Ann):
    labels: Sequence[int]
    points: Sequence[Pt]


# 4. 训练目标类型


@dataclass(frozen=True)
class ClsTgt(Tgt):
    label: Tensor                                   # 类别 ID，int64 标量


@dataclass(frozen=True)
class DetTgt(Tgt):
    labels: Tensor                                  # 类别 ID，int64 [N]
    boxes: Tensor                                   # XYXY 框，float32 [N,4]


@dataclass(frozen=True)
class SSegTgt(Tgt):
    mask: Tensor                                    # 类别掩码，int64 [H,W]，默认忽略值 -100


@dataclass(frozen=True)
class ISegTgt(Tgt):
    labels: Tensor                                  # 实例类别，int64 [N]
    masks: Tensor                                   # 实例掩码，bool [N,H,W]
    boxes: Tensor | None = None                     # XYXY 框，float32 [N,4]


@dataclass(frozen=True)
class KeypointTgt(Tgt):
    labels: Tensor  # int64 [N]
    points: Tensor  # XY，float32 [N,2]


# 5. 模型预测类型


@dataclass(frozen=True)
class ClsPred(Pred):
    label: Tensor                                   # 预测类别，int64 标量
    score: Tensor                                   # 类别置信度，float32 标量
    scores: Tensor                                  # 全部类别概率，float32 [C]


@dataclass(frozen=True)
class DetPred(Pred):
    labels: Tensor                                  # 预测类别，int64 [M]
    boxes: Tensor                                   # XYXY 框，float32 [M,4]
    scores: Tensor                                  # 目标置信度，float32 [M]


@dataclass(frozen=True)
class SSegPred(Pred):
    mask: Tensor                                    # 预测类别图，int64 [H,W]
    scores: Tensor | None = None                    # 像素类别概率，float32 [C,H,W]


@dataclass(frozen=True)
class ISegPred(Pred):
    labels: Tensor                                  # 实例类别，int64 [M]
    masks: Tensor                                   # 实例掩码，bool [M,H,W]
    scores: Tensor                                  # 实例置信度，float32 [M]
    boxes: Tensor | None = None                     # XYXY 框，float32 [M,4]


# 6. 训练与评估过程类型


@dataclass
class TrnBtchRec:
    loss: Tensor                                    # 批次平均损失，保留梯度
    predictions: Tensor | Sequence[Pred]            # 分类及语义分割 logits，或逐图预测
    targets: Tensor | Sequence[Tgt]                 # 批次张量或逐图目标
    batch_size: int                                 # 实际图像数


@dataclass
class EvlBtchRec:
    loss: float                                     # 当前批次平均损失，无梯度
    predictions: Sequence[Pred]                     # 后处理后的逐图预测
    targets: Sequence[Tgt]                          # 同序逐图目标
    batch_size: int                                 # 实际图像数
    num_classes: int | None = None                  # 分割必填，来自 logits 通道数


@dataclass(frozen=True)
class TrnEpSmry:
    epoch: int                                      # 轮次，从 1 开始
    lr: float                                       # 轮初首个参数组的学习率
    loss: float                                     # 按样本数加权的平均损失
    step_losses: list[float]                        # 每个 Step 的损失
    num_samples: int
    num_batches: int


@dataclass(frozen=True)
class EvlEpSmry:
    loss: float | None                                  # 平均损失，未计算时为 None
    metrics: Mtrcs                                      # 全量评估指标
    num_samples: int
    num_batches: int


# 7. 性能评价类型


@dataclass(frozen=True)
class ClsMtrcs(Mtrcs):
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float                                         # 各类别 F1 的均值
    roc_auc: float                                          # 多分类取宏平均 OvR，缺类时为 NaN
    confusion_matrix: list[list[int]]                       # [C,C]，行真值、列预测


@dataclass(frozen=True)
class DetMtrcs(Mtrcs):
    precision: float                                        # 同类框一对一匹配的精确率
    recall: float                                           # 同一匹配阈值下的召回率
    mean_iou: float                                         # 匹配框对的平均 IoU
    map50: float                                            # 框 mAP，IoU = 0.50
    map50_95: float                                         # 框 mAP，IoU 0.50:0.05:0.95


@dataclass(frozen=True)
class SSegMtrcs(Mtrcs):
    pixel_accuracy: float                                   # 各项均排除忽略像素
    mean_iou: float                                         # 含背景，跳过空并集
    mean_dice: float                                        # 含背景
    foreground_iou: float                                   # 前景宏平均 IoU
    foreground_precision: float
    foreground_recall: float
    confusion_matrix: list[list[int]]                       # 像素混淆矩阵 [C,C]，行真值、列预测


@dataclass(frozen=True)
class ISegMtrcs(Mtrcs):
    mask_map50: float                                       # 掩码 mAP，IoU = 0.50
    mask_map50_95: float                                    # 掩码 mAP，IoU 0.50:0.05:0.95
    box_map50: float | None = None                          # 可选框 mAP，IoU = 0.50
    box_map50_95: float | None = None                       # 可选框 mAP，IoU 0.50:0.05:0.95
