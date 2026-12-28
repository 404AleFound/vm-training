"""定义图像样本、标注、训练目标、预测结果及训练与评估所需的公共数据结构。

类型顺序对应 doc/类型定义.md。Tensor 形状中，B 表示批量大小，C 表示类别数，
H、W 表示图像高度和宽度，N、M 分别表示单张图像的标注数量和预测数量。

author: Ale
date: 2026-12-26
"""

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


# ---------------------------------------------------------------------------------------------
# 01. 基础数据类型
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Img:
    """单张 RGB 图像，通道顺序为 [3, H, W]。"""

    data: Tensor  # 原图为 uint8 [0, 255] 或浮点数 [0, 1]，标准化后可超出该范围


@dataclass(frozen=True)
class Ann:
    """原始标注的公共基类，保留标注文件中的任务语义。"""


@dataclass(frozen=True)
class Tgt:
    """单张图像的训练目标基类，几何信息与当前图像对齐。"""


@dataclass(frozen=True)
class Pred:
    """单张图像的预测结果基类，由模型对原始输出进行后处理后生成。"""


@dataclass(frozen=True)
class Mtrcs:
    """在整个评估集上汇总的任务指标基类。"""


# ---------------------------------------------------------------------------------------------
# 02. 样本数据类型
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SmplPth:
    """通过样本 ID 配对图像和标注路径，此时尚未解码图像。"""

    id: str
    img_path: Path
    anno_path: Path


@dataclass(frozen=True)
class Smpl:
    """已读取的原始样本，包含图像和未经增广的标注。"""

    id: str
    img: Img
    anno: Ann


# ---------------------------------------------------------------------------------------------
# 03. 原始标注类型
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pt:
    """图像像素坐标，以左上角为原点，向右为 x 正方向，向下为 y 正方向。"""

    x: float  # 横坐标（像素）
    y: float  # 纵坐标（像素）


@dataclass(frozen=True)
class BBox:
    """由左上角和右下角确定的轴对齐边界框。"""

    top_left: Pt
    bottom_right: Pt


@dataclass(frozen=True)
class Plgn:
    """由有序顶点描述的多边形轮廓。"""

    points: Sequence[Pt]  # 按轮廓顺序排列的顶点


@dataclass(frozen=True)
class ClsAnn(Ann):
    """单标签分类标注，每张图像对应一个类别 ID。"""

    label: int


@dataclass(frozen=True)
class DetAnn(Ann):
    """目标检测标注，类别与原图边界框按索引对应。"""

    labels: Sequence[int]
    boxes: Sequence[BBox]  # 与类别一一对应的边界框


@dataclass(frozen=True)
class SSegAnn(Ann):
    """语义分割标注，每个多边形对应一个类别 ID。"""

    labels: Sequence[int]  # 各多边形的类别 ID
    polygons: Sequence[Plgn]
    ignored: Sequence[Plgn] = ()  # 不参与损失和指标计算的区域


@dataclass(frozen=True)
class ISegAnn(Ann):
    """实例分割标注，同一实例可包含多个不相连的多边形。"""

    labels: Sequence[int]  # 各实例的类别 ID
    polygons: Sequence[Sequence[Plgn]]  # 按实例分组的多边形
    ignored: Sequence[Plgn] = ()  # 不参与损失和指标计算的区域


@dataclass(frozen=True)
class KeypointAnn(Ann):
    """关键点标注，类别与原图像素坐标按索引对应。"""

    labels: Sequence[int]
    points: Sequence[Pt]


# ---------------------------------------------------------------------------------------------
# 04. 训练目标类型
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClsTgt(Tgt):
    """单标签分类目标，组批后类别 ID 的形状为 [B]。"""

    label: Tensor  # 类别 ID，int64 标量


@dataclass(frozen=True)
class DetTgt(Tgt):
    """目标检测的类别和边界框，坐标以当前图像的像素为单位。"""

    labels: Tensor  # 类别 ID，int64 [N]
    boxes: Tensor  # 像素坐标 (x1, y1, x2, y2)，float32 [N, 4]


@dataclass(frozen=True)
class SSegTgt(Tgt):
    """语义分割的逐像素类别图，忽略区域不参与损失和指标计算。"""

    mask: Tensor  # 类别掩码，int64 [H, W]，默认忽略值 -100


@dataclass(frozen=True)
class ISegTgt(Tgt):
    """实例分割目标，每个实例对应一张独立的二值 Mask。"""

    labels: Tensor  # 实例类别，int64 [N]
    masks: Tensor  # 实例掩码，bool [N, H, W]
    boxes: Tensor | None = None  # 像素坐标 (x1, y1, x2, y2)，float32 [N, 4]


@dataclass(frozen=True)
class KeypointTgt(Tgt):
    """与图像同步变换后的关键点类别和像素坐标。"""

    labels: Tensor  # 关键点类别 ID，int64 [N]
    points: Tensor  # 像素坐标 (x, y)，float32 [N, 2]


# ---------------------------------------------------------------------------------------------
# 05. 模型预测类型
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClsPred(Pred):
    """分类预测，保留所有类别的概率以计算 ROC AUC。"""

    label: Tensor  # 预测类别，int64 标量
    score: Tensor  # 预测类别的概率，float32 标量
    scores: Tensor  # 全部类别概率，float32 [C]


@dataclass(frozen=True)
class DetPred(Pred):
    """检测预测，类别、边界框和置信度按索引对应。"""

    labels: Tensor  # 预测类别，int64 [M]
    boxes: Tensor  # 像素坐标 (x1, y1, x2, y2)，float32 [M, 4]
    scores: Tensor  # 目标置信度，float32 [M]


@dataclass(frozen=True)
class SSegPred(Pred):
    """语义分割预测，默认只保留类别图以节省内存。"""

    mask: Tensor  # 预测类别图，int64 [H, W]
    scores: Tensor | None = None  # 像素类别概率，float32 [C, H, W]


@dataclass(frozen=True)
class ISegPred(Pred):
    """实例分割预测，类别、Mask、置信度和可选边界框按索引对应。"""

    labels: Tensor  # 实例类别，int64 [M]
    masks: Tensor  # 实例掩码，bool [M, H, W]
    scores: Tensor  # 实例置信度，float32 [M]
    boxes: Tensor | None = None  # 像素坐标 (x1, y1, x2, y2)，float32 [M, 4]


# ---------------------------------------------------------------------------------------------
# 06. 训练与评估过程类型
# ---------------------------------------------------------------------------------------------


@dataclass
class TrnBtchRec:
    """一个训练 Batch 的损失、预测和目标，损失保留计算图。"""

    loss: Tensor  # 批次平均损失，保留梯度
    predictions: Tensor | Sequence[Pred]  # 分类及语义分割 logits，或逐图预测
    targets: Tensor | Sequence[Tgt]  # 批次张量或逐图目标
    batch_size: int  # 实际图像数


@dataclass
class EvlBtchRec:
    """一个评估 Batch 的平均损失及按图像顺序配对的预测和目标。"""

    loss: float  # 当前批次平均损失，无梯度
    predictions: Sequence[Pred]  # 后处理后的逐图预测
    targets: Sequence[Tgt]  # 同序逐图目标
    batch_size: int  # 实际图像数
    num_classes: int | None = (
        None  # 分割任务必填，即使当前 Batch 缺少某些类别也保持不变
    )


@dataclass(frozen=True)
class TrnEpSmry:
    """一个训练 Epoch 的学习率、逐步损失和汇总统计。"""

    epoch: int  # 轮次，从 1 开始
    lr: float  # 轮初首个参数组的学习率
    loss: float  # 按样本数加权的平均损失
    step_losses: list[float]  # 每个 Step 的损失
    num_samples: int
    num_batches: int


@dataclass(frozen=True)
class EvlEpSmry:
    """一次完整验证或测试的平均损失、任务指标和样本统计。"""

    loss: float | None  # 平均损失，未计算时为 None
    metrics: Mtrcs  # 全量评估指标
    num_samples: int
    num_batches: int


# ---------------------------------------------------------------------------------------------
# 07. 性能评价类型
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClsMtrcs(Mtrcs):
    """分类指标，宏平均时各参与统计的类别权重相同。"""

    accuracy: float
    macro_precision: float  # 各类别精确率的均值
    macro_recall: float  # 各类别召回率的均值
    macro_f1: float  # 各类别 F1 的均值
    roc_auc: float  # 多分类取宏平均 OvR，缺类时为 NaN
    confusion_matrix: list[list[int]]  # [C, C]，行真值、列预测


@dataclass(frozen=True)
class DetMtrcs(Mtrcs):
    """检测指标，按类别对预测框与真实框进行一对一匹配。"""

    precision: float  # 同类框一对一匹配的精确率
    recall: float  # 同一匹配阈值下的召回率
    mean_iou: float  # 匹配框对的平均 IoU
    map50: float  # 框 mAP，IoU = 0.50
    map50_95: float  # 框 mAP，IoU 0.50:0.05:0.95


@dataclass(frozen=True)
class SSegMtrcs(Mtrcs):
    """基于全局像素混淆矩阵的分割指标，排除忽略像素，类别 0 为背景。"""

    pixel_accuracy: float  # 所有有效像素中预测正确的比例
    mean_iou: float  # 含背景，跳过空并集
    mean_dice: float  # 含背景，跳过真值和预测均为空的类别
    foreground_iou: float  # 前景宏平均 IoU
    foreground_precision: float  # 前景类别的宏平均精确率
    foreground_recall: float  # 前景类别的宏平均召回率
    confusion_matrix: list[list[int]]  # 像素混淆矩阵 [C, C]，行真值、列预测


@dataclass(frozen=True)
class ISegMtrcs(Mtrcs):
    """实例分割指标，分别报告 Mask 和可选边界框的 mAP。"""

    mask_map50: float  # 掩码 mAP，IoU = 0.50
    mask_map50_95: float  # 掩码 mAP，IoU 0.50:0.05:0.95
    box_map50: float | None = None  # 可选框 mAP，IoU = 0.50
    box_map50_95: float | None = None  # 可选框 mAP，IoU 0.50:0.05:0.95
