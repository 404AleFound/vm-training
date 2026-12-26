"""Markdown reports for classification experiments."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.common.json import write_json
from src.common.types import ClassificationResult, ClassStats, FitResult

__all__ = ["write_classification_report"]


def write_classification_report(
    run_dir: Path,
    *,
    title: str,
    config: Mapping[str, Any],
    distribution: Mapping[str, Mapping[int, ClassStats]],
    training: FitResult,
    test: ClassificationResult,
    note: str = "",
) -> Path:
    """Save test scores and a readable report alongside the run artifacts."""
    write_json(run_dir / "test.json", {
        "best_epoch": training.best_epoch,
        "num_samples": len(test.targets),
        "loss": test.loss,
        "metrics": test.metrics,
        "per_class": test.per_class,
    })
    # Older runs stored both sections in one flat dictionary.
    data = config.get("global", config)
    train = config.get("train", config)
    size = train["size"] if "size" in train else data["size"]
    classes: Sequence[str] = data["classes"]
    best = training.history[training.best_epoch - 1]
    monitor = train["monitor"]
    criterion = train.get("criterion", train.get("loss"))
    correct = int((test.predictions == test.targets).sum())
    lines = [
        f"# {title}", "",
        f"共训练 {len(training.history)} 轮，第 **{training.best_epoch}** 轮验证集 "
        f"{monitor} 为 **{best['val_metrics'][monitor]:.4f}**，验证损失为 {best['val_loss']:.4f}。",
        f"测试集共 {len(test.targets)} 张，预测正确 {correct} 张，损失为 {test.loss:.4f}。", "",
    ]
    if note:
        lines.extend([f"> {note}", ""])
    if test.predictions.unique().numel() == 1 and len(classes) > 1:
        label = classes[int(test.predictions[0])]
        lines.extend([f"**测试集全部预测为 {label}。** 请结合各类召回率解读准确率。", ""])

    lines.extend([
        "## 数据划分", "",
        "| 集合 | 总数 | " + " | ".join(classes) + " |",
        "| :--- | ---: |" + " ---: |" * len(classes),
    ])
    for name, stats in distribution.items():
        total = sum(item.count for item in stats.values())
        cells = [f"{stats[i].count} ({stats[i].ratio:.1%})" if i in stats else "0"
                 for i in range(len(classes))]
        lines.append(f"| {name} | {total} | " + " | ".join(cells) + " |")

    lines.extend([
        "", "## 模型与训练", "",
        f"模型为 {train['model']}，预训练权重{'已启用' if train['pretrained'] else '未启用'}。"
        f"输入尺寸 {size} × {size}，批大小 {train['batch_size']}，"
        f"随机种子 {data['seed']}。",
        f"使用 {criterion}、{train['optimizer']} 和 {train['scheduler']}，"
        f"初始学习率为 {train['lr']}。验证指标相同时选择验证损失更低的轮次。",
        "", "![训练曲线](curves.png)", "",
        "## 测试结果", "", "| 指标 | 得分 |", "| :--- | ---: |",
    ])
    for metric, value in test.metrics.items():
        lines.append(f"| {metric} | {value:.4f} |")
    lines.extend([
        "", "| 类别 | 样本数 | 精确率 | 召回率 | F1 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for name, scores in test.per_class.items():
        lines.append(
            f"| {name} | {int(scores['support'])} | {scores['precision']:.4f} | "
            f"{scores['recall']:.4f} | {scores['f1-score']:.4f} |"
        )
    lines.extend(["", "![混淆矩阵](confusion_matrix.png)", ""])
    if (run_dir / "errors.png").is_file():
        lines.extend(["### 错分样本", "", "图中从左到右为标注类别和预测类别。", "",
                      "![错分样本](errors.png)", ""])
    lines.extend([
        "## 试验文件", "",
        "[配置](config.json) · [划分清单](split.csv) · [训练样本](samples.png) · "
        "[训练记录](history.json) · [最佳权重](best.pth) · [测试指标](test.json) · "
        "[逐图预测](predictions.csv) · [日志](train.log)", "",
    ])
    path = run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
