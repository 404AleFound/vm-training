"""训练并评估用于管道泥沙分类的 ResNet-18 模型。

author: Ale
date: 2026-12-26
"""

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import v2

from src.algorithm.resnet18 import ResNet18
from src.common.logging import (
    finish_logging,
    setup_logging,
    shutdown_logging,
)
from src.common.types import ClsMtrcs
from src.data.augment import cls_augment, preprocess
from src.data.builder import discover_samples, load_dataset_config, load_samples
from src.data.dataset import ClsDataset, build_loaders
from src.data.split import split_dataset
from src.data.statistic import summarize_distribution
from src.training import ClsLoss, ClsMetrics, eval_one_epoch, fit
from src.training.visualize import (
    save_class_preview,
    save_classification_plots,
    save_model_graph,
    save_model_summary,
    save_training_curves,
)

# -------------------- 实验参数 --------------------
EXPERIMENT_CONFIG: dict[str, Any] = {
    "dataset_config": "dataset/clssilt.yaml",
    "output_dir": "run/clssilt-resnet18",
    "finish_marker": "Finish Training",
    "seed": 6666,
    "max_samples": 100,
    "batch_size": 16,
    "epochs": 1,
    "patience": None,
    "monitor": "macro_f1",
}


def main() -> None:
    """运行 ResNet-18 分类实验并导出测试结果。"""
    # -------------------- 1. 初始化实验环境 --------------------
    experiment = EXPERIMENT_CONFIG
    torch.manual_seed(experiment["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(experiment["output_dir"]) / datetime.now(
        timezone.utc
    ).astimezone().strftime("%Y%m%d-%H%M%S-%f")
    logger = setup_logging(
        run_dir / "run.log",
        level="DEBUG",
        finish_marker=experiment["finish_marker"],
    )

    try:
        logger.info("[1/5] ResNet-18 | device=%s | run_dir=%s", device, run_dir)
        logger.info("Config | %s", experiment)

        # -------------------- 2. 加载与划分数据集 --------------------
        logger.info("[2/5] Loading dataset from %s", experiment["dataset_config"])
        config = load_dataset_config(Path(experiment["dataset_config"]))
        classes = tuple(config["classes"].values())
        if classes != ("NoSilt", "Silt"):
            raise ValueError("Expected classes in this order: NoSilt, Silt")

        logger.info("Discovering image and annotation files...")
        paths = discover_samples(config)
        logger.info("Found %d sample pairs.", len(paths))
        samples = load_samples(
            paths,
            config,
            max_samples=experiment["max_samples"],
            seed=experiment["seed"],
            logger=logger,
        )

        logger.info("Building classification targets for %d samples...", len(samples))
        dataset = ClsDataset(samples)
        dataset.classes = classes
        if not any(tgt.label.item() == 0 for _, tgt in dataset.items):
            raise ValueError(
                "No verified NoSilt samples in the selection. Empty annotations are not negatives."
            )

        logger.info("Splitting dataset...")
        splits = split_dataset(dataset, seed=experiment["seed"])
        summarize_distribution(splits, logger)
        save_class_preview(splits["train"], run_dir / "samples.png")

        # 验证和测试保持训练时的标准化，不做随机翻转。
        normalize = cls_augment.transforms[-1]
        train_loader, val_loader, test_loader = build_loaders(
            splits,
            batch_size=experiment["batch_size"],
            train_transform=v2.Compose([preprocess, cls_augment]),
            eval_transform=v2.Compose([preprocess, normalize]),
            generator=torch.Generator().manual_seed(experiment["seed"]),
        )

        # -------------------- 3. 构建模型并训练 --------------------
        logger.info(
            "[3/5] Training | epochs=%d | batch size=%d | patience=%s",
            experiment["epochs"],
            experiment["batch_size"],
            experiment["patience"],
        )
        model = ResNet18(num_classes=len(classes)).to(device)
        logger.info("Exporting model graph and summary...")
        inputs = torch.zeros(1, 3, 224, 224, device=device)
        save_model_summary(model, inputs, run_dir / "model.txt")
        save_model_graph(model, inputs, run_dir / "model.png")

        criterion = ClsLoss.CrossEntropy().to(device)
        optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        scheduler = CosineAnnealingLR(optimizer, T_max=experiment["epochs"])

        history = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            criterion,
            device,
            epochs=experiment["epochs"],
            patience=experiment["patience"],
            scheduler=scheduler,
            metric_cls=ClsMetrics,
            monitor=experiment["monitor"],
            output_dir=run_dir,
        )
        save_training_curves(history, run_dir / "curves.png")

        # -------------------- 4. 加载最佳权重并测试 --------------------
        logger.info("[4/5] Evaluating best.pt on the test set")
        model.load_state_dict(
            torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
        )
        test = eval_one_epoch(
            model, test_loader, criterion, device, metric_cls=ClsMetrics
        )
        assert isinstance(test.metrics, ClsMtrcs)
        logger.info(
            "Test | loss=%.4f | accuracy=%.4f | macro F1=%.4f | ROC AUC=%.4f",
            test.loss,
            test.metrics.accuracy,
            test.metrics.macro_f1,
            test.metrics.roc_auc,
        )

        # -------------------- 5. 导出测试指标与预测结果 --------------------
        logger.info("[5/5] Saving test metrics, plots and predictions")
        (run_dir / "test.json").write_text(
            json.dumps(asdict(test), indent=2), encoding="utf-8"
        )
        scores = []
        with torch.inference_mode():
            for images, _ in test_loader:
                outputs = model(images.to(device))
                scores.append(
                    torch.stack(
                        [pred.scores for pred in model.postprocess(outputs)]
                    ).cpu()
                )
        probabilities = torch.cat(scores)
        test_set = splits["test"]
        save_classification_plots(probabilities, test_set, run_dir)

        image_paths = {path.id: path.img_path for path in paths}
        with (run_dir / "predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["image", "label", "prediction", "silt_score"])
            for key, (_, tgt), row in zip(
                test_set.sample_ids, test_set.items, probabilities, strict=True
            ):
                writer.writerow(
                    [
                        image_paths[key],
                        tgt.label.item(),
                        row.argmax().item(),
                        row[1].item(),
                    ]
                )
        logger.info(
            "Experiment complete | epochs=%d | output=%s", len(history), run_dir
        )
        finish_logging(experiment["finish_marker"])
    finally:
        shutdown_logging()


if __name__ == "__main__":
    main()
