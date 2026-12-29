"""训练并评估用于管道泥沙语义分割的 DeepLabV3+ 模型。

author: Ale
date: 2026-12-26
"""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import v2

from src.algorithm.deeplabv3plus import DeepLabV3Plus
from src.common.logging import (
    finish_logging,
    setup_logging,
    shutdown_logging,
)
from src.common.types import SSegMtrcs
from src.data.augment import preprocess, seg_augment
from src.data.builder import discover_samples, load_dataset_config, load_samples
from src.data.dataset import SSegDataset, build_loaders
from src.data.split import split_dataset
from src.training import SegLoss, SSegMetrics, eval_one_epoch, fit
from src.training.visualize import (
    save_model_graph,
    save_model_summary,
    save_sample_preview,
    save_segmentation_plots,
    save_training_curves,
    save_worst_segmentation_plots,
)

# -------------------- 实验参数 --------------------
EXPERIMENT_CONFIG: dict[str, Any] = {
    "dataset_config": "dataset/segsilt.yaml",
    "output_dir": "run/segsilt-deeplabv3plus",
    "finish_marker": "Finish Training",
    "seed": 6666,
    "max_samples": None,
    "batch_size": 128,
    "epochs": 1000,
    "patience": 50,
    "monitor": "foreground_iou",
}


def main() -> None:
    """运行 DeepLabV3+ 分割实验并导出测试结果。"""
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
        logger.info("[1/5] DeepLabV3+ | device=%s | run_dir=%s", device, run_dir)
        logger.info("Config | %s", experiment)

        # -------------------- 2. 加载与划分数据集 --------------------
        logger.info("[2/5] Loading dataset from %s", experiment["dataset_config"])
        config = load_dataset_config(Path(experiment["dataset_config"]))
        ignore_index = config.get("ignore_index", -100)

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

        logger.info("Building segmentation masks for %d samples...", len(samples))
        dataset = SSegDataset(samples, ignore_index=ignore_index)
        dataset.classes = tuple(config["classes"].values())

        logger.info("Splitting dataset...")
        splits = split_dataset(dataset, seed=experiment["seed"])

        logger.info(
            "Samples | train=%d | val=%d | test=%d",
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
        )

        save_sample_preview(splits["train"], run_dir / "train_samples.png")

        train_loader, val_loader, test_loader = build_loaders(
            splits,
            batch_size=experiment["batch_size"],
            train_transform=v2.Compose([preprocess, seg_augment]),
            eval_transform=preprocess,
            generator=torch.Generator().manual_seed(experiment["seed"]),
        )

        # -------------------- 3. 构建模型并训练 --------------------
        logger.info(
            "[3/5] Training | epochs=%d | batch size=%d | patience=%d",
            experiment["epochs"],
            experiment["batch_size"],
            experiment["patience"],
        )
        model = DeepLabV3Plus().to(device)
        logger.info("Exporting model graph and summary...")
        inputs = torch.zeros(1, 3, 224, 224, device=device)
        save_model_summary(model, inputs, run_dir / "model.txt")
        save_model_graph(model, inputs, run_dir / "model.png")

        criterion = SegLoss.CrossEntropy(ignore_index=ignore_index).to(device)
        metric_cls = partial(SSegMetrics, model.num_classes, ignore_index)
        optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = CosineAnnealingLR(
            optimizer, T_max=experiment["epochs"], eta_min=1e-5
        )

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
            metric_cls=metric_cls,
            monitor=experiment["monitor"],
            output_dir=run_dir,
        )

        save_training_curves(history, run_dir / "segmentation_training.png")

        # -------------------- 4. 加载最佳权重并测试 --------------------
        logger.info("[4/5] Evaluating best.pt on the test set")

        model.load_state_dict(
            torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
        )
        batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        test = eval_one_epoch(
            model,
            test_loader,
            criterion,
            device,
            metric_cls=metric_cls,
            segmentation_batches=batches,
        )

        assert isinstance(test.metrics, SSegMtrcs)
        logger.info(
            "Test | loss=%.4f | foreground IoU=%.4f | mean Dice=%.4f",
            test.loss,
            test.metrics.foreground_iou,
            test.metrics.mean_dice,
        )

        # -------------------- 5. 导出测试指标与预测图 --------------------
        logger.info("[5/5] Saving test metrics and prediction plots")
        (run_dir / "test.json").write_text(
            json.dumps(asdict(test), indent=2), encoding="utf-8"
        )
        save_segmentation_plots(
            test.metrics.confusion_matrix, dataset.classes, *batches[0], run_dir
        )
        save_worst_segmentation_plots(
            batches,
            run_dir / "test_worst_predictions.png",
            monitor=experiment["monitor"],
            num_classes=model.num_classes,
            ignore_index=ignore_index,
        )
        logger.info(
            "Experiment complete | epochs=%d | output=%s", len(history), run_dir
        )
        finish_logging(experiment["finish_marker"])
    finally:
        shutdown_logging()


if __name__ == "__main__":
    main()
