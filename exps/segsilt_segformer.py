"""Train and evaluate SegFormer-B0 for pipe sediment segmentation.

author: Ale
date: 2026-12-26
"""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import v2

from src.algorithm.segformer import SegFormer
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
)

# -------------------- 实验参数 --------------------
DATASET_CONFIG = Path("dataset/segsilt.yaml")
OUTPUT_DIR = Path("run/segsilt-segformer")
FINISH_MARKER = "Finish Training"
SEED = 6666
MAX_SAMPLES = 1000
BATCH_SIZE = 16
EPOCHS = 100
PATIENCE = 20


def main() -> None:
    # -------------------- 1. 初始化实验环境 --------------------
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = OUTPUT_DIR / datetime.now(timezone.utc).astimezone().strftime(
        "%Y%m%d-%H%M%S-%f"
    )
    logger = setup_logging(
        run_dir / "run.log",
        level="DEBUG",
        finish_marker=FINISH_MARKER,
    )

    try:
        logger.info(
            "[1/5] SegFormer-B0 | device=%s | seed=%d | output=%s",
            device,
            SEED,
            run_dir,
        )

        # -------------------- 2. 加载与划分数据集 --------------------
        logger.info("[2/5] Loading dataset from %s", DATASET_CONFIG)
        config = load_dataset_config(DATASET_CONFIG)
        ignore_index = config.get("ignore_index", -100)

        logger.info("Discovering image and annotation files...")
        paths = discover_samples(config)

        logger.info("Found %d sample pairs.", len(paths))
        samples = load_samples(
            paths, config, max_samples=MAX_SAMPLES, seed=SEED, logger=logger
        )

        logger.info("Building segmentation masks for %d samples...", len(samples))
        dataset = SSegDataset(samples, ignore_index=ignore_index)
        dataset.classes = tuple(config["classes"].values())

        logger.info("Splitting dataset...")
        splits = split_dataset(dataset, seed=SEED)

        logger.info(
            "Samples | train=%d | val=%d | test=%d",
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
        )

        save_sample_preview(splits["train"], run_dir / "train_samples.png")

        train_loader, val_loader, test_loader = build_loaders(
            splits,
            batch_size=BATCH_SIZE,
            train_transform=v2.Compose([preprocess, seg_augment]),
            eval_transform=preprocess,
            generator=torch.Generator().manual_seed(SEED),
        )

        # -------------------- 3. 构建模型并训练 --------------------
        logger.info(
            "[3/5] Training | epochs=%d | batch size=%d | patience=%d",
            EPOCHS,
            BATCH_SIZE,
            PATIENCE,
        )
        model = SegFormer().to(device)
        logger.info("Exporting model graph and summary...")
        inputs = torch.zeros(1, 3, 224, 224, device=device)
        save_model_summary(model, inputs, run_dir / "model.txt")
        save_model_graph(model, inputs, run_dir / "model.png")

        criterion = SegLoss.CrossEntropy(ignore_index=ignore_index).to(device)
        metric_cls = partial(SSegMetrics, model.num_classes, ignore_index)
        optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

        history = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            criterion,
            device,
            epochs=EPOCHS,
            patience=PATIENCE,
            scheduler=scheduler,
            metric_cls=metric_cls,
            monitor="foreground_iou",
            output_dir=run_dir,
        )

        save_training_curves(history, run_dir / "segmentation_training.png")

        # -------------------- 4. 加载最佳权重并测试 --------------------
        logger.info("[4/5] Evaluating best.pt on the test set")

        model.load_state_dict(
            torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
        )
        test = eval_one_epoch(
            model, test_loader, criterion, device, metric_cls=metric_cls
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
        images, masks = next(iter(test_loader))
        with torch.inference_mode():
            outputs = model(images.to(device))
            predictions = torch.stack(
                [pred.mask for pred in model.postprocess(outputs)]
            ).cpu()
        save_segmentation_plots(
            test.metrics.confusion_matrix,
            dataset.classes,
            images,
            masks,
            predictions,
            run_dir,
        )
        logger.info(
            "Experiment complete | epochs=%d | output=%s", len(history), run_dir
        )
        finish_logging(FINISH_MARKER)
    finally:
        shutdown_logging()


if __name__ == "__main__":
    main()
