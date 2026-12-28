"""管道淤积物分割 · SegFormer-B0。在项目根目录运行 python -m exps.segsilt_segformer。"""

import json
from dataclasses import asdict
from datetime import datetime
from functools import partial
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import v2

from src.algorithm.segformer import SegFormer
from src.common.logging import setup_logging, shutdown_logging
from src.common.types import SSegMtrcs
from src.data.augment import preprocess, seg_augment
from src.data.builder import discover_samples, load_dataset_config, load_samples
from src.data.dataset import SSegDataset, build_loaders
from src.data.split import split_dataset
from src.training import SegLoss, SSegMetrics, eval_one_epoch, fit
from src.training.visualize import save_sample_preview, save_segmentation_plots, save_training_curves


def main() -> None:
    seed, epochs = 6666, 100
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path("run/segsilt-segformer") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    logger = setup_logging(run_dir / "run.log")

    cfg = load_dataset_config("dataset/segsilt.yaml")
    ignore_index = cfg.get("ignore_index", -100)
    dataset = SSegDataset(load_samples(discover_samples(cfg), cfg), ignore_index=ignore_index)
    dataset.classes = tuple(cfg["classes"].values())
    datasets = split_dataset(dataset, seed=seed, max_samples=1000)
    logger.info("样本数 %s", {name: len(part) for name, part in datasets.items()})
    save_sample_preview(datasets["train"], run_dir / "train_samples.png")
    train_loader, val_loader, test_loader = build_loaders(
        datasets, batch_size=16, train_transform=v2.Compose([preprocess, seg_augment]),
        eval_transform=preprocess, generator=torch.Generator().manual_seed(seed),
    )

    model = SegFormer().to(device)
    criterion = SegLoss.CrossEntropy(ignore_index=ignore_index).to(device)
    metric_cls = partial(SSegMetrics, model.num_classes, ignore_index)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    history = fit(
        model, train_loader, val_loader, optimizer, criterion, device,
        epochs=epochs, output_dir=run_dir, scheduler=scheduler, patience=20,
        metric_cls=metric_cls, monitor="foreground_iou",
    )
    save_training_curves(history, run_dir / "segmentation_training.png")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    test = eval_one_epoch(model, test_loader, criterion, device, metric_cls=metric_cls)
    logger.info("测试集 %s", test)
    (run_dir / "test.json").write_text(json.dumps(asdict(test), indent=2), encoding="utf-8")
    assert isinstance(test.metrics, SSegMtrcs)
    images, masks = next(iter(test_loader))
    with torch.inference_mode():
        predictions = model(images.to(device)).argmax(1).cpu()
    save_segmentation_plots(
        test.metrics.confusion_matrix, dataset.classes, images, masks, predictions, run_dir,
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        shutdown_logging()
