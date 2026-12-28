"""管道淤泥二分类。在项目根目录运行 python -m exps.clssilt_resnet。"""

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.transforms import v2

from src.algorithm.resnet18 import ResNet18
from src.common.logging import setup_logging, shutdown_logging
from src.data.augment import cls_augment, preprocess
from src.data.builder import discover_samples, load_dataset_config, load_samples
from src.data.dataset import ClsDataset, build_loaders
from src.data.split import split_dataset
from src.data.statistic import summarize_distribution
from src.training import ClsLoss, ClsMetrics, eval_one_epoch, fit
from src.training.visualize import save_class_preview, save_classification_plots, save_training_curves


def main() -> None:
    seed, epochs = 6666, 1
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path("run/clssilt-resnet18") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    logger = setup_logging(run_dir / "run.log")

    cfg = load_dataset_config("dataset/clssilt.yaml")
    paths = discover_samples(cfg)
    dataset = ClsDataset(load_samples(paths, cfg))
    dataset.classes = tuple(cfg["classes"].values())
    if dataset.classes != ("NoSilt", "Silt"):
        raise ValueError("淤泥分类要求类别顺序为 NoSilt、Silt")
    if not any(tgt.label.item() == 0 for _, tgt in dataset.items):
        raise ValueError("缺少已核验的 NoSilt 负样本，空标注不能用于二分类。")
    datasets = split_dataset(dataset, seed=seed, max_samples=100)
    summarize_distribution(datasets, logger)
    save_class_preview(datasets["train"], run_dir / "samples.png")
    # 验证和测试沿用分类增广的标准化，不做随机翻转。
    normalize = cls_augment.transforms[-1]
    train_loader, val_loader, test_loader = build_loaders(
        datasets, batch_size=16, train_transform=v2.Compose([preprocess, cls_augment]),
        eval_transform=v2.Compose([preprocess, normalize]),
        generator=torch.Generator().manual_seed(seed),
    )

    model = ResNet18(num_classes=len(dataset.classes)).to(device)
    criterion = ClsLoss.CrossEntropy().to(device)
    optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    history = fit(
        model, train_loader, val_loader, optimizer, criterion, device,
        metric_cls=ClsMetrics, monitor="macro_f1",
        epochs=epochs, output_dir=run_dir, scheduler=CosineAnnealingLR(optimizer, T_max=epochs),
    )
    save_training_curves(history, run_dir / "curves.png")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    test = eval_one_epoch(model, test_loader, criterion, device, metric_cls=ClsMetrics)
    logger.info("测试集 %s", test)
    (run_dir / "test.json").write_text(json.dumps(asdict(test), indent=2), encoding="utf-8")
    with torch.inference_mode():
        probabilities = torch.cat([model(x.to(device)).softmax(1).cpu() for x, _ in test_loader])
    test_set = datasets["test"]
    save_classification_plots(probabilities, test_set, run_dir)
    images = {path.id: path.img_path for path in paths}
    with (run_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "label", "prediction", "silt_score"])
        for key, (_, tgt), scores in zip(test_set.sample_ids, test_set.items, probabilities, strict=True):
            writer.writerow([images[key], tgt.label.item(), scores.argmax().item(), scores[1].item()])


if __name__ == "__main__":
    try:
        main()
    finally:
        shutdown_logging()
