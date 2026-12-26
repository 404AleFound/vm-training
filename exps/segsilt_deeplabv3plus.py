"""管道淤积物分割 · DeepLabV3+。在项目根目录运行 python -m exps.segsilt_deeplabv3plus。"""

# ---------------------------------------------------------------------------------------------
# %% 01. 导入依赖
# ---------------------------------------------------------------------------------------------
import logging
from pathlib import Path
from unittest.mock import patch

import torch
from mmengine.logging import MMLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvista import trace_model

from src.algorithm.deeplabv3plus import DeepLabV3Plus
from src.common.config import save_config
from src.common.json import write_json
from src.common.logger import RUN_END, shutdown_logging, start_run
from src.common.types import GlobalConfig, TrainConfig
from src.common.utils import set_seed
from src.data import augment
from src.data.builder import build_dataset, load_dataset_config
from src.data.dataset import build_loaders
from src.data.split import save_split_csv, split_segmentation_dataset
from src.training import (
    SegEvaluator,
    SegLoss,
    SegMetric,
    evaluate,
    fit,
    load_checkpoint,
    seg_batch_step,
)
from src.training.visualize import save_sample_preview, save_segmentation_plots, save_training_curves

# ---------------------------------------------------------------------------------------------
# %% 02. 实验配置与日志设置
# ---------------------------------------------------------------------------------------------
config = GlobalConfig(
    name="segsilt-deeplabv3plus",
    run_root=Path("run"),
    dataset=load_dataset_config("dataset/segsilt.yaml"),
    seed=6666,
    max_samples=1000,
    split_ratios=(0.8, 0.1, 0.1),
)
train_config = TrainConfig(
    device="cuda" if torch.cuda.is_available() else "cpu",
    epochs=100,
    batch_size=16,
    num_workers=0,
    size=augment.INPUT_SIZE,
    lr=1e-3,
    weight_decay=1e-2,
)
min_lr = 1e-5
early_stop_patience = 20
set_seed(config.seed)
MMLogger.get_current_instance().setLevel(logging.WARNING)
run_dir, logger = start_run(config.run_root / config.name)
save_config(run_dir, config)

# ---------------------------------------------------------------------------------------------
# %% 03. 数据集划分与预览
# ---------------------------------------------------------------------------------------------
dataset = build_dataset(config.dataset, max_samples=config.max_samples, seed=config.seed)
datasets = split_segmentation_dataset(dataset, ratios=config.split_ratios, seed=config.seed)
logger.info("样本数 %s", {name: len(part) for name, part in datasets.items()})

save_split_csv(datasets, run_dir / "split.csv")
save_sample_preview(datasets["train"], run_dir / "train_samples.png")

# ---------------------------------------------------------------------------------------------
# %% 04. 数据增强与批次
# ---------------------------------------------------------------------------------------------
transform = augment.segmentation_transform
train_loader, val_loader, test_loader = build_loaders(
    datasets, batch_size=train_config.batch_size, num_workers=train_config.num_workers,
    size=train_config.size, transform=transform,
    generator=torch.Generator().manual_seed(config.seed),
)

# ---------------------------------------------------------------------------------------------
# %% 05. 模型构建与结构预览
# ---------------------------------------------------------------------------------------------
device = torch.device(train_config.device)
classes = config.dataset.class_names
model_factory = DeepLabV3Plus
model = model_factory(num_classes=len(classes), checkpoint_file=None).to(device).eval()
example = torch.zeros(1, 3, train_config.size, train_config.size, device=device)
with torch.inference_mode():
    logger.info("%s | %s -> %s", model_factory.__name__, example.shape, model(example).shape)
graph_path = run_dir / "deeplabv3plus_model.html"
# TorchVista 枚举 ResNetV1c 属性时需要深层 stem 的名称。
with patch.object(model.backbone, "norm1_name", "stem", create=True):
    trace_model(model=model, inputs=example, height=400, export_path=str(graph_path))

# 验证集前景 IoU 相同时，优先保留损失较低的权重。
criterion = SegLoss.CrossEntropy(ignore_index=config.dataset.ignore_index)
optimizer = AdamW(model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay)
scheduler = CosineAnnealingLR(optimizer, T_max=train_config.epochs, eta_min=min_lr)
evaluator = SegEvaluator(len(classes), ignore_index=config.dataset.ignore_index)
monitor = SegMetric.ForegroundIoU()
metrics = [
    monitor, SegMetric.PixelAccuracy(), SegMetric.MeanIoU(), SegMetric.MeanDice(),
    SegMetric.Precision(include_background=False), SegMetric.Recall(include_background=False),
]
save_config(
    run_dir, config, train_config, model=model_factory, criterion=criterion, optimizer=optimizer,
    scheduler=scheduler, min_lr=scheduler.eta_min, metrics=metrics, monitor=monitor,
    early_stop_patience=early_stop_patience, transform=transform,
)

# ---------------------------------------------------------------------------------------------
# %% 06. 训练验证与可视化
# ---------------------------------------------------------------------------------------------
result = fit(
    model, train_loader, val_loader, epochs=train_config.epochs, device=device, run_dir=run_dir,
    optimizer=optimizer, criterion=criterion, scheduler=scheduler,
    batch_step=seg_batch_step, evaluator=evaluator, metrics=metrics,
    monitor=monitor.get_name(), early_stop_patience=early_stop_patience,
)
save_training_curves(result, run_dir / "segmentation_training.png")

# ---------------------------------------------------------------------------------------------
# %% 07. 测试评估与可视化
# ---------------------------------------------------------------------------------------------
load_checkpoint(model, result.best_checkpoint, device)
model.eval()
test = evaluate(
    model, test_loader, device, evaluator=evaluator, metrics=metrics, criterion=criterion,
)
matrix = evaluator.last_confusion_matrix
assert matrix is not None
write_json(run_dir / "test.json", {
    "best_epoch": result.best_epoch, "num_samples": test.num_samples,
    "loss": test.loss, "metrics": test.metrics, "confusion_matrix": matrix.tolist(),
})
images, targets = next(iter(test_loader))
with torch.inference_mode():
    predictions = model(images.to(device)).argmax(1).cpu()
save_segmentation_plots(matrix, classes, images, targets["labels"], predictions, run_dir)
logger.info("测试集 %d 张 | loss %.4f | %s", test.num_samples, test.loss, test.metrics)
logger.info(RUN_END)
shutdown_logging()
