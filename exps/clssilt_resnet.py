"""管道淤泥二分类。在项目根目录运行 python -m exps.clssilt_resnet。"""

# ---------------------------------------------------------------------------------------------
# %% 01. 导入依赖
# ---------------------------------------------------------------------------------------------
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.models import ResNet18_Weights, resnet18

from src.common.config import save_config
from src.common.csv import write_csv
from src.common.logger import RUN_END, shutdown_logging, start_run
from src.common.report import write_classification_report
from src.common.types import GlobalConfig, IndexSplit, TrainConfig
from src.common.utils import set_seed
from src.data import augment
from src.data.builder import build_dataset, load_dataset_config
from src.data.dataset import ClsDataset, build_loaders
from src.data.split import save_split_csv, split_indices
from src.data.statistic import summarize_distribution
from src.training import ClsEvaluator, ClsLoss, ClsMetric, cls_batch_step, evaluate_classification, fit
from src.training.checkpoint import load_checkpoint
from src.training.visualize import save_class_preview, save_classification_plots, save_training_curves

# ---------------------------------------------------------------------------------------------
# %% 02. 全局配置与日志设置
# ---------------------------------------------------------------------------------------------
global_config = GlobalConfig(
    name="clssilt-resnet18",
    run_root=Path("run"),
    dataset=load_dataset_config("dataset/clssilt.yaml"),
    seed=6666,
    max_samples=100,  # 三个集合的有效样本总上限，None 使用全部
    split_ratios=(0.8, 0.1, 0.1),
)
set_seed(global_config.seed)
run_dir, logger = start_run(global_config.run_root / global_config.name)
save_config(run_dir, global_config)

# ---------------------------------------------------------------------------------------------
# %% 03. 数据载入与检查
# ---------------------------------------------------------------------------------------------
dataset = build_dataset(
    global_config.dataset,
    max_samples=global_config.max_samples,
    seed=global_config.seed,
)
if not isinstance(dataset, ClsDataset) or dataset.classes != ("NoSilt", "Silt"):
    raise ValueError("淤泥分类试验要求类别顺序为 NoSilt、Silt")
logger.info(dataset.summary())
classes, labels = dataset.classes, dataset.labels
if 0 not in labels:
    raise ValueError("当前样本缺少已核验的 NoSilt 负样本，空标注不能用于二分类。")

# ---------------------------------------------------------------------------------------------
# %% 04. 数据集划分与预览
# ---------------------------------------------------------------------------------------------
splits: IndexSplit = split_indices(
    len(dataset), labels=labels, ratios=global_config.split_ratios, seed=global_config.seed,
)
distribution = summarize_distribution(labels, splits, classes, logger)
datasets = dataset.subsets(splits)

save_split_csv(datasets, run_dir / "split.csv")
save_class_preview(datasets["train"], run_dir / "samples.png")

# ---------------------------------------------------------------------------------------------
# %% 05. 训练配置与模型构建
# ---------------------------------------------------------------------------------------------
train_config = TrainConfig(
    device="cuda" if torch.cuda.is_available() else "cpu",
    epochs=1,
    batch_size=16,
    num_workers=0,
    size=augment.INPUT_SIZE,
    pretrained=False,
    lr=3e-4,
    weight_decay=1e-2,
)
if train_config.num_workers and torch.multiprocessing.get_start_method() == "spawn":
    raise ValueError("当前顺序脚本在 spawn 模式下需设置 num_workers=0")
transform = augment.classification_transform
train_loader, val_loader, test_loader = build_loaders(
    datasets,
    batch_size=train_config.batch_size,
    num_workers=train_config.num_workers,
    size=train_config.size, transform=transform,
)

device = torch.device(train_config.device)
weights = ResNet18_Weights.DEFAULT if train_config.pretrained else None
model_factory = resnet18
model = model_factory(weights=weights)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(device)
criterion = ClsLoss.CrossEntropy().to(device)
optimizer = AdamW(model.parameters(), lr=train_config.lr, weight_decay=train_config.weight_decay)
scheduler = CosineAnnealingLR(optimizer, T_max=train_config.epochs)
monitor = ClsMetric.F1Score()
metrics = [
    ClsMetric.Accuracy(), ClsMetric.Precision(), ClsMetric.Recall(), monitor, ClsMetric.AUROC(),
]
config = save_config(
    run_dir, global_config, train_config,
    model=model_factory, criterion=criterion, optimizer=optimizer,
    scheduler=scheduler, metrics=metrics, monitor=monitor, transform=transform,
)

# ---------------------------------------------------------------------------------------------
# %% 06. 训练验证与可视化
# ---------------------------------------------------------------------------------------------
training = fit(
    model, train_loader, val_loader,
    epochs=train_config.epochs, device=device, run_dir=run_dir,
    optimizer=optimizer, criterion=criterion, scheduler=scheduler,
    batch_step=cls_batch_step, evaluator=ClsEvaluator(),
    metrics=metrics, monitor=monitor.get_name(),
)
save_training_curves(training, run_dir / "curves.png")

# ---------------------------------------------------------------------------------------------
# %% 07. 测试评估与可视化
# ---------------------------------------------------------------------------------------------
load_checkpoint(model, training.best_checkpoint, device)
test = evaluate_classification(
    model, test_loader, device, classes=classes, criterion=criterion, metrics=metrics
)
test_set = datasets["test"]
if test.targets.tolist() != test_set.labels:
    raise ValueError("测试集标签顺序与划分清单不一致")
save_classification_plots(test, test_set, classes, run_dir)
logger.info("测试集 %d 张 | loss %.4f | %s", len(test.targets), test.loss, test.metrics)

silt_scores = test.probabilities[:, 1].tolist()
predictions = (
    {"image": image, "label": label, "prediction": pred, "silt_score": score}
    for image, label, pred, score in zip(
        test_set.image_paths, test_set.labels, test.predictions.tolist(), silt_scores, strict=True,
    )
)
write_csv(run_dir / "predictions.csv", predictions)

# ---------------------------------------------------------------------------------------------
# %% 08. 试验报告生成
# ---------------------------------------------------------------------------------------------
report_path = write_classification_report(
    run_dir, title="管道淤泥二分类 · ResNet-18",
    config=config, distribution=distribution,
    training=training, test=test,
    note="正样本由淤泥多边形标注派生，负样本仅使用已核验的 NoSilt 标注。",
)
logger.info("试验报告 %s", report_path.resolve())
logger.info(RUN_END)
shutdown_logging()
