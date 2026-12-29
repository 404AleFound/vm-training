"""按指定随机种子串行调度管道泥沙语义分割实验。

author: Ale
date: 2026-12-29
"""

import argparse
import subprocess
import sys
from importlib import import_module
from pathlib import Path

MODELS = ("bisenetv2", "deeplabv3plus", "pidnet", "segformer", "unet")
SEEDS = (7788,)
TASKS = [
    (model, seed)
    for model in MODELS
    for seed in SEEDS
]


def main() -> None:
    """按编号调度实验，遇到失败时停止并提示续跑命令。"""
    parser = argparse.ArgumentParser(
        description="Run segmentation experiments sequentially."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List tasks without training."
    )
    group = parser.add_mutually_exclusive_group()
    indices = range(1, len(TASKS) + 1)
    group.add_argument(
        "--start-from",
        type=int,
        choices=indices,
        default=1,
        help="Resume at this task number.",
    )
    group.add_argument(
        "--task", type=int, choices=indices, help="Run only this task number."
    )
    args = parser.parse_args()

    if args.task is not None:
        model, seed = TASKS[args.task - 1]
        if args.dry_run:
            print(f"[{args.task}/{len(TASKS)}] {model} | seed={seed}")
            return
        experiment = import_module(f"exps.segsilt_{model}")
        experiment.EXPERIMENT_CONFIG["seed"] = seed
        experiment.main()
        return

    for index in range(args.start_from, len(TASKS) + 1):
        model, seed = TASKS[index - 1]
        print(f"[{index}/{len(TASKS)}] {model} | seed={seed}", flush=True)
        if args.dry_run:
            continue
        # 每次训练使用独立进程，避免上一轮的 CUDA 显存和全局状态影响下一轮。
        result = subprocess.run(
            [sys.executable, "-m", "exps.run_segsilt", "--task", str(index)],
            cwd=Path(__file__).resolve().parents[1],
            check=False,
        )
        if result.returncode:
            sys.exit(
                f"Task {index} failed. Resume with: python -m exps.run_segsilt --start-from {index}"
            )


if __name__ == "__main__":
    main()
