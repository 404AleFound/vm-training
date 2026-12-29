# 环境配置

在项目根目录执行以下命令。`environment.yml` 通过 Conda 安装 Python 3.10、pip 和 Graphviz，并自动调用 pip 安装 `requirements.txt` 中的依赖。

## 创建或更新环境

首次安装：

```powershell
conda env create -f environment.yml
```

如果已有 `vm-training` 环境，改用更新命令，无需重新创建：

```powershell
conda env update -n vm-training -f environment.yml
```

如需临时使用清华 PyPI 镜像，在同一 PowerShell 会话中先执行 `$env:PIP_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"`，再运行上述创建或更新命令。该设置不改变 Conda 软件源。

## 验证环境

```powershell
conda activate vm-training
dot -V
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

`dot -V` 应显示 Graphviz 版本。导出 `model.png` 需要 Graphviz 的 `dot` 可执行程序，仅通过 pip 安装 `graphviz` Python 包无法提供该程序。找不到 `dot` 时，实验会跳过模型结构图导出并继续训练。

在 Windows 或 Linux 上使用支持 CUDA 的 NVIDIA 显卡且驱动兼容时，PyTorch 检查的预期输出为：

```
2.5.1+cu121
12.1
True
```

# 快速开始

激活环境后，在项目根目录选择一个实验运行：

```powershell
python -m exps.segsilt_deeplabv3plus
python -m exps.segsilt_bisenetv2
python -m exps.segsilt_pidnet
python -m exps.segsilt_segformer
python -m exps.segsilt_unet
python -m exps.clssilt_resnet
python -m exps.clswater_resnet
```
