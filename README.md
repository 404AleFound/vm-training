# 环境配置

```
conda create -n vm-training python=3.10 -y

conda activate vm-training

python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

验证：
```
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

预期输出：

```
2.5.1+cu121
12.1
True
```
