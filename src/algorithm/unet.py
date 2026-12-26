from mmseg import models as mmseg
from torch import Tensor, nn


class UNet(nn.Module):
    """使用 MMSegmentation 的 U-Net 和 FCNHead 进行语义分割。"""

    def __init__(
        self,
        num_classes: int = 2,
        base_channels: int = 32,
        *,
        backbone_kwargs: dict | None = None,
        head_kwargs: dict | None = None,
    ) -> None:
        """初始化 U-Net 骨干和分类头，并传入各自的覆盖参数。"""

        super().__init__()
        backbone_config = {
            "in_channels": 3,
            "base_channels": base_channels,
            "upsample_cfg": dict(type="mmseg.InterpConv"),
            **(backbone_kwargs or {}),
        }
        head_config = {
            "in_channels": backbone_config["base_channels"],
            "in_index": -1,
            "channels": backbone_config["base_channels"],
            "num_convs": 1,
            "concat_input": False,
            "num_classes": num_classes,
            "norm_cfg": dict(type="BN"),
            "loss_decode": dict(
                type="CrossEntropyLoss",
                use_sigmoid=False,
                loss_weight=1.0,
                avg_non_ignore=True,
            ),
            **(head_kwargs or {}),
        }
        head_config.setdefault("out_channels", head_config["num_classes"])
        self.backbone = mmseg.UNet(**backbone_config)
        self.decode_head = mmseg.FCNHead(**head_config)
        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, images: Tensor) -> Tensor:
        """接收预处理后的 RGB 图像，返回逐像素的类别分数。"""

        return self.decode_head(self.backbone(images))
