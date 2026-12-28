"""U-Net 语义分割模型。"""

from mmseg import models as mmseg
from torch import Tensor, nn


class UNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.backbone = mmseg.UNet(
            in_channels=3,
            base_channels=32,
            upsample_cfg={"type": "mmseg.InterpConv"},
        )
        self.decode_head = mmseg.FCNHead(
            in_channels=32,
            in_index=-1,
            channels=32,
            num_classes=2,
            out_channels=2,
            num_convs=1,
            concat_input=False,
            norm_cfg={"type": "BN"},
            loss_decode={"type": "CrossEntropyLoss", "avg_non_ignore": True},
        )

        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, x: Tensor) -> Tensor:
        return self.decode_head(self.backbone(x))
