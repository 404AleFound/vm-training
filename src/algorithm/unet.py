"""U-Net 语义分割模型。"""

from mmseg import models as mmseg
from torch import Tensor, nn

from src.common.types import SSegPred


class UNet(nn.Module):
    num_classes = 2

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
            num_classes=self.num_classes,
            out_channels=self.num_classes,
            num_convs=1,
            concat_input=False,
            norm_cfg={"type": "BN"},
        )

        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, x: Tensor) -> Tensor:
        return self.decode_head(self.backbone(x))

    def postprocess(self, outputs: Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(dim=1)]
