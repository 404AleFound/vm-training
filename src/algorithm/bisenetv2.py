"""BiSeNet V2 语义分割模型。"""

from mmseg import models as mmseg
from torch import Tensor, nn
from torch.nn.functional import interpolate

from src.common.types import SSegPred


class BiSeNetV2(nn.Module):
    num_classes = 2

    def __init__(self) -> None:
        super().__init__()

        self.backbone = mmseg.BiSeNetV2(out_indices=(0,))

        self.decode_head = mmseg.FCNHead(
            in_channels=128,
            channels=1024,
            num_classes=self.num_classes,
            num_convs=1,
            concat_input=False,
            norm_cfg={"type": "BN"},
        )

        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, x: Tensor) -> Tensor:
        logits = self.decode_head(self.backbone(x))
        return interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def postprocess(self, outputs: Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(dim=1)]
