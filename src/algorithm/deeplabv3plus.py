"""DeepLabV3+ 语义分割模型。"""

from mmseg import models as mmseg
from torch import Tensor, nn
from torch.nn.functional import interpolate


class DeepLabV3Plus(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.backbone = mmseg.ResNetV1c(
            depth=18,
            strides=(1, 2, 1, 1),
            dilations=(1, 1, 2, 4),
            contract_dilation=True,
        )
        self.decode_head = mmseg.DepthwiseSeparableASPPHead(
            in_channels=512,
            in_index=3,
            channels=128,
            dilations=(1, 12, 24, 36),
            c1_in_channels=64,
            c1_channels=12,
            num_classes=2,
            norm_cfg={"type": "GN", "num_groups": 4},
        )

        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, x: Tensor) -> Tensor:
        logits = self.decode_head(self.backbone(x))
        return interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
