"""PIDNet-S 语义分割模型。"""

from mmseg import models as mmseg
from mmseg.models.decode_heads import pid_head
from torch import Tensor, nn
from torch.nn.functional import interpolate, pad

from src.common.types import SSegPred


class PIDNet(nn.Module):
    num_classes = 2

    def __init__(self) -> None:
        super().__init__()

        self.backbone = mmseg.PIDNet(
            in_channels=3,
            channels=32,
            ppm_channels=96,
            num_stem_blocks=2,
            num_branch_blocks=3,
            align_corners=False,
        )
        self.decode_head = pid_head.BasePIDHead(in_channels=128, channels=128)
        self.classifier = nn.Conv2d(128, self.num_classes, kernel_size=1)

        self.backbone.init_weights()
        if self.decode_head.init_cfg is not None:
            self.decode_head.init_weights()
        nn.init.kaiming_normal_(self.classifier.weight, mode="fan_out", nonlinearity="relu")
        if self.classifier.bias is not None:
            nn.init.zeros_(self.classifier.bias)

    def forward(self, x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        x = pad(x, (0, -width % 8, 0, -height % 8))
        features = self.backbone(x)
        if isinstance(features, tuple):
            features = features[1]
        logits = self.decode_head(features, self.classifier)
        logits = interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=True)
        return logits[..., :height, :width]

    def postprocess(self, outputs: Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(dim=1)]
