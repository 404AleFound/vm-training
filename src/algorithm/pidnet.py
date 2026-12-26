"""定义使用 MMSegmentation 组件的 PIDNet-S。"""

from pathlib import Path

from mmseg import models as mmseg
from mmseg.models.decode_heads import pid_head
from torch import Tensor, nn
from torch.nn.functional import interpolate, pad


class PIDNet(nn.Module):
    """使用 PIDNet-S 骨干和主分割头进行语义分割。"""

    def __init__(
        self,
        num_classes: int = 2,
        checkpoint_file: Path | None = None,
        *,
        backbone_kwargs: dict | None = None,
        head_kwargs: dict | None = None,
    ) -> None:
        """构建分割模型，支持本地骨干权重和组件参数覆盖。"""

        super().__init__()
        init_cfg = None
        if checkpoint_file is not None:
            init_cfg = dict(type="Pretrained", checkpoint=str(checkpoint_file))
        backbone_config = dict(
            in_channels=3,
            channels=32,
            ppm_channels=96,
            num_stem_blocks=2,
            num_branch_blocks=3,
            align_corners=False,
            init_cfg=init_cfg,
        )
        backbone_config.update(backbone_kwargs or {})
        head_config = dict(in_channels=backbone_config["channels"] * 4, channels=128)
        head_config.update(head_kwargs or {})
        self.backbone = mmseg.PIDNet(**backbone_config)
        self.decode_head = pid_head.BasePIDHead(**head_config)
        self.classifier = nn.Conv2d(head_config["channels"], num_classes, kernel_size=1)
        self.backbone.init_weights()
        if self.decode_head.init_cfg is not None:
            self.decode_head.init_weights()
        nn.init.kaiming_normal_(self.classifier.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.classifier.bias)

    def forward(self, images: Tensor) -> Tensor:
        """返回裁回原图大小的主分支分割分数。"""

        height, width = images.shape[-2:]
        padded = pad(images, (0, -width % 8, 0, -height % 8))
        features = self.backbone(padded)
        fused_features = features[1] if isinstance(features, tuple) else features
        logits = self.decode_head(fused_features, self.classifier)
        logits = interpolate(logits, size=padded.shape[-2:], mode="bilinear", align_corners=True)
        return logits[..., :height, :width]
