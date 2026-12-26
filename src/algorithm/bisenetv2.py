"""定义使用 MMSegmentation 组件的 BiSeNet V2。"""

from pathlib import Path

from mmseg import models as mmseg
from torch import Tensor, nn
from torch.nn.functional import interpolate, pad


class BiSeNetV2(nn.Module):
    """使用双分支骨干和主 FCN 分割头进行语义分割。"""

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
        backbone_config = dict(out_indices=(0,), init_cfg=init_cfg)
        backbone_config.update(backbone_kwargs or {})
        self.backbone = mmseg.BiSeNetV2(**backbone_config)
        channels_by_stage = (self.backbone.bga_channels, *self.backbone.semantic_channels)
        head_config = dict(
            in_channels=channels_by_stage[self.backbone.out_indices[0]],
            in_index=0,
            channels=1024,
            num_convs=1,
            concat_input=False,
            dropout_ratio=0.1,
            num_classes=num_classes,
            norm_cfg=dict(type="BN"),
            align_corners=False,
        )
        head_config.update(head_kwargs or {})
        self.decode_head = mmseg.FCNHead(**head_config)
        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, images: Tensor) -> Tensor:
        """填充到骨干所需尺寸，返回裁回原图大小的分割分数。"""

        height, width = images.shape[-2:]
        padded = pad(images, (0, -width % 32, 0, -height % 32))
        logits = self.decode_head(self.backbone(padded))
        logits = interpolate(
            logits, size=padded.shape[-2:], mode="bilinear",
            align_corners=self.decode_head.align_corners,
        )
        return logits[..., :height, :width]
