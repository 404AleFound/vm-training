from pathlib import Path

from mmseg import models as mmseg
from torch import Tensor, nn
from torch.nn.functional import interpolate


class DeepLabV3Plus(nn.Module):
    """使用 MMSegmentation 的 DeepLabV3+ 进行管道图像分割。"""

    def __init__(
        self,
        num_classes: int = 2,
        checkpoint_file: Path | None = None,
        *,
        backbone_kwargs: dict | None = None,
        head_kwargs: dict | None = None,
    ) -> None:
        """构建骨干和分割头，支持本地骨干权重和组件参数覆盖。"""

        super().__init__()
        init_cfg = None
        if checkpoint_file is not None:
            init_cfg = dict(type="Pretrained", checkpoint=str(checkpoint_file))
        backbone_config = dict(
            depth=18,
            out_indices=(0, 1, 2, 3),
            strides=(1, 2, 1, 1),
            dilations=(1, 1, 2, 4),
            contract_dilation=True,
            init_cfg=init_cfg,
        )
        backbone_config.update(backbone_kwargs or {})
        self.backbone = mmseg.ResNetV1c(**backbone_config)
        head_config = dict(
            in_channels=self.backbone.feat_dim,
            in_index=3,
            channels=128,
            dilations=(1, 12, 24, 36),
            c1_in_channels=self.backbone.base_channels * self.backbone.block.expansion,
            c1_channels=12,
            num_classes=num_classes,
            norm_cfg=dict(type="GN", num_groups=4),
            align_corners=False,
        )
        head_config.update(head_kwargs or {})
        self.decode_head = mmseg.DepthwiseSeparableASPPHead(**head_config)
        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, images: Tensor) -> Tensor:
        """返回与输入图像同尺寸的逐像素类别分数。"""

        logits = self.decode_head(self.backbone(images))
        return interpolate(
            logits, size=images.shape[-2:], mode="bilinear",
            align_corners=self.decode_head.align_corners,
        )
