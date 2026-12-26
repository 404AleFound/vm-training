"""定义使用 MMSegmentation 组件的 SegFormer-B0。"""

from pathlib import Path

from mmseg import models as mmseg
from torch import Tensor, nn
from torch.nn.functional import interpolate


class SegFormer(nn.Module):
    """使用 MiT-B0 骨干和 SegformerHead 进行语义分割。"""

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
            embed_dims=32,
            num_layers=[2, 2, 2, 2],
            num_heads=[1, 2, 5, 8],
            patch_sizes=[7, 3, 3, 3],
            sr_ratios=[8, 4, 2, 1],
            out_indices=(0, 1, 2, 3),
            mlp_ratio=4,
            qkv_bias=True,
            drop_path_rate=0.1,
            init_cfg=init_cfg,
        )
        backbone_config.update(backbone_kwargs or {})
        channels_by_stage = [backbone_config["embed_dims"] * heads for heads in backbone_config["num_heads"]]
        output_channels = [
            channels for stage, channels in enumerate(channels_by_stage)
            if stage in backbone_config["out_indices"]
        ]
        head_config = dict(
            in_channels=output_channels,
            in_index=list(range(len(output_channels))),
            channels=256,
            dropout_ratio=0.1,
            num_classes=num_classes,
            norm_cfg=dict(type="BN"),
            align_corners=False,
        )
        head_config.update(head_kwargs or {})
        self.backbone = mmseg.MixVisionTransformer(**backbone_config)
        self.decode_head = mmseg.SegformerHead(**head_config)
        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, images: Tensor) -> Tensor:
        """返回与输入图像同尺寸的逐像素类别分数。"""

        logits = self.decode_head(self.backbone(images))
        return interpolate(
            logits, size=images.shape[-2:], mode="bilinear",
            align_corners=self.decode_head.align_corners,
        )
