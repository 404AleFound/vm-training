"""SegFormer-B0 语义分割模型。"""

from mmseg import models as mmseg
from torch import Tensor, nn
from torch.nn.functional import interpolate


class SegFormer(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.backbone = mmseg.MixVisionTransformer(
            embed_dims=32,
            num_layers=[2, 2, 2, 2],
            num_heads=[1, 2, 5, 8],
            qkv_bias=True,
            drop_path_rate=0.1,
        )
        self.decode_head = mmseg.SegformerHead(
            in_channels=[32, 64, 160, 256],
            in_index=[0, 1, 2, 3],
            channels=256,
            num_classes=2,
            norm_cfg={"type": "BN"},
        )

        self.backbone.init_weights()
        self.decode_head.init_weights()

    def forward(self, x: Tensor) -> Tensor:
        logits = self.decode_head(self.backbone(x))
        return interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
