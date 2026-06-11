from __future__ import annotations

import torch.nn as nn

from .backbone import ConvNextBackbone, ResNetBackbone
from .fpn import FPN
from .heads import FCOSHead


class FCOSDetector(nn.Module):
    def __init__(self, num_classes: int = 5, backbone_name: str = "convnext_tiny"):
        super().__init__()
        try:
            self.backbone = ConvNextBackbone() if backbone_name == "convnext_tiny" else ResNetBackbone()
            self.backbone_name = backbone_name
        except Exception:
            self.backbone = ResNetBackbone()
            self.backbone_name = "resnet50"
        self.fpn = FPN(self.backbone.out_channels)
        self.head = FCOSHead(num_classes=num_classes)

    def forward(self, x):
        return self.head(self.fpn(self.backbone(x)))
