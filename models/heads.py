from __future__ import annotations

import math

import torch.nn as nn
import torch.nn.functional as F


class FCOSHead(nn.Module):
    def __init__(self, channels: int = 256, num_classes: int = 5):
        super().__init__()
        self.cls_tower = self._make_tower(channels, dropout=0.1)
        self.box_tower = self._make_tower(channels, dropout=0.0)
        self.ctr_tower = self._make_tower(channels, dropout=0.1)
        self.cls_logits = nn.Conv2d(channels, num_classes, 3, padding=1)
        self.bbox_pred = nn.Conv2d(channels, 4, 3, padding=1)
        self.centerness = nn.Conv2d(channels, 1, 3, padding=1)
        nn.init.constant_(self.cls_logits.bias, -math.log((1 - 0.01) / 0.01))

    @staticmethod
    def _make_tower(channels: int, dropout: float) -> nn.Sequential:
        layers = []
        for _ in range(4):
            layers += [
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.GroupNorm(32, channels),
                nn.ReLU(inplace=True),
            ]
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))
        return nn.Sequential(*layers)

    def forward(self, feats):
        cls, bbox, ctr = [], [], []
        for feat in feats:
            cls.append(self.cls_logits(self.cls_tower(feat)))
            bbox.append(F.relu(self.bbox_pred(self.box_tower(feat))))
            ctr.append(self.centerness(self.ctr_tower(feat)))
        return {"cls": cls, "bbox": bbox, "centerness": ctr}
