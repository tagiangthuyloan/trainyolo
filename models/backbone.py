from __future__ import annotations

import torch.nn as nn
import torchvision


class ConvNextBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        weights = getattr(torchvision.models, "ConvNeXt_Tiny_Weights", None)
        model = torchvision.models.convnext_tiny(weights=weights.DEFAULT if weights else None)
        self.features = model.features
        self.out_channels = [192, 384, 768]

    def forward(self, x):
        feats = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in (3, 5, 7):
                feats.append(x)
        return feats


class ResNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        weights = getattr(torchvision.models, "ResNet50_Weights", None)
        model = torchvision.models.resnet50(weights=weights.DEFAULT if weights else None)
        self.stem = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool)
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4
        self.out_channels = [512, 1024, 2048]

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c3, c4, c5]
