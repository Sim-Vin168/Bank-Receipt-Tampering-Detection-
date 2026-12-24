"""Shared EfficientNet-B0 backbone with bank and edit-status output heads."""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from torchvision.models.efficientnet import EfficientNet


class ReceiptClassifier(nn.Module):
    """Predict bank layout and real/edited appearance from one receipt image."""

    def __init__(self, backbone: EfficientNet, num_banks: int) -> None:
        super().__init__()
        if num_banks < 2:
            raise ValueError("Bank-layout classification requires at least two banks.")

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        feature_count = backbone.classifier[1].in_features
        self.bank_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(feature_count, num_banks),
        )
        self.authenticity_head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(feature_count, 2),
        )

        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(images)
        features = self.avgpool(features)
        features = torch.flatten(features, 1)
        return self.bank_head(features), self.authenticity_head(features)


def build_model(num_banks: int, pretrained: bool = True) -> ReceiptClassifier:
    """Create an EfficientNet-B0 transfer-learning model with two output heads."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    backbone = efficientnet_b0(weights=weights)
    return ReceiptClassifier(backbone, num_banks)
