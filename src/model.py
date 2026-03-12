# model.py

import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


def get_model(num_classes):

    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    # 🔥 Unfreeze deeper blocks
    for param in model.layer3.parameters():
        param.requires_grad = True

    for param in model.layer4.parameters():
        param.requires_grad = True

    # Replace final layer
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes)
    )

    for param in model.fc.parameters():
        param.requires_grad = True

    return model
