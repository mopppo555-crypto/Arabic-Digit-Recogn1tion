import torch.nn as nn
from torchvision import models

def build_resnet18(num_classes=10, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    old = model.conv1
    model.conv1 = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                            stride=old.stride, padding=old.padding, bias=False)
    if pretrained:
        with __import__("torch").no_grad():
            model.conv1.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
