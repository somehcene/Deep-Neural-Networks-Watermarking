import torch.nn as nn
from torchvision.models import vgg16_bn

def build_vgg16_bn(num_classes: int):
    m = vgg16_bn(weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m
