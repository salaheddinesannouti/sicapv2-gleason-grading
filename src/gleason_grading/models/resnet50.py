from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


def build_resnet50(num_classes, weights=ResNet50_Weights.IMAGENET1K_V2):
    model = resnet50(weights=weights)

    # Freeze the stem and the first two residual stages.
    frozen_blocks = (model.conv1, model.bn1, model.layer1, model.layer2)
    for block in frozen_blocks:
        block.requires_grad_(False)

    # # Replace the ImageNet classification head with one output per target class.
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    return model