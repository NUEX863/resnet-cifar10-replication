"""ResNet-18/34/50/101/152 adapted from the supplied model definitions.

ImageNet: 7x7 stride-2 stem, max pooling, 1000 classes.
CIFAR-10 adaptation: 3x3 stride-1 stem, no max pooling, 10 classes.
Both use four stages and Option B projection shortcuts where dimensions change.
This CIFAR adaptation is separate from the paper's 6n+2 CIFAR models.
Bottleneck v1.5 (default) downsamples in 3x3; v1 downsamples in first 1x1.
Returns logits suitable for CrossEntropyLoss. No pretrained weights are loaded.
"""

import torch
from torch import nn


def _shortcut(in_channels, out_channels, stride):
    if stride == 1 and in_channels == out_channels:
        return nn.Identity()
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
        nn.BatchNorm2d(out_channels),
    )


class ResidualBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.left = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.shortcut = _shortcut(in_channels, channels, stride)
        self.relu = nn.ReLU()

    def forward(self, inputs):
        return self.relu(self.left(inputs) + self.shortcut(inputs))


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1, variant="v1.5"):
        super().__init__()
        if variant not in ("v1", "v1.5"):
            raise ValueError("variant must be v1 or v1.5")
        first_stride = stride if variant == "v1" else 1
        second_stride = stride if variant == "v1.5" else 1
        out_channels = channels * self.expansion
        self.left = nn.Sequential(
            nn.Conv2d(in_channels, channels, 1, first_stride, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, second_stride, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = _shortcut(in_channels, out_channels, stride)
        self.relu = nn.ReLU()

    def forward(self, inputs):
        return self.relu(self.left(inputs) + self.shortcut(inputs))


LAYOUTS = {
    18: (ResidualBlock, (2, 2, 2, 2)),
    34: (ResidualBlock, (3, 4, 6, 3)),
    50: (Bottleneck, (3, 4, 6, 3)),
    101: (Bottleneck, (3, 4, 23, 3)),
    152: (Bottleneck, (3, 8, 36, 3)),
}


class ResNet(nn.Module):
    def __init__(self, depth=34, dataset="imagenet", num_classes=None, variant="v1.5"):
        super().__init__()
        if depth not in LAYOUTS:
            raise ValueError("depth must be 18, 34, 50, 101 or 152")
        if dataset not in ("imagenet", "cifar10"):
            raise ValueError("dataset must be imagenet or cifar10")
        if variant not in ("v1", "v1.5"):
            raise ValueError("variant must be v1 or v1.5")
        if num_classes is None:
            num_classes = 1000 if dataset == "imagenet" else 10
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        self.model_name = f"resnet{depth}"
        self.dataset = dataset
        self.variant = variant
        self.depth = depth
        block, blocks = LAYOUTS[depth]
        self.in_channels = 64
        if dataset == "imagenet":
            stem_conv = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            stem_pool = nn.MaxPool2d(3, 2, 1)
        else:
            stem_conv = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
            stem_pool = nn.Identity()
        self.stem = nn.Sequential(stem_conv, nn.BatchNorm2d(64), nn.ReLU(), stem_pool)
        self.layer1 = self._make_layer(block, 64, blocks[0], 1)
        self.layer2 = self._make_layer(block, 128, blocks[1], 2)
        self.layer3 = self._make_layer(block, 256, blocks[2], 2)
        self.layer4 = self._make_layer(block, 512, blocks[3], 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def _make_layer(self, block, channels, count, stride):
        layers = []
        for index in range(count):
            block_stride = stride if index == 0 else 1
            options = {"variant": self.variant} if block is Bottleneck else {}
            layers.append(block(self.in_channels, channels, block_stride, **options))
            self.in_channels = channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, inputs):
        features = self.stem(inputs)
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        features = self.layer4(features)
        return self.fc(self.avgpool(features).flatten(1))


def create_model(depth=34, dataset="imagenet", num_classes=None, variant="v1.5", seed=1):
    """Construct on CPU with an isolated seed; transfer with model.to(device)."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an integer in [0, 2**64)")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return ResNet(depth, dataset, num_classes, variant)


def ResNet18(**kwargs):
    return create_model(18, **kwargs)


def ResNet34(**kwargs):
    return create_model(34, **kwargs)


def ResNet50(**kwargs):
    return create_model(50, **kwargs)


def ResNet101(**kwargs):
    return create_model(101, **kwargs)


def ResNet152(**kwargs):
    return create_model(152, **kwargs)
