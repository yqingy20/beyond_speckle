"""Compact three-level U-Net for grayscale ultrasound segmentation."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs):
        layers = []
        for channels in (inputs, outputs):
            layers.extend([nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                           nn.GroupNorm(2, outputs), nn.ReLU(inplace=True)])
        super().__init__(*layers)


class UNet(nn.Module):
    """A fixed averaging stem limits CPU cost; all learned stages share both axes."""
    def __init__(self, width=4, learned_input=False, stem=4):
        super().__init__()
        if stem not in (1, 2, 4) or width < 2 or width % 2:
            raise ValueError("stem must be 1/2/4 and width must be a positive even integer")
        self.stem = stem
        channels = [width * 2**i for i in range(4)]
        self.enc = nn.ModuleList(ConvBlock(a, b) for a, b in zip([1] + channels, channels))
        self.dec = nn.ModuleList(ConvBlock(channels[i + 1] + channels[i], channels[i])
                                 for i in (2, 1, 0))
        self.head = nn.Conv2d(width, 1, 1)
        # Construct the trunk first so matched E0/E4 seeds have identical weights.
        self.front = (nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(4, 1, 3, padding=1)) if learned_input else None)
        if self.front is not None:
            nn.init.zeros_(self.front[-1].weight)
            nn.init.zeros_(self.front[-1].bias)

    def forward(self, x):
        size = x.shape[-2:]
        if self.front is not None:
            x = x + self.front(x)
        if self.stem > 1:
            x = F.avg_pool2d(x, self.stem)
        skips = []
        for block in self.enc[:-1]:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.enc[-1](x)
        for block, skip in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([skip, x], dim=1))
        return F.interpolate(self.head(x), size=size, mode="bilinear", align_corners=False)


def count_parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def objective(logits, target):
    probability = logits.sigmoid()
    intersection = (probability * target).sum((1, 2, 3))
    total = (probability + target).sum((1, 2, 3))
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - ((2*intersection + 1)/(total + 1)).mean()
