"""Small CNN image classifier: 3x16x16 images -> 10 class logits.

The model contract OpenAssembler reads (see openassembler.toml):

* ``create_model()`` returns a CPU float32 ``torch.nn.Module``;
* ``forward`` is built from supported operations only: ``Conv2d`` (groups=1), ReLU,
  ``MaxPool2d``, ``AdaptiveAvgPool2d(1)``, flatten and ``Linear``;
* the output is ``[batch, classes]`` logits, so ``loss = "cross_entropy"`` can consume it.
"""
import torch
from torch import nn

BATCH, CHANNELS, SIZE, CLASSES = 8, 3, 16, 10


class SmallCNN(nn.Module):
    def __init__(self, classes=CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(CHANNELS, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(16, classes)

    def forward(self, images):
        return self.classifier(torch.flatten(self.features(images), 1))


def create_model():
    return SmallCNN()


example_inputs = (torch.randn(BATCH, CHANNELS, SIZE, SIZE),)
