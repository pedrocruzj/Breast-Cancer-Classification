import torch.nn as nn


class CancerNetwork(nn.Module):

    def __init__(self, features=30) -> None:
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.model(x)
